"""ANF-ISA v1 single-stream runtime for KV260 (direct PL_CLK0 & MMCM bitstreams)."""
import ctypes
import json
import pathlib
import re
import time
import xml.etree.ElementTree as ET
import numpy as np
from pynq import Clocks, MMIO, Overlay, allocate

REG_CTRL        = 0x00  # [0]=START, [1]=CANCEL
REG_STATUS      = 0x04
REG_DDR_BASE_LO = 0x08
REG_DDR_BASE_HI = 0x0C
REG_PROG_LEN    = 0x10
REG_STREAM_OFF   = 0x14
REG_SCHED_MODE  = 0x18
REG_SIGNATURE   = 0x1C
REG_DDR_LIMIT    = 0x20
REG_HW_VERSION  = 0x24  # v1.0: 0x0001_0000

PERF_REGS = {
    "total":        0x40,
    "gemm":         0x44,
    "tri_overlap":  0x48,
    "dma":          0x4C,
    "dma_exposed":  0x50,
    "dma_rd_beats": 0x54,
    "dma_wr_beats": 0x58,
    "ifetch_beats": 0x5C,
    "idle_gap":     0x60,
    "compute":      0x64,
    "ew":           0x68,
    "overlap":      0x6C,
    "stall_ld":     0x70,
    "stall_st":     0x74,
    "stall_conv":   0x78,
    "stall_vec":    0x7C,
}

HW_SIGNATURE = 0x414E4631
_PINNED = []  # A hung master can still reference this memory. Never recycle it.

class CmaLockedError(RuntimeError):
    """The FPGA may still own the CMA buffer and requires a system reset."""


def _sync_cma_range(buf, off: int, size: int, is_flush: bool):
    a0 = off & ~63
    a1 = min(len(buf), (off + size + 63) & ~63)
    ln = a1 - a0
    if ln <= 0:
        return
    try:
        dev = getattr(buf, "device", None)
        bo = getattr(buf, "bo", None)
        if dev is not None and bo is not None:
            phys = int(buf.physical_address) + a0
            if is_flush:
                dev.flush(bo, a0, phys, ln)
            else:
                dev.invalidate(bo, a0, phys, ln)
            return
    except Exception:
        pass
    if is_flush:
        buf.flush()
    else:
        buf.invalidate()


_DEFAULT_CLOCK = object()
MAX_SUPPORTED_FREQ_MHZ = 300.0


def _inspect_hwh_clocks(bit_path: str) -> dict:
    """Parse companion .hwh XML to detect PS pl_clk0, MMCM (clk_wiz), and NPU core clock."""
    hwh_path = pathlib.Path(bit_path).with_suffix(".hwh")
    if not hwh_path.is_file():
        raise FileNotFoundError(f"Companion HWH file not found: {hwh_path}")
    root = ET.parse(hwh_path).getroot()
    modules = {m.attrib.get("INSTANCE", ""): m for m in root.findall("./MODULES/MODULE")}

    ps_mhz = None
    npu_mhz = None
    uses_mmcm = False

    for mod in modules.values():
        if mod.attrib.get("MODTYPE") == "zynq_ultra_ps_e":
            for port in mod.findall("./PORTS/PORT"):
                if port.attrib.get("NAME") == "pl_clk0" and "CLKFREQUENCY" in port.attrib:
                    ps_mhz = float(port.attrib["CLKFREQUENCY"]) / 1e6
                    break

    for inst, mod in modules.items():
        if "npu" in inst.lower() or "npu" in mod.attrib.get("MODTYPE", "").lower():
            for port in mod.findall("./PORTS/PORT"):
                if port.attrib.get("NAME") == "clk" and "CLKFREQUENCY" in port.attrib:
                    npu_mhz = float(port.attrib["CLKFREQUENCY"]) / 1e6
                    for conn in port.findall("./CONNECTIONS/CONNECTION"):
                        src_mod = modules.get(conn.attrib.get("INSTANCE", ""))
                        if src_mod is not None and src_mod.attrib.get("MODTYPE") == "clk_wiz":
                            uses_mmcm = True
                    break
            if npu_mhz is not None:
                break

    if not uses_mmcm and any(m.attrib.get("MODTYPE") == "clk_wiz" for m in modules.values()):
        if ps_mhz and npu_mhz and abs(npu_mhz - ps_mhz) > 1.0:
            uses_mmcm = True

    if ps_mhz is None:
        ps_mhz = 100.0 if uses_mmcm else (npu_mhz or 250.0)
    if npu_mhz is None:
        npu_mhz = ps_mhz
    mmcm_ratio = (npu_mhz / ps_mhz) if (uses_mmcm and ps_mhz > 0) else 1.0
    return {
        "ps_mhz": ps_mhz,
        "npu_mhz": npu_mhz,
        "uses_mmcm": uses_mmcm,
        "mmcm_ratio": mmcm_ratio,
    }


def _load_layout():
    here = pathlib.Path(__file__).resolve().parent
    path = here / "layout_neon.so"
    if path.is_file():
        try:
            lib = ctypes.CDLL(str(path))
        except OSError as exc:
            import warnings
            warnings.warn(f"Using NumPy because {path} could not load: {exc}", RuntimeWarning)
            return None
        args = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.pack_f32.argtypes = args + [ctypes.c_double]
        lib.unpack_i8.argtypes = args
        lib.pack_f32.restype = lib.unpack_i8.restype = None
        if hasattr(lib, "pack_i8"):
            lib.pack_i8.argtypes = args
            lib.pack_i8.restype = None
        if hasattr(lib, "copy_bytes"):
            lib.copy_bytes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.copy_bytes.restype = None
        return lib
    return None


_LAYOUT = _load_layout()


def _native_shape(meta, storage):
    if _LAYOUT is None or meta.get("layout") != "nhwc16":
        return None
    shape = meta.get("shape", [])
    if len(shape) != 4:
        return None
    n, c, h, w = shape
    stride = meta["storage_shape"][-1]
    if (n == 1 and h > 0 and w > 0 and 0 < c <= stride <= 64
            and list(meta["storage_shape"]) == [1, h, w, stride]
            and storage.flags.c_contiguous and storage.dtype == np.uint8
            and h * w * stride == storage.size == meta["size_bytes"] < 2**31):
        return h * w, c, stride
    return None


class ANFGraphRunner:
    """PYNQ hardware inference runner for NPU4FPGA v1.0 KV260 bundles."""

    def __init__(self, bit_path: str, freq_mhz=_DEFAULT_CLOCK):
        if _PINNED:
            raise RuntimeError("DMA still owns CMA. System reset required.")
        self.bit_path = str(bit_path)
        clk_info = _inspect_hwh_clocks(self.bit_path)
        self.uses_mmcm = bool(clk_info["uses_mmcm"])

        if self.uses_mmcm:
            ps_mhz = clk_info["ps_mhz"]
            npu_mhz = clk_info["npu_mhz"]
            if npu_mhz > MAX_SUPPORTED_FREQ_MHZ + 1.0:
                raise ValueError(
                    f"HWH NPU clock {npu_mhz:.3f} MHz exceeds max supported {MAX_SUPPORTED_FREQ_MHZ:.0f} MHz"
                )
            if freq_mhz is not _DEFAULT_CLOCK:
                requested = float(freq_mhz)
                if abs(requested - npu_mhz) > 1.5 and abs(requested - ps_mhz) > 1.5:
                    raise ValueError(
                        f"MMCM bitstream fixes NPU clock at {npu_mhz:.3f} MHz "
                        f"(PS pl_clk0={ps_mhz:.3f} MHz); cannot override to {requested:.3f} MHz"
                    )
            fclk0_target = ps_mhz
        else:
            default_npu = clk_info["npu_mhz"]
            requested = default_npu if freq_mhz is _DEFAULT_CLOCK else float(freq_mhz)
            if not 0 < requested <= MAX_SUPPORTED_FREQ_MHZ + 1.0:
                raise ValueError(f"Supported PL clock range is (0, {MAX_SUPPORTED_FREQ_MHZ:.0f}] MHz")
            fclk0_target = requested

        self.overlay = Overlay(self.bit_path)
        actual_fclk0 = float(Clocks.fclk0_mhz)
        if abs(actual_fclk0 - fclk0_target) > 0.5:
            Clocks.fclk0_mhz = fclk0_target
            if self.uses_mmcm:
                # Allow MMCM re-lock and proc_sys_reset release before first AXI-Lite access
                time.sleep(0.005)
            actual_fclk0 = float(Clocks.fclk0_mhz)
        if abs(actual_fclk0 - fclk0_target) > 1.0:
            raise RuntimeError(
                f"Unexpected PS pl_clk0 {actual_fclk0:.3f} MHz (expected {fclk0_target:.3f} MHz)"
            )
        self.fclk0_mhz = actual_fclk0
        self.freq_mhz = actual_fclk0 * clk_info["mmcm_ratio"] if self.uses_mmcm else actual_fclk0

        ip_key = None
        for k in self.overlay.ip_dict:
            if "npu" in k.lower():
                ip_key = k
                break
        if ip_key is None:
            raise RuntimeError(f"No NPU IP found in overlay ip_dict: {list(self.overlay.ip_dict.keys())}")

        ip_info = self.overlay.ip_dict[ip_key]
        self.phys_ctrl_addr = int(ip_info["phys_addr"])
        ctrl_range = int(ip_info["addr_range"])
        if ctrl_range < 0x80:
            raise RuntimeError("NPU AXI-Lite address range does not cover the v1.0 registers")
        # The PS interconnect may advertise a very large window in the HWH.
        # Map only the page containing the control and performance registers.
        self.mmio = MMIO(self.phys_ctrl_addr, min(ctrl_range, 0x1000))

        sig = self.mmio.read(REG_SIGNATURE)
        if sig != HW_SIGNATURE:
            raise RuntimeError(f"Hardware signature mismatch: got 0x{sig:08x}, expected 0x{HW_SIGNATURE:08x}")

        ver_reg = self.mmio.read(REG_HW_VERSION)
        if ver_reg != 0x00010000:
            raise RuntimeError(f"Expected v1.0, got 0x{ver_reg:08x}")
        self.hw_version = (1, 0)
        self.cma_buf = self.manifest = self.bundle_dir = None
        self._locked = False

    def _guard(self):
        if self._locked:
            raise CmaLockedError("DMA is locked. Keep this process alive and reset the system.")
        state = self.mmio.read(REG_STATUS)
        if state & 8:
            self._pin()
        if state & 2:
            raise RuntimeError("Hardware is busy")

    def _pin(self):
        if not self._locked:
            self._locked = True
            _PINNED.append(self.cma_buf)
        raise CmaLockedError("AXI failed to drain. CMA locked. Keep process alive and reset the system.")

    def close(self):
        if self.cma_buf is not None and not self._locked:
            self._guard()
            self.cma_buf.freebuffer()
            self.cma_buf = self.manifest = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _check_bundle_compat(self, manifest: dict):
        self._guard()
        if (manifest.get("isa") != "ANF-ISA-v1" or manifest.get("layout") != "nhwc16"
                or manifest.get("min_hw_version") != "1.0"):
            raise ValueError("Expected a v1.0 ANF-ISA v1 NHWC16 model")

    def load_bundle(self, bundle_dir: str, cacheable: bool = False):
        bdir = pathlib.Path(bundle_dir)
        manifest = json.loads((bdir / "manifest.json").read_text())
        self._check_bundle_compat(manifest)
        ddr_bytes = (bdir / "ddr_image.bin").read_bytes()

        limit = int(manifest["ddr_image_size"])
        count = int(manifest["num_instructions"])
        off = int(manifest["cmd_stream_off"])
        program = (bdir/"program.bin").read_bytes()
        if not (0 < count and 0 <= off and off % 32 == 0 and len(program) == 32*count
                and len(ddr_bytes) == manifest["ddr_file_size"] <= limit < 2**32
                and ddr_bytes[off:off+32*count] == program):
            raise ValueError("Invalid DDR image or command stream")
        for obj in manifest["inputs"]+manifest["outputs"]:
            size = obj.get("storage_bytes", obj["size_bytes"])
            if not (0 <= obj["ddr_offset"] <= limit-size):
                raise ValueError("Tensor outside DDR image")
        self.close()
        self.cma_buf = allocate(shape=((limit+4095) & ~4095,), dtype=np.uint8, cacheable=cacheable)
        self.cma_buf[:len(ddr_bytes)] = np.frombuffer(ddr_bytes, dtype=np.uint8)
        self.cma_buf.flush()
        phys_base = int(self.cma_buf.physical_address)
        if phys_base & 31 or phys_base+limit >= 2**40:
            raise ValueError("Invalid CMA physical range")
        self.mmio.write(REG_DDR_BASE_LO, phys_base & 0xffffffff)
        self.mmio.write(REG_DDR_BASE_HI, phys_base >> 32)
        self.mmio.write(REG_STREAM_OFF, off)
        self.mmio.write(REG_DDR_LIMIT, limit)
        self.mmio.write(REG_PROG_LEN, count)
        self.manifest, self.bundle_dir = manifest, bdir
        return phys_base

    def get_input_buffer(self):
        """Return (writable int8 NHWC16 CMA view, physical DDR4 address) for zero-copy upstream producers."""
        self._guard()
        if self.cma_buf is None or self.manifest is None:
            raise RuntimeError("No model bundle loaded. Call load_bundle() first.")
        inp_meta = self.manifest["inputs"][0]
        off = int(inp_meta["ddr_offset"])
        length = int(inp_meta["size_bytes"])
        shape = tuple(inp_meta.get("storage_shape") or inp_meta["shape"])
        view = np.asarray(self.cma_buf[off:off + length]).view(np.int8).reshape(shape)
        phys = int(self.cma_buf.physical_address) + off
        return view, phys

    def _write_dynamic_input(self, x: np.ndarray, input_layout: str = "auto"):
        inp_meta = self.manifest["inputs"][0]
        arr = np.asarray(x)
        off = int(inp_meta["ddr_offset"])
        length = int(inp_meta["size_bytes"])
        target = np.asarray(self.cma_buf[off:off + length])
        is_nhwc16_meta = (inp_meta.get("layout") == "nhwc16")
        storage_shape = tuple(inp_meta.get("storage_shape") or inp_meta["shape"])

        # Fast path 0: Zero-copy (caller already populated runner.get_input_buffer() in-place)
        if arr.ctypes.data == target.ctypes.data and arr.nbytes == length:
            if getattr(self.cma_buf, "cacheable", False):
                _sync_cma_range(self.cma_buf, off, length, is_flush=True)
            return

        # Fast path 1: Upstream already produces INT8 NHWC16 (zero quantize, zero transpose)
        is_prepacked_nhwc16 = (
            arr.dtype == np.int8 and (
                input_layout == "nhwc16"
                or (
                    input_layout == "auto"
                    and (
                        tuple(arr.shape) == storage_shape
                        or (len(storage_shape) == 4 and storage_shape[0] == 1
                            and tuple(arr.shape) == storage_shape[1:])
                        or (arr.ndim == 1 and arr.nbytes == length)
                    )
                )
            )
        )
        if is_prepacked_nhwc16:
            if arr.nbytes != length:
                raise ValueError(
                    f"INT8 NHWC16 input size mismatch: got {arr.nbytes} B ({arr.shape}), expected {length} B ({storage_shape})"
                )
            src = np.ascontiguousarray(arr)
            if _LAYOUT is not None and hasattr(_LAYOUT, "copy_bytes") and target.flags.writeable:
                _LAYOUT.copy_bytes(src.ctypes.data, target.ctypes.data, length)
            else:
                self.cma_buf[off:off + length] = src.view(np.uint8).reshape(-1)
            if getattr(self.cma_buf, "cacheable", False):
                _sync_cma_range(self.cma_buf, off, length, is_flush=True)
            return

        # Fast path 2: Pre-quantized INT8 NCHW -> NHWC16 transpose only (no float division/rounding)
        shape = _native_shape(inp_meta, target)
        if (arr.dtype == np.int8 and is_nhwc16_meta and list(arr.shape) == inp_meta["shape"]):
            src = np.ascontiguousarray(arr)
            if shape and _LAYOUT is not None and hasattr(_LAYOUT, "pack_i8") and target.flags.writeable:
                _LAYOUT.pack_i8(src.ctypes.data, target.ctypes.data, *shape)
            else:
                n, c, h, w = inp_meta["shape"]
                packed = np.zeros(storage_shape, dtype=np.int8)
                packed[..., :c] = src.transpose(0, 2, 3, 1)
                self.cma_buf[off:off + length] = packed.view(np.uint8).reshape(-1)
            if getattr(self.cma_buf, "cacheable", False):
                _sync_cma_range(self.cma_buf, off, length, is_flush=True)
            return

        # Standard path: FP32 NCHW -> fp64 quantize + NHWC16 transpose
        scale = float(inp_meta.get("scale", 1.0)) or 1.0
        if (shape and arr.dtype == np.float32 and arr.flags.c_contiguous
                and list(arr.shape) == inp_meta["shape"]
                and target.flags.writeable):
            _LAYOUT.pack_f32(arr.ctypes.data, target.ctypes.data, *shape, scale)
            if getattr(self.cma_buf, "cacheable", False):
                _sync_cma_range(self.cma_buf, off, length, is_flush=True)
            return
        if arr.dtype != np.int8:
            temp = np.divide(arr.astype(np.float64, copy=False), scale)
            np.rint(temp, out=temp)
            arr = np.clip(temp, -127, 127, out=temp).astype(np.int8)

        if inp_meta["layout"] == "nhwc16_s2d" and list(arr.shape) == inp_meta["raw_nchw_shape"]:
            h, w, _ = storage_shape
            packed = np.zeros(storage_shape, dtype=np.int8)
            packed[..., :12] = arr[0].transpose(1, 2, 0).reshape(
                h, 2, w, 2, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, 12)
            arr = packed
        if is_nhwc16_meta:
            n, c, h, w = inp_meta["shape"]
            if tuple(arr.shape) != (n, c, h, w):
                raise ValueError(f"Expected NCHW {(n, c, h, w)} or INT8 NHWC16 {storage_shape}, got {arr.shape}")
            packed = np.zeros(storage_shape, dtype=np.int8)
            packed[..., :c] = arr.transpose(0, 2, 3, 1)
            arr = packed

        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
        self.cma_buf[off:off + len(raw)] = raw
        if getattr(self.cma_buf, "cacheable", False):
            _sync_cma_range(self.cma_buf, off, len(raw), is_flush=True)

    def read_raw_output_span(self) -> np.ndarray:
        start = int(self.manifest["outputs"][0]["ddr_offset"])
        length = sum(m.get("storage_bytes", m["size_bytes"]) for m in self.manifest["outputs"])
        if getattr(self.cma_buf, "cacheable", False):
            _sync_cma_range(self.cma_buf, start, length, is_flush=False)
        return np.asarray(self.cma_buf[start:start + length]).view(np.int8).copy()

    def _read_outputs(self, dequantize, raw_nhwc16: bool = False):
        outputs = {}
        for meta in self.manifest["outputs"]:
            off, length = int(meta["ddr_offset"]), int(meta["size_bytes"])
            if getattr(self.cma_buf, "cacheable", False):
                _sync_cma_range(self.cma_buf, off, length, is_flush=False)
            storage = np.asarray(self.cma_buf[off:off + length])
            shape = meta.get("shape")
            if raw_nhwc16:
                st_shape = meta.get("storage_shape")
                raw = storage.view(np.int8)
                if st_shape and int(np.prod(st_shape)) == raw.size:
                    raw = raw.reshape(st_shape)
                elif shape and int(np.prod(shape)) == raw.size:
                    raw = raw.reshape(shape)
            else:
                dims = _native_shape(meta, storage)
                if dims:
                    raw = np.empty(shape, dtype=np.int8)
                    _LAYOUT.unpack_i8(storage.ctypes.data, raw.ctypes.data, *dims)
                else:
                    raw = storage.view(np.int8).copy()
                    if meta.get("layout") == "nhwc16" and shape and len(shape) == 4:
                        n, c, h, w = shape
                        raw = raw.reshape(meta["storage_shape"])[..., :c].transpose(0, 3, 1, 2)
                        if raw.shape != (n, c, h, w):
                            raise ValueError("Output storage shape does not match logical shape")
                        raw = np.ascontiguousarray(raw)
                    elif shape and int(np.prod(shape)) == raw.size:
                        raw = raw.reshape(shape)
            if dequantize:
                raw = raw.astype(np.float32) * float(meta.get("scale", 1.0))
            name = meta.get("name", "output")
            if name in outputs:
                raise ValueError(f"Duplicate output {name}")
            outputs[name] = raw
        return next(iter(outputs.values())) if len(outputs) == 1 else outputs

    def infer(
        self,
        input_data=None,
        overlap: bool = True,
        dequantize: bool = False,
        timeout_s: float = 10.0,
        clear_output: bool = False,
        read_perf: bool = True,
        input_layout: str = "auto",
        raw_nhwc16: bool = False,
    ):
        self._guard()
        if self.cma_buf is None or self.manifest is None:
            raise RuntimeError("No model bundle loaded. Call load_bundle() first.")

        t_wall0 = time.perf_counter()
        if input_data is not None:
            self._write_dynamic_input(input_data, input_layout=input_layout)
        elif getattr(self.cma_buf, "cacheable", False):
            # The zero-copy view can have been filled by the host CPU.
            meta = self.manifest["inputs"][0]
            _sync_cma_range(self.cma_buf, int(meta["ddr_offset"]), int(meta["size_bytes"]), is_flush=True)

        t_input = time.perf_counter()
        if clear_output:
            for meta in self.manifest["outputs"]:
                off = int(meta["ddr_offset"])
                length = int(meta.get("storage_bytes", meta["size_bytes"]))
                self.cma_buf[off:off + length] = 0xAA
                if getattr(self.cma_buf, "cacheable", False):
                    _sync_cma_range(self.cma_buf, off, length, is_flush=True)

        self.mmio.write(REG_SCHED_MODE, 1 if overlap else 0)

        deadline = time.monotonic()+timeout_s
        try:
            self.mmio.write(REG_CTRL, 1)
            while True:
                status = self.mmio.read(REG_STATUS)
                if status & 8:
                    self._pin()
                if not status & 2 and status & 5:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("NPU timed out")
        except BaseException:
            if not self._locked:
                try:
                    self.mmio.write(REG_CTRL, 2)
                    stop = time.monotonic()+1
                    while self.mmio.read(REG_STATUS) & 2:
                        if time.monotonic() > stop:
                            self._pin()
                except BaseException:
                    self._pin()
            raise
        if status & 4:
            raise RuntimeError(f"NPU fault {(status >> 8) & 255}, status=0x{status:08x}")
        t_execute = time.perf_counter()
        out_raw = self._read_outputs(dequantize, raw_nhwc16=raw_nhwc16)
        wall_us = (time.perf_counter() - t_wall0) * 1e6
        perf = {}
        if read_perf:
            for k, off in PERF_REGS.items():
                perf[k] = int(self.mmio.read(off))
            if perf["dma"] != perf["overlap"] + perf["dma_exposed"]:
                raise RuntimeError("Inconsistent DMA counters")
            if perf["ifetch_beats"] != 2*self.manifest["num_instructions"]:
                raise RuntimeError("Instruction fetch count mismatch")
            perf["hw_us"] = perf["total"] / self.freq_mhz
        perf["input_us"] = (t_input - t_wall0) * 1e6
        perf["execute_us"] = (t_execute - t_input) * 1e6
        perf["output_us"] = wall_us - (t_execute - t_wall0) * 1e6
        perf["wall_us"] = wall_us
        perf["status"] = status
        perf["freq_mhz"] = self.freq_mhz
        perf["fclk0_mhz"] = self.fclk0_mhz
        perf["uses_mmcm"] = self.uses_mmcm
        perf["num_segments"] = 1
        return out_raw, perf
