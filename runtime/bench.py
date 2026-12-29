"""KV260 v1.0 universal on-board golden comparison (logical NCHW + NHWC16 padding) & latency."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def resolve_bundle(base: Path, spec: str) -> Path:
    p = Path(spec)
    if p.is_dir():
        return p.resolve()
    cand = base / "models" / spec
    if cand.is_dir():
        return cand.resolve()
    raise FileNotFoundError(f"Model bundle not found: {spec}")


def resolve_bitstream(base: Path, explicit_bit: str | None) -> Path:
    if explicit_bit:
        return Path(explicit_bit).resolve()
    search_dirs = [base.parent / "hw", base.parent / "build" / "kv260" / "export"]
    for hw_dir in search_dirs:
        for name in ("anf_npu_dualhp_300mhz.bit", "anf_npu_dualhp_250mhz.bit"):
            bit = hw_dir / name
            if bit.is_file():
                return bit.resolve()
    raise FileNotFoundError(f"No bitstream found under {search_dirs}")


def test_model(
    runner,
    folder: Path,
    iterations: int,
    check_padding: bool,
    input_mode: str = "int8_nhwc16",
    raw_nhwc16: bool = True,
    cacheable: bool = False,
    warmup: int = 1,
    csv_rows: list | None = None,
):
    runner.load_bundle(str(folder), cacheable=cacheable)
    compact = "compact" in runner.manifest
    if compact or (folder / "golden_heads.npz").is_file():
        gold_raw = np.fromfile(folder / "golden.bin", dtype=np.int8)
        if compact:
            # Only the valid candidate bytes are compared, even for zero hits.
            expected = {"output": gold_raw.view(np.uint8)}
        else:
            with np.load(folder / "golden_heads.npz") as data:
                expected = {k: data[k] for k in data.files}
            if raw_nhwc16:
                expected = {k: np.ascontiguousarray(v.transpose(0, 2, 3, 1))
                            for k, v in expected.items()}
        if input_mode == "fp32_nchw":
            sample = np.load(folder / "input_nchw.npy")
            infer_layout = "auto"
        elif input_mode == "int8_nhwc16":
            # Simulate upstream module producing pre-quantized INT8 NHWC16 in host RAM
            cma_view, _ = runner.get_input_buffer()
            sample = cma_view.copy()
            infer_layout = "nhwc16"
        elif input_mode == "zero_copy":
            # Simulate upstream HLS/DMA module writing INT8 NHWC16 directly into NPU CMA DDR4
            sample = None
            infer_layout = "auto"
        else:
            raise ValueError(f"Unsupported input_mode: {input_mode}")
    else:
        sample = None if input_mode == "zero_copy" else np.load(
            folder / ("input_nchw.npy" if input_mode == "fp32_nchw" else "sample_input.npy"))
        infer_layout = "auto"
        expected = {"output": np.fromfile(folder / "golden.bin", dtype=np.int8)}
        gold_raw = np.load(folder / "golden_p16.npy").ravel()

    report = {}
    for overlap in (False, True):
        mode = "OVERLAP" if overlap else "SERIAL"
        times = []
        hw_ms_list = []
        last_perf = None
        for i in range(iterations + warmup):
            output, perf = runner.infer(
                input_data=sample, overlap=overlap,
                clear_output=(i == 0), timeout_s=15.0,
                input_layout=infer_layout, raw_nhwc16=raw_nhwc16,
            )
            if not isinstance(output, dict):
                output = {"output": output.reshape(-1)}
            if set(output.keys()) != set(expected.keys()):
                raise RuntimeError(f"Unexpected outputs {list(output)} vs {list(expected)}")
            mismatches = 0
            for name, ref in expected.items():
                actual = output[name]
                if raw_nhwc16 and actual.ndim == 4 and ref.ndim == 4:
                    actual = actual[..., :ref.shape[-1]]
                if actual.shape != ref.shape:
                    raise RuntimeError(f"{name} shape {actual.shape} != {ref.shape}")
                errors = int(np.count_nonzero(actual != ref))
                mismatches += errors
                if errors:
                    raise RuntimeError(f"{folder.name} {mode} run={i} {name} mismatches={errors}")
            if i == 0 and check_padding:
                raw_span = runner.read_raw_output_span()
                pad_err = int(np.count_nonzero(raw_span != gold_raw))
                if pad_err:
                    raise RuntimeError(f"{folder.name} {mode} NHWC16 raw/padding mismatches={pad_err}")
            if i >= warmup:
                times.append((perf["hw_us"], perf["wall_us"], perf["input_us"],
                              perf["execute_us"], perf["output_us"]))
                hw_ms_val = perf["hw_us"] / 1000.0
                hw_ms_list.append(hw_ms_val)
                if csv_rows is not None:
                    csv_rows.append({
                        "model": folder.name,
                        "mode": mode,
                        "iter": i - warmup,
                        "freq_mhz": round(runner.freq_mhz, 4),
                        "enable_2x": int("DUAL_CLK_2X" in runner.hw_capabilities),
                        "hw_ms": round(hw_ms_val, 6),
                        "wall_ms": round(perf["wall_us"] / 1000.0, 6),
                        "input_ms": round(perf["input_us"] / 1000.0, 6),
                        "execute_ms": round(perf["execute_us"] / 1000.0, 6),
                        "output_ms": round(perf["output_us"] / 1000.0, 6),
                        "mismatches": mismatches,
                        "total": perf["total"],
                        "compute": perf["compute"],
                        "gemm": perf["gemm"],
                        "ew": perf["ew"],
                        "dma": perf["dma"],
                        "overlap": perf["overlap"],
                        "tri_overlap": perf.get("tri_overlap", 0),
                        "dma_exposed": perf["dma_exposed"],
                        "idle_gap": perf["idle_gap"],
                        "stall_conv": perf.get("stall_conv", 0),
                        "dma_rd_beats": perf["dma_rd_beats"],
                        "dma_wr_beats": perf["dma_wr_beats"],
                        "ifetch_beats": perf["ifetch_beats"],
                        "conv_dual_issue": perf.get("conv_dual_issue", 0),
                        "conv_single_issue": perf.get("conv_single_issue", 0),
                        "conv_wgt_wait": perf.get("conv_wgt_wait", 0),
                        "conv_drain_cyc": perf.get("conv_drain_cyc", 0),
                    })
            last_perf = perf
        hw, wall, pack, execute, unpack = np.mean(times, axis=0) / 1000.0
        hw_p50 = float(np.percentile(hw_ms_list, 50))
        hw_p95 = float(np.percentile(hw_ms_list, 95))
        hw_max = float(np.max(hw_ms_list))
        if "candidate_bytes" in last_perf:
            print(f"  Compact output={last_perf['candidate_bytes']} bytes")
        rd_mb = last_perf.get("dma_rd_beats", 0) * 16 / (1024 * 1024)
        wr_mb = last_perf.get("dma_wr_beats", 0) * 16 / (1024 * 1024)
        bw_gbs = ((rd_mb + wr_mb) / 1024.0) / (hw / 1000.0) if hw > 0 else 0.0
        print(
            f"{folder.name} {mode} {','.join(expected)} mismatches=0 "
            f"HW={hw:.3f} ms (P50={hw_p50:.3f} P95={hw_p95:.3f} Max={hw_max:.3f}, N={len(hw_ms_list)}) "
            f"Wall={wall:.3f} ms FPS={1000.0/wall:.2f}",
            flush=True,
        )
        print(
            f"  Cycles={last_perf['total']} gemm={last_perf['gemm']} ew={last_perf.get('ew',0)} dma={last_perf['dma']} "
            f"ovl={last_perf['overlap']} tri={last_perf.get('tri_overlap',0)} "
            f"dma_exp={last_perf.get('dma_exposed',0)} idle_gap={last_perf['idle_gap']} "
            f"dual={last_perf.get('conv_dual_issue',0)} single={last_perf.get('conv_single_issue',0)}",
            flush=True,
        )
        print(
            f"  Input+CMA={pack:.3f} ms  Execute={execute:.3f} ms  Read+NCHW={unpack:.3f} ms"
            + (f"  RD={rd_mb:.2f}MiB WR={wr_mb:.2f}MiB EffBW={bw_gbs:.2f}GB/s" if (rd_mb + wr_mb) > 0 else ""),
            flush=True,
        )
        report[mode] = dict(
            candidate_bytes=last_perf.get("candidate_bytes"),
            samples=len(hw_ms_list),
            hw_ms=round(hw, 4), hw_p50_ms=round(hw_p50, 4), hw_p95_ms=round(hw_p95, 4), hw_max_ms=round(hw_max, 4),
            wall_ms=round(wall, 4), fps=round(1000.0 / wall, 3),
            input_ms=round(pack, 4), execute_ms=round(execute, 4), output_ms=round(unpack, 4),
            cycles=last_perf["total"], compute=last_perf.get("compute", 0), gemm=last_perf["gemm"],
            ew=last_perf.get("ew", 0), dma=last_perf["dma"],
            overlap=last_perf["overlap"], tri_overlap=last_perf.get("tri_overlap", 0),
            dma_exposed=last_perf.get("dma_exposed", 0), idle_gap=last_perf["idle_gap"],
            stall_conv=last_perf.get("stall_conv", 0), ifetch_beats=last_perf["ifetch_beats"],
            dma_rd_beats=last_perf.get("dma_rd_beats", 0), dma_wr_beats=last_perf.get("dma_wr_beats", 0),
            conv_dual_issue=last_perf.get("conv_dual_issue", 0),
            conv_single_issue=last_perf.get("conv_single_issue", 0),
            conv_wgt_wait=last_perf.get("conv_wgt_wait", 0),
            conv_drain_cyc=last_perf.get("conv_drain_cyc", 0),
        )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+", help="Model names under runtime/models/ or bundle paths")
    ap.add_argument("--bit", type=str, default=None, help="Optional explicit bitstream path")
    ap.add_argument("--freq", type=float, default=None, help="Optional PL clock override in MHz")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=1, help="Number of untimed warmup iterations per mode")
    ap.add_argument("--csv", type=Path, default=None, help="Optional per-iteration CSV log path")
    ap.add_argument("--input-mode", choices=("fp32_nchw", "int8_nhwc16", "zero_copy"),
                    default="int8_nhwc16",
                    help="Input preprocessing path: int8_nhwc16 (default, upstream INT8 NHWC16 copy), zero_copy (in-place CMA), fp32_nchw")
    ap.add_argument("--raw-nhwc16", dest="raw_nhwc16", action="store_true", default=True,
                    help="Return zero-copy NHWC16 output views directly (default)")
    ap.add_argument("--unpack-nchw", dest="raw_nhwc16", action="store_false",
                    help="Unpack outputs from NHWC16 back to NCHW")
    ap.add_argument("--cacheable", action="store_true",
                    help="Allocate cacheable CMA buffer with explicit range flush/invalidate")
    ap.add_argument("--check", action="store_true", help="Validate files and compatibility without programming FPGA")
    ap.add_argument("--ignore-compat", action="store_true",
                    help="Bypass major/minor/capability compatibility gates (prints loud warnings)")
    ap.add_argument("--no-pad-check", action="store_true", help="Skip raw NHWC16 padding verification")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()
    if args.iters < 1:
        ap.error("--iters must be positive")
    base = Path(__file__).resolve().parent
    bit = resolve_bitstream(base, args.bit)
    bundles = [resolve_bundle(base, m) for m in args.models]

    from anf_runtime import (
        RUNTIME_VERSION,
        check_bundle_compat,
        load_hw_manifest,
        parse_semver,
    )

    hw_manifest = load_hw_manifest(bit)
    offline_hw_ver = parse_semver(hw_manifest["hw_version"]) if (hw_manifest and "hw_version" in hw_manifest) else None
    offline_caps = hw_manifest.get("capabilities") if hw_manifest else None
    offline_isa_maj = int(hw_manifest.get("isa_major", 1)) if hw_manifest else 1
    offline_isa_min = int(hw_manifest.get("isa_minor", 0)) if hw_manifest else 0

    required = [bit, bit.with_suffix(".hwh"), base / "anf_runtime.py"]
    empty_allowed = set()
    for folder in bundles:
        manifest = folder / "manifest.json"
        if not manifest.is_file():
            ap.error(f"Missing manifest: {manifest}")
        meta = json.loads(manifest.read_text())
        if "compact" in meta:
            if args.check and "ST_COMPACT" not in (offline_caps or []):
                ap.error("Offline compact check requires an ST_COMPACT hardware manifest")
            if meta.get("golden_size") == 0:
                empty_allowed.add(folder / "golden.bin")
        required.extend(folder / name for name in ("ddr_image.bin", "golden.bin"))
        if "compact" not in meta:
            heads = folder / "golden_heads.npz"
            required.append(heads if heads.is_file() else folder / "sample_input.npy")
        check_bundle_compat(
            meta,
            hw_version=offline_hw_ver,
            hw_caps=offline_caps,
            isa_major=offline_isa_maj,
            isa_minor=offline_isa_min,
            ignore_compat=args.ignore_compat,
        )
        required.extend([folder / "program.bin", folder / "input_nchw.npy"])
        if len(meta["outputs"]) == 1 and "compact" not in meta:
            required.append(folder/"golden_p16.npy")
        program = (folder/"program.bin").read_bytes()
        with (folder/"ddr_image.bin").open("rb") as stream:
            stream.seek(meta["cmd_stream_off"])
            if len(program) != 32*meta["num_instructions"] or stream.read(len(program)) != program:
                raise ValueError(f"Command stream mismatch: {folder}")
    for p in required:
        if not p.is_file() or (not p.stat().st_size and p not in empty_allowed):
            ap.error(f"Missing or empty file: {p}")
    if args.check:
        hm_info = (
            f" + hw_manifest(v{hw_manifest['hw_version']}, git={hw_manifest.get('git_sha', '?')})"
            if hw_manifest
            else " (no hw_manifest.json; legacy offline range check)"
        )
        print(f"OK: runtime=v{RUNTIME_VERSION} | {bit} + {bit.with_suffix('.hwh').name}{hm_info}")
        for b in bundles:
            print(f"OK: {b}")
        return

    from anf_runtime import ANFGraphRunner, _LAYOUT, _DEFAULT_CLOCK
    print("Layout backend:", "NEON" if _LAYOUT else "NumPy")
    freq_arg = _DEFAULT_CLOCK if args.freq is None else args.freq
    results = {"bitstream": bit.name, "runtime_version": RUNTIME_VERSION, "models": {}}
    csv_rows = [] if args.csv else None
    with ANFGraphRunner(str(bit), freq_mhz=freq_arg, ignore_compat=args.ignore_compat) as runner:
        clk_desc = (
            f"NPU_CLK={runner.freq_mhz:.3f} MHz (MMCM from PL_CLK0={runner.fclk0_mhz:.3f} MHz)"
            if runner.uses_mmcm
            else f"NPU_CLK={runner.freq_mhz:.3f} MHz (direct PL_CLK0)"
        )
        caps_desc = "legacy" if runner.hw_info["legacy_v1_0"] else ",".join(runner.hw_capabilities)
        print(
            f"HW=v{runner.hw_info['hw_version']} git={runner.hw_info['git_sha']} "
            f"isa=v{runner.hw_isa_compat[0]}.{runner.hw_isa_compat[1]} caps=[{caps_desc}] "
            f"runtime=v{RUNTIME_VERSION} {clk_desc}, "
            f"iters={args.iters}, warmup={args.warmup}, input_mode={args.input_mode}, "
            f"raw_nhwc16={args.raw_nhwc16}, cacheable={args.cacheable}"
        )
        results["hw_info"] = runner.hw_info
        results["freq_mhz"] = runner.freq_mhz
        results["fclk0_mhz"] = runner.fclk0_mhz
        results["uses_mmcm"] = runner.uses_mmcm
        results["input_mode"] = args.input_mode
        results["raw_nhwc16"] = args.raw_nhwc16
        results["cacheable"] = args.cacheable
        for b in bundles:
            results["models"][b.name] = test_model(
                runner, b, args.iters, not args.no_pad_check,
                input_mode=args.input_mode,
                raw_nhwc16=args.raw_nhwc16,
                cacheable=args.cacheable,
                warmup=args.warmup,
                csv_rows=csv_rows,
            )
    if args.csv and csv_rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        # Keep the CMA allocation alive if the AXI master could not drain.
        # Normal process exit would allow the kernel to reclaim it.
        import sys
        runtime = sys.modules.get("anf_runtime")
        if runtime is None or not isinstance(exc, runtime.CmaLockedError):
            raise
        import signal
        import time
        print(str(exc), file=sys.stderr, flush=True)
        print("Reset the KV260 system to recover; this process is retaining CMA.", file=sys.stderr, flush=True)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        while True:
            time.sleep(1)
