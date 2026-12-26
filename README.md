<div align="center">

**English** · [简体中文](docs/overview/README.zh-CN.md)

<img src="docs/assets/npu4fpga-banner.png" alt="Argus Neural Fabric · NPU4FPGA" width="100%">

<p>
  <img src="docs/assets/badges/target.png" alt="Target AMD Kria KV260" height="20">
  <img src="docs/assets/badges/flow.png" alt="Vivado 2023.2" height="20">
  <a href="LICENSE">Apache-2.0</a>
</p>

**An open-source INT8 graph accelerator for the AMD Kria KV260**

Developed at **Guangdong University of Technology (GDUT)**<br>
Developers: [kqin-dev](https://github.com/kqin-dev) ([Kevin_Quinn_Cat@outlook.com](mailto:Kevin_Quinn_Cat@outlook.com)) · [HYDDK550](https://github.com/HYDDK550) ([hydk1124@126.com](mailto:hydk1124@126.com))

</div>

**NPU4FPGA v1.0.0 (pre-release)** accelerates convolutional networks and object detection on the KV260. On the host, **ANF-Compiler** converts a static ONNX graph into a deployment bundle containing a single ANF-ISA v1 instruction stream, packed weights, a DDR image and reference outputs. On the board, **ANF-Runner** loads the bundle into contiguous DDR4 memory and starts the accelerator in programmable logic (PL). The processing system (PS) prepares inputs and handles detection postprocessing.

> [!IMPORTANT]
> This source release requires a compatible ONNX model and a bitstream built with Vivado 2023.2. Follow the steps below to build the overlay and compile your model.

[Architecture](#architecture) · [Quick start](#quick-start) · [ANF-Compiler manual](docs/compiler/ANF_COMPILER_MANUAL.md) · [Supported operators](#supported-operators) · [Repository layout](#repository-layout) · [Verification](#verification) · [Development log](docs/dev_logs/DEVELOPMENT.md) · [License](#license)

## Design overview

| Component | v1.0.0 |
| --- | --- |
| Compute array | PP=4 × ICP=16 × OCP=16, WP486 dual INT8 MACs, 1,024 MACs/cycle, 512 array DSP48E2s, 64-lane epilogue and 8-page LUT |
| On-chip memory | 1 MiB of dual-bank activation memory with four true dual-port subbanks per bank, 512 KiB of weight memory, 48 URAM288s in total and a 512-entry instruction ring |
| Data path | NHWC16, four 128-bit subbanks, 128-bit AXI4 on HP0 for reads and HP1 for writes, separate read IDs for instructions and data |
| Clock and peak throughput | 250 MHz from PS `pl_clk0` without an MMCM, 512.0 GOPS theoretical peak |
| Reference build | Vivado 2023.2, WNS +0.002 ns, WHS +0.010 ns, 670 DSPs, 48 URAMs, 52 BRAM tiles, 61,455 LUTs, zero DRC errors or critical warnings |
| Control | AXI4-Lite, 256-bit ANF-ISA v1 instructions, four DAE queues, AXI fault draining and timeout protection |

### End-to-end latency by input mode (OVERLAP)

| Model | Input mode | End-to-end latency (ms) |
| --- | --- | ---: |
| ResNet-18 | FP32 NCHW | 18.998 |
| ResNet-18 | INT8 NHWC | 10.113 |
| LeNet | UINT8 NHWC  | **0.579** |


## Architecture

[System diagram (light)](docs/arch/npu4fpga-architecture-light.svg) · [System diagram (dark)](docs/arch/npu4fpga-architecture-dark.svg)

<img src="docs/arch/anf-hardware.svg" alt="KV260 hardware data flow from DDR4 through the instruction ring, scheduler, DMA and compute engines" width="100%">

<img src="docs/assets/legend-control.svg" alt="" width="40"> Control · <img src="docs/assets/legend-read.svg" alt="" width="40"> AXI reads (HP0) · <img src="docs/assets/legend-write.svg" alt="" width="40"> AXI writes (HP1) · <img src="docs/assets/legend-local.svg" alt="" width="40"> On-chip transfers

Both DDR4 bars represent the same memory. The four squares in each activation bank represent dual-port subbanks. Instruction prefetch and data loads share HP0 bandwidth. HP1 writes results back to the same DDR4 buffer. The four-pixel fetcher feeds two physical 16 × 16 arrays. Each array processes two pixels in parallel using dual INT8 MACs. The convolution and vector engines share an eight-page activation LUT.

- **Host compiler** — [ANF-Compiler](docs/compiler/ANF_COMPILER_MANUAL.md) combines a standalone C++17 core (`anf-cc`) with a Go CLI and interactive SSH TUI (`anf`). *(The embedded Web UI was removed in v1.1.0.)* It checks the entire graph before emitting a 256-bit instruction stream. Optimizations include NHWC16 layout, WP486 dual-row weight packing in `[-127, 127]`, first-layer Space-to-Depth folding, backward `clear_tail` pruning, dynamic 8-page Belady LUT paging with prefetch, equivalent rescale fusion, Conv/ConvTranspose/Add/Resize/Concat on-chip chaining, and weight prefetch.
- **Board runtime** — ANF-Runner checks the ISA, hardware ABI and layout, loads the DDR image into contiguous CMA memory, and programs the stream offset and length over AXI4-Lite. The optional AArch64 NEON/OpenMP helper supports FP64 quantization and layout conversion. The runner also accepts prepacked INT8 NHWC16 and zero-copy CMA input.
- **PL accelerator** — A 512-entry ring feeds four 16-entry queues for LD, ST, CONV and VEC. The systolic array and 64-lane epilogue handle convolution and GEMM. Eight resident 256-entry LUT pages, a 64-byte vector engine and the NHWC16 repack engine handle activation, pooling, elementwise operations, resizing, slicing, concatenation and DepthToSpace.
- **Scheduling** — SERIAL issues instructions in order. OVERLAP checks dependencies, memory ranges and resource conflicts before issuing work concurrently. AXI faults trigger draining or a lock if a bus timeout prevents recovery.
- **Storage** — Each 512 KiB activation bank supports four-pixel stride-2 reads in one cycle when read-only. Weight memory has two 256 KiB halves. ResNet-18 keeps intermediate activations on chip. VFE-S and VFE-M use URAM strips within convolution chains and exchange data through DDR between chains.

<details>
<summary>Compiler URAM address map</summary>

| Byte range | Size | Use |
| --- | --- | --- |
| `0x000000–0x07FFFF` | 512 KiB | `ACT_BANK0` for NHWC16 activations |
| `0x080000–0x0BFFFF` | 256 KiB | `WGT_PING` with a 256-byte LUT staging slot at `0x0BFF00` |
| `0x0C0000–0x0FFFFF` | 256 KiB | `WGT_PONG` |
| `0x100000–0x17FFFF` | 512 KiB | `ACT_BANK1` selected by `addr[20]=1` |

</details>

## Quick start

Run the Bash commands from the project root on the indicated machine.

### 1. Build the FPGA overlay

On Linux, install Vivado 2023.2 and the `xilinx.com:kv260_som:part0:1.4` board definition.

```bash
source /tools/Xilinx/Vivado/2023.2/settings64.sh
vivado -mode batch -source hw/fpga/kv260/tcl/build_kv260.tcl -tclargs 250 1
```

Review the timing, utilization, DRC and routing reports. Keep the matching `.bit` and `.hwh` files from the same build together.

### 2. Compile an ONNX model

Build [ANF-Compiler](docs/compiler/ANF_COMPILER_MANUAL.md) and put `anf` and `anf-cc` on your PATH. The native compiler runs independently of Python, NumPy and ONNX. Use `anf tui` for an interactive terminal session, `anf version` to inspect toolchain versions, or `anf compat` to check software/bundle/hardware compatibility.

```bash
anf inspect --onnx path/to/resnet18.onnx
anf compile --onnx path/to/resnet18.onnx  --out models/resnet18 --verify
```

The [user manual](docs/compiler/ANF_COMPILER_MANUAL.md) covers builds, standalone packages, the TUI and web interface, compatibility checks and localization. Detection models use both banks by default. Pass `--sample` to supply a calibration input. The manifest declares `isa: "ANF-ISA-v1"` and `min_hw_version: "1.0"`.

### 3. Deploy and run on the KV260

Copy the matching files from `build/kv260/export/` to `hw/` on the board. Copy the runtime and compiled bundles as shown below. The launcher uses `/usr/local/share/pynq-venv/bin/python3` and requires Python 3.10+, PYNQ and NumPy.

```text
NPU4FPGA/
├── hw/
│   ├── anf_npu_dualhp_250mhz.bit
│   └── anf_npu_dualhp_250mhz.hwh
└── runtime/
    ├── run.sh
    ├── bench.py
    ├── anf_runtime.py
    ├── layout_neon.c
    ├── layout_neon.so    # optional, built on the board
    └── models/
        ├── resnet18/
```

Run the file check and benchmark from the board project root. List only the models you deployed. The file check runs without programming the FPGA.

```bash
chmod +x runtime/run.sh
./runtime/run.sh --bit hw/anf_npu_dualhp_250mhz.bit resnet18 vfe_s vfe_m --check
sudo ./runtime/run.sh --bit hw/
```

For optional NEON acceleration, run `gcc -O3 -fPIC -shared -fopenmp runtime/layout_neon.c -o runtime/layout_neon.so -lm` on the board. The runner uses NumPy when the shared library is unavailable.

### 250 MHz implementation results

The `clk_pl_0` period is 4.000 ns.

| Metric | Result |
| --- | ---: |
| WNS / TNS | +0.002 ns / 0.000 ns |
| WHS / THS | +0.010 ns / 0.000 ns |
| WPWS / TPWS | +0.500 ns / 0.000 ns |
| Failing setup, hold and pulse-width endpoints | 0 / 0 / 0 |
| Unconstrained internal endpoints | 0 |
| Routed nets | 141,172 / 141,172 |
| DRC errors / critical warnings | 0 / 0 |
| CLB LUTs / registers | 61,455 / 67,133 |
| BRAM36 equivalents / URAM288s / DSP48E2s | 52 / 48 / 670 |

## Supported operators

### Detection pipeline (`--pipeline detection`)

Both `anf inspect` and `anf compile` check the full graph and report unsupported nodes with suggested fixes. The pipeline accepts one static NCHW input with batch size 1. See the [operator guide](docs/compiler/ANF_COMPILER_MANUAL.md#7-supported-operators-compatibility-preflight--graph-modification-guide).

| Operator or pattern | Requirements |
| --- | --- |
| `Conv` | Constant weights, `group=1`, no dilation, explicit padding or `VALID`, output width up to 1024 |
| `ConvTranspose` | One group, no dilation, square kernel with equal kernel size and stride in `{1, 2, 4}`, zero padding, no `output_padding` or explicit `output_shape`, output channels divisible by 16 when upsampling |
| `BatchNormalization` | Inference parameters folded into the preceding convolution or transposed convolution |
| `Relu`, `Sigmoid`, `HardSwish`, `LeakyRelu`, `SiLU` | Fused into convolution. The compiler recognizes `x * Sigmoid(x)` as SiLU. |
| `Add` | Residual addition with identical input shapes, without broadcasting |
| `MaxPool` | Floor mode, explicit padding or `VALID`, no dilation |
| `Resize` | Integer nearest-neighbor upsampling with `asymmetric` coordinates and `floor` rounding |
| `Split`, `Concat` | Channel axis, 16-channel alignment and matching spatial dimensions for concatenation |
| `Constant` | Evaluated at compile time |

The [vector engine](hw/rtl/postproc/nhwc_vec_engine.sv) and [repack engine](hw/rtl/postproc/nhwc_repack.sv) also implement elementwise multiplication, subtraction, minimum, maximum, average pooling, slicing and DepthToSpace. The detection compiler uses these instructions for supported patterns.

## Repository layout

| Path | Contents |
| --- | --- |
| [`hw/rtl/`](hw/rtl/README.md) | Synthesizable SystemVerilog, `anf_npu_top`, instruction frontend, DAE queues, compute engines, memory, and 300 MHz timing architecture |
| [`hw/fpga/kv260/`](hw/fpga/kv260) | Vivado 2023.2 build, wrapper, out-of-context synthesis and timing scripts |
| [`verif/`](verif/README.md) | Standalone Vivado 2023.2 XSim UVM 1.2 cycle-decoupled verification suite and C++17 VM golden generator |
| [`compiler/`](compiler) | [ANF-Compiler](docs/compiler/ANF_COMPILER_MANUAL.md), C++17 core, Go frontend and language catalogs |
| [`runtime/`](runtime) | ANF-Runner, optional AArch64 NEON helper, launcher and benchmark |
| [`compat.json`](compat.json) | Single source of truth for release version, ABI/ISA ranges, and HW capability bits |
| [`scripts/check_compat.py`](scripts/check_compat.py) | Anti-drift checker verifying parity across `compat.json`, RTL, Tcl, and runtime |
| [`scripts/package_compiler.py`](scripts/package_compiler.py) | Shared three-platform compiler archive packager and SHA-256 generator |
| [`.github/workflows/`](.github/workflows) | GitHub Actions CI and tag-triggered three-platform compiler release workflows |
| [`docs/overview/`](docs/overview) | Chinese repository README |
| [`docs/compatibility/`](docs/compatibility/VERSIONING_AND_COMPATIBILITY.md) | Bilingual version compatibility and hardware fingerprint specification |
| [`docs/ci/`](docs/ci/GITHUB_ACTIONS.md) | Bilingual GitHub Actions CI and automated release guide |
| [`docs/arch/`](docs/arch) | Hardware and system diagrams in SVG |
| [`docs/rtl/`](docs/rtl) | Chinese RTL architecture guide |
| [`docs/verif/`](docs/verif) | Chinese UVM 1.2 verification suite guide |
| [`docs/compiler/`](docs/compiler) | Chinese compiler README and bilingual user manuals |
| [`docs/dev_logs/`](docs/dev_logs) | Bilingual development logs starting with v1.0.0 |
| [`docs/assets/`](docs/assets) | Banner, legends and badges |

## Verification

| Level | Coverage |
| --- | --- |
| Vivado at 250 MHz | Zero setup, hold and pulse-width violations, 141,172 fully routed nets and zero DRC errors or critical warnings |
| KV260 board benchmarks | The reference runs at 249.998 MHz reported zero mismatches for ResNet-18, VFE-S and VFE-M across three input modes and both SERIAL and OVERLAP scheduling |
| ANF-Compiler | Native core tests, Go tests and deterministic builds on Windows x86-64, Linux x86-64 and Linux AArch64 |

## License

NPU4FPGA is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for attribution and third-party dependency license texts.

<div align="center">
<sub>English · <a href="docs/overview/README.zh-CN.md">简体中文</a></sub>
</div>
