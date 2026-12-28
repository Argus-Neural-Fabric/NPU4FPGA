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

> [!TIP]
> 🚀 **Interested in our latest work?** Active development happens on the **`next`** branch — visit [**Argus-Neural-Fabric/NPU4FPGA at `next`**](https://github.com/Argus-Neural-Fabric/NPU4FPGA/tree/next) for the newest features, improvements, and ongoing updates.

**NPU4FPGA v1.1.0 (next)** accelerates convolutional networks and object detection on the KV260. On the host, **ANF-Compiler** converts a static ONNX graph into a deployment bundle containing a single ANF-ISA v1 instruction stream, packed weights, a DDR image and reference outputs. On the board, **ANF-Runner** loads the bundle into contiguous DDR4 memory and starts the accelerator in programmable logic (PL). The processing system (PS) prepares inputs and handles detection postprocessing.

Detection models write dense tensors by default. With head filtering enabled, the PL screens INT8 scores and keeps all class scores for each candidate. The PS applies the exact confidence cutoff, decodes boxes and runs NMS.

> [!IMPORTANT]
> This source release requires a compatible ONNX model and a bitstream built with Vivado 2023.2. Follow the steps below to build the overlay and compile your model.

[Architecture](#architecture) · [Quick start](#quick-start) · [ANF-Compiler manual](docs/compiler/ANF_COMPILER_MANUAL.md) · [Supported operators](#supported-operators) · [Repository layout](#repository-layout) · [Verification](#verification) · [Development log](docs/dev_logs/DEVELOPMENT.md) · [License](#license)

## Design overview

| Component | v1.1.0 (next) |
| --- | --- |
| Compute array | PP=4 × ICP=16 × OCP=16, WP486 dual INT8 MACs, 1,024 MACs/cycle, 512 array DSP48E2s, 64-lane epilogue and 8-page LUT |
| On-chip memory | 1 MiB of dual-bank activation memory with four true dual-port subbanks per bank, 512 KiB of weight memory, 48 URAM288s in total and a 512-entry instruction ring |
| Data path | NHWC16, four 128-bit subbanks, 128-bit AXI4 on HP0 for reads and HP1 for writes, separate read IDs for instructions and data |
| Clock and peak throughput | 300 MHz via `clk_wiz_0` MMCM from PS `pl_clk0` (99.999 MHz → 299.997 MHz measured on board), 614.4 GOPS theoretical peak (250 MHz zero-MMCM mode still supported) |
| Reference build | Vivado 2023.2 · [Resource utilization](#resource-utilization) |
| Control | AXI4-Lite (with 4-slot hardware fingerprint CSRs `0x24–0x34`), 256-bit ANF-ISA v1 instructions, four DAE queues, AXI fault draining and timeout protection |

### Historical dense baseline · End-to-end latency by input mode (OVERLAP, 300 MHz KV260)

Measured on KV260 at **299.997 MHz** over 10 iterations for ResNet-18 and 20 for YOLOv5s CrowdHuman. Both used `raw_nhwc16=True` with `mismatches=0`. Dense YOLOv5s measurements are available only for zero-copy input. Wall time excludes decoding and NMS.

| Model | Input mode | HW (ms) | Wall (ms) | FPS |
| --- | --- | ---: | ---: | ---: |
| ResNet-18 | FP32 NCHW | 8.166 | 17.478 | 57.21 |
| ResNet-18 | INT8 NHWC16 | 8.165 | 8.762 | 114.12 |
| ResNet-18 | Zero-copy CMA | 8.165 | **8.479** | **117.94** |
| YOLOv5s CrowdHuman | Zero-copy CMA | 42.335 | **43.067** | **23.22** |


## Architecture

[System diagram (light)](docs/arch/npu4fpga-architecture-light.svg) · [System diagram (dark)](docs/arch/npu4fpga-architecture-dark.svg)

<img src="docs/arch/anf-hardware.svg" alt="KV260 hardware data flow from DDR4 through the instruction ring, scheduler, DMA and compute engines" width="100%">

<img src="docs/assets/legend-control.svg" alt="" width="40"> Control · <img src="docs/assets/legend-read.svg" alt="" width="40"> AXI reads (HP0) · <img src="docs/assets/legend-write.svg" alt="" width="40"> AXI writes (HP1) · <img src="docs/assets/legend-local.svg" alt="" width="40"> On-chip transfers

Both DDR4 bars represent the same memory. The four squares in each activation bank represent dual-port subbanks. Instruction prefetch and data loads share HP0 bandwidth. HP1 writes results back to the same DDR4 buffer. The four-pixel fetcher feeds two physical 16 × 16 arrays. Each array processes two pixels in parallel using dual INT8 MACs. The convolution and vector engines share an eight-page activation LUT.

- **Host compiler** — [ANF-Compiler](docs/compiler/ANF_COMPILER_MANUAL.md) combines a standalone C++17 core (`anf-cc`) with a Go CLI and interactive SSH TUI (`anf`). *(The embedded Web UI was removed in v1.1.0.)* It checks the entire graph before emitting a 256-bit instruction stream. Optimizations include NHWC16 layout, WP486 dual-row weight packing in `[-127, 127]`, first-layer Space-to-Depth folding, backward `clear_tail` pruning, dynamic 8-page Belady LUT paging with prefetch, equivalent rescale fusion, Conv/ConvTranspose/Add/Resize/Concat on-chip chaining, and weight prefetch.
- **Board runtime** — ANF-Runner checks the ISA, hardware ABI and layout, loads the DDR image into contiguous CMA memory, and programs the stream offset and length over AXI4-Lite. The optional AArch64 NEON/OpenMP helper supports FP64 quantization and layout conversion. The runner also accepts prepacked INT8 NHWC16 and zero-copy CMA input.
- **PL accelerator** — A 512-entry ring feeds four 16-entry queues for LD, ST, CONV and VEC. The systolic array and 64-lane epilogue handle convolution and GEMM. Eight resident 256-entry LUT pages, a 64-byte vector engine and the NHWC16 repack engine handle activation, pooling, elementwise operations, resizing, slicing, concatenation and DepthToSpace.
- **Scheduling** — SERIAL issues instructions in order. OVERLAP checks dependencies, memory ranges and resource conflicts before issuing work concurrently. AXI faults trigger draining or a lock if a bus timeout prevents recovery.
- **Storage** — Each 512 KiB activation bank supports four-pixel stride-2 reads in one cycle when read-only. Weight memory has two 256 KiB halves. ResNet-18 keeps intermediate activations on chip. Larger detection models use URAM strips within convolution chains and exchange data through DDR between chains.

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
vivado -mode batch -source hw/fpga/kv260/tcl/build_kv260.tcl -tclargs 300 1
```

Review the timing, utilization, DRC and routing reports. Keep the matching `.bit`, `.hwh`, and `.hw_manifest.json` files from the same build together.

### 2. Compile an ONNX model

Build [ANF-Compiler](docs/compiler/ANF_COMPILER_MANUAL.md) and put `anf` and `anf-cc` on your PATH. The native compiler runs independently of Python, NumPy and ONNX. Use `anf tui` for an interactive terminal session, `anf version` to inspect toolchain versions, or `anf compat` to check software/bundle/hardware compatibility.

```bash
anf inspect --onnx path/to/resnet18.onnx
anf compile --onnx path/to/resnet18.onnx --out models/resnet18 --verify
```

The [user manual](docs/compiler/ANF_COMPILER_MANUAL.md) covers builds, standalone packages, the interactive TUI, version/compatibility checks and localization. Detection models use both banks by default. Pass `--sample` to supply a calibration input. Dense bundles declare `min_hw_version: "1.0"`. Compact bundles require `1.1.0` and `ST_COMPACT`. Both use ANF-ISA v1.

#### Optional example · YOLOv5s CrowdHuman

Use a single-class model with three raw detection heads. Supply your own ONNX weights and test image. Skip this step for classification.

```bash
anf compile --onnx yolov5s_crowdhuman_best.onnx --out models/crowd --pipeline detection --freq 300 --compact-heads --nms-threshold 0.35 --verify
anf compat --bundle models/crowd --hw-manifest build/kv260/export/anf_npu_dualhp_300mhz.hw_manifest.json
```

Compact bundles require `ST_COMPACT`. In `anf tui`, select detection under Parameters and enable head filtering to set one confidence cutoff for all classes. Lowering it generally retains more candidates.

### 3. Deploy and run on the KV260

Copy the matching files from `build/kv260/export/` to `hw/` on the board. Copy the runtime and compiled bundles as shown below. The launcher uses `/usr/local/share/pynq-venv/bin/python3` and requires Python 3.10+, PYNQ and NumPy.

```text
NPU4FPGA/
├── hw/
│   ├── anf_npu_dualhp_300mhz.bit
│   ├── anf_npu_dualhp_300mhz.hwh
│   └── anf_npu_dualhp_300mhz.hw_manifest.json
└── runtime/
    ├── run.sh
    ├── bench.py
    ├── anf_runtime.py
    ├── compact.py
    ├── detection.py
    ├── build_postproc.sh
    ├── postproc_neon.cpp
    ├── layout_neon.c
    ├── layout_neon.so    # optional, built on the board
    └── models/
        └── resnet18/
```

Run the file check and benchmark from the board project root. List only the models you deployed. The file check runs without programming the FPGA.

```bash
chmod +x runtime/run.sh
./runtime/run.sh --bit hw/anf_npu_dualhp_300mhz.bit resnet18 --check
sudo ./runtime/run.sh --bit hw/anf_npu_dualhp_300mhz.bit resnet18
```

For optional NEON acceleration, run `gcc -O3 -fPIC -shared -fopenmp runtime/layout_neon.c -o runtime/layout_neon.so -lm` on the board. The runner uses NumPy when the shared library is unavailable.

For detection, copy `models/crowd` to `runtime/models/crowd` on the board. Use a shell with XRT, PYNQ, device access, a C++17 compiler and OpenCV.

```bash
bash runtime/build_postproc.sh
python3 runtime/detection.py --bit hw/anf_npu_dualhp_300mhz.bit --model runtime/models/crowd --image crowd.jpg --no-preview --no-save
```

### Resource utilization

The table shows resource use for the dual-HP KV260 design built with Vivado 2023.2 at 300 MHz before the detection format changes.

| Resource | Used | Available | Utilization |
| --- | ---: | ---: | ---: |
| CLB LUT | 63,003 | 117,120 | 53.79% |
| CLB FF | 70,563 | 234,240 | 30.12% |
| BRAM (36 Kb) | 52 | 144 | 36.11% |
| URAM288 | 48 | 64 | 75.00% |
| DSP48E2 | 668 | 1,248 | 53.53% |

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

The implementation, simulation and board results below predate the detection format changes. The current RTL still needs a new Vivado build, XSim regression and board validation.

| Level | Coverage |
| --- | --- |
| Vivado implementation | All 143,504 nets routed with zero DRC errors or critical warnings |
| XSim UVM 1.2 | 24 built-in tests passed, plus five synthetic heads under both schedules |
| KV260 | Dense and compact boxes matched within tolerance on a YOLOv5s CrowdHuman image |
| Local software checks | CTest, Go tests, contract synchronization, runtime compatibility and postprocessing tests |

These board checks do not establish dataset accuracy. See [KV260 measurements](verif/README.md#kv260).

## License

NPU4FPGA is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for attribution and third-party dependency license texts.

<div align="center">
<sub>English · <a href="docs/overview/README.zh-CN.md">简体中文</a></sub>
</div>
