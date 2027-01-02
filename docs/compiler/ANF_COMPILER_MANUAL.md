# ANF-Compiler User Manual (ANF-ISA v1)

**English** · [简体中文](ANF_COMPILER_MANUAL.zh-CN.md) · [Back to README](../../README.md) · [Compiler Developer Notes](../../compiler/README.md) · [Architecture Guide](ANF_COMPILER_ARCHITECTURE.md)

**ANF-Compiler** is the native host compiler toolchain for the AMD Kria KV260 (`ANF-ISA v1`) NPU accelerator. It converts static ONNX models into bit-exact ANF deployment bundles (`manifest.json`, `program.bin`, `ddr_image.bin`, `golden*`) with **zero runtime Python/NumPy/ONNX dependencies**.

---

## 1. Overview & Architecture

ANF-Compiler uses a decoupled **zero-CGO two-process architecture**:

| Component | Binary | Language & Dependencies | Responsibilities |
| --- | --- | --- | --- |
| **Compiler Core** | `anf-cc` / `anf-cc.exe` | C++17 (zero third-party libraries) | ONNX Protobuf parsing, static shape inference, full-graph operator compatibility preflight, IEEE-754 round-half-to-even (`rint_even`) quantization, WP486 `[-127, +127]` packing, fusion, 48-URAM dual-bank allocation, ANF-ISA v1 scheduling, workload/DDR/URAM/4-Queue DAE latency analysis, and built-in VM verification |
| **Unified Frontend** | `anf` / `anf.exe` | Pure Go (`CGO_ENABLED=0`) | Single standalone binary providing scriptable **CLI**, SSH-friendly interactive **TUI**, with decoupled JSON multi-language catalogs (`zh-CN`, `en-US`, plus `--locales-dir` overrides) |

The frontend discovers target backends, memory banks, supported operators, and tuning parameters dynamically from `anf-cc targets --json` and forwards compile options via generic `--param <id>=<value>` flags over a versioned JSON/NDJSON protocol. New hardware revisions can add backend parameters in C++ without modifying Go frontend code.

---

## 2. Installation & Building from Source

### 2.1 Using Standalone Release Archives

Three pre-packaged standalone archives are supported (source repository itself remains source-only):

| Platform | Archive | Runtime Requirements |
| --- | --- | --- |
| Windows 10/11 `x86_64` | `anf-compiler-v1.1.0-windows-amd64.zip` | None (statically linked, zero external DLLs) |
| Linux `x86_64` | `anf-compiler-v1.1.0-linux-amd64.tar.gz` | `glibc >= 2.17` (tested on CentOS 7.9, Ubuntu 16.04–24.04) |
| Linux `aarch64` | `anf-compiler-v1.1.0-linux-arm64.tar.gz` | `glibc` `libm`/`libc` (runs natively on KV260 Ubuntu 22.04) |

Verify integrity and extract:

```bash
# Verify checksum against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# Linux
tar -xzf anf-compiler-v1.1.0-linux-amd64.tar.gz
cd anf-compiler-v1.1.0-linux-amd64
./anf targets
```

```powershell
# Windows (PowerShell)
Expand-Archive anf-compiler-v1.1.0-windows-amd64.zip -DestinationPath .
cd anf-compiler-v1.1.0-windows-amd64
.\anf.exe targets
```

Package contents (assembled by `scripts/package_compiler.py`):
- `anf` / `anf.exe` — Unified CLI / TUI frontend
- `anf-cc` / `anf-cc.exe` — Native C++17 compiler core (auto-discovered next to `anf`, via `--core-bin`, `ANF_CORE_BIN`, `../core/build/`, or `PATH`)
- `en-US.json`, `zh-CN.json` — External JSON language catalogs (also embedded inside `anf`)
- `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES` — Apache-2.0 legal notices
- `compat.json` — Single-source-of-truth compatibility contract manifest

### 2.2 Building from Source

**Requirements:**
- C++17 compiler (GCC >= 8, Clang >= 7, MSVC, or MinGW-w64); CMake 3.16+ is optional on Linux.
- Go 1.22+ for the frontend (`CGO_ENABLED=0`).

```bash
# Linux (auto-detects GCC >= 8 / /opt/rh/devtoolset-{11,10,9,8} / Clang >= 7;
# falls back to direct g++ compilation if CMake >= 3.16 is missing, e.g. CentOS 7)
bash compiler/core/scripts/build.sh

# Cross-compile Go frontend for linux-amd64, linux-arm64, and windows-amd64
bash compiler/cli/scripts/build.sh
```

```powershell
# Windows (with MSYS2 UCRT64 or MinGW/Clang/MSVC on PATH; links -static on MinGW)
powershell -File compiler/core/scripts/build.ps1

# Cross-compile Go frontend for windows-amd64, linux-amd64, and linux-arm64
powershell -File compiler/cli/scripts/build.ps1
```

> **Note for CentOS 7 (`glibc 2.17`):** `build.sh` automatically prepends `/opt/rh/devtoolset-*` to `PATH` and probes `-static-libstdc++` support. If `devtoolset-11-gcc-c++` is not installed, install it first so `g++` >= 8 is available.

---

## 3. Five-Minute Quick Start

1. **Inspect your ONNX model and run full-graph compatibility preflight:**

   ```bash
   anf inspect --onnx resnet18.onnx
   ```

   Check `"compatible": true` and `"unsupported_count": 0`. If any node is incompatible, follow the reported `hint_key` / modification hints in Section 7 before compiling.

2. **Compile into a ANF deployment bundle and verify on the built-in ANF-ISA VM:**

   ```bash
   # ResNet-18
   anf compile --onnx resnet18.onnx --pipeline classification --out ./models/resnet18 --verify

   # YOLOv5s CrowdHuman
   anf compile --onnx yolov5s_crowdhuman_best.onnx --pipeline detection --sample input_nchw.npy --out ./models/yolov5s_crowdhuman --verify
   ```

3. **Copy the generated bundle directory to KV260 and run on 300 MHz hardware:**

   ```bash
   # On KV260
   ./runtime/run.sh --check --bit hw/anf_npu_dualhp_300mhz.bit models/resnet18 models/yolov5s_crowdhuman
   sudo ./runtime/run.sh --bit hw/anf_npu_dualhp_300mhz.bit models/resnet18 models/yolov5s_crowdhuman --iters 30
   ```

---

## 4. CLI Reference

### 4.1 Global Flags

Global flags may be placed **either before or after** the subcommand (for example, both `anf --lang zh-CN targets` and `anf targets --lang zh-CN` work):

| Flag | Description |
| --- | --- |
| `--lang <code>` | Active locale code (`zh-CN`, `en-US`, or a custom `<lang>.json` code) |
| `--locales-dir <dir>` | External directory of JSON locale files overriding/extending built-in catalogs |
| `--core-bin <path>` | Explicit path to the `anf-cc` / `anf-cc.exe` executable |
| `--project <path>` | Open a project directory, `anf_compiler.proj.json`, or `.anfc.zip` archive in `anf tui` |
| `--ascii` | Use pure ASCII fallback for TUI borders and charts |
| `-h`, `--help` | Print localized usage summary |

### 4.2 Frontend Subcommands (`anf`)

| Command | Usage & Purpose |
| --- | --- |
| `tui` *(default)* | Launch interactive SSH terminal workbench (`anf` or `anf tui --onnx m.onnx --out ./out`) |
| `version` | Print frontend (`anf`), core (`anf-cc`), schema, and HW ABI compatibility versions (`--version` / `-v` shortcut) |
| `compat` | Analyze compatibility across frontend, core, optional `--bundle`, and `--hw-manifest` (`--ignore-compat`, `--json`) |
| `targets` | Print JSON target schema, memory banks, supported ops, and parameter specs |
| `inspect` | Parse ONNX graph and print shapes, opset, parameter count, suggested pipeline, and full-graph `compatibility` report |
| `quantize` | Run multi-sample PTQ calibration, QDQ import, CLE/Bias Correction/Sensitivity scan, and emit `quant_profile.json` + `quant_report.{json,md,html}` + optional `--dump-outputs` `.npz` |
| `compile` | Run preflight compatibility check, compile ONNX (or frozen `--quant-profile`) to a schema 1 bundle, analyze metrics, and optionally verify on VM |
| `analyze` | Compute MACs, DDR read/write traffic, URAM/LUT peaks, and 4-Queue DAE latency for an existing bundle |
| `verify` | Run built-in ANF-ISA v1 VM verification comparing physical NHWC16 outputs against `golden*` |

### 4.3A `anf quantize` Flags & Two-Stage Quantization Engineering

Decouple calibration and accuracy analysis from hardware scheduling by running `anf quantize` first, inspecting `quant_report.{json,md,html}` (or iterating inside `anf tui` Step 3 **Quantize**), and passing `--quant-profile` into `anf compile`:

```bash
# 1. Calibrate YOLOv5s directly on real JPG/PNG validation images with Percentile + Bias Correction
anf quantize --onnx yolov5s_det_640.onnx --calib ./calib_imgs --preset yolo --max-samples 16 \
  --method percentile --percentile 99.99 --bias-correction --sensitivity --out ./q_yolo

# 2. Override a sensitive layer and compare against the previous run
anf quantize --onnx yolov5s_det_640.onnx --calib ./calib_imgs --preset yolo --max-samples 16 \
  --method percentile --layer-override "*head*:method=minmax,bias_correction=on" \
  --compare ./q_yolo/quant_report.json --dump-outputs ./q_yolo_v2/eval_out.npz --out ./q_yolo_v2

# 3. Compile deterministically from the frozen quant_profile.json and verify bit-exactness on VM
anf compile --onnx yolov5s_det_640.onnx --quant-profile ./q_yolo_v2/quant_profile.json \
  --calib ./calib_imgs --preset yolo --max-samples 1 --out ./bundle_yolo --verify
```

| Flag | Default | Description |
| --- | --- | --- |
| `--calib <path>` | *(synthetic)* | `.npy` (single or `[N,C,H,W]` batch), `.npz`, `.npy` directory, `.txt`/`.json` manifest, or JPG/PNG image directory |
| `--preset <name>` | `auto` | Pure-Go image preprocessing preset: `auto` (`yolo` for detection / `imagenet` for classification), `yolo`, `imagenet`, `raw-01`, `custom` |
| `--method <m>` | `minmax` | Activation calibration solver: `minmax` \| `percentile` \| `entropy` (KL) \| `mse` |
| `--percentile <p>` | `99.99` | Percentile threshold in `(50, 100]` when `--method percentile` |
| `--weight-method <wm>` | `per_channel_minmax` | Per-channel WP486 `[-127,+127]` weight solver: `per_channel_minmax` \| `per_channel_mse` |
| `--max-samples <n>` | `0` | Cap loaded calibration samples (`0` = all) |
| `--hist-bins <n>` | `2048` | Histogram bins for PTQ calibration solvers |
| `--layer-override <spec>` | *(none)* | Repeatable per-layer override `pattern:key=val,...` (supports wildcards `*` and `op:Conv`/`op:Add`) |
| `--profile <file>` | *(none)* | Optional frozen `quant_profile.json` input (alias: `--quant-profile`) |
| `--bias-correction` | `false` | Compensate per-channel FP32 vs INT8 pre-activation mean drift into `INT32` bias |
| `--cle` | `false` | Cross-Layer Equalization across consecutive scale-equivariant convolutions |
| `--sensitivity` | `false` | Run per-layer isolation sensitivity scan and emit Top-K tuning suggestions |
| `--dump-outputs <npz>` | *(none)* | Export dequantized & FP32 reference outputs for external Top-1 / mAP scripts |
| `--compare <report.json>` | *(none)* | Print global and per-layer ΔSQNR / ΔCosine / ΔRisk diff against a baseline report |
| `--cache-dir <dir>` | *(auto)* | Persistent two-level incremental quantization cache directory |
| `--no-cache` | `false` | Bypass cache reads and force full recomputation |
| `--threads <n>` | `0` | CPU worker threads (`0` = auto `min(16, max(1, cores - 2))` reserving headroom, `1..32` explicit; also via `ANF_THREADS`) |
| `--no-ooc` | `false` | Disable OOC multi-core parallelism for sensitivity, multi-sample calib, and solvers (also via `ANF_OOC=0`) |
| `--ooc-mem-mb <mb>` | `0` | OOC memory budget in MB (`0` = default `512` MB, `64..8192`; also via `ANF_OOC_MEM_MB`). OOC workers are additionally bounded by memory budget and sample/layer count |
| `--html <file>` | *(auto)* | Explicit output path for offline HTML report (default `<out>/quant_report.html`) |
| `--no-html` | `false` | Skip generating the single-file offline SVG `quant_report.html` (no web server) |
| `--json` | `false` | Emit machine-readable JSON output |

> **Symmetric QAT / QDQ ONNX Import:** Models exported from PyTorch QAT or ONNX Runtime with `QuantizeLinear`/`DequantizeLinear` are imported natively when `zero_point == 0` (symmetric INT8 required by `ANF-ISA v1`). Non-zero `zero_point` nodes are caught in preflight (`ANF_E_QDQ_ASYMMETRIC`) with actionable re-export hints.

### 4.3 `anf compile` Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--onnx <path>` | *(required)* | Input static ONNX model file (batch = 1, NCHW) |
| `--out <dir>` | *(required)* | Output directory for the ANF deployment bundle |
| `--target <id>` | `kv260` | Target hardware backend ID |
| `--pipeline <mode>` | `auto` | `auto` \| `classification` \| `detection` |
| `--compact-heads` | `false` | Filter supported detection heads during writeback |
| `--nms-threshold <p>` | `0.10` | Shared pre-NMS confidence, 0 < p < 1. Requires `--compact-heads` |
| `--sample <path>` | *(synthetic)* | Optional `float32` NCHW `.npy`/`.npz`/dir/list or image directory calibration input (alias: `--calib`) |
| `--quant-profile <file>` | *(none)* | Reuse frozen `quant_profile.json` from `anf quantize` (alias: `--profile`) |
| `--preset <name>` | `auto` | Image preprocessing preset (`--calib-preset`) |
| `--method <m>` | `minmax` | Activation calibration solver (`--quant-method`) |
| `--percentile <p>` | `99.99` | Percentile threshold (`--quant-percentile`) |
| `--weight-method <wm>` | `per_channel_minmax` | Weight solver (`--quant-weight-method`) |
| `--max-samples <n>` | `0` | Cap calibration samples (`--calib-max-samples`) |
| `--layer-override <spec>` | *(none)* | Repeatable per-layer quantization override |
| `--bias-correction` | `false` | Enable per-channel bias correction |
| `--cle` | `false` | Enable cross-layer equalization |
| `--threads <n>` | `0` | CPU worker threads (`0` = auto, `1..32`; env `ANF_THREADS`) |
| `--no-ooc` | `false` | Disable OOC multi-core parallelism (env `ANF_OOC=0`) |
| `--ooc-mem-mb <mb>` | `0` | OOC memory budget in MB (`0` = `512`, `64..8192`; env `ANF_OOC_MEM_MB`) |
| `--freq <MHz>` | `250.0` | Target PL clock frequency used for latency estimation |
| `--single-bank` | `false` | Disable `ACT_BANK1` (restricts execution to single activation bank) |
| `--no-strip-fuse` | `false` | Disable multi-layer Conv/ConvTranspose strip fusion |
| `--no-concat-fuse` | `false` | Disable detection-head Concat + 1×1 fusion |
| `--no-wgt-cache` | `false` | Disable weight Ping/Pong residency & prefetching |
| `--no-clear-tail` | `false` | Disable backward `clear_tail` zero-DMA pruning |
| `--no-quant-fusion` | `false` | Disable equivalent rescale LUT fusion (M2) |
| `--no-onchip-chain` | `false` | Disable on-chip `Add`/`Resize`/`Concat` chaining (M4) |
| `--lut-prefetch <mode>` | `off` | Dynamic LUT prefetch mode: `off` \| `k1` \| `k2` \| `auto` (6-candidate joint search) |
| `--param <k>=<v>` | *(none)* | Repeatable schema-driven parameter override validated against target schema |
| `--ignore-compat` | `false` | Bypass compatibility gates (major/minor/unknown `--param`) with loud warnings |
| `--max-halo-overhead <f>` | `0.18` | Maximum allowed MAC recomputation ratio for strip chaining (`0.0–1.0`) |
| `--verify` | `false` | Run built-in ANF-ISA VM verification immediately after compilation |

### 4.4 Direct Core CLI (`anf-cc`)

Advanced scripts can invoke `anf-cc` directly with `--json-events` (streaming NDJSON progress/result/error events), repeatable `--param <id>=<value>`, and `disassemble`:

```bash
anf-cc targets --json
anf-cc compile --onnx model.onnx --out ./out --param pipeline=auto --param verify=true --json-events
anf-cc disassemble --program ./out/program.bin --json
```

### 4.5 Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success (and VM verification passed if requested) |
| `1` | Compilation/inspection/CLI error (including `ANF_E_UNSUPPORTED_OP` with structured `issues` array) |
| `2` | Invalid command flags or VM verification mismatch (`verify` failed) |

---

## 5. Interactive SSH TUI Guide (`anf tui`)

Launch the TUI directly over local terminals or SSH sessions:

```bash
anf tui --onnx model.onnx --out ./bundle_out
```

- **Full-Viewport Workbench Shell:**
  - **Top Menu Bar (`F` / `E` / `V` / `T` / `S` / `H` + contextual accent menu):** Uppercase toggleable dropdown menus (press the same key again to close, `←`/`→` to slide). **Edit** collects all current-page actions; **View** handles window/pane layout; **Settings** holds theme, language, mouse, ASCII, auto-save project, **CPU threads & OOC (`n`)** selector modal, and workspace/global `.anf/compiler_cfg.json` config actions; contextual accent menus (e.g. **Quantize (`X`)**) appear only on relevant pages.
  - **Persistent Config & Project Workflow:** Layered JSONC preferences (`~/.anf/compiler_cfg.json` and `./.anf/compiler_cfg.json`, `null` = unset default). Projects (`anf_compiler.proj.json` / `.anfc.zip`) isolate outputs under `quant_out/`, `bundle_out/`, and `.anf_quant_cache/`, feature 3-choice Soft/Hard/Cancel overwrite and `.anfc.zip` overwrite safeguards, **File → Save Project As (`a`)** (lightweight copy of manifest + `quant_out/` + `.history/`), compatibility warning migration (**Save As New Project & Open** vs read-only `(RAM)` in-memory loading that guards quantize/compile from writing into the original project dir, skips auto-save, and redirects `Ctrl+S` to Save As), rolling `.history/` Diff snapshots, `Ctrl+S` quick-save with `[ProjName* Ctrl+S]` dirty indicator, optional auto-save, `inspected_sha256` prerequisite gate, and 1-step A↔B Undo/Redo (`u`) for quantization strategy edits.
  - **Consistent Input UX:** Every inline text/numeric input shows a content-aware `(Enter confirm)` hint while preserving long path tails, and clicking another row or a Confirm/Apply/Create/Export/Done button inside the same form automatically commits the active buffer (`Esc` or clicking outside cancels).
  - **Reusable Plugin Shell (`pkg/workbench`):** Built around a decoupled `PagePlugin` contract, `EventBus`, `SplitTree` resizable tiling engine (drag dividers / double-click reset / `[` `]` / `Alt+Arrow` / `z` zoom), atomic staging commits on quantize/compile, and cancellable subprocess contexts.
  - **One-Stop Help & Command Palette (`?` / `Ctrl+P`):** Automatically generated from registered `ActionSpec`s — search by keyword and press `Enter` to execute immediately.
  - **Left Flow Navigator (`1`–`6`):** Sequential pipeline with live status glyphs (`○` idle, `◐` running, `✓` pass, `!` warn, `✗` fail). Active model, `quant_profile.json`, and output bundle directory flow automatically from step to step.
  - **Collapsible Log Drawer (`L`):** Cycles `Hidden (OFF)` → `Collapsed (1L)` → `Docked (7L)` → `Expanded (MAX)`. Auto-opens during running tasks, auto-collapses on clean success, and stays docked on failure.
  - **Built-in Path Picker:** Floating file/directory browser with directory traversal, extension highlighting, `Tab` completion, direct path input, `Space` to pick the highlighted folder, and `.` to pick the current directory.
- **Six Flow Pages:**
  1. **Home** — The only page displaying the centered `ANF / Compiler` ASCII banner, paired with Quick Start actions (recent paths, workspace bindings) and Environment & Compatibility summary.
  2. **Inspect** — ONNX metadata, I/O shapes, operator distribution bars, and full-graph compatibility preflight issues with modification hints.
  3. **Quantize** — Summary KPI strip, sortable/filterable/searchable layer table (`Enter` opens per-layer override modal, `o` opens calibration options, `c` picks calibration input, `d` opens `.history/` Diff baseline picker, `u` toggles 1-step A↔B Undo/Redo, `e` saves report copy, `t` adjusts Risk Grading Thresholds), plus hideable right detail card and `g` toggle between Braille/ASCII SQNR curve and FP32 vs INT8 dual histogram (`Log`/`Diff`/`Linear`).
  4. **Compile** — Unified input/output bindings (ONNX, `quant_profile.json`, calibration, bundle dir, post-compile verify toggle) alongside the scrollable Schema-driven target parameter list.
  5. **Analyze** — Roofline/latency/DDR KPI strip, URAM/WGT/LUT utilization bars, queue finish cycles, and sortable opcode counts.
  6. **Verify** — Prominent VM verification pass/fail banner with executed instructions, checked physical bytes, and per-output tensor mismatch table.

### Detection settings

Inspect the ONNX graph in auto mode or select `detection` manually. Classification hides and omits detection options. Enable head filtering to edit **Pre-NMS confidence**. For a supported CrowdHuman export, run

```bash
anf compile --onnx yolov5s_crowdhuman_best.onnx --pipeline detection --compact-heads --nms-threshold 0.35 --freq 300 --out models/crowd --verify
```

The compiler quantizes the same probability separately for each head. Check `compact.confidence` in `manifest.json` and inspect `compact_fallback` if output stays dense. DDR reservation covers all candidates. Lower thresholds typically increase write traffic.

On KV260, build the decoder with `bash runtime/build_postproc.sh`. CrowdHuman uses the bundle confidence unless `runtime/detection.py --conf` overrides it. Dense inference defaults to 0.35. `--iou` independently controls overlap suppression (default 0.45). For a custom decoder, call `runner.set_compact_thresholds(p)` before inference and pass the same probability to PS decoding. Call `runner.set_compact_thresholds()` to restore compiled thresholds. See [KV260 validation](../../verif/README.md#kv260).

### Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `F` / `E` / `V` / `T` / `S` / `H` / `X` | Open File / Edit / View / Target / Settings / Help / contextual Quantize menu (uppercase, case-sensitive) |
| `1`–`6` | Switch Flow Navigator step (`Home` .. `Verify`) |
| `L` | Cycle bottom Log drawer (`OFF` / `1L` / `7L` / `MAX`) |
| `Tab` / `Shift+Tab` | Cycle focus panes within current page |
| `↑` / `↓` (`k` / `j`) | Move selection cursor / scroll |
| `Enter` / `Space` | Open modal / toggle bool / cycle enum / pick entry |
| `Esc` | Close active dropdown, modal, or inline edit |
| `p` / `b` / `c` / `q` | Open Path Picker (ONNX / bundle / calib / quant profile) |
| `r` / `o` / `s` / `f` / `/` / `g` / `d` / `e` | Page-local actions highlighted inline without brackets |
| `t` | Open Risk Grading Thresholds modal (Quantize page) |
| `n` | Open CPU Threads & OOC selector modal |
| `z` | Zoom / unzoom the active pane |
| `[` / `]` | Shrink / grow the active split divider |
| `Ctrl+P` | Open Command Palette |
| `?` | Open Keyboard Shortcuts help modal |
| `Ctrl+S` | Quick-save active project (`anf_compiler.proj.json`) |
| `u` | 1-step A↔B Undo/Redo of the most recent quantization strategy change |
| `Q` / `Ctrl+C` | Quit |

---

## 6. Web UI Removal Notice (`v1.1.0`)

> [!IMPORTANT]
> The embedded Web UI (`anf web`) was **removed in NPU4FPGA v1.1.0** (`BREAKING CHANGE`). The UI now focuses exclusively on the responsive SSH-friendly terminal workbench (`anf tui`), which surfaces frontend/core/schema/HW ABI compatibility summary on **Home (1)** and manual bundle/manifest diagnostics via **Target (`T`) → `c`**. Running `anf web` prints a migration message and exits with status `2`.

---

## 7. Supported Operators, Compatibility Preflight & Graph Modification Guide

### 7.1 Strict Full-Graph Preflight Behavior

Both `anf inspect` and `anf compile` scan **every node** in the ONNX graph **before quantization**:
- **Never silently skips unsupported nodes.**
- Lists **every** incompatible node in one pass with: `node_index`, `node_name`, `op_type`, `reason_key`, `hint_key`, and technical `detail`.
- Blocks `compile` immediately at `[5%]` with error code `ANF_E_UNSUPPORTED_OP` if any violation is found.

### 7.2 Supported Operators (`kv260`)

| Operator | Classification Pipeline | Detection Pipeline | Hardware / Attribute Constraints |
| --- | :---: | :---: | --- |
| `Conv` | Yes | Yes | Static weights, `group=1`, `dilations=[1,1]`, explicit padding or `VALID`, output width ≤ 1024 |
| `ConvTranspose` | — | Yes | `group=1`, `dilations=[1,1]`, square kernel == stride (`1`/`2`/`4`), zero pad, upsample `Cout % 16 == 0` |
| `BatchNormalization` | Yes | Yes | Inference mode; folded into preceding `Conv`/`ConvTranspose` |
| `Relu`, `Sigmoid`, `HardSwish`, `LeakyRelu`, `SiLU` | Yes | Yes | Fused into convolution / 8-page activation LUT |
| `Mul` *(fused SiLU only)* | — | Yes | Only accepted when directly matching `Sigmoid(x) * x` |
| `Add` | Yes | Yes | Two same-shape inputs (no broadcasting) |
| `MaxPool` | Yes | Yes | Single output, floor mode, `dilations=[1,1]` |
| `AveragePool`, `GlobalAveragePool` | Yes | — | Classification head pooling |
| `Flatten`, `Reshape`, `Gemm` | Yes | — | Classification head lowering |
| `Resize` | — | Yes | Integer nearest-neighbor only (`mode='nearest'`, `asymmetric`, `floor`) |
| `Split`, `Concat` | — | Yes | Channel axis, 16-channel aligned, matching H×W |
| `QuantizeLinear`, `DequantizeLinear` | Yes | Yes | Symmetric QAT/QDQ import only (`zero_point == 0`) |
| `Constant` | Yes | Yes | Read at compile time (not executed on PL) |

### 7.3 Common Incompatible Operators & Actionable Fixes

| Reported Issue / Op | Reason | Recommended Fix |
| --- | --- | --- |
| `Softmax` / `LogSoftmax` | Not implemented on PL | Move trailing Softmax to PS/CPU post-processing; export logits |
| `Gelu` / `QuickGelu` / `Mish` / `Elu` / `Selu` / `Tanh` / `Softplus` / `Clip` | Unsupported activation | Replace with `Relu`, `Sigmoid`, `SiLU`, `HardSwish`, or `LeakyRelu` |
| `LayerNormalization` / `GroupNormalization` / `InstanceNormalization` | Unsupported norm | Replace with `BatchNormalization` before export so it folds into Conv |
| `MatMul` | Unsupported standalone matmul | Rewrite as `Gemm` (classification) or `1×1 Conv` |
| `Transpose` / `Squeeze` / `Unsqueeze` / `Slice` / `Gather` | Layout transform unsupported | Simplify redundant shape ops; `Reshape`/`Flatten` only in classification head |
| `Sub` / `Div` / `Pow` / `ReduceMean` / `ReduceSum` | Unsupported elementwise/reduce | Fold constant scaling into Conv/BN or offload to PS |
| Standalone `Mul` | Only `Sigmoid(x)*x` SiLU is fused | Ensure `Mul` pairs with `Sigmoid(x)` or fold constant scale into Conv/BN |
| `Conv` / `ConvTranspose` with `group != 1` | No grouped/depthwise Conv | Replace with standard `group=1` convolution before export |
| `Conv` / `ConvTranspose` with `dilations != [1,1]` | No dilated Conv | Replace with standard `dilations=[1,1]` convolution |
| `Resize` with `mode != 'nearest'` | Non-nearest interpolation | Re-export `Resize` with `mode='nearest'` |
| `ANF_E_QDQ_ASYMMETRIC` (`zero_point != 0`) | Asymmetric QDQ unsupported | Re-export symmetric QAT/QDQ with `zero_point == 0` |
| Pipeline mismatch | Op belongs to the other pipeline | Switch `--pipeline` to `detection`, `classification`, or `auto` |

---

## 8. Multi-Language (`i18n`) & Community Translations

No user-facing text is hardcoded in the Go frontend. All UI labels, diagnostics (`diag.*`), compatibility reasons/hints (`compat.*`), and progress logs (`log.stage.*`) live in JSON files under `locales/`.

To add or customize a language without recompiling `anf`:
1. Copy `locales/en-US.json` to `<my_locales>/ja-JP.json`.
2. Translate all values while keeping **every key** and **`{placeholder}`** token unchanged (e.g. `{count}`, `{ins}`, `{bytes}`, `{bad}`, `{port}`, `{path}`).
3. Launch with:

   ```bash
   anf --locales-dir /path/to/my_locales --lang ja-JP
   ```

---

## 9. Deployment Bundle Layout & KV260 Execution

A compiled bundle directory contains:

| File | Description |
| --- | --- |
| `manifest.json` | ABI metadata (`isa: "ANF-ISA-v1"`, `min_hw_version` (dense `1.0`, compact `1.1.0`), `layout: "nhwc16"`), tensor offsets, scales, and segment pointers |
| `program.bin` | Contiguous 256-bit `ANF-ISA v1` instruction stream |
| `ddr_image.bin` | Initial packed DDR4 image (weights, LUTs, embedded program, and golden/input layout) |
| `golden.bin`, `golden.npy` | Reference output. Compact bundles store valid candidate bytes. With zero hits, `golden.bin` may be empty |
| `golden_p16.npy` (classification) / `golden_heads.npz` (detection) | Padded classification output or logical detection head references |
| `schedule_report.json` | Compiler scheduling report |
| `sample_input.npy`, `input_nchw.npy` | Quantized NHWC16 and float32 NCHW sample inputs used for verification |

On KV260, `runtime/run.sh` supports `--input-mode int8_nhwc16`, `fp32_nchw`, and `zero_copy`, plus `--iters <N>` and `--json <report.json>`. If `AXI_HUNG_LOCK` occurs on hardware, the runtime retains CMA memory and requires a system-level reset.

---

## 10. Troubleshooting & Empirical Verification

### Common Issues

| Symptom | Cause & Fix |
| --- | --- |
| `anf-cc not found` | Place `anf-cc` next to `anf`, set `ANF_CORE_BIN`, or pass `--core-bin <path>` |
| `ANF_E_WP486_TRAP` | Weight value `-128` generated; WP486 dual-MAC strictly enforces `[-127, +127]` |
| `ANF_E_ACT_OVERFLOW` / `WGT_OVERFLOW` | Strip/weight exceeds URAM bank capacity; verify `--dual-bank` is enabled (disable `--single-bank`) |
| `ANF_E_LUT_OVERFLOW` | Legacy static 8-page limit error (superseded in v1.1.0 by dynamic Belady MIN 8-page LUT paging & reload) |
| Garbled borders or clipped hero in TUI | Enlarge terminal to ≥ 92×28 for full ASCII hero (smaller terminals auto-collapse) |
| `CentOS 7`: `No C++17-capable compiler` | Install `devtoolset-11-gcc-c++` (or `devtoolset-8/9/10`), then re-run `core/scripts/build.sh` |

### Empirical Verification Summary

For ResNet-18, `program.bin`, `ddr_image.bin` and `golden.bin` had identical SHA-256 hashes across Windows x64, Linux x64 and Linux ARM64.

| Model | Mode | Mismatches (249.998 MHz HW) | HW (ms) | Wall (ms) | FPS | Cycles |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | SERIAL | **0** | 12.345 | 12.880 | 77.64 | 3,086,023 |
| ResNet-18 | OVERLAP | **0** | 9.590 | 10.148 | 98.54 | 2,397,411 |

#### Multi-Core OOC Speedup & Bit-Exact Parity (YOLOv5s 640×640, Windows x64)

Measured on real 85-layer YOLOv5s 640×640 calibration images (`--no-cache`, on top of existing row-parallel conv kernels):

| Comparison | `--no-ooc` | Candidate | Speedup | `quant_profile.json` SHA-256 | Max Diff (`SQNR/Cos/MSE/Sens`) |
| --- | ---: | ---: | ---: | --- | --- |
| `--sensitivity` (1 img, `--ooc-mem-mb 512`) | `24.338s` | `9.941s` | **2.45×** | Identical (`23836bb82010`) | **`0.000E+00`** |
| `--sensitivity` (1 img, `--ooc-mem-mb 64` fallback) | `24.338s` | `25.069s` | `0.97×` | Identical (`23836bb82010`) | **`0.000E+00`** |
| 8-image calib (`percentile + BC`, `--ooc-mem-mb 512`) | `30.771s` | `17.071s` | **1.80×** | Identical (`25a3b5de3924`) | **`0.000E+00`** |

#### PTQ Calibration Ablation (YOLOv5s 640×640, 8 Real Calibration Images)

Measured using default risk grading thresholds (`PASS >= 22 dB`, `WARN >= 15 dB`) with shared incremental cache (`--cache-dir`):

| Config | Output SQNR (dB) | Output Cosine | Mean SQNR (dB) | Min SQNR (dB) | PASS / WARN / HIGH | Cache | Core Time (s) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| MinMax | 21.10 | 0.9961 | 9.95 | 4.50 | 1 / 11 / 73 | `miss` | 11.40 |
| Percentile 99.99 | **28.22** | **0.9992** | **17.70** | **13.32** | **11 / 61 / 13** | `fp32_hit` | 6.06 |
| Entropy (KL) | 19.98 | 0.9950 | 9.83 | 4.87 | 0 / 15 / 70 | `fp32_hit` | 6.05 |
| MSE | 20.87 | 0.9960 | 10.80 | 4.28 | 2 / 21 / 62 | `fp32_hit` | 6.03 |
| Percentile 99.99 + BC | 21.50 | 0.9964 | 12.21 | 6.40 | 4 / 23 / 58 | `fp32_hit` | 11.05 |
| Percentile 99.99 + CLE + BC | 21.50 | 0.9964 | 12.21 | 6.40 | 4 / 23 / 58 | `miss` | 15.76 |

*Note: On this SiLU-based YOLOv5s graph, CLE leaves non-ReLU layers unchanged (matching `Percentile 99.99 + BC`), and empirical Bias Correction reduces SQNR compared with pure `Percentile 99.99`. Always verify with ablation + Diff rather than enabling every flag blindly.*
