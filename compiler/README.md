# ANF-Compiler (`compiler`)

**English** · [简体中文](../docs/compiler/README.zh-CN.md) · **[User Manual](../docs/compiler/ANF_COMPILER_MANUAL.md)** · **[Architecture Guide](../docs/compiler/ANF_COMPILER_ARCHITECTURE.md)**

This directory contains the native **ANF-Compiler** toolchain for `ANF-ISA v1`:

- **`core/` (`anf-cc`)** — Zero-external-dependency C++17 compiler core (ONNX Protobuf wire parser, static shape inference including `AveragePool`, `Reshape`, and symmetric QDQ `QuantizeLinear`/`DequantizeLinear` import, full-graph operator compatibility preflight with actionable modification hints, unified quantization engine with multi-sample `.npy`/`.npz`/dir/manifest calibration, two-level incremental cache with prefix hashing and binary checkpoints, bit-exact multi-threaded conv & OOC parallelism for sensitivity/multi-sample/solver stages, PTQ solvers `minmax`/`percentile`/`entropy`/`mse` + `per_channel_mse` + CLE + Bias Correction + per-layer overrides + isolation sensitivity scan, IEEE-754 round-half-to-even quantization matching NumPy, WP486 `[-127, +127]` packing, graph fusion, 48-URAM dual-bank allocation, ANF-ISA v1 scheduler, workload/DDR/URAM/DAE-latency analyzer, and built-in functional VM verifier).
- **`cli/` (`anf`)** — Pure Go (`CGO_ENABLED=0`) unified frontend providing:
  - Scriptable CLI (`anf quantize`, `compile`, `inspect`, `analyze`, `verify`, `targets`, `version`, `compat`) with `--threads`, `--no-ooc`, `--ooc-mem-mb`, `--project`, `--cache-dir`, `--no-cache`, `--compare`, `--no-html`, pure-Go JPG/PNG calibration preprocessing (`yolo`/`imagenet`/`raw-01`/`custom`), and single-file offline SVG `quant_report.html` + run-vs-run Diff
  - SSH-friendly full-viewport interactive TUI (`anf tui`, BubbleTea + LipGloss) on top of the reusable `pkg/workbench` framework: top dropdown menus (`File`/`Edit`/`View`/`Target`/`Settings`/`Help` + contextual accent menus), 6-step Flow Navigator (`Home` / `Inspect` / `Quantize` / `Compile` / `Analyze` / `Verify`), layered JSONC persistent config (`.anf/compiler_cfg.json`), project lifecycle (`anf_compiler.proj.json` / `.anfc.zip` / `.history/` / `Ctrl+S` / auto-save), prerequisite inspect gate, 1-step A↔B Undo/Redo (`u`), CPU threads & OOC selector modal, Risk Grading Thresholds, Log/Diff/Linear histograms, inline `Enter` hints with form-click auto-commit, 6 themes, and full mouse support
  - Decoupled multi-language JSON catalogs (`locales/zh-CN.json`, `locales/en-US.json`, plus runtime `--locales-dir` override)
  - *(Breaking change in v1.1.0: the embedded Web UI was removed; `anf web` prints a migration notice to `anf tui` and exits with code 2.)*

## 1. Technical Feasibility Evaluation (C++ vs. Go vs. Python vs. CGO)

| Criterion | Python | Pure Go | C++17 + CGO in Go | **C++17 Core + Go Frontend (Zero-CGO)** |
| --- | --- | --- | --- | --- |
| Tensor/quantization compute & memory control | Relies on NumPy/Python runtime | Good, less natural for SIMD/DSP packing | Good | **Optimal** (native `-O3`, deterministic IEEE-754 `rint_even`, zero runtime deps) |
| Standalone Win/Linux distribution | Requires Python + NumPy + ONNX env | Best (`CGO_ENABLED=0` static binary) | Painful cross-OS C/C++ linker & MinGW/glibc ABI | **Clean** (Go cross-compiles statically; C++17 builds with CMake on each OS with zero external libs) |
| Frontend/core evolution & maintainability | Tightly coupled scripts | Single binary | Tight ABI coupling | **Best** (versioned JSON/NDJSON protocol + self-describing `TargetSchema` + generic `--param key=val`) |
| SSH & graphical usability | CLI only | Great (TUI + Web) | Great | **Great** (single `anf` binary delivers CLI and SSH TUI) |
| Compile speed (synthetic ResNet-18) | ~3.8s (NumPy) | — | — | **~1.3s** (deterministic across platforms) |

**Conclusion**: A **zero-CGO two-process architecture** (`anf-cc` C++17 core + `anf` Go frontend communicating over JSON/NDJSON) avoids cross-platform CGO/ABI pain while achieving bit-exact determinism across platforms and supporting both scriptable CLI pipelines and SSH-friendly interactive TUI workflows.

## 2. Build & Standalone Packaging

### C++17 Core (`anf-cc`)
Requirements: A C++17 compiler (GCC >= 8, Clang >= 7, MSVC, or MinGW-w64) and optionally CMake 3.16+. Zero third-party libraries are required.

```bash
# Linux (auto-detects GCC >= 8 / /opt/rh/devtoolset-{11,10,9,8} / Clang >= 7;
# falls back to direct g++ compilation if CMake >= 3.16 is absent, e.g. CentOS 7)
bash compiler/core/scripts/build.sh
```

```powershell
# Windows (with MSYS2 UCRT64 or MinGW/Clang/MSVC on PATH)
powershell -File compiler/core/scripts/build.ps1
```

On Windows with MinGW-w64 (`-DANF_STATIC=ON`), `anf-cc.exe` is linked with `-static` and has zero external DLL dependencies. On CentOS 7 (`devtoolset-11`, `glibc 2.17`), `build.sh` automatically prepends the devtoolset toolchain to `PATH` and probes `-static-libstdc++` support.

### Go Unified Frontend (`anf`)
Requirements: Go 1.22+ (`CGO_ENABLED=0`). Both build scripts cross-compile `windows-amd64`, `linux-amd64`, and `linux-arm64`.

```powershell
# Windows, Linux x86_64, and Linux ARM64 frontend binaries
powershell -File compiler/cli/scripts/build.ps1
```

```bash
# Linux x86_64, Linux ARM64, and Windows frontend binaries
bash compiler/cli/scripts/build.sh
```

Standalone package layout:
- `anf` / `anf.exe`
- `anf-cc` / `anf-cc.exe` (discovered automatically next to `anf`, via `--core-bin`, `ANF_CORE_BIN`, `../core/build/`, or `PATH`)
- `locales/` (optional external JSON override directory; `zh-CN.json` and `en-US.json` are already embedded in `anf`)
- `LICENSE`, `NOTICE`, [`THIRD_PARTY_NOTICES`](../THIRD_PARTY_NOTICES) (bundled automatically by `build.ps1` / `build.sh`)

## 3. Usage

### Unified CLI
```bash
anf version                                              # Show frontend, core, and handshake versions
anf compat --bundle bundle_dir --hw-manifest hw.json     # Analyze bundle/hardware ABI compatibility
anf targets                                              # Inspect hardware backend & parameter schema
anf inspect --onnx model.onnx                            # Show graph summary, shapes, opset, and compatibility report
anf quantize --onnx det.onnx --calib ./calib_imgs --preset yolo --method percentile --percentile 99.99 --bias-correction --cache-dir ./.anf_quant_cache --out ./q_out
anf quantize --onnx det.onnx --calib ./calib_imgs --preset yolo --sensitivity --ooc-mem-mb 512 --out ./q_sens
anf compile --onnx det.onnx --quant-profile ./q_out/quant_profile.json --out bundle_dir --verify
anf tui --project ./my_proj                               # Resume an anf_compiler.proj.json / .anfc.zip project
anf compile --onnx model.onnx --out bundle_dir --verify  # One-shot compatibility check, unified quantize, compile, and VM verify
anf compile --onnx det.onnx --sample input.npy --out out --pipeline detection --single-bank --lut-prefetch auto --verify
anf analyze --bundle bundle_dir --freq 250               # MACs, DDR traffic, URAM/LUT peaks, 4-queue DAE latency
anf verify --bundle bundle_dir                           # Verify physical outputs against golden
```

The core (`anf-cc`) also accepts repeatable `--param <id>=<value>` flags matching the schema returned by `anf-cc targets --json`, enabling future target backends to expose new tuning knobs without modifying Go frontend code.

### Interactive SSH TUI (`anf tui`)
```bash
anf tui --onnx model.onnx --out bundle_dir
```

- **`F` / `E` / `V` / `T` / `S` / `H`** (uppercase, press again to close, `←`/`→` to slide): **File / Edit / View / Target / Settings / Help**, plus contextual accent menus (e.g. **`Quantize (X)`** with 4/3/2-pane layouts)
- **`?` / `Ctrl+P`**: Open the searchable, executable **Help & Command Palette** (single source of truth for all live shortcuts and commands)
- **Adaptive tiling & charts**: Drag pane dividers with mouse (`[`/`]` or `Alt+Arrows` on keyboard, `z` to zoom focused pane); zoom/pan charts with `+`/`-`/`0`/`←`/`→` or mouse wheel/drag; full mouse click/double-click/wheel support including the Path Picker

> [!NOTE]
> The embedded Web UI (`anf web`) was removed in **v1.1.0** (`BREAKING CHANGE`). Running `anf web` now prints a migration message pointing to `anf tui` and exits with status `2`.

For supported detection heads, use `--pipeline detection --compact-heads --nms-threshold 0.35`. Classification hides these controls in the TUI. Compact output requires `ST_COMPACT` on the board. See the [compiler manual](../docs/compiler/ANF_COMPILER_MANUAL.md#detection-settings).

## 4. Multi-Language (`i18n`) & Backend Extensibility

- **Decoupled i18n**: No user-facing text is hardcoded in the TUI. All labels, diagnostics (`diag.ANF_E_*`), progress stages (`log.stage.*`), and metric titles live in `cli/locales/zh-CN.json` and `cli/locales/en-US.json`. Add a new language by dropping `<lang>.json` into an external directory and passing `--locales-dir <dir> --lang <lang>`.
- **Backend Registry (`TargetBackend` / `OpLoweringRegistry`)**: Implement `TargetBackend` in `core/include/anf/target_registry.hpp`, declare its `memory_banks()` and `param_schemas()`, and register it in `register_builtin_targets()`. The TUI dynamically renders the new backend's controls and memory bank gauges without frontend code changes.
- **No Dynamic `.so`/`.dll` ABI Plugins (by design)**: To avoid cross-platform ABI fragility while maintaining strong version-evolution maintainability, extensibility uses a versioned JSON/NDJSON schema boundary + internal C++ registry.

## 5. Verification

Run the built-in unit tests for both the C++17 core (`ctest` / `test_native_core`) and Go frontend (`go test ./...`):

```bash
ctest --test-dir compiler/core/build --output-on-failure
(cd compiler/cli && go test ./...)
```

To verify a compiled deployment bundle against its golden outputs using the built-in functional VM:

```bash
anf verify --bundle /path/to/bundle_dir
```

## 6. Empirical Verification Summary (historical, before compact writeback)

### Cross-Platform Build & Bit-Exact Determinism

For ResNet-18, `program.bin`, `ddr_image.bin` and `golden.bin` had identical SHA-256 hashes across Windows x64, Linux x64 and Linux ARM64.

| Platform | Toolchain & Linkage | Unit Tests | ResNet-18 Compile |
| --- | --- | --- | --- |
| Windows 11 `x86_64` | MinGW-w64 GCC 15.2.0 (`-static`) | 6/6 C++ · 100% Go | 1.32s (`143` ins) |
| CentOS 7.9 `x86_64` | `devtoolset-11` GCC 11.2.1 (max `GLIBC_2.17`, direct build) | 6/6 C++ | 1.57s (`143` ins) |
| KV260 Ubuntu 22.04 `aarch64` | GCC 11.4.0 + CMake 3.22.1 (`libm`/`libc` only) | 1/1 CTest | 14.64s (`143` ins) |

### Real 250 MHz KV260 Hardware Verification (`anf_npu_dualhp_250mhz.bit`, `PL_CLK0=249.998 MHz`, NEON layout, `iters=10`)

| Model | Mode | Mismatches | HW (ms) | Wall (ms) | FPS | Cycles |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | SERIAL | **0** | 12.345 | 12.880 | 77.64 | 3,086,023 |
| ResNet-18 | OVERLAP | **0** | 9.590 | 10.148 | 98.54 | 2,397,411 |
