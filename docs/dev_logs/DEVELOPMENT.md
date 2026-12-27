# Development Log

[Back to README](../../README.md) · [中文](DEVELOPMENT.zh-CN.md)

## Unreleased · Optional detection head filtering on KV260

- The compiler reserves worst-case candidate storage and emits `ST_COMPACT` for supported exports. Dense output remains the default. The TUI separates classification and detection and marks missing output as pending.
- The PL filters quantized scores. PS code decodes full-score records and performs NMS. Rebuild the overlay and check capability bit 6 before deploying a compact bundle.
- [Board measurements and simulation coverage](../verif/NMS-KV260.en.md) include the new 300 MHz timing report. Earlier entries describe previous builds.

## NEXT (2026-12-27) — v1.1.0 Compatibility Contract, Dynamic LUT Paging, Three-Platform CI & 300 MHz Silicon Validation

Development milestone on `next` completing the `v1.1.0` software-hardware compatibility contract, Belady 8-page dynamic LUT paging, Web UI removal (`BREAKING CHANGE`), cross-platform GitHub Actions CI & release automation (both Linux architectures pinned to `glibc 2.17`), and live **300 MHz** KV260 silicon verification across micro-ISA and real ONNX models (PR #10–#16).

- **Hardware / Architecture (`hw/`)**:
  - **4-Slot Hardware Fingerprint CSRs**: Added `hw/rtl/pkg/anf_version_pkg.sv` and extended `npu_ctrl_csr.sv` (`0x24–0x34`) to expose `MAGIC`, `VERSION`, `ABI_CAPS`, `ISA_COMPAT`, `BUILD_GIT`, and `BUILD_META`; updated `hw/fpga/kv260/tcl/build_kv260.tcl` to auto-inject version/git metadata from `compat.json` and export `.hw_manifest.json`.
  - **Vivado 2023.2 300 MHz Signoff (`anf_kv260_bd`)**: Full KV260 dual-HP + `clk_wiz_0` MMCM build closed at **300.000 MHz** with **`WNS +0.007 ns`**, `TNS 0.000 ns`, **`WHS +0.010 ns`**, `THS 0.000 ns`, `WPWS +0.167 ns` (0 / 262,755 failing setup endpoints, `140,813 / 140,813` routed nets, `60,774 LUTs`, `69,950 FFs`, `52 BRAM tiles`, `48 URAM288`, `668 DSP48E2`, `0` DRC errors or critical warnings).
- **Verification (`verif/`)**:
  - Expanded Vivado 2023.2 XSim UVM 1.2 regression to **18 / 18 PASS** (`UVM_ERROR = 0, UVM_FATAL = 0`), adding 3 dynamic LUT / post-LUT / prefetch micro-tests (`micro_lut_reload`, `micro_add_post_lut`, `micro_lut_prefetch`) and hardware fingerprint CSR checks in `SMOKE_CSR`; committed `+x` bits on `verif/scripts/*.sh`.
- **ANF-Compiler (`compiler/`)**:
  - **Dynamic LUT Paging & Fusion (PR #10, related to Issue #9)**: Added M0–M4 8-page Belady dynamic LUT paging, LUT prefetch, equivalent rescale fusion (`80,352` words removed on VFE-S), and Conv/ConvTranspose/Add/Resize/Concat on-chip chaining (`22 / 22` C++17 unit tests passing).
  - **v1.1.0 Contract & UI Consolidation (PR #12, related to Issue #1)**: Bumped `anf-cc` and `anf` to `v1.1.0` (`compiler/core/include/anf/version.hpp`, Go `internal/compat`), added `anf version`, `anf compat`, `--param`, and `--ignore-compat`, and added Hero version/compat badges plus a **Software & Compat** analyzer tab to the TUI. Tidied `go.mod` and bundled `LICENSE` / `NOTICE` / `THIRD_PARTY_NOTICES` in `dist/`. **`BREAKING CHANGE`**: Removed the embedded Web UI (`compiler/cli/internal/web/`); `anf web` now prints a bilingual migration notice and exits with status `2`.
  - **Three-Platform Deterministic Verification**: Verified official CI archives on Windows `amd64`, Linux `x86_64`, and Linux `arm64` across `cnn2x_lenet_bench.onnx`, `resnet18.onnx`, and `V5_VFE_V1_S_fp32.onnx` — **`12 / 12` SHA-256 bit-exact match** (`program.bin`, `ddr_image.bin`, `golden.bin`, `golden_p16.npy` / `golden_heads.npz`) and VM `0` mismatches *(compiled with built-in deterministic synthetic calibration seeds `synthetic_seed42` / `synthetic_seed31`, not external dataset `.npy` files)*.
- **ANF-Runner (`runtime/`)**:
  - Enforced SemVer range compatibility (`min <= ver <= max`) with cross-major and out-of-range minor hard rejection, patch tolerance, live CSR ↔ `.hw_manifest.json` cross-checks, and loud `--ignore-compat` override (`runtime/test_compat.py`: **10 / 10 OK**).
  - **Live 300 MHz KV260 Silicon Validation (`299.997 MHz`, NEON backend)**: Verified all 6 live CSRs (`0x414e4631`, `0x00010100`, `0x0000003f`, `0x00010000`, `0x496ea014`, `0x012c0103`), **16 / 16** micro-ISA bundle runs (`0` mismatches), and **18 / 18** real ONNX runs (`int8_nhwc16` / `fp32_nchw` / `zero_copy` × `SERIAL` / `OVERLAP`, `iters=10`, full NHWC16 padding check, `0` mismatches). `OVERLAP` Wall latencies: `ResNet-18` `17.478 ms` (`FP32 NCHW`) / `8.762 ms` (`INT8 NHWC16`) / **`8.479 ms`** (`Zero-copy`, `117.94 FPS`); `VFE-S` `51.116 ms` / `27.339 ms` / **`25.003 ms`** (`39.99 FPS`); `LeNet` `0.603 ms` / `0.570 ms` / **`0.404 ms`** (`2,477.79 FPS`).
- **CI / Release & Tooling (`.github/`, `scripts/`)**:
  - Added single-source-of-truth `compat.json`, anti-drift checker `scripts/check_compat.py`, shared three-platform packager `scripts/package_compiler.py`, and Node.js 24-native `.github/workflows/ci.yml` & `.github/workflows/release.yml`.
  - Pinned **both** `linux-amd64` (`quay.io/pypa/manylinux2014_x86_64`) and `linux-arm64` (`quay.io/pypa/manylinux2014_aarch64`) to **`GLIBC <= 2.17`** with zero dynamic `libstdc++.so` (fixing a real `GLIBC_2.38 > 2.35` failure caught on Ubuntu 22.04 KV260), plus Windows MSYS2 UCRT64 static build and 3-platform unpacked `e2e-smoke` matrix (`9 / 9` green, `0` Node 20 warnings).
- **Documentation (`docs/`)**: Added bilingual [Version Compatibility & Hardware Fingerprints](../compatibility/VERSIONING_AND_COMPATIBILITY.md) and [GitHub Actions CI & Release](../ci/GITHUB_ACTIONS.md); synced [ANF-Compiler User Manual](../compiler/ANF_COMPILER_MANUAL.md), [README](../../README.md), and module guides.

## NEXT (2026-12-23) — Vivado 2023.2 UVM 1.2 Verification, SV RTL Refactor & 300 MHz Timing Closure

Development milestone on `next` establishing a reusable Vivado 2023.2 XSim UVM 1.2 verification framework, simplifying internal RTL buses with Vivado 2023.2-safe SystemVerilog interfaces/structs, and closing both OOC and full KV260 Block Design timing at **300 MHz** (tracked in Issue #2).

- **Hardware / Architecture (`hw/`)**:
  - **SV Interface & Packed Struct Refactor**: Added `hw/rtl/pkg/anf_rtl_types_pkg.sv` (packed engine command structs) and `hw/rtl/if/anf_mem_if.sv` (7 single-instance parameterized `interface`s with explicit `modport`s and packed 2D subbank arrays, avoiding `[Synth 8-6038]` interface arrays), simplifying `anf_npu_top.sv` (896 → ~522 lines before comments) while keeping external ports flat behind `hw/fpga/kv260/wrapper/anf_npu_wrapper.v` for Vivado Block Design compatibility.
  - **300 MHz Timing Optimization**: Added 1-cycle registered ACT URAM Bank0/Bank1 read demuxes (3-cycle total ACT read latency synchronized across `act_4pix_fetcher`, `ws_conv_engine`, `nhwc_repack`, `nhwc_vec_engine`, and `npu_data_bridge`), split soft-reset into 5 per-engine local domains with `(* max_fanout = 64 *)`, removed async resets from wide datapath arrays (`>4,600` FFs), pipelined the 32-byte `-128` weight guard into 2 stages, replicated systolic shadow weights (4-way/col), ACT LUT write/bypass pipelines (8-cluster + `WRITE_DRAIN`), and 64-lane vector controls (4/8-way), split `ST_MUL_SHIFT`/`ST_MUL_SAT`, and replaced 2 pool DSP multiplies with running window accumulators. Annotated all timing-critical sites with `[TIMING-CRITICAL @ 300 MHz]` Doxygen banners.
  - **Vivado 2023.2 Signoff (`xck26-sfvc784-2LV-c`)**:
    - OOC (`anf_npu_top`): progressed from `250 MHz` baseline (`WNS +0.033 ns`) → `280 MHz` (`WNS +0.026 ns`) → **`300 MHz`** (`WNS +0.006 ns`, `TNS 0.000 ns`, `WHS +0.037 ns`, `58,033 LUTs`, `65,756 FFs`, `48 URAM288`, `52 BRAM tiles`, `668 DSP48E2`, equivalent 250 MHz WNS `+0.673 ns`).
    - Full KV260 Block Design (`anf_kv260_bd`, dual-HP + `clk_wiz_0` MMCM @ **300.000 MHz**): **`WNS +0.006 ns`**, `TNS 0.000 ns`, `WHS +0.009 ns`, `THS 0.000 ns`, `WPWS +0.167 ns` (262,938 endpoints, 140,498 routed nets, `60,930 LUTs`, `69,602 FFs`, `52 BRAM tiles`, `48 URAM288`, `668 DSP48E2`, `0` DRC errors / critical warnings, `write_bitstream` completed). *Note: 300 MHz KV260 on-board hardware validation is pending.*
- **Verification (`verif/`)**:
  - Built a standalone Vivado 2023.2 XSim UVM 1.2 (`-L uvm -L xpm` + `glbl`) cycle-decoupled verification suite (`verif/tb/`, `verif/uvm/`, `verif/scripts/`) paired with an offline C++17 `AnfVm` micro-ISA golden generator (`verif/tools/anf_micro_gen.cpp`, directly reusing `compiler/core/src/vm_interpreter.cpp`) and `xcrg` functional coverage subscriber.
  - Verified **13 / 13** regression tests (`UVM_ERROR = 0, UVM_FATAL = 0`) on the final 300 MHz RTL: `anf_smoke_test`, `anf_fault_test` (9 protocol/exception/cancel/drain/recovery cases), 5 VM-golden micro-ISA bundles × `{OVERLAP+STRESS, SERIAL}`, and compiled LeNet ONNX (`anf-cc --verify`, bit-exact 16/16 output bytes).
- **Documentation (`docs/`)**: Added bilingual module guides [RTL Architecture Guide](../../hw/rtl/README.md) and [UVM 1.2 Verification Guide](../../verif/README.md) (Chinese twins in `docs/rtl/` and `docs/verif/`); registered `hw/rtl/`, `verif/`, `docs/rtl/`, and `docs/verif/` in root READMEs.

## v1.0.0 (2026-12-21) — Initial Open-Source Release (Apache-2.0)

Initial Apache-2.0 release of **NPU4FPGA**, featuring the **ANF-ISA v1** neural processing architecture for AMD Kria KV260 and the native **ANF-Compiler** host toolchain.

- **Architecture (`hw/`)**: Board-agnostic SystemVerilog RTL (`hw/rtl/`) and Vivado 2023.2 KV260 FPGA flow (`hw/fpga/kv260/`).
  - Self-contained 256-bit **ANF-ISA v1** single-stream frontend with four dependency-aware queues (DAE), dual-ID ring prefetch, eight resident LUT pages, AXI fault draining, and CMA retention on unrecoverable bus timeout.
  - 16×16 WP486 dual-INT8 MAC systolic array (`PP=4 × ICP=16 × OCP=16`, 1,024 MACs/cycle in 512 systolic DSP48E2) with centralized `-128` illegal-weight rejection.
  - 48-URAM288 4-SubBank True Dual-Port activation memory and 64-lane epilogue/vector/repack pipeline closed at 250 MHz on KV260 (`WNS +0.002 ns`, `WHS +0.010 ns`, zero timing violations).
- **ANF-Compiler (`compiler/`)**:
  - `compiler/core/` (`anf-cc`): Zero-external-dependency C++17 compiler core with ONNX Protobuf wire parsing, static shape inference, full-graph operator compatibility preflight with actionable hints, IEEE-754 round-half-to-even symmetric quantization, WP486 `[-127, +127]` packing, graph/strip fusion, 48-URAM dual-bank allocation, ANF-ISA v1 scheduler, workload/DDR/URAM/DAE-latency analyzer, and built-in functional VM verifier.
  - `compiler/cli/` (`anf`): Pure Go (`CGO_ENABLED=0`) unified CLI, SSH-friendly interactive TUI, and zero-CDN offline embedded Web UI with decoupled `zh-CN`/`en-US` JSON i18n.
  - Deterministic cross-platform builds across Windows `x86_64` (static), Linux `x86_64` (`glibc >= 2.17`), and Linux `aarch64`.
- **ANF-Runner (`runtime/`)**: PYNQ-based KV260 runtime (`anf_runtime.py`), AArch64 NEON layout library (`layout_neon.c`), and on-board validation harness (`bench.py`, `run.sh`).
- **Documentation (`docs/`)**: [ANF-Compiler User Manual](../compiler/ANF_COMPILER_MANUAL.md) · [Compiler Developer Notes](../../compiler/README.md) · [Chinese README](../overview/README.zh-CN.md)
