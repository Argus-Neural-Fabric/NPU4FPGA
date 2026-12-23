# Development Log

[Back to README](../../README.md) · [中文](DEVELOPMENT.zh-CN.md)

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
