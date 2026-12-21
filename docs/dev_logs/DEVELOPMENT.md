# Development Log

[Back to README](../../README.md) · [中文](DEVELOPMENT.zh-CN.md)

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
