# 开发日志

[返回 README](../overview/README.zh-CN.md) · [English](DEVELOPMENT.md)

## v1.0.0 (2026-12-21) — 首个开源版本（Apache-2.0）

**NPU4FPGA** 首个 Apache-2.0 开源发布版本，包含面向 AMD Kria KV260 的 **ANF-ISA v1** 神经网络处理器架构与原生 **ANF-Compiler** 主机端编译工具链。

- **硬件架构（`hw/`）**：板卡无关的可综合 SystemVerilog RTL（`hw/rtl/`）与 Vivado 2023.2 KV260 实现流程（`hw/fpga/kv260/`）。
  - 自包含 256-bit **ANF-ISA v1** 单流前端，支持四条依赖感知队列（DAE）、双 ID 环形预取、8 页常驻 LUT、AXI 故障排空以及不可恢复总线超时下的 CMA 保护。
  - 16×16 WP486 双 INT8 MAC 脉动阵列（`PP=4 × ICP=16 × OCP=16`，512 个阵列 DSP48E2 实现 1,024 MACs/cycle），内置 `-128` 非法权重集中拒绝机制。
  - 48-URAM288 四子库真双口激活存储与 64-lane epilogue/向量/重排流水线，KV260 上 250 MHz 时序收敛（`WNS +0.002 ns`、`WHS +0.010 ns`、零时序违例）。
- **ANF-Compiler（`compiler/`）**：
  - `compiler/core/`（`anf-cc`）：零外部依赖 C++17 编译器核心，提供 ONNX Protobuf 线协议解析、静态形状推导、全图算子兼容性体检与修改建议、IEEE-754 偶舍入对称量化、WP486 `[-127, +127]` 权重打包、算子与条带融合、48-URAM 双 Bank 分配、ANF-ISA v1 调度、算力/DDR/URAM/DAE 延时分析器与内置功能 VM 校验器。
  - `compiler/cli/`（`anf`）：纯 Go（`CGO_ENABLED=0`）统一 CLI、SSH 友好交互式 TUI 以及零外部 CDN 的离线内嵌 Web UI，支持解耦的 `zh-CN`/`en-US` JSON 国际化。
  - 支持 Windows `x86_64`（静态链接）、Linux `x86_64`（`glibc >= 2.17`）与 Linux `aarch64` 三平台确定性构建。
- **ANF-Runner（`runtime/`）**：基于 PYNQ 的 KV260 板端运行时（`anf_runtime.py`）、AArch64 NEON 布局加速库（`layout_neon.c`）及板端验证脚本（`bench.py`、`run.sh`）。
- **文档（`docs/`）**：[ANF-Compiler 用户使用手册](../compiler/ANF_COMPILER_MANUAL.zh-CN.md) · [编译器开发说明](../compiler/README.zh-CN.md) · [中文首页说明](../overview/README.zh-CN.md)
