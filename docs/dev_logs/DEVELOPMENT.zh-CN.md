# 开发日志

[返回 README](../overview/README.zh-CN.md) · [English](DEVELOPMENT.md)

## NEXT (2026-12-23) — Vivado 2023.2 UVM 1.2 验证平台、SV 接口重构与 300 MHz 时序收敛

`next` 开发里程碑（关联 Issue #2）：建成可复用的 Vivado 2023.2 XSim UVM 1.2 周期解耦验证平台，在 UVM 回归护航下完成符合 Vivado 2023.2 安全子集的内部 SystemVerilog 接口重构，并实现 OOC 与完整 KV260 Block Design 的 **300 MHz** 时序收敛。

- **硬件架构（`hw/`）**：
  - **SV 接口与打包结构体重构**：新增 `hw/rtl/pkg/anf_rtl_types_pkg.sv`（引擎打包命令结构体）与 `hw/rtl/if/anf_mem_if.sv`（7 组单实例参数化 `interface` + 显式 `modport` + packed 二维子体数组，规避 `[Synth 8-6038]` 接口数组禁区），将 `anf_npu_top.sv` 精简（注释前由 896 行缩至约 522 行），同时保持 `hw/fpga/kv260/wrapper/anf_npu_wrapper.v` 外部扁平端口不变以兼容 Vivado Block Design。
  - **300 MHz 时序优化**：在顶层为 ACT URAM Bank0/Bank1 读出路径增加 1 级寄存器解复用（总读延迟 3 周期，同步适配 `act_4pix_fetcher`、`ws_conv_engine`、`nhwc_repack`、`nhwc_vec_engine` 与 `npu_data_bridge`）；将内部软复位拆分为 5 组引擎局部复位并采用 `(* max_fanout = 64 *)` 允许工具复制；移除宽数据阵列非必要异步复位（释放 `>4,600` FF 复位扇出）；将 32 字节 `-128` 权重校验拆为 2 级流水；对脉动阵列影子权重（每列 4 路）、激活 LUT 写/旁路通道（8 簇 + `WRITE_DRAIN`）及 64 路向量控制（4/8 路）实施扇出复制；拆分 `ST_MUL_SHIFT`/`ST_MUL_SAT` 并用递推窗口累加器消除 2 颗池化 DSP 乘法器。全部关键优化点均已添加 `[TIMING-CRITICAL @ 300 MHz]` Doxygen 英文警示注释。
  - **Vivado 2023.2 签核实测（`xck26-sfvc784-2LV-c`）**：
    - OOC（`anf_npu_top`）：从 `250 MHz` 基线（`WNS +0.033 ns`）→ `280 MHz`（`WNS +0.026 ns`）→ **`300 MHz`**（`WNS +0.006 ns`、`TNS 0.000 ns`、`WHS +0.037 ns`、`58,033 LUT`、`65,756 FF`、`48 URAM288`、`52 BRAM`、`668 DSP48E2`，等效 250 MHz 余量 `+0.673 ns`）。
    - 完整 KV260 Block Design（`anf_kv260_bd`，双 HP + `clk_wiz_0` MMCM @ **300.000 MHz**）：**`WNS +0.006 ns`**、`TNS 0.000 ns`、`WHS +0.009 ns`、`THS 0.000 ns`、`WPWS +0.167 ns`（262,938 个端点、140,498 条网络全部布通、`60,930 LUT`、`69,602 FF`、`52 BRAM`、`48 URAM288`、`668 DSP48E2`、DRC Error / Critical Warning 均为 `0`，已生成比特流与 HWH）。*注：300 MHz 比特流尚未在 KV260 实体板卡上完成实板验证。*
- **验证平台（`verif/`）**：
  - 搭建独立运行的 Vivado 2023.2 XSim UVM 1.2（`-L uvm -L xpm` + `glbl`）周期解耦验证平台（`verif/tb/`、`verif/uvm/`、`verif/scripts/`），配套离线 C++17 `AnfVm` 微指令黄金包生成器（`verif/tools/anf_micro_gen.cpp`，直接复用 `compiler/core/src/vm_interpreter.cpp`）与 `xcrg` 功能覆盖率订阅器。
  - 在最终 300 MHz RTL 上通过全部 **13 / 13** 项回归（`UVM_ERROR = 0, UVM_FATAL = 0`）：`anf_smoke_test`、`anf_fault_test`（9 类协议/异常/取消/排空/恢复场景）、5 套 VM 黄金微指令包 × `{OVERLAP+STRESS, SERIAL}` 以及 `anf-cc --verify` 编译的 LeNet ONNX 实模（16/16 输出字节逐位一致）。
- **文档（`docs/`）**：新增中英文模块文档 [RTL 架构指南](../rtl/README.zh-CN.md) 与 [UVM 1.2 验证指南](../verif/README.zh-CN.md)（英文版位于 `hw/rtl/README.md` 与 `verif/README.md`）；在双语首页仓库结构表中同步登记 `hw/rtl/`、`verif/`、`docs/rtl/` 与 `docs/verif/`。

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
