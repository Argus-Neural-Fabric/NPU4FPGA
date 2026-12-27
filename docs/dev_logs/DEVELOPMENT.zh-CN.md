# 开发日志

[返回 README](../overview/README.zh-CN.md) · [English](DEVELOPMENT.md)

## 未发布 · KV260 可选检测头筛选

- 编译器按全部命中预留空间，对支持的导出布局生成 `ST_COMPACT`，默认仍输出稠密张量。TUI 区分分类与检测，输出包尚未生成时显示“待验证”。
- PL 按量化分数粗筛，PS 使用完整类别分数解码并执行 NMS。部署筛选包前需确认位流支持能力位 6。
- [实板数据与仿真覆盖](../verif/NMS-KV260.md)包含新版 300 MHz 时序结果。以下历史条目记录的是各自当时的构建。

## NEXT (2026-12-27) — v1.1.0 兼容契约、动态 LUT 换页、三平台 CI 与 300 MHz 实板验证

`next` 开发里程碑（PR #10–#16）：完成 `v1.1.0` 软硬件兼容性契约、8 页 Belady 动态 LUT 换页、移除内嵌 Web UI（`BREAKING CHANGE`）、三平台 GitHub Actions CI 与自动发包（双 Linux 架构统一锁定 `glibc 2.17`），并在 KV260 实板上完成 **300 MHz** 微指令与真实 ONNX 模型全模式验证。

- **硬件架构（`hw/`）**：
  - **四槽硬件指纹 CSR**：新增 `hw/rtl/pkg/anf_version_pkg.sv`，扩展 `npu_ctrl_csr.sv`（`0x24–0x34`）以暴露 `MAGIC`、`VERSION`、`ABI_CAPS`、`ISA_COMPAT`、`BUILD_GIT` 与 `BUILD_META`；更新 `hw/fpga/kv260/tcl/build_kv260.tcl` 自动从 `compat.json` 注入版本/Git 信息并导出 `.hw_manifest.json`。
  - **Vivado 2023.2 300 MHz 整机签核（`anf_kv260_bd`）**：完整 KV260 双 HP + `clk_wiz_0` MMCM 构建在 **300.000 MHz** 收敛，**`WNS +0.007 ns`**、`TNS 0.000 ns`、**`WHS +0.010 ns`**、`THS 0.000 ns`、`WPWS +0.167 ns`（`0 / 262,755` 建立违例端点、`140,813 / 140,813` 条网络布通、`60,774 LUT`、`69,950 FF`、`52 BRAM`、`48 URAM288`、`668 DSP48E2`、DRC Error / Critical Warning 均为 `0`）。
- **验证平台（`verif/`）**：
  - Vivado 2023.2 XSim UVM 1.2 回归扩展至 **18 / 18 PASS**（`UVM_ERROR = 0, UVM_FATAL = 0`），新增 3 项动态 LUT / 后置 LUT / 预取微测（`micro_lut_reload`、`micro_add_post_lut`、`micro_lut_prefetch`）以及 `SMOKE_CSR` 硬件指纹 CSR 校验；补齐 `verif/scripts/*.sh` 的可执行位（`100755`）。
- **ANF-Compiler（`compiler/`）**：
  - **动态 LUT 换页与融合（PR #10，关联 Issue #9）**：实现 M0–M4 8 页 Belady 动态 LUT 换页、LUT 预取、等效重缩放融合（VFE-S 消除 `80,352` 个字）及 Conv/ConvTranspose/Add/Resize/Concat 片上衔接（C++17 核心单测 `22 / 22` 全过）。
  - **v1.1.0 契约与 UI 聚焦（PR #12，关联 Issue #1）**：将 `anf-cc` 与 `anf` 升级至 `v1.1.0`（`compiler/core/include/anf/version.hpp`、Go `internal/compat`），新增 `anf version`、`anf compat`、`--param`、`--ignore-compat`，并在 TUI 增加顶部版本/兼容徽章与 **软件详情与兼容分析** 页签；整理 `go.mod` 并在 `dist/` 随包附带 `LICENSE` / `NOTICE` / `THIRD_PARTY_NOTICES`。**`BREAKING CHANGE`**：移除内嵌 Web UI（`compiler/cli/internal/web/`），`anf web` 仅输出双语迁移提示并以退出码 `2` 结束。
  - **三平台确定性验证**：使用官方 CI 产物在 Windows `amd64`、Linux `x86_64` 与 Linux `arm64` 上实测 `cnn2x_lenet_bench.onnx`、`resnet18.onnx` 与 `V5_VFE_V1_S_fp32.onnx`——**`12 / 12` 份产物（`program.bin`、`ddr_image.bin`、`golden.bin`、`golden_p16.npy` / `golden_heads.npz`）SHA-256 逐位一致**，内置 VM 全部 `0` mismatch*（注：使用编译器内置确定性校准种子 `synthetic_seed42` / `synthetic_seed31`，非外部真实数据集 `.npy`）*。
- **ANF-Runner（`runtime/`）**：
  - 实现 SemVer 兼容范围门禁（`min <= ver <= max`）：跨 Major 与 Minor 越界强拦截、同 Minor 内 Patch 放行、实板 CSR ↔ `.hw_manifest.json` 交叉校验，以及带醒目告警的 `--ignore-compat` 开关（`runtime/test_compat.py`：**10 / 10 OK**）。
  - **300 MHz KV260 实板验证（`299.997 MHz`，NEON 后端）**：全部 6 项实板 CSR 完全一致（`0x414e4631`、`0x00010100`、`0x0000003f`、`0x00010000`、`0x496ea014`、`0x012c0103`）；**16 / 16** 次微指令包运行 `0` mismatch；**18 / 18** 次真实 ONNX 运行（`int8_nhwc16` / `fp32_nchw` / `zero_copy` × `SERIAL` / `OVERLAP`，`iters=10`，含完整 NHWC16 padding 校验）全部 `0` mismatch。`OVERLAP` 端到端延时：`ResNet-18` `17.478 ms`（`FP32 NCHW`）/ `8.762 ms`（`INT8 NHWC16`）/ **`8.479 ms`**（`Zero-copy`，`117.94 FPS`）；`VFE-S` `51.116 ms` / `27.339 ms` / **`25.003 ms`**（`39.99 FPS`）；`LeNet` `0.603 ms` / `0.570 ms` / **`0.404 ms`**（`2,477.79 FPS`）。
- **CI / 发包与工具链（`.github/`、`scripts/`）**：
  - 新增单一真源 `compat.json`、防漂移脚本 `scripts/check_compat.py`、共用三平台打包脚本 `scripts/package_compiler.py`，以及升级至 Node.js 24 原生大版本的 `.github/workflows/ci.yml` 与 `.github/workflows/release.yml`。
  - 双 Linux 架构（`quay.io/pypa/manylinux2014_x86_64` 与 `quay.io/pypa/manylinux2014_aarch64`）统一锁定 **`GLIBC <= 2.17`** 且零动态 `libstdc++.so`（修复了在 Ubuntu 22.04 KV260 上实测捕获的 `GLIBC_2.38 > 2.35` 问题）；Windows 采用 MSYS2 UCRT64 静态构建并配精简 `PATH` 解包冒烟，三平台 CI **9 / 9 全绿、0 警告**。
- **文档（`docs/`）**：新增双语规范 [版本兼容性与硬件指纹规范](../compatibility/VERSIONING_AND_COMPATIBILITY.zh-CN.md) 与 [GitHub Actions CI 与自动发包流程](../ci/GITHUB_ACTIONS.zh-CN.md)；同步更新 [ANF-Compiler 用户使用手册](../compiler/ANF_COMPILER_MANUAL.zh-CN.md)、[中文首页说明](../overview/README.zh-CN.md) 与各模块指南。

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
