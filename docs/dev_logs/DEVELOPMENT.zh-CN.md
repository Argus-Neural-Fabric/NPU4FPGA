# 开发日志

[返回 README](../overview/README.zh-CN.md) · [English](DEVELOPMENT.md)

## 未发布（next）— ANF-Compiler 量化工作台、工程化流程与多核 OOC 并行

`next` / `feat/quant-engineering` 分支的重要演进（Refs #20、#26）：将 **ANF-Compiler** 升级为两阶段 PTQ 量化工作台，沉淀可复用的 `pkg/workbench` 终端框架，并落地分层 JSONC 持久配置、工程隔离与快照、两级增量缓存以及严格逐比特一致的多核 OOC 并行引擎。

- **ANF-Compiler（`compiler/`）**：
  - **统一 PTQ 引擎与对称 QDQ 导入**：支持 `minmax` / `percentile` / `entropy`（KL）/ `mse` 激活校准、`per_channel_mse` WP486 `[-127,+127]` 权重量化、逐层覆写、Bias Correction、CLE、`--sensitivity` 隔离敏感度扫描、对称 QAT/QDQ（`zero_point == 0`）导入、纯 Go JPG/PNG 预处理（`yolo` / `imagenet` / `raw-01` / `custom`）、`--dump-outputs`、单文件离线 SVG `quant_report.html` 与多轮 Diff 对比。
  - **两级增量缓存与多核 OOC 并行**：新增 `L1` FP32 统计/直方图缓存 + `L2` 累积前缀哈希与二进制断点；新增 `ConvThreadPool` 卷积行并行与可选关闭的 OOC 多核并行（`--no-ooc`、`--ooc-mem-mb`、`ANF_OOC`、`ANF_OOC_MEM_MB`，默认开启，默认 512 MB 预算并在敏感度扫描超限自动回退低内存串行、在评估阶段按 `1.25×` FP32+INT8 限流）。严格保证 **`0.000E+00` 逐比特一致**（`test_ooc_bit_exact_parity()` 与真实 YOLOv5s 双基准验证）。
  - **可复用 TUI 工作台（`pkg/workbench`）、持久配置与工程管理**：基于解耦的 `PagePlugin` / `ActionSpec` / `SplitTree` 重构 `anf tui`，提供 7 组顶栏/上下文菜单、`Ctrl+S` 快存与 `[工程名* Ctrl+S]` 脏标记、`anf_compiler.proj.json`（`"tool": "anf-compiler"`）/ `.anfc.zip` / 软硬覆写保护 / `.history/` 滚动 Diff 快照、分层 JSONC 配置（`.anf/compiler_cfg.json`）、`inspected_sha256` 前置检查门禁、单步 A↔B 撤回/重做（`u`）、风险分级阈值、对数/差分/线性直方图、独立 **CPU 并行与 OOC** 选择器弹窗、内容感知内联 `Enter` 提示与表单内点击自动提交，以及反射反漂移测试护栏。
  - **本地实测验证（`feat/quant-engineering`，Windows x64）**：
    - C++17 静态核心（MinGW-w64 `-static`，0 警告）：空 `PATH` 下 **33/33** 单测全绿（含 `test_ooc_bit_exact_parity`、`cap64=PASS`、`0.000E+000`、`test_compact_store`、`test_detection_add_relu_vm` 及二进制/量化/Split 敏感度审阅回归测试）。
    - Go 前端：**10/10** 包单测全绿（含 `TestConfigSchemaReflectNoDrift`、`TestProjectManifestReflectNoDrift`、`TestAntiDriftContractsAndNewFeatures`、`TestInlineEditHintsAndAutoCommitOnClick`、安全归档合并、环境变量透传、Schema 握手、任务代次隔离与词典重复键校验），`go vet` 0 警告，`scripts/check_compat.py --strict-all` OK（`v1.1.0`）。
    - 真实 85 层 YOLOv5s 640×640 OOC 基准（`--no-cache`，`quant_profile.json` SHA-256 100% 一致且最大误差 `0.000E+00`）：`--sensitivity`（`512` MB）`24.338s → 9.941s`（**`2.45×`**），`--sensitivity`（`64` MB 回退）`25.069s`（`0.97×`），8 图 `percentile + BC`（`512` MB）`30.771s → 17.071s`（**`1.80×`**）。
    - 真实 8 图 YOLOv5s 640×640 PTQ 消融（默认阈值、共享 `--cache-dir`）：`MinMax` `21.10 dB`（Cos `0.9961`，`1/11/73`），`Percentile 99.99` **`28.22 dB`**（Cos `0.9992`，Mean `17.70 dB`，Min `13.32 dB`，`11/61/13`，`fp32_hit` `6.06s`），`Entropy (KL)` `19.98 dB`，`MSE` `20.87 dB`，`Percentile 99.99 + BC` `21.50 dB`，`Percentile 99.99 + CLE + BC` `21.50 dB`。
    - 三平台 CI 交叉构建已在提交 `3d47a90`（Run `#53129953212`）取得 9/9 通过（Windows x64、Linux x86_64/arm64 `GLIBC <= 2.17`）；本次 PR #27 审阅修复提交推送后待重新触发验证。
- **文档（`docs/`）**：
  - 新增双语开发者架构指南 [ANF_COMPILER_ARCHITECTURE.zh-CN.md](../compiler/ANF_COMPILER_ARCHITECTURE.zh-CN.md)（英文版 `ANF_COMPILER_ARCHITECTURE.md`），登记于双语根/模块 README，并同步更新 [ANF_COMPILER_MANUAL.zh-CN.md](../compiler/ANF_COMPILER_MANUAL.zh-CN.md) 与 [docs/compiler/README.zh-CN.md](../compiler/README.zh-CN.md) 中的新参数、TUI 工作流、OOC 基准与消融表。

## v1.1.0 (2026-12-28) — 300 MHz NPU、硬件检测头筛选（ST_COMPACT）、动态 LUT 换页与跨平台 CI

基于 **ANF-ISA v1** 的首个次版本功能发布（自 `v1.0.0` 起包含 PR #5–#23）：将 KV260 NPU 工作频率提升至 **300 MHz**（理论峰值提升 20% 至 **`614.4 GOPS`**），以符合 Vivado 2023.2 安全子集的 SystemVerilog 接口/打包结构体重构内部总线，建成独立 XSim UVM 1.2 验证平台，新增可选的 PL 硬件检测头筛选（`ST_COMPACT`）与 PS 稀疏解码/NMS 后处理，引入 8 页 Belady 动态 LUT 换页及编译器融合优化，建立 `compat.json` 契约与四槽硬件指纹 CSR，移除内嵌 Web UI（`BREAKING CHANGE`），并实现三平台 CI 与自动发包（`GLIBC <= 2.17`）。

- **硬件架构（`hw/`）**：
  - **SV 接口与打包结构体重构（PR #5）**：新增 `hw/rtl/pkg/anf_rtl_types_pkg.sv`（引擎打包命令结构体）与 `hw/rtl/if/anf_mem_if.sv`（7 组单实例参数化 `interface` + 显式 `modport` + packed 二维子体数组，规避 `[Synth 8-6038]` 接口数组禁区），将 `anf_npu_top.sv` 精简（注释前由 896 行缩至约 522 行），同时保持 `hw/fpga/kv260/wrapper/anf_npu_wrapper.v` 外部扁平端口不变以兼容 Vivado Block Design。
  - **300 MHz 时序架构与 MMCM 时钟方案（PR #5）**：在顶层为 ACT URAM Bank0/Bank1 读出路径增加 1 级寄存器解复用（总读延迟 3 周期，同步适配 `act_4pix_fetcher`、`ws_conv_engine`、`nhwc_repack`、`nhwc_vec_engine` 与 `npu_data_bridge`）；将内部软复位拆分为 5 组引擎局部复位并采用 `(* max_fanout = 64 *)` 允许工具复制；移除宽数据阵列非必要异步复位（释放 `>4,600` FF 复位扇出）；将 32 字节 `-128` 权重校验拆为 2 级流水；对脉动阵列影子权重（每列 4 路）、激活 LUT 写/旁路通道（8 簇 + `WRITE_DRAIN`）及 64 路向量控制（4/8 路）实施扇出复制；拆分 `ST_MUL_SHIFT`/`ST_MUL_SAT` 并用递推窗口累加器消除 2 颗池化 DSP 乘法器。全部关键优化点均添加 `[TIMING-CRITICAL @ 300 MHz]` Doxygen 英文警示注释，并新增 `clk_wiz_0` MMCM 300 MHz 构建流程（保留 250 MHz 零 MMCM 模式）。
  - **四槽硬件指纹 CSR（PR #11）**：新增 `hw/rtl/pkg/anf_version_pkg.sv`，扩展 `npu_ctrl_csr.sv`（`0x1C`、`0x24–0x34`）以暴露 `MAGIC`、`VERSION`、`ABI_CAPS`、`ISA_COMPAT`、`BUILD_GIT` 与 `BUILD_META`；更新 `hw/fpga/kv260/tcl/build_kv260.tcl` 自动从 `compat.json` 注入版本/Git/构建元数据并导出 `.hw_manifest.json`。
  - **硬件检测头筛选（`ST_COMPACT`，PR #21）**：新增 `hw/rtl/axi/nhwc_anchor_compactor.sv`，扩展 `npu_data_bridge.sv`（`WR_COMPACT`）与 `npu_dae_decode.sv`（`ST_COMPACT` 子操作 3 合法性与容量/溢出保护校验），新增阈值/状态 CSR，并声明能力位 bit 6（`ST_COMPACT`，300 MHz 双 HP MMCM 掩码 `0x7F`）。
  - **Vivado 2023.2 实现与签核（`xck26-sfvc784-2LV-c`）**：
    - `ST_COMPACT` 合入前 300 MHz 签核：OOC `anf_npu_top` 收敛于 `300 MHz`（`WNS +0.006 ns`、`TNS 0.000 ns`、`WHS +0.037 ns`、`58,033 LUT`、`65,756 FF`、`48 URAM288`、`52 BRAM`、`668 DSP48E2`）；完整 KV260 `anf_kv260_bd`（`300.000 MHz`）收敛于 **`WNS +0.007 ns`**、`TNS 0.000 ns`、**`WHS +0.010 ns`**、`THS 0.000 ns`、`WPWS +0.167 ns`（`0 / 262,755` 建立违例端点、`140,813 / 140,813` 条网络布通、`60,774 LUT`、`69,950 FF`、`52 BRAM`、`48 URAM288`、`668 DSP48E2`、DRC Error / Critical Warning 均为 `0`）。
    - 合入 `ST_COMPACT` 后（最终检测头记录格式整理前）：完整 KV260 双 HP 300 MHz 构建占用 `63,003 LUT`（53.79%）、`70,563 FF`（30.12%）、`52 BRAM`（36.11%）、`48 URAM288`（75.00%）、`668 DSP48E2`（53.53%）、`143,504` 条布通网络，DRC Error / Critical Warning 均为 `0`。*（注：检测头记录格式整理后的最新 RTL 仍需重新执行 Vivado 300 MHz 签核构建。）*
- **验证平台（`verif/`）**：
  - 搭建独立运行的 Vivado 2023.2 XSim UVM 1.2（`-L uvm -L xpm` + `glbl`）周期解耦验证平台（`verif/tb/`、`verif/uvm/`、`verif/scripts/`），配套离线 C++17 `AnfVm` 微指令黄金包生成器（`verif/tools/anf_micro_gen.cpp`，直接复用 `compiler/core/src/vm_interpreter.cpp`）与 `xcrg` 功能覆盖率订阅器；补齐 `verif/scripts/*.sh` 的可执行位（`100755`）。
  - 回归套件由 13 → 18 → **24 项内置测试**（`anf_smoke_test` 含硬件指纹 CSR 校验、`anf_fault_test` 含紧凑写回取消/排空/恢复，以及 11 套 VM 黄金微指令包 × `{OVERLAP+STRESS, SERIAL}`，覆盖动态 LUT 重载/预取、后置 LUT Add 及 `micro_compact` / `micro_compact_empty` / `micro_compact_overflow`），另加 **5 个合成检测头 × 2 种调度**（`UVM_ERROR = 0, UVM_FATAL = 0`）。*（验证于最终检测头记录格式整理前，最新 RTL 尚待重跑回归。）*
- **ANF-Compiler（`compiler/`）**：
  - **动态 LUT 换页、融合与调度（PR #10，关联 Issue #9）**：实现 M0–M4 8 页 Belady OPT 动态 LUT 换页、LUT 预取（`K=2` 暂存）、等效重缩放融合、Conv/ConvTranspose/Add/Resize/Concat 片上衔接、存储与预取联合搜索及 `schedule_report.json`。
  - **检测头筛选与 VM 支持（PR #21）**：新增可选 `--compact-heads` 与 `--nms-threshold`（默认 `0.10`，范围 `0 < p < 1`；默认仍输出稠密张量），在 `compiler/core/include/anf/compact.hpp` 定义通用 `YOLOv5` / `DFL` / `CenterPoint` 元数据，内置 `AnfVm` 支持 `ST_COMPACT` 模拟，并在 `anf tui` 中区分分类与检测参数面板。
  - **v1.1.0 契约、TUI 增强与 `BREAKING CHANGE`（PR #12，关联 Issue #1）**：将 `anf-cc` 与 `anf` 升级至 `v1.1.0`（`compiler/core/include/anf/version.hpp`、Go `internal/compat`），新增 `anf version`、`anf compat`、`--param`、`--ignore-compat`，在 TUI 增加顶部版本/兼容徽章与 **软件详情与兼容分析** 页签，整理 `go.mod`，并在 `dist/` 随包附带 `LICENSE` / `NOTICE` / `THIRD_PARTY_NOTICES` / `compat.json`。**`BREAKING CHANGE`**：移除内嵌 Web UI（`compiler/cli/internal/web/`），`anf web` 仅输出双语迁移提示并以退出码 `2` 结束。
  - **三平台确定性验证**：使用官方 CI 产物在 Windows `amd64`、Linux `x86_64` 与 Linux `arm64` 上实测三个 ONNX 模型——**`12 / 12` 份产物（`program.bin`、`ddr_image.bin`、`golden.bin`、`golden_p16.npy` / `golden_heads.npz`）SHA-256 逐位一致**，内置 VM 全部 `0` mismatch*（注：使用编译器内置确定性校准种子 `synthetic_seed42` / `synthetic_seed31`，非外部真实数据集 `.npy`）*。
- **ANF-Runner（`runtime/`）**：
  - **兼容门禁与时钟自动检测（PR #5、PR #11、PR #21）**：自动识别 MMCM 与 NPU 实际工作频率；实现 SemVer 兼容范围门禁（`min <= ver <= max`：跨 Major 与 Minor 越界强拦截、同 Minor 内 Patch 放行）、实板 CSR ↔ `.hw_manifest.json` 交叉校验、`ST_COMPACT` bit 6 强校验（筛选包要求 `1.1.0` 及 `ST_COMPACT`，硬件不支持时即使 `--ignore-compat` 也拦截；稠密包兼容最低 `1.0`），以及带醒目告警的 `--ignore-compat` 开关（`runtime/test_compat.py`）。
  - **稀疏检测后处理与 CLI 工具（PR #21）**：新增 C++17 NEON 稀疏解码与 NMS（`runtime/postproc_neon.cpp`、`build_postproc.sh`、`compact.py`、`test_postproc.py`），支持 `yolov5` / `dfl` / `centerpoint` 检测头及运行时 `--conf` / `--iou` 覆盖；新增支持终端 TrueColor 预览的 `runtime/classify.py` 与 `runtime/detection.py`。
  - **300 MHz KV260 实板实测（`299.997 MHz`、`OVERLAP`、NEON 后端、`mismatches=0`）**：
    - `ST_COMPACT` 合入前里程碑校验全部 6 项实板 CSR 完全一致（`0x414e4631`、`0x00010100`、`0x0000003f`、`0x00010000`、`0x496ea014`、`0x012c0103`），通过 `16 / 16` 次微指令包运行与 `18 / 18` 次真实 ONNX 运行（`int8_nhwc16` / `fp32_nchw` / `zero_copy` × `SERIAL` / `OVERLAP`，`iters=10`，含完整 NHWC16 padding 校验）。
    - 端到端延时（Wall 不含解码与 NMS）：`ResNet-18` 硬件 `8.166 ms` / 端到端 `17.478 ms`（`FP32 NCHW`，`57.21 FPS`），硬件 `8.165 ms` / `8.762 ms`（`INT8 NHWC16`）/ **`8.479 ms`**（`Zero-copy`，**`117.94 FPS`**）；`YOLOv5s CrowdHuman`（`INT8 NHWC16`）硬件 `42.335 ms` / 端到端 **`43.067 ms`**（**`23.22 FPS`**），单图测试中稠密与筛选路径最终检测框在容差内一致。*（测于最终检测头记录格式整理前，最新 RTL 尚待重新上板回归；单图测试不代表完整数据集精度评估。）*
- **CI / 发包与工具链（`.github/`、`scripts/`）**：
  - 新增单一真源 `compat.json`、防漂移脚本 `scripts/check_compat.py`、共用三平台打包脚本 `scripts/package_compiler.py`，以及升级至 Node.js 24 原生大版本的 `.github/workflows/ci.yml` 与 `.github/workflows/release.yml`（PR #11、PR #13–#16）。
  - 双 Linux 架构（`quay.io/pypa/manylinux2014_x86_64` 与 `quay.io/pypa/manylinux2014_aarch64`）统一锁定 **`GLIBC <= 2.17`** 且零动态 `libstdc++.so`（修复了在 Ubuntu 22.04 KV260 上实测捕获的 `GLIBC_2.38 > 2.35` 问题）；Windows 采用 MSYS2 UCRT64 静态构建并配精简 `PATH` 解包 E2E 冒烟。
- **文档（`docs/`）**：
  - 规范化模块中文 README 至 `docs/<module>/`，新增由 `NOTICE` 引用的 `THIRD_PARTY_NOTICES`，在双语首页补充 GDUT 署名与开发者联系信息（PR #6），新增双语指南 [RTL 架构指南](../rtl/README.zh-CN.md)、[UVM 1.2 验证指南](../verif/README.zh-CN.md)（PR #7）、[版本兼容性与硬件指纹规范](../compatibility/VERSIONING_AND_COMPATIBILITY.zh-CN.md)（PR #11）与 [GitHub Actions CI 与自动发包流程](../ci/GITHUB_ACTIONS.zh-CN.md)（PR #13）；同步更新 [中文首页说明](../overview/README.zh-CN.md)、[ANF-Compiler 用户使用手册](../compiler/ANF_COMPILER_MANUAL.zh-CN.md) 与各模块文档。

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
