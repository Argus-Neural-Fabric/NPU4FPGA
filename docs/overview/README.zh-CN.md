<div align="center">

[English](../../README.md) · **简体中文**

<img src="../assets/npu4fpga-banner.png" alt="Argus Neural Fabric · NPU4FPGA 横幅" width="100%">

<p>
  <img src="../assets/badges/target.png" alt="目标: AMD Kria KV260" height="20">
  <img src="../assets/badges/flow.png" alt="流程: Vivado 2023.2" height="20">
  <a href="../../LICENSE">Apache-2.0</a>
</p>

**面向 AMD Kria KV260 的开源图模式 INT8 NPU 加速器。**

来自 **广东工业大学（GDUT）**<br>
开发者：[kqin-dev](https://github.com/kqin-dev)（[Kevin_Quinn_Cat@outlook.com](mailto:Kevin_Quinn_Cat@outlook.com)） · [HYDDK550](https://github.com/HYDDK550)（[hydk1124@126.com](mailto:hydk1124@126.com)）

</div>

> [!TIP]
> 🚀 **如果你对我们最新的工作感兴趣**，前沿功能开发与持续更新均在 **`next`** 分支进行——欢迎跳转仓库的开发分支 [**Argus-Neural-Fabric/NPU4FPGA at `next`**](https://github.com/Argus-Neural-Fabric/NPU4FPGA/tree/next) 查看最新进展。

**NPU4FPGA** 是面向 AMD Kria KV260 的 INT8 卷积与目标检测加速器。主机编译器 **ANF-Compiler** 将静态 ONNX 计算图转换为部署包，包含单段连续 **ANF-ISA v1** 指令流、打包权重、DDR 镜像和参考输出。板端运行时 **ANF-Runner** 将部署包载入连续的 DDR4 内存并驱动 PL 加速器，PS 负责数据准备和检测后处理。**当前开发版本为 v1.1.0（next）**。

检测模型默认写回稠密张量。开启检测头筛选后，PL 按 INT8 阈值粗筛并保留候选的全部类别分数，PS 再按置信度精筛、解码并执行 NMS。

> [!IMPORTANT]
> 本仓库仅提供源码，不包含位流、ONNX 模型或预构建部署包。实板运行需要自行使用 Vivado 2023.2 构建位流，并提供兼容的 ONNX 模型。

**快速跳转：** [架构](#架构) · [快速开始](#快速开始) · [ANF-Compiler 用户手册](../compiler/ANF_COMPILER_MANUAL.zh-CN.md) · [支持的算子](#支持的算子) · [仓库结构](#仓库结构) · [验证](#验证) · [开发日志](../dev_logs/DEVELOPMENT.zh-CN.md) · [许可证](#许可证)

## 设计速览

| 设计项 | **v1.1.0（next）** |
| --- | --- |
| 计算阵列 | PP=4 × ICP=16 × OCP=16 WP486 双 INT8 MAC（1,024 MACs/cyc，512 阵列 DSP48E2）+ 64 路尾处理与 8 页 LUT |
| 片上存储 | 1 MiB 双 Bank 4-SubBank TDP ACT URAM + 512 KiB WGT URAM（48 URAM288），512 条环形取指缓存 |
| 数据布局 | NHWC16，4 × 128-bit SubBank TDP；双口 128-bit AXI4（HP0 读 + HP1 写），双 ID 指令与数据读仲裁 |
| 参考时钟 | 300 MHz（`clk_wiz_0` MMCM 倍频，实板 99.999 MHz → 299.997 MHz），理论峰值 614.4 GOPS（仍兼容 250 MHz 零 MMCM 模式） |
| 参考实现 | Vivado 2023.2 · [资源占用](#资源占用) |
| 控制与数据 | AXI4-Lite 控制（含 `0x24–0x34` 四槽硬件指纹 CSR），256-bit ANF-ISA v1，四队列 DAE，AXI 异常排空及超时保护 |

### 历史稠密输出基线 · 不同输入模式的端到端延时（OVERLAP，300 MHz KV260）

KV260 实测频率为 **299.997 MHz**。ResNet-18 计时 10 次，YOLOv5s CrowdHuman 计时 20 次。两者均使用 `raw_nhwc16=True`，输出校验均为 `mismatches=0`。YOLOv5s 仅有零拷贝输入的稠密输出记录，端到端延时不含解码和 NMS。

| 模型 | 输入模式 | 硬件耗时（ms） | 端到端延时（ms） | FPS |
| --- | --- | ---: | ---: | ---: |
| ResNet-18 | FP32 NCHW | 8.166 | 17.478 | 57.21 |
| ResNet-18 | INT8 NHWC16 | 8.165 | 8.762 | 114.12 |
| ResNet-18 | Zero-copy CMA | 8.165 | **8.479** | **117.94** |
| YOLOv5s CrowdHuman | Zero-copy CMA | 42.335 | **43.067** | **23.22** |

## 架构

[系统架构（浅色）](../arch/npu4fpga-architecture-light.svg) · [系统架构（深色）](../arch/npu4fpga-architecture-dark.svg)

<img src="../arch/anf-hardware.svg" alt="KV260 ANF 硬件架构。HP0 为环形取指缓存和 URAM 供数，DAE 调度器向 LD、ST、CONV 和 VEC 四个队列分发指令，HP1 将结果写回 DDR4。" width="100%">

**图例** &nbsp; <img src="../assets/legend-control.svg" alt="" width="40"> 控制流 &nbsp; · &nbsp; <img src="../assets/legend-read.svg" alt="" width="40"> AXI 读入（HP0） &nbsp; · &nbsp; <img src="../assets/legend-write.svg" alt="" width="40"> AXI 写回（HP1） &nbsp; · &nbsp; <img src="../assets/legend-local.svg" alt="" width="40"> 片上数据流

上下两条 DDR4 表示同一片内存。每个 ACT Bank 中的四个小方框代表四个双口子存储体。指令预取和数据加载共享 HP0 读带宽，HP1 将结果写回同一块 DDR4 缓冲区。四像素取数器向两个 16 × 16 物理阵列供数，每个阵列通过双 INT8 MAC 并行处理两个像素。卷积和向量引擎共享 8 页激活 LUT。

- **主机编译器（ANF-Compiler）** — [ANF-Compiler](../compiler/ANF_COMPILER_MANUAL.zh-CN.md)（`compiler/core/` 零依赖 C++17 `anf-cc` 核心 + `compiler/cli/` 纯 Go `anf` 统一 CLI/TUI 前端，*内嵌 Web UI 已在 v1.1.0 移除*）为静态 ONNX 图生成单段 256-bit ANF-ISA v1 指令流并内置全图算子兼容性预检，支持 NHWC16、WP486 双行权重打包（`[-127, +127]`）、首层 Space-to-Depth 折叠、反向 `clear_tail` 裁剪、8 页动态 Belady LUT 换页与预取、等效重缩放融合、Conv/ConvTranspose/Add/Resize/Concat 片上衔接及权重预取。
- **板端运行时（ANF-Runner）** — 将 DDR 镜像装入连续 CMA 内存，核验 `isa`、`min_hw_version` 与布局兼容性，通过 AXI4-Lite 写入指令流偏移和长度并读取结果。`runtime/layout_neon.c` 提供可选 AArch64 NEON/OpenMP FP64 量化与布局转换，同时支持 INT8 NHWC16 和零拷贝 CMA 输入。
- **PL 加速器** — 512 条 256-bit 环形取指缓存向 LD、ST、CONV、VEC 四个深度 16 的队列供指令。**PP=4 × 16 × 16 WP486 双 MAC 脉动阵列**（512 颗 DSP48E2，1,024 INT8 MACs/cyc）搭配 64 路尾处理负责卷积和 GEMM；8 页常驻 256 项激活 LUT、64 字节并行向量引擎及 NHWC16 重排引擎负责激活、池化、逐元素运算、缩放、切分/拼接和 DepthToSpace。
- **调度模式** — `SERIAL` 逐条顺序执行；`OVERLAP` 根据依赖、存储区域和资源冲突检查，允许 DMA、卷积、向量与重排命令并发。AXI 异常触发安全排空或不可恢复超时锁定。
- **存储** — 1 MiB 双 Bank 4-SubBank TDP 激活 URAM（每 Bank 512 KiB，只读 Bank 支持 1 拍 4 像素 stride=2 取数）与 512 KiB 权重 URAM（两个 256 KiB 半区），合计 48 URAM288。ResNet-18 的中间激活驻留片上；较大的检测模型在卷积链内使用 URAM 条带，链间通过 DDR 交换。

<details>
<summary>编译器侧 URAM 地址映射</summary>

| 字节范围 | 大小 | 用途 |
| --- | --- | --- |
| `0x000000–0x07FFFF` | 512 KiB | `ACT_BANK0`：NHWC16 激活值 |
| `0x080000–0x0BFFFF` | 256 KiB | `WGT_PING` 半区（顶端 `0x0BFF00` 固定预留 256 B 激活 LUT 装载槽位） |
| `0x0C0000–0x0FFFFF` | 256 KiB | `WGT_PONG` 半区 |
| `0x100000–0x17FFFF` | 512 KiB | `ACT_BANK1`：第二激活 Bank（`addr[20]=1`） |

</details>

## 快速开始

以下命令均从仓库根目录以 Bash 执行，另有说明除外。

### 1. 构建 FPGA 位流（Vivado 2023.2）

Linux 端需要 Vivado 2023.2 和 `xilinx.com:kv260_som:part0:1.4`。

```bash
source /tools/Xilinx/Vivado/2023.2/settings64.sh
vivado -mode batch -source hw/fpga/kv260/tcl/build_kv260.tcl -tclargs 300 1
```

检查同次构建的时序、资源、DRC 和路由报告，并将导出的 `.bit`、`.hwh` 与 `.hw_manifest.json` 一同复制到板端部署目录。

### 2. 编译 ONNX 模型（ANF-Compiler）

使用原生 **[ANF-Compiler](../compiler/ANF_COMPILER_MANUAL.zh-CN.md)**（`anf` + `anf-cc`，运行期无需 Python/NumPy/ONNX）进行预检与编译，亦可运行 `anf tui` 启动 SSH 交互界面、`anf version` 查看工具链版本或 `anf compat` 分析软件/部署包/硬件兼容性：

```bash
anf inspect --onnx path/to/resnet18.onnx
anf compile --onnx path/to/resnet18.onnx --out models/resnet18 --verify
```

完整构建、独立发布包、交互式 TUI、版本与兼容性校验、全图算子兼容性检查及多语言（`zh-CN`/`en-US`）配置请参阅 [ANF-Compiler 用户使用手册](../compiler/ANF_COMPILER_MANUAL.zh-CN.md)。

检测模型默认启用双 Bank，并可通过 `--sample` 指定标定输入。稠密包的 `min_hw_version` 为 `1.0`，筛选包要求 `1.1.0` 及 `ST_COMPACT`。两者均使用 ANF-ISA v1。

#### 可选示例 · YOLOv5s CrowdHuman

使用单类别、三尺度的原始检测头。自行提供 ONNX 和测试图片，源码仓库不包含模型权重。分类模型跳过这一步。

```bash
anf compile --onnx yolov5s_crowdhuman_best.onnx --out models/crowd --pipeline detection --freq 300 --compact-heads --nms-threshold 0.35 --verify
anf compat --bundle models/crowd --hw-manifest build/kv260/export/anf_npu_dualhp_300mhz.hw_manifest.json
```

筛选包要求硬件声明 `ST_COMPACT`。在 `anf tui` 的参数配置中选择目标检测，开启检测头筛选后可设置一个共用置信度。降低阈值通常会保留更多候选。

### 3. 板端部署与运行（ANF-Runner）

将 `build/kv260/export/` 下的同名位流、HWH 与硬件指纹清单复制到 KV260 的 `hw/`，将 `runtime/` 和模型包按下图放置。板端脚本使用 `/usr/local/share/pynq-venv/bin/python3`，需要 Python 3.10+、PYNQ 和 NumPy。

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
    ├── layout_neon.so    # 可选，在板端编译
    └── models/
        └── resnet18/
```

在板端项目根目录执行校验与基准测试。仅列出已部署的模型名称。文件校验无需加载 FPGA 位流。

```bash
chmod +x runtime/run.sh
./runtime/run.sh --bit hw/anf_npu_dualhp_300mhz.bit resnet18 --check
sudo ./runtime/run.sh --bit hw/anf_npu_dualhp_300mhz.bit resnet18
```

板端若有 GCC/OpenMP，可执行 `gcc -O3 -fPIC -shared -fopenmp runtime/layout_neon.c -o runtime/layout_neon.so -lm` 编译 NEON 布局加速库；库不可用时运行时自动回退至 NumPy。

若要复现检测示例，把 `models/crowd` 复制到板端 `runtime/models/crowd`。在已加载 XRT 和 PYNQ 环境、具备设备访问权限的终端运行以下命令。需要 C++17 编译器和 OpenCV。

```bash
bash runtime/build_postproc.sh
python3 runtime/detection.py --bit hw/anf_npu_dualhp_300mhz.bit --model runtime/models/crowd --image crowd.jpg --no-preview --no-save
```

### 资源占用

下表记录检测头格式调整前的 KV260 双 HP 整机资源占用，使用 Vivado 2023.2 构建，工作频率为 300 MHz。

| 资源 | 已用 | 可用总量 | 占用率 |
| --- | ---: | ---: | ---: |
| CLB LUT | 63,003 | 117,120 | 53.79% |
| CLB FF | 70,563 | 234,240 | 30.12% |
| BRAM (36 Kb) | 52 | 144 | 36.11% |
| URAM288 | 48 | 64 | 75.00% |
| DSP48E2 | 668 | 1,248 | 53.53% |

## 支持的算子

### 检测路径（`--pipeline detection`）

[ANF-Compiler](../compiler/ANF_COMPILER_MANUAL.zh-CN.md#7-支持算子全图兼容性预检与改图指南) 在 `anf inspect` 与 `anf compile` 阶段均执行**全图算子兼容性预检**（一次性列出全部不支持节点、原因及修改建议，绝不静默跳过）。接收静态单输入 NCHW 图，要求 batch = 1。

| 算子或模式 | 适用条件 |
| --- | --- |
| `Conv` | 常量权重，`group=1`，无空洞卷积，显式填充或 `VALID`。卷积输出宽度不超过 1024。 |
| `ConvTranspose` | 单组、无空洞卷积。正方形卷积核的边长与步幅相等，步幅取 `{1, 2, 4}`。无填充、无 `output_padding`，且不指定 `output_shape`。放大时输出通道数必须是 16 的倍数。 |
| `BatchNormalization` | 推理模式；参数折叠到前面的卷积或转置卷积。 |
| `Relu`、`Sigmoid`、`HardSwish`、`LeakyRelu`、`SiLU` | 融合到卷积路径。也能识别 `x * Sigmoid(x)` 形式的 SiLU。 |
| `Add` | 两个输入形状相同，用于残差连接；不支持广播。 |
| `MaxPool` | 单输出，向下取整模式，无空洞卷积，显式填充或 `VALID`。 |
| `Resize` | 整数倍最近邻上采样，坐标模式 `asymmetric`，最近邻取整模式 `floor`。 |
| `Split`、`Concat` | 沿通道轴切分或拼接，按 16 通道对齐。拼接输入的高宽必须一致。 |
| `Constant` | 编译期读取，不在硬件中执行。 |

[向量引擎](../../hw/rtl/postproc/nhwc_vec_engine.sv) 与 [重排引擎](../../hw/rtl/postproc/nhwc_repack.sv) 还实现逐元素乘、减、最小、最大、平均池化、切片及 DepthToSpace 指令。检测编译器可在特定模式中使用这些指令。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`hw/rtl/`](../rtl/README.zh-CN.md) | 板卡无关的可综合 SystemVerilog RTL（`anf_npu_top`：ANF-ISA v1、环形取指、四队列 DAE、PP4×16×16 WP486 阵列、64 路尾处理、48-URAM 4-SubBank TDP） |
| [`hw/fpga/kv260/`](../../hw/fpga/kv260) | KV260 Vivado 2023.2 工程与位流 Tcl、Verilog 封装、OOC/时序检查 Tcl |
| [`verif/`](../verif/README.zh-CN.md) | 独立运行的 Vivado 2023.2 XSim UVM 1.2 周期解耦验证平台与 C++17 VM 黄金包生成器 |
| [`compiler/`](../../compiler) | **[ANF-Compiler](../compiler/ANF_COMPILER_MANUAL.zh-CN.md)**（`core/` C++17 `anf-cc` 核心 + `cli/` 纯 Go `anf` 统一 CLI/TUI 与双语词典；Web UI 已在 v1.1.0 移除） |
| [`runtime/`](../../runtime) | **ANF-Runner**：PYNQ 运行时、可选 AArch64 NEON 布局库、`run.sh` 与 `bench.py` |
| [`compat.json`](../../compat.json) | 发布版本、ABI/ISA 兼容范围与硬件能力位的单一真源 |
| [`scripts/check_compat.py`](../../scripts/check_compat.py) | 防漂移校验脚本，核对 `compat.json`、RTL、Tcl 与运行时的一致性 |
| [`scripts/package_compiler.py`](../../scripts/package_compiler.py) | 共用的三平台编译器打包与 SHA-256 生成校验脚本 |
| [`.github/workflows/`](../../.github/workflows) | GitHub Actions CI 与基于标签的三平台编译器自动发包工作流 |
| [`docs/overview/`](.) | 中文仓库首页 README |
| [`docs/compatibility/`](../compatibility/VERSIONING_AND_COMPATIBILITY.zh-CN.md) | 中英文版版本兼容性与硬件指纹规范 |
| [`docs/ci/`](../ci/GITHUB_ACTIONS.zh-CN.md) | 中英文版 GitHub Actions CI 与自动发包说明 |
| [`docs/arch/`](../arch) | 硬件与系统架构图及 SVG 源文件 |
| [`docs/rtl/`](../rtl) | 中文版 RTL 架构指南 |
| [`docs/verif/`](../verif) | 中文版 UVM 1.2 验证套件指南 |
| [`docs/compiler/`](../compiler) | 中文版编译器 README 与中英文 `ANF_COMPILER_MANUAL` 用户使用手册 |
| [`docs/dev_logs/`](../dev_logs) | 中英文孪生开发日志（从 `v1.0.0` 起） |
| [`docs/assets/`](../assets) | 横幅、图例与徽章 |

## 验证

以下实现、仿真和实板结果来自检测头格式调整前的构建。当前 RTL 尚需重新执行 Vivado 实现、XSim 回归及实板验证。

| 层级 | 覆盖内容 |
| --- | --- |
| Vivado 实现 | 143,504 条网络全部布通，DRC 错误和严重警告均为 0 |
| XSim UVM 1.2 | 内置 24 项通过，另有 5 个合成检测头 × 2 种调度通过 |
| KV260 实板 | YOLOv5s CrowdHuman 1 张图片。稠密和筛选路径的最终框在容差内一致 |
| 本地软件检查 | CTest、Go 测试、版本契约同步检查、运行时兼容性与后处理测试 |

单张图片的结果无法代表完整数据集的精度。详见[KV260 验证记录](../verif/README.zh-CN.md#kv260)。

## 许可证

本项目采用 [Apache License 2.0](../../LICENSE) 开源许可。署名与第三方依赖许可证全文详见 [NOTICE](../../NOTICE) 与 [THIRD_PARTY_NOTICES](../../THIRD_PARTY_NOTICES)。

<div align="center">
<sub><a href="../../README.md">English</a> · 简体中文</sub>
</div>
