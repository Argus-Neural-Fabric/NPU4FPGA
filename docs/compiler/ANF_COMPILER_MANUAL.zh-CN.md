# ANF-Compiler 用户使用手册（ANF-ISA v1）

[English](ANF_COMPILER_MANUAL.md) · **简体中文** · [返回仓库 README](../overview/README.zh-CN.md) · [编译器开发说明](README.zh-CN.md) · [开发者架构指南](ANF_COMPILER_ARCHITECTURE.zh-CN.md)

**ANF-Compiler** 是面向 AMD Kria KV260（`ANF-ISA v1`）NPU 加速器的原生主机编译器工具链。它将静态 ONNX 模型编译为逐字节兼容的 ANF 部署包（`manifest.json`、`program.bin`、`ddr_image.bin`、`golden*`），**运行期无需安装 Python、NumPy 或 ONNX 环境**。

---

## 1. 概述与架构

ANF-Compiler 采用解耦的 **无 CGO 双进程架构**：

| 组件 | 可执行文件 | 语言与依赖 | 核心职责 |
| --- | --- | --- | --- |
| **编译器核心** | `anf-cc` / `anf-cc.exe` | C++17（零第三方库） | ONNX Protobuf 线协议解析、静态形状推导、全图算子兼容性预检、匹配 NumPy 的 IEEE-754 偶舍入（`rint_even`）对称量化、WP486 `[-127, +127]` 权重打包、算子与条带融合、48-URAM 双 Bank 分配、ANF-ISA v1 调度、算力/DDR/URAM/4-Queue DAE 延时分析，以及内置虚拟机校验 |
| **统一前端** | `anf` / `anf.exe` | 纯 Go（`CGO_ENABLED=0`） | 单文件同时提供脚本化 **CLI**、适配 SSH 的交互式 **TUI**，并内置解耦 JSON 多语言词典（`zh-CN`、`en-US`，支持 `--locales-dir` 外部覆盖扩展） |

前端通过 `anf-cc targets --json` 动态获取硬件目标、片上存储 Bank、支持算子和可调参数 Schema，并通过通用 `--param <id>=<value>` 透传编译选项（版本化 JSON/NDJSON 协议）。后续演进硬件版本或新增参数时，无需修改 Go 前端代码。

---

## 2. 安装与源码构建

### 2.1 使用独立发布压缩包

支持以下三个平台的独立免安装压缩包（源码仓库本身保持 pure source-only）：

| 平台 | 压缩包文件名 | 运行环境要求 |
| --- | --- | --- |
| Windows 10/11 `x86_64` | `anf-compiler-v1.1.0-windows-amd64.zip` | 无（`-static` 静态链接，零外部 DLL 依赖） |
| Linux `x86_64` | `anf-compiler-v1.1.0-linux-amd64.tar.gz` | `glibc >= 2.17`（已于 CentOS 7.9 实测，兼容主流发行版） |
| Linux `aarch64` | `anf-compiler-v1.1.0-linux-arm64.tar.gz` | 仅依赖 `libm`/`libc`（可直接在 KV260 Ubuntu 22.04 原生运行） |

校验完整性并解压：

```bash
# 对照 SHA256SUMS.txt 校验压缩包哈希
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

压缩包目录结构（由 `scripts/package_compiler.py` 打包）：
- `anf` / `anf.exe` — 统一 CLI / TUI 前端
- `anf-cc` / `anf-cc.exe` — 原生 C++17 编译器核心（按 `--core-bin` → `ANF_CORE_BIN` → 同目录 → `../core/build/` → `PATH` 顺序自动查找）
- `en-US.json`、`zh-CN.json` — 外部多语言词典（二进制内已通过 `go:embed` 内嵌一份）
- `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES` — Apache-2.0 许可与声明文件
- `compat.json` — 版本与兼容性单一真源契约文件

### 2.2 从源码构建

**环境要求：**
- 支持 C++17 的编译器（GCC ≥ 8、Clang ≥ 7、MSVC 或 MinGW-w64）；Linux 上 CMake 3.16+ 为可选依赖。
- Go 1.22+（`CGO_ENABLED=0`）。

```bash
# Linux 构建（自动识别 GCC >= 8 / /opt/rh/devtoolset-{11,10,9,8} / Clang >= 7；
# 若系统无 CMake >= 3.16，如 CentOS 7，将自动回退为直接 g++ 编译）
bash compiler/core/scripts/build.sh

# 交叉编译三平台 Go 前端（linux-amd64 / linux-arm64 / windows-amd64）
bash compiler/cli/scripts/build.sh
```

```powershell
# Windows 构建（PATH 中需有 MSYS2 UCRT64 / MinGW / Clang / MSVC；MinGW 下默认 -static）
powershell -File compiler/core/scripts/build.ps1

# 交叉编译三平台 Go 前端（windows-amd64 / linux-amd64 / linux-arm64）
powershell -File compiler/cli/scripts/build.ps1
```

> **CentOS 7（`glibc 2.17`）提示：** `build.sh` 会自动将 `/opt/rh/devtoolset-*` 前置到 `PATH` 并探测 `-static-libstdc++` 支持。若系统尚未安装 `devtoolset-11-gcc-c++`，请先安装后再执行构建脚本。

---

## 3. 五分钟快速上手

1. **解析 ONNX 模型并执行全图算子兼容性体检：**

   ```bash
   anf inspect --onnx resnet18.onnx
   ```

   确认输出中包含 `"compatible": true` 与 `"unsupported_count": 0`。若发现不兼容节点，请根据返回的 `hint_key` 及本文第 7 节的改图建议调整后再编译。

2. **编译生成 ANF 部署包，并使用内置虚拟机校验物理输出：**

   ```bash
   # ResNet-18
   anf compile --onnx resnet18.onnx --pipeline classification --out ./models/resnet18 --verify

   # YOLOv5s CrowdHuman
   anf compile --onnx yolov5s_crowdhuman_best.onnx --pipeline detection --sample input_nchw.npy --out ./models/yolov5s_crowdhuman --verify
   ```

3. **拷贝部署包至 KV260 并在 300 MHz 硬件上验收：**

   ```bash
   # 在 KV260 板端执行
   ./runtime/run.sh --check --bit hw/anf_npu_dualhp_300mhz.bit models/resnet18 models/yolov5s_crowdhuman
   sudo ./runtime/run.sh --bit hw/anf_npu_dualhp_300mhz.bit models/resnet18 models/yolov5s_crowdhuman --iters 30
   ```

---

## 4. 命令行参考（CLI）

### 4.1 通用全局选项

全局选项可放在子命令**之前或之后**（例如 `anf --lang zh-CN targets` 与 `anf targets --lang zh-CN` 均有效）：

| 参数 | 说明 |
| --- | --- |
| `--lang <code>` | 界面语言代码（`zh-CN`、`en-US` 或外部词典文件名） |
| `--locales-dir <dir>` | 外部 JSON 多语言词典目录，用于覆盖或新增语言 |
| `--core-bin <path>` | 显式指定 `anf-cc` / `anf-cc.exe` 可执行文件路径 |
| `--project <path>` | 在 `anf tui` 启动时直接打开工程目录、`anf_compiler.proj.json` 或 `.anfc.zip` |
| `--ascii` | TUI 边框与图表使用纯 ASCII 回退模式 |
| `-h`、`--help` | 输出当前语言的帮助说明 |

### 4.2 前端子命令（`anf`）

| 子命令 | 用法与说明 |
| --- | --- |
| `tui` *（默认）* | 启动交互式 SSH 终端工作台（`anf` 或 `anf tui --onnx m.onnx --out ./out`） |
| `version` | 打印前端（`anf`）、核心（`anf-cc`）、协议与硬件 ABI 兼容版本（支持 `--version` / `-v`） |
| `compat` | 分析前端、核心、可选 `--bundle` 与 `--hw-manifest` 的兼容性及建议（支持 `--ignore-compat`、`--json`） |
| `targets` | 输出硬件后端、存储 Bank、支持算子与参数 Schema JSON |
| `inspect` | 解析 ONNX 图结构，输出形状、Opset、参数量、推荐流水线与全图 `compatibility` 体检报告 |
| `quantize` | 执行多样本 PTQ 校准、QDQ 导入、CLE/偏差校正/敏感度扫描，产出 `quant_profile.json`、`quant_report.{json,md,html}` 与可选 `--dump-outputs` `.npz` |
| `compile` | 执行编译前全图体检、编译 ONNX（或消费冻结 `--quant-profile`）生成 ANF 部署包、输出分析报告并可选执行 VM 校验 |
| `analyze` | 分析已有部署包的 MACs、DDR 读写流量、URAM/LUT 峰值与 4-Queue DAE 延时 |
| `verify` | 在内置 ANF-ISA v1 虚拟机上逐字节核对物理 NHWC16 输出与 `golden*` |

### 4.3A `anf quantize` 参数与两阶段量化校准工作流

通过先运行 `anf quantize` 审阅 `quant_report.{json,md,html}`（或在 `anf tui` 第 3 步**量化校准**中交互调优），再向 `anf compile` 传入 `--quant-profile`，将量化校准与硬件调度解耦：

```bash
# 1. 直接基于真实 JPG/PNG 图片目录校准 YOLOv5s，启用 Percentile + Bias Correction + 敏感度扫描
anf quantize --onnx yolov5s_det_640.onnx --calib ./calib_imgs --preset yolo --max-samples 16 \
  --method percentile --percentile 99.99 --bias-correction --sensitivity --out ./q_yolo

# 2. 对敏感层做逐层策略覆写，并与上一轮报告做 Diff 对比，同时导出反量化浮点预测供外部 mAP 脚本评测
anf quantize --onnx yolov5s_det_640.onnx --calib ./calib_imgs --preset yolo --max-samples 16 \
  --method percentile --layer-override "*head*:method=minmax,bias_correction=on" \
  --compare ./q_yolo/quant_report.json --dump-outputs ./q_yolo_v2/eval_out.npz --out ./q_yolo_v2

# 3. 复用冻结的 quant_profile.json 执行确定性编译并通过内置虚拟机校验
anf compile --onnx yolov5s_det_640.onnx --quant-profile ./q_yolo_v2/quant_profile.json \
  --calib ./calib_imgs --preset yolo --max-samples 1 --out ./bundle_yolo --verify
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--calib <path>` | *（合成样本）* | `.npy`（单样本或 `[N,C,H,W]` 批次）、`.npz`、`.npy` 目录、`.txt`/`.json` 清单或 JPG/PNG 图片目录 |
| `--preset <name>` | `auto` | 纯 Go 图像预处理预设：`auto`（检测选 `yolo` / 分类选 `imagenet`）、`yolo`、`imagenet`、`raw-01`、`custom` |
| `--method <m>` | `minmax` | 激活范围校准算法：`minmax` \| `percentile` \| `entropy`（KL 散度）\| `mse` |
| `--percentile <p>` | `99.99` | `--method percentile` 时使用的截断百分位，范围 `(50, 100]` |
| `--weight-method <wm>` | `per_channel_minmax` | 遵循 WP486 `[-127,+127]` 的逐通道权重求解器：`per_channel_minmax` \| `per_channel_mse` |
| `--max-samples <n>` | `0` | 最大校准样本数（`0` 表示全部） |
| `--hist-bins <n>` | `2048` | PTQ 求解器直方图分桶数 |
| `--layer-override <spec>` | *（无）* | 可重复逐层策略覆写 `pattern:key=val,...`（支持 `*` 通配与 `op:Conv`/`op:Add`） |
| `--profile <file>` | *（无）* | 可选冻结的 `quant_profile.json` 输入（别名：`--quant-profile`） |
| `--bias-correction` | `false` | 将校准集 FP32 与 INT8 逐通道均值偏移直接补偿至 `INT32` 偏置 |
| `--cle` | `false` | 对连续尺度等变卷积执行跨层权重均衡（CLE） |
| `--sensitivity` | `false` | 执行逐层隔离敏感度扫描并输出 Top-K 调优建议 |
| `--dump-outputs <npz>` | *（无）* | 导出反量化与 FP32 参考输出 `.npz`，便于外部脚本评估 Top-1 / mAP |
| `--compare <report.json>` | *（无）* | 与基线 `quant_report.json` 输出全局与逐层 ΔSQNR / ΔCosine / ΔRisk 对比 |
| `--cache-dir <dir>` | *（自动）* | 持久化两级增量量化缓存目录 |
| `--no-cache` | `false` | 跳过缓存读取，强制全量重算 |
| `--threads <n>` | `0` | CPU 并行线程数（`0` = 自动 `min(16, max(1, cores - 2))` 预留系统余量，`1..32` 显式指定；亦可设 `ANF_THREADS`） |
| `--no-ooc` | `false` | 关闭敏感度扫描、多样本校准与求解器的 OOC 多核并行（亦可设 `ANF_OOC=0`） |
| `--ooc-mem-mb <mb>` | `0` | OOC 内存预算上限 MB（`0` = 默认 `512` MB，`64..8192`；亦可设 `ANF_OOC_MEM_MB`）。OOC 实际并发度同时受内存预算与样本/层数约束 |
| `--html <file>` | *（自动）* | 显式指定离线 HTML 报告输出路径（默认 `<out>/quant_report.html`） |
| `--no-html` | `false` | 跳过生成单文件离线 SVG `quant_report.html`（纯静态文件，不启动任何 Web 服务） |
| `--json` | `false` | 输出结构化 JSON |

> **外部对称 QAT / QDQ ONNX 导入：** 原生支持导入 PyTorch QAT 或 ONNX Runtime 导出的 `QuantizeLinear`/`DequantizeLinear` 节点（须满足 `ANF-ISA v1` 对称约束 `zero_point == 0`）；若存在非零 `zero_point`，预检阶段会给出带节点定位的 `ANF_E_QDQ_ASYMMETRIC` 报错与重导出建议。

### 4.3 `anf compile` 参数详解

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--onnx <path>` | *（必填）* | 输入静态 ONNX 模型路径（batch = 1，NCHW） |
| `--out <dir>` | *（必填）* | 输出 ANF 部署包目录 |
| `--target <id>` | `kv260` | 目标硬件后端 ID |
| `--pipeline <mode>` | `auto` | `auto` \| `classification` \| `detection` |
| `--compact-heads` | `false` | 对支持的检测头开启写回筛选 |
| `--nms-threshold <p>` | `0.10` | NMS 前各类别共用置信度，0 < p < 1。需要同时开启 `--compact-heads` |
| `--sample <path>` | *（合成样本）* | 可选 `float32` NCHW `.npy`/`.npz`/目录/清单或图片目录校准输入（别名：`--calib`） |
| `--quant-profile <file>` | *（无）* | 复用 `anf quantize` 产出的冻结 `quant_profile.json`（别名：`--profile`） |
| `--preset <name>` | `auto` | 图片预处理预设（`--calib-preset`） |
| `--method <m>` | `minmax` | 激活校准算法（`--quant-method`） |
| `--percentile <p>` | `99.99` | 截断百分位阈值（`--quant-percentile`） |
| `--weight-method <wm>` | `per_channel_minmax` | 权重量化算法（`--quant-weight-method`） |
| `--max-samples <n>` | `0` | 最大校准样本数（`--calib-max-samples`） |
| `--layer-override <spec>` | *（无）* | 可重复逐层量化覆写 |
| `--bias-correction` | `false` | 启用逐通道偏差校正 |
| `--cle` | `false` | 启用跨层权重均衡（CLE） |
| `--threads <n>` | `0` | CPU 工作线程数（`0` = 自动，`1..32`；环境变量 `ANF_THREADS`） |
| `--no-ooc` | `false` | 关闭 OOC 多核并行（环境变量 `ANF_OOC=0`） |
| `--ooc-mem-mb <mb>` | `0` | OOC 内存预算上限 MB（`0` = `512`，`64..8192`；环境变量 `ANF_OOC_MEM_MB`） |
| `--freq <MHz>` | `250.0` | 用于延时评估的目标 PL 时钟频率 |
| `--single-bank` | `false` | 禁用 `ACT_BANK1`（仅使用单个激活 Bank） |
| `--no-strip-fuse` | `false` | 关闭连续 Conv/ConvTranspose Strip 条带融合 |
| `--no-concat-fuse` | `false` | 关闭检测头 Concat + 1×1 融合 |
| `--no-wgt-cache` | `false` | 关闭权重 Ping/Pong 驻留与跨层预取 |
| `--no-clear-tail` | `false` | 关闭反向 `clear_tail` 尾部清零裁剪 |
| `--no-quant-fusion` | `false` | 关闭等价重缩放 LUT 融合（M2） |
| `--no-onchip-chain` | `false` | 关闭 `Add`/`Resize`/`Concat` 片上衔接（M4） |
| `--lut-prefetch <mode>` | `off` | 动态 LUT 预取模式：`off` \| `k1` \| `k2` \| `auto`（6 候选联合搜索） |
| `--param <k>=<v>` | *（无）* | 可重复通用 Schema 参数，按后端 Schema 校验 |
| `--ignore-compat` | `false` | 强制忽略兼容性门禁（跨 Major/Minor/未知 `--param`）并打印醒目告警 |
| `--max-halo-overhead <f>` | `0.18` | 条带融合允许的最大 Halo MAC 重算比例（`0.0–1.0`） |
| `--verify` | `false` | 编译完成后立即运行内置 ANF-ISA 虚拟机校验 |

### 4.4 直接调用底层核心（`anf-cc`）

自动化脚本可直接调用 `anf-cc` 并启用 `--json-events`（输出 NDJSON 流式进度/结果/错误事件）、可重复的 `--param <id>=<value>` 以及 `disassemble`：

```bash
anf-cc targets --json
anf-cc compile --onnx model.onnx --out ./out --param pipeline=auto --param verify=true --json-events
anf-cc disassemble --program ./out/program.bin --json
```

### 4.5 退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 执行成功（若指定 `--verify`，则代表校验 0 不匹配） |
| `1` | 解析、编译或参数错误（包括附带结构化 `issues` 数组的 `ANF_E_UNSUPPORTED_OP`） |
| `2` | 命令行标志语法错误，或 VM 校验发现物理输出不匹配 |

---

## 5. 交互式 SSH 终端界面（`anf tui`）

直接在本机终端或 SSH 会话中启动：

```bash
anf tui --onnx model.onnx --out ./bundle_out
```

- **全视口工作台框架：**
  - **顶栏下拉菜单（`F` / `E` / `V` / `T` / `S` / `H` + 上下文强调色菜单）：** 大写菜单支持连按两次关闭及 `←`/`→` 横滑切换。**编辑**汇总当前页全部操作；**视图**专注窗口与窗格布局；**设置**集中管理主题、语言、鼠标、ASCII、自动保存工程、**CPU 并行与 OOC（`n`）** 独立选择器弹窗以及工作区/全局 `.anf/compiler_cfg.json` 配置；上下文菜单（如量化页的 **`量化工具(X)`**）仅在对应页面亮起。
  - **持久配置与工程化工作流：** 支持分层 JSONC 持久偏好（`~/.anf/compiler_cfg.json` 与 `./.anf/compiler_cfg.json`，`null` 表示继承默认）。工程（`anf_compiler.proj.json` / `.anfc.zip`）将产物隔离在 `quant_out/`、`bundle_out/` 与 `.anf_quant_cache/` 下，提供软/硬/取消三选一新建覆写与 `.anfc.zip` 撞名保护、**文件 → 另存为工程（`a`）**（轻量复制清单 + `quant_out/` + `.history/`）、兼容警告迁移（**另存为新工程并打开** vs 只读 `(RAM)` 内存打开，拦截向原工程目录的量化/编译写入、屏蔽自动保存并将 `Ctrl+S` 引导至另存为）、`.history/` 滚动历史快照 Diff、`Ctrl+S` 快存与 `[工程名* Ctrl+S]` 脏标记、默认关闭的自动保存、`inspected_sha256` 前置检查门禁，以及量化策略单步 A↔B 撤回/重做（`u`）。
  - **一致的输入交互：** 所有文本/数值输入框均配备内容感知的 `(Enter 确认)` 提示（窄列长路径优先保留文件名尾部）；在同一表单/弹窗内未按 `Enter` 直接点击其他行或确认/应用/创建/导出/完成按钮时自动提交缓冲（`Esc` 或点外部取消）。
  - **可复用插件化壳层（`pkg/workbench`）：** 基于解耦的 `PagePlugin` 契约、`EventBus`、`SplitTree` 自适应磁贴布局（鼠标拖分割线/双击复原、`[` `]` / `Alt+方向键`、`z` 最大化窗格）、临时目录原子提交与可取消子进程上下文，供 ANF SDK 后续工具复用。
  - **一站式帮助与命令面板（`?` / `Ctrl+P`）：** 由 `ActionSpec` 单一真源自动生成，支持实时关键词搜索并按 `Enter` 直接执行。
  - **左侧流程导航（`1`–`6`）：** 按典型开发流程排列，并实时显示状态徽章（`○` 未开始 / `◐` 运行中 / `✓` 通过 / `!` 警告 / `✗` 失败）。选定的 ONNX、`quant_profile.json` 与部署包目录自动向下游步骤传递。
  - **底部可折叠日志抽屉（`L`）：** 在 `隐藏 (OFF)` → `折叠 (1L)` → `停靠 (7L)` → `展开 (MAX)` 间循环。任务启动自动弹出停靠窗口，正常完成后自动收起为 1 行摘要，出错时保持展开便于排查。
  - **内置文件/目录选择器：** 浮层目录浏览、目标扩展名高亮、`Tab` 补全与直接输入路径；在目录选择模式下，`Space` 选择光标高亮的子文件夹，`.` 选择当前已进入目录。
- **六个流程页面：**
  1. **首页**：唯一居中展示 `ANF / Compiler` ASCII 横幅的页面，下方展示**快速开始**（最近文件与当前工作区）与**环境与兼容性**摘要卡。
  2. **模型检查**：展示 ONNX 元信息、输入输出形状、算子分布条图与全图兼容性预检及改图建议。
  3. **量化校准**：顶部摘要指标条、可排序/过滤/搜索的逐层诊断表（`Enter` 弹出单层覆写、`o` 弹出校准选项、`c` 选校准集、`d` 打开 `.history/` Diff 基线选择器、`u` 单步 A↔B 撤回/重做、`e` 报告另存为、`t` 自定义风险分级阈值），右侧可隐藏的详情卡与按 `g` 切换的 Braille/ASCII SQNR 曲线及 FP32/INT8 双分布直方图（`对数/差分/线性`）。
  4. **编译部署**：合并输入输出绑定（ONNX、`quant_profile.json`、校准样本、部署包目录、编译后自动校验开关）与可滚动的 Schema 驱动目标参数列表。
  5. **性能分析**：展示时延/吞吐/DDR 指标条、URAM/WGT/LUT 水位条、队列完成周期与可排序算子指令分布。
  6. **仿真校验**：醒目的虚拟机校验 `PASS`/`FAIL` 状态条、指令数与校验字节数，以及逐输出张量不匹配明细表。

### 检测模式与阈值

自动模式根据 ONNX 解析结果选择模型模式，也可手动选择目标检测。分类模式隐藏检测专用选项，编译时不会传入这些参数。开启“检测头筛选”后可设置“NMS 置信度阈值”。以下命令适用于受支持的 CrowdHuman 导出布局。

```bash
anf compile --onnx yolov5s_crowdhuman_best.onnx --pipeline detection --compact-heads --nms-threshold 0.35 --freq 300 --out models/crowd --verify
```

编译器按每个检测头的量化比例分别换算同一概率。可在 `manifest.json` 中核对 `compact.confidence`。如果仍输出稠密张量，检查 `compact_fallback`。DDR 按全部命中预留，降低阈值通常会增加实际写回量。

在板端执行 `bash runtime/build_postproc.sh` 构建解码库。CrowdHuman 示例 `runtime/detection.py` 默认读取筛选包的置信度，稠密包默认使用 0.35。`--conf` 覆盖本次运行的置信度，`--iou` 独立控制重叠抑制，默认 0.45。自定义解码时，在推理前调用 `runner.set_compact_thresholds(p)` 并向 PS 解码器传入相同概率。调用 `runner.set_compact_thresholds()` 恢复编译值。详见[KV260 验收记录](../verif/README.zh-CN.md#kv260)。

### 快捷键一览

| 按键 | 功能 |
| --- | --- |
| `F` / `E` / `V` / `T` / `S` / `H` / `X` | 打开文件 / 编辑 / 视图 / 目标 / 设置 / 帮助 / 上下文量化工具菜单（大写，严格区分大小写） |
| `1`–`6` | 切换左侧流程导航（`首页` .. `仿真校验`） |
| `L` | 循环切换底部日志抽屉（`OFF` / `1L` / `7L` / `MAX`） |
| `Tab` / `Shift+Tab` | 在当前页的焦点窗格间切换 |
| `↑` / `↓`（`k` / `j`） | 移动光标或滚动 |
| `Enter` / `Space` | 打开弹窗、切换布尔开关、循环枚举或确认目录/文件 |
| `Esc` | 关闭下拉菜单、弹窗或行内编辑 |
| `p` / `b` / `c` / `q` | 打开路径选择器（ONNX / 部署包 / 校准集 / 量化档案） |
| `r` / `o` / `s` / `f` / `/` / `g` / `d` / `e` | 页内操作键（行内直接高亮） |
| `t` | 打开风险分级阈值弹窗（量化校准页） |
| `n` | 打开 CPU 并行与 OOC 设置弹窗 |
| `z` | 最大化 / 还原当前焦点窗格 |
| `[` / `]` | 缩小 / 放大当前分栏分割比例 |
| `Ctrl+P` | 打开命令面板 |
| `?` | 打开快捷键说明弹窗 |
| `Ctrl+S` | 快捷保存当前工程（`anf_compiler.proj.json`） |
| `u` | 最近一次量化策略改动的单步 A↔B 撤回/重做 |
| `Q` / `Ctrl+C` | 退出工作台 |

---

## 6. Web UI 移除说明（`v1.1.0`）

> [!IMPORTANT]
> 内嵌 Web UI（`anf web`）已在 **NPU4FPGA v1.1.0 移除**（`BREAKING CHANGE`）。交互界面现统一聚焦于面向 SSH 的终端工作台（`anf tui`），在**首页（1）**展示前端/核心/协议/硬件 ABI 兼容摘要，并通过**目标（`T`）→ `c`** 打开手动部署包与 `.hw_manifest.json` 兼容性诊断弹窗。运行 `anf web` 会打印迁移提示并以退出码 `2` 退出。

---

## 7. 支持算子、全图兼容性预检与改图指南

### 7.1 全图预检策略

`anf inspect` 与 `anf compile` 均会在进入量化之前扫描**全图所有节点**：
- **绝不静默跳过**任何不支持的算子或非法属性。
- 一次性汇总**全部**问题节点，结构化输出 `node_index`、`node_name`、`op_type`、`reason_key`、`hint_key` 与 `detail`。
- `compile` 阶段若检测到任意不兼容节点，将在 `[5%]` 立即以 `ANF_E_UNSUPPORTED_OP` 阻断编译。

### 7.2 支持算子矩阵（`kv260`）

| 算子 | 分类流水线 | 检测流水线 | 硬件 / 属性约束 |
| --- | :---: | :---: | --- |
| `Conv` | 支持 | 支持 | 常量权重、`group=1`、`dilations=[1,1]`、显式填充或 `VALID`、输出宽度 ≤ 1024 |
| `ConvTranspose` | — | 支持 | `group=1`、`dilations=[1,1]`、方核且核长 == 步幅（`1`/`2`/`4`）、无填充、放大时 `Cout % 16 == 0` |
| `BatchNormalization` | 支持 | 支持 | 推理模式，编译期折叠进前置 `Conv`/`ConvTranspose` |
| `Relu`、`Sigmoid`、`HardSwish`、`LeakyRelu`、`SiLU` | 支持 | 支持 | 融合进卷积通路 / 8 页常驻激活 LUT |
| `Mul` *（仅 SiLU 融合）* | — | 支持 | 仅当严格匹配 `Sigmoid(x) * x` 模式时允许 |
| `Add` | 支持 | 支持 | 双输入同形状，不支持广播 |
| `MaxPool` | 支持 | 支持 | 单输出、floor 模式、`dilations=[1,1]` |
| `AveragePool`、`GlobalAveragePool` | 支持 | — | 分类头部池化 |
| `Flatten`、`Reshape`、`Gemm` | 支持 | — | 分类头部展平与全连接映射 |
| `Resize` | — | 支持 | 仅整数倍最近邻上采样（`mode='nearest'`、`asymmetric`、`floor`） |
| `Split`、`Concat` | — | 支持 | 通道轴切分/拼接，16 通道对齐，输入高宽一致 |
| `QuantizeLinear`、`DequantizeLinear` | 支持 | 支持 | 仅支持对称 QAT/QDQ 导入（`zero_point == 0`） |
| `Constant` | 支持 | 支持 | 编译期读取，不在 PL 侧执行 |

### 7.3 常见不兼容算子与修改建议

| 报错算子 / 约束 | 原因 | 推荐修改方式 |
| --- | --- | --- |
| `Softmax` / `LogSoftmax` | PL 侧未实现 | 将末端 Softmax 移至 PS/CPU 后处理，仅导出前置 Logits |
| `Gelu` / `QuickGelu` / `Mish` / `Elu` / `Selu` / `Tanh` / `Softplus` / `Clip` | 激活函数未支持 | 替换为硬件原生支持的 `Relu`、`Sigmoid`、`SiLU`、`HardSwish` 或 `LeakyRelu` |
| `LayerNormalization` / `GroupNormalization` / `InstanceNormalization` | 归一化算子未支持 | 导出前替换为 `BatchNormalization` 以便折叠进卷积权重 |
| `MatMul` | 独立矩阵乘未支持 | 改写为 `Gemm`（分类流水线）或 `1×1 Conv` |
| `Transpose` / `Squeeze` / `Unsqueeze` / `Slice` / `Gather` | 布局变换未支持 | 简化多余维度变换；`Reshape`/`Flatten` 仅在分类头部支持 |
| `Sub` / `Div` / `Pow` / `ReduceMean` / `ReduceSum` | 逐元素/归约未支持 | 将常量缩放折叠进 Conv/BN 或移至 PS 侧执行 |
| 独立 `Mul` | 仅融合 `Sigmoid(x)*x` | 确认是否匹配 SiLU 模式，否则将常量缩放折叠进 Conv/BN |
| `Conv` / `ConvTranspose`（`group != 1`） | 不支持分组/深度可分离卷积 | 导出前改为标准 `group=1` 卷积 |
| `Conv` / `ConvTranspose`（`dilations != [1,1]`） | 不支持空洞卷积 | 改用 `dilations=[1,1]` 标准卷积 |
| `Resize`（`mode != 'nearest'`） | 不支持双线性等插值 | 重新导出为 `mode='nearest'` |
| `ANF_E_QDQ_ASYMMETRIC`（`zero_point != 0`） | 不支持非对称 QDQ | 重新导出为 `zero_point == 0` 的对称 QAT/QDQ |
| 流水线不匹配 | 算子仅属于另一条流水线 | 将 `--pipeline` 切换为 `detection`、`classification` 或 `auto` |

---

## 8. 多语言（`i18n`）配置与社区翻译

Go 前端无硬编码界面文字。所有标签、错误诊断（`diag.*`）、兼容性原因/建议（`compat.*`）与阶段日志（`log.stage.*`）均保存在 `locales/*.json` 中。

无需重新编译即可新增或覆盖语言：
1. 复制 `locales/en-US.json` 为 `<my_locales>/ja-JP.json`。
2. 翻译文本值，同时保持**全部键名**与**`{占位符}`**（如 `{count}`、`{ins}`、`{bytes}`、`{bad}`、`{port}`、`{path}`）完全一致。
3. 启动时指定：

   ```bash
   anf --locales-dir /path/to/my_locales --lang ja-JP
   ```

---

## 9. 部署包结构与 KV260 板端运行

编译输出目录包含以下文件：

| 文件 | 说明 |
| --- | --- |
| `manifest.json` | ABI 元数据（`isa: "ANF-ISA-v1"`、`min_hw_version`（稠密包 `1.0`，筛选包 `1.1.0`）、`layout: "nhwc16"`）、张量偏移、量化系数与指令段信息 |
| `program.bin` | 连续 256-bit `ANF-ISA v1` 指令流 |
| `ddr_image.bin` | 初始打包 DDR4 镜像（权重、LUT、内嵌指令流与缓冲布局） |
| `golden.bin`、`golden.npy` | 参考输出。筛选包保存有效候选字节，零命中时 `golden.bin` 可以为空 |
| `golden_p16.npy`（分类）/ `golden_heads.npz`（检测） | 分类的补齐结果或检测头的逻辑参考张量 |
| `schedule_report.json` | 编译器调度报告 |
| `sample_input.npy`、`input_nchw.npy` | 量化后 NHWC16 与原始 float32 NCHW 校验样本 |

KV260 上 `runtime/run.sh` 支持 `--input-mode int8_nhwc16`、`fp32_nchw`、`zero_copy` 以及 `--iters <N>`、`--json <report.json>`。若硬件触发 `AXI_HUNG_LOCK`，运行时会保留 CMA 缓冲区并需执行系统级复位。

---

## 10. 常见问题排查与实测验证汇总

### 常见问题

| 现象 | 原因与解决方法 |
| --- | --- |
| `anf-cc not found` | 将 `anf-cc` 放在 `anf` 同目录、设置 `ANF_CORE_BIN` 或传入 `--core-bin <path>` |
| `ANF_E_WP486_TRAP` | 生成了 `-128` 非法权重；WP486 双 MAC 严格约束权重在 `[-127, +127]` |
| `ANF_E_ACT_OVERFLOW` / `WGT_OVERFLOW` | 条带或权重超出 URAM 容量；确认未误开 `--single-bank` |
| `ANF_E_LUT_OVERFLOW` | 旧版静态 8 页上限错误（v1.1.0 已升级为 Belady MIN 8 页动态 LUT 换页与预取） |
| TUI 边框错位或未显示大艺术字 | 将终端窗口放大至 ≥ 92×28（小屏会自动折叠为紧凑单行顶栏） |
| CentOS 7 报缺少 C++17 编译器 | 安装 `devtoolset-11-gcc-c++`（或 `devtoolset-8/9/10`）后重跑 `core/scripts/build.sh` |

### 实测验证结果

ResNet-18 的 `program.bin`、`ddr_image.bin` 和 `golden.bin` 在 Windows x64、Linux x64 和 Linux ARM64 上生成的 SHA-256 均一致。

| 模型 | 模式 | 249.998 MHz 实板 Mismatches | HW (ms) | Wall (ms) | FPS | Cycles |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | SERIAL | **0** | 12.345 | 12.880 | 77.64 | 3,086,023 |
| ResNet-18 | OVERLAP | **0** | 9.590 | 10.148 | 98.54 | 2,397,411 |

#### 多核 OOC 加速比与逐比特一致性（YOLOv5s 640×640，Windows x64）

在真实 85 层 YOLOv5s 640×640 校准图上实测（`--no-cache`，均已叠加此前卷积行并行优化）：

| 对比组 | `--no-ooc` | 候选耗时 | 加速比 | `quant_profile.json` SHA-256 | 最大误差 (`SQNR/Cos/MSE/Sens`) |
| --- | ---: | ---: | ---: | --- | --- |
| `--sensitivity`（1 图，`--ooc-mem-mb 512`） | `24.338s` | `9.941s` | **2.45×** | 一致 (`23836bb82010`) | **`0.000E+00`** |
| `--sensitivity`（1 图，`--ooc-mem-mb 64` 回退） | `24.338s` | `25.069s` | `0.97×` | 一致 (`23836bb82010`) | **`0.000E+00`** |
| 8 图多样本（`percentile + BC`，`--ooc-mem-mb 512`） | `30.771s` | `17.071s` | **1.80×** | 一致 (`25a3b5de3924`) | **`0.000E+00`** |

#### PTQ 校准算法消融实测（YOLOv5s 640×640，8 张真实校准图）

采用默认风险阈值（`PASS >= 22 dB`、`WARN >= 15 dB`）并共享同一增量缓存目录（`--cache-dir`）：

| 配置方案 | 输出 SQNR (dB) | 输出 Cosine | 平均 SQNR (dB) | 最小 SQNR (dB) | PASS / WARN / HIGH | 缓存状态 | 内核耗时 (s) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| MinMax | 21.10 | 0.9961 | 9.95 | 4.50 | 1 / 11 / 73 | `miss` | 11.40 |
| Percentile 99.99 | **28.22** | **0.9992** | **17.70** | **13.32** | **11 / 61 / 13** | `fp32_hit` | 6.06 |
| Entropy (KL) | 19.98 | 0.9950 | 9.83 | 4.87 | 0 / 15 / 70 | `fp32_hit` | 6.05 |
| MSE | 20.87 | 0.9960 | 10.80 | 4.28 | 2 / 21 / 62 | `fp32_hit` | 6.03 |
| Percentile 99.99 + BC | 21.50 | 0.9964 | 12.21 | 6.40 | 4 / 23 / 58 | `fp32_hit` | 11.05 |
| Percentile 99.99 + CLE + BC | 21.50 | 0.9964 | 12.21 | 6.40 | 4 / 23 / 58 | `miss` | 15.76 |

*注：在该 SiLU 结构的 YOLOv5s 上，CLE 跳过非 ReLU 层故结果与 `Percentile 99.99 + BC` 完全相同；Bias Correction 反而低于纯 `Percentile 99.99`，实际调优请结合消融表与 Diff 对比按需开启。*
