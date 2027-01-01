# ANF-Compiler (`compiler`)

[English](../../compiler/README.md) · **简体中文** · **[用户使用手册](ANF_COMPILER_MANUAL.zh-CN.md)** · **[开发者架构指南](ANF_COMPILER_ARCHITECTURE.zh-CN.md)**

本目录包含面向 `ANF-ISA v1` 的原生 **ANF-Compiler** 工具链：

- **`core/`（`anf-cc`）**：零外部依赖的 C++17 编译器核心（ONNX Protobuf 线协议解析、含 `AveragePool`/`Reshape` 及对称 QDQ `QuantizeLinear`/`DequantizeLinear` 导入的静态形状推导、全图算子兼容性体检与修改建议、统一量化引擎与多样本 `.npy`/`.npz`/目录/清单校准、两级前缀哈希增量缓存与二进制断点、支持逐比特一致的多线程卷积与 OOC 并行（敏感度/多样本/求解器）、PTQ 算法族 `minmax`/`percentile`/`entropy`/`mse` + `per_channel_mse` + CLE + Bias Correction + 逐层覆写 + 隔离敏感度扫描、匹配 NumPy 的 IEEE-754 偶舍入对称量化、WP486 `[-127, +127]` 权重打包、算子与条带融合、48-URAM 双 Bank 分配、ANF-ISA v1 向量时钟调度、算力/DDR/URAM/4-Queue DAE 延时分析器，以及内置 ANF-ISA 虚拟机校验器）。
- **`cli/`（`anf`）**：纯 Go（`CGO_ENABLED=0`）统一前端，单二进制同时提供：
  - 脚本化 CLI（`anf quantize`、`compile`、`inspect`、`analyze`、`verify`、`targets`、`version`、`compat`），支持 `--threads`、`--no-ooc`、`--ooc-mem-mb`、`--project`、`--cache-dir`、`--no-cache`、`--compare`、`--no-html`，内置纯 Go JPG/PNG 图片校准预处理（`yolo`/`imagenet`/`raw-01`/`custom`）、单文件离线 SVG `quant_report.html` 与多轮 Diff 对比
  - 适配 SSH 的全视口交互式终端界面（`anf tui`，基于可复用 `pkg/workbench` 插件框架）：顶栏下拉菜单（`File`/`Edit`/`View`/`Target`/`Settings`/`Help` + 强调色上下文菜单）、6 步左侧流程导航（`首页` / `模型检查` / `量化校准` / `编译部署` / `性能分析` / `仿真校验`）、分层 JSONC 持久配置（`.anf/compiler_cfg.json`）、工程管理（`anf_compiler.proj.json` / `.anfc.zip` / `.history/` / `Ctrl+S` / 自动保存）、前置检查门禁、单步 A↔B 撤回/重做（`u`）、CPU 并行与 OOC 弹窗、风险分级阈值、对数/差分/线性直方图、内容感知 `Enter` 输入提示与表单点击自动提交、6 套配色主题与全局鼠标支持
  - 解耦的多语言 JSON 词典（内置 `locales/zh-CN.json`、`locales/en-US.json`，支持运行时 `--locales-dir` 外部覆盖与扩展）
  - *（v1.1.0 破坏性变更：已移除内嵌 Web UI；执行 `anf web` 将提示迁移至 `anf tui` 并以退出码 2 退出。）*

## 1. 语言与架构技术可行性评估（C++ vs Go vs Python vs CGO）

| 评估维度 | Python | 纯 Go | C++17 + CGO | **C++17 核心 + Go 前端（无 CGO 双进程）** |
| --- | --- | --- | --- | --- |
| 张量/量化计算与内存控制 | 依赖 NumPy 与 Python 环境 | 可用，但打包与 SIMD 生态弱 | 强 | **最优**（原生 `-O3`、精确 IEEE-754 `rint_even`、零运行时依赖） |
| Win/Linux 独立单文件分发 | 需配 Python/NumPy/ONNX 环境 | 最优（`CGO_ENABLED=0`） | 跨平台交叉链接与 ABI 极易踩坑 | **清晰可控**（Go 零成本交叉编译；C++17 零外部库 CMake 本地构建） |
| 前端/核心解耦与演进可维护性 | 强耦合脚本 | 单体二进制 | ABI 紧耦合 | **最优**（版本化 JSON/NDJSON 协议 + 自描述 `TargetSchema` + 通用 `--param key=val`） |
| SSH 与图形界面适应性 | 仅命令行 | 优秀（TUI + Web） | 优秀 | **优秀**（单一 `anf` 可执行文件兼顾 CLI 与 SSH TUI） |
| 编译耗时（合成 ResNet-18） | ~3.8s（NumPy） | — | — | **~1.3s**（三平台输出逐字节一致） |

**结论**：采用 **无 CGO 的 C++17 核心 + Go 统一前端** 双进程架构，通过 Schema 自描述 JSON/NDJSON 协议解耦，规避跨平台 CGO/ABI 维护风险，同时满足独立分发、脚本化 CLI 与 SSH 交互式 TUI 编译需求，并在三平台保持逐字节确定性一致。

## 2. 构建与独立打包

### C++17 核心（`anf-cc`）
依赖：支持 C++17 的编译器（GCC >= 8 / Clang >= 7 / MSVC / MinGW-w64），以及可选的 CMake 3.16+；**无需任何第三方 C/C++ 库**。

```bash
# Linux 构建（自动识别 GCC >= 8 / /opt/rh/devtoolset-{11,10,9,8} / Clang >= 7；
# 若系统无 CMake >= 3.16，如 CentOS 7，将自动回退为直接 g++ 编译）
bash compiler/core/scripts/build.sh
```

```powershell
# Windows 构建（PATH 中需包含 MSYS2 UCRT64 / MinGW / Clang / MSVC）
powershell -File compiler/core/scripts/build.ps1
```

在 Windows MinGW-w64 下启用 `-DANF_STATIC=ON` 会使用 `-static` 静态链接，生成的 `anf-cc.exe` 无外部 DLL 依赖（已在空 `PATH` 下验证通过）。在 CentOS 7（`devtoolset-11`、`glibc 2.17`）下，`build.sh` 会自动将 devtoolset 工具链加入 `PATH` 并探测 `-static-libstdc++` 可用性。

### Go 统一前端（`anf`）
依赖：Go 1.22+（`CGO_ENABLED=0`）。构建脚本会同时交叉编译 `windows-amd64`、`linux-amd64` 与 `linux-arm64` 三个目标。

```powershell
# 交叉构建 Windows、Linux x86_64 与 Linux ARM64 前端二进制
powershell -File compiler/cli/scripts/build.ps1
```

```bash
# 交叉构建 Linux x86_64、Linux ARM64 与 Windows 前端二进制
bash compiler/cli/scripts/build.sh
```

独立发布包结构：
- `anf` / `anf.exe`
- `anf-cc` / `anf-cc.exe`（自动按 `--core-bin` → `ANF_CORE_BIN` → 同目录 → `../core/build/` → `PATH` 顺序查找）
- `locales/`（可选外部覆盖目录；`zh-CN.json` 与 `en-US.json` 已通过 `go:embed` 内嵌于二进制中）
- `LICENSE`、`NOTICE`、[`THIRD_PARTY_NOTICES`](../../THIRD_PARTY_NOTICES)（由 `build.ps1` / `build.sh` 自动打入发布包）

## 3. 使用指南

### 统一 CLI
```bash
anf version                                              # 查看前端、核心与握手协议版本
anf compat --bundle bundle_dir --hw-manifest hw.json     # 分析部署包与硬件指纹清单的兼容性
anf targets                                              # 查看硬件后端与自描述参数 Schema
anf inspect --onnx model.onnx                            # 解析 ONNX 模型摘要、形状、Opset 与算子兼容性体检报告
anf quantize --onnx det.onnx --calib ./calib_imgs --preset yolo --method percentile --percentile 99.99 --bias-correction --cache-dir ./.anf_quant_cache --out ./q_out
anf quantize --onnx det.onnx --calib ./calib_imgs --preset yolo --sensitivity --ooc-mem-mb 512 --out ./q_sens
anf compile --onnx det.onnx --quant-profile ./q_out/quant_profile.json --out bundle_dir --verify
anf tui --project ./my_proj                               # 直接打开 anf_compiler.proj.json 或 .anfc.zip 工程
anf compile --onnx model.onnx --out bundle_dir --verify  # 一键兼容体检、统一量化、生成部署包并执行内置虚拟机校验
anf compile --onnx det.onnx --sample input.npy --out out --pipeline detection --single-bank --lut-prefetch auto --verify
anf analyze --bundle bundle_dir --freq 250               # 计算量、DDR 流量、URAM/LUT 峰值与 4 队列延时分析
anf verify --bundle bundle_dir                           # 执行 ANF-ISA 虚拟机校验
```

`anf-cc compile` 支持可重复的 `--param <id>=<value>` 参数，与 `anf-cc targets --json` 返回的 Schema 直接对应；后续新增后端参数时 Go 前端无需修改代码。

### 交互式 SSH 终端界面（`anf tui`）
```bash
anf tui --onnx model.onnx --out bundle_dir
```

- **`F` / `E` / `V` / `T` / `S` / `H`**（大写，再按一次关闭，`←`/`→` 横滑）：**文件 / 编辑 / 视图 / 目标 / 设置 / 帮助**，以及页面专属强调色上下文菜单（如 **`量化工具(X)`** 切换 4/3/2 窗格同屏布局）
- **`?` / `Ctrl+P`**：打开可搜索、可直接回车执行的**帮助与命令面板**（所有快捷键与命令的单一真源）
- **自适应磁贴与图表缩放**：鼠标拖动分割线（键盘 `[`/`]` 或 `Alt+方向键`，`z` 最大化当前窗格）；图表聚焦支持 `+`/`-`/`0`/`←`/`→` 及滚轮缩放、左键拖平移；工作区与路径选择器全面支持鼠标点击/双击/滚轮

> [!NOTE]
> 内嵌 Web UI（`anf web`）已在 **v1.1.0** 移除（`BREAKING CHANGE`）。运行 `anf web` 会打印迁移至 `anf tui` 的提示并以退出码 `2` 退出。

受支持的检测头可使用 `--pipeline detection --compact-heads --nms-threshold 0.35`。分类模式会隐藏这些选项。筛选包需要板端支持 `ST_COMPACT`。详见[编译器手册](ANF_COMPILER_MANUAL.zh-CN.md#检测模式与阈值)。

## 4. 多语言（i18n）与后端可扩展性

- **非硬编码多语言**：TUI 中的所有界面文字、错误诊断（`diag.ANF_E_*`）、阶段日志（`log.stage.*`）与指标标题均来自 `cli/locales/zh-CN.json` 与 `cli/locales/en-US.json`（单元测试强制校验双语键名与占位符 100% 一致）。社区新增语言时只需放入 `<lang>.json` 并通过 `--locales-dir <dir> --lang <lang>` 加载，无需重新编译。
- **后端与算子注册表（`TargetBackend` / `OpLoweringRegistry`）**：后续演进硬件版本时，只需在 `core/include/anf/target_registry.hpp` 接口下实现新 `TargetBackend`、声明其 `memory_banks()` 与 `param_schemas()` 并注册到 `register_builtin_targets()`，TUI 即可自动适配新参数与存储水位条。
- **暂不做动态 `.so/.dll` 插件**：为避免跨平台动态库 ABI 碎裂风险，本版以「Schema 驱动协议边界 + 内部 C++ 注册表」兼顾演进可维护性与社区易贡献度。

## 5. 校验与测试

运行 C++17 核心（`ctest` / `test_native_core`）与 Go 前端（`go test ./...`）的单元测试：

```bash
ctest --test-dir compiler/core/build --output-on-failure
(cd compiler/cli && go test ./...)
```

使用内置功能 VM 校验已生成的部署包与 golden 输出：

```bash
anf verify --bundle /path/to/bundle_dir
```

## 6. 实测验证结果（筛选功能加入前的历史数据）

### 三平台构建与逐字节确定性（SHA-256 三方一致）

ResNet-18 的 `program.bin`、`ddr_image.bin` 和 `golden.bin` 在 Windows x64、Linux x64 和 Linux ARM64 上生成的 SHA-256 均一致。

| 平台 | 工具链与链接方式 | 单元测试 | ResNet-18 编译耗时 |
| --- | --- | --- | --- |
| Windows 11 `x86_64` | MinGW-w64 GCC 15.2.0（`-static`） | 6/6 C++ · 100% Go | 1.32s（`143` 条指令） |
| CentOS 7.9 `x86_64` | `devtoolset-11` GCC 11.2.1（最高 `GLIBC_2.17`，直编回退） | 6/6 C++ | 1.57s（`143` 条指令） |
| KV260 Ubuntu 22.04 `aarch64` | GCC 11.4.0 + CMake 3.22.1（仅依赖 `libm`/`libc`） | 1/1 CTest | 14.64s（`143` 条指令） |

### KV260 250 MHz 实板上板验证（`anf_npu_dualhp_250mhz.bit`，`PL_CLK0=249.998 MHz`，NEON 布局库，`iters=10`）

| 模型 | 模式 | Mismatches | HW (ms) | Wall (ms) | FPS | Cycles |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | SERIAL | **0** | 12.345 | 12.880 | 77.64 | 3,086,023 |
| ResNet-18 | OVERLAP | **0** | 9.590 | 10.148 | 98.54 | 2,397,411 |
