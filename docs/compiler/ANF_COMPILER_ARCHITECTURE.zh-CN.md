# ANF-Compiler 开发者架构指南

[English](ANF_COMPILER_ARCHITECTURE.md) · **简体中文** · [编译器 README](README.zh-CN.md) · [用户手册](ANF_COMPILER_MANUAL.zh-CN.md)

本文档是 **ANF-Compiler** 内部架构、跨层不变量、可复用 `pkg/workbench` 终端框架及扩展清单的单一真源。面向终端用户的命令行与交互界面操作说明见[用户手册](ANF_COMPILER_MANUAL.zh-CN.md)。

---

## 1. 系统边界与零 CGO 双进程架构

`ANF-Compiler` 将高计算密度的图/量化编译与终端界面、工程管理及图像预处理解耦为两个通过版本化 JSON/NDJSON 通信的独立可执行文件：

```text
compiler/cli/ (anf，纯 Go，CGO_ENABLED=0)
  ├── cmd/anf/              CLI 参数解析、优先级合并与子命令分发
  ├── pkg/workbench/        可复用插件化 TUI 壳层（亦供后续 ANF Builder 复用）
  ├── internal/config/      分层 JSONC 持久配置（.anf/compiler_cfg.json）
  ├── internal/project/     工程清单、白名单清理、.history/ 快照与 .anfc.zip
  ├── internal/calibprep/   纯 Go JPG/PNG 预处理（yolo/imagenet/raw-01/custom）
  ├── internal/quantreport/ QuantReport 结构、Diff 对比与单文件离线 SVG HTML 渲染
  ├── internal/coreclient/  子进程 JSON/NDJSON 客户端与运行时环境变量注入
  ├── internal/compat/      版本与硬件 ABI 握手分析器
  ├── internal/i18n/        内嵌与外部 JSON 多语言词典（en-US / zh-CN）
  └── internal/tui/         6 个流程工作台页面插件与交互弹窗

           │  stdin/stdout JSON & NDJSON 事件流 + 环境变量
           │  （ANF_CORE_BIN / ANF_THREADS / ANF_OOC / ANF_OOC_MEM_MB）
           ▼

compiler/core/ (anf-cc，零外部依赖 C++17)
  ├── onnx_ir               Protobuf 线协议解析、静态形状推导、对称 QDQ 导入
  ├── quant_engine          统一 PTQ 引擎、CLE、Bias Correction、敏感度、线程池与 OOC
  ├── quant_cache           L1 FP32 统计/直方图缓存 + L2 前缀哈希与二进制断点
  ├── target_registry       TargetBackend / OpLoweringRegistry 与 TargetSchema JSON
  ├── resnet_pass /         图融合、WP486 打包、URAM 双 Bank 与条带调度
  │   detection_pass
  ├── analyzer /            MACs、DDR、URAM/LUT、四队列 DAE 延时与内置 ANF-ISA VM
  │   vm_interpreter
  └── version.hpp           镜像根目录 compat.json（由 scripts/check_compat.py 校验）
```

### 运行时环境变量与优先级契约

| 边界项 | 契约说明 |
| --- | --- |
| `ANF_CORE_BIN` | 可选 `anf-cc` 路径覆盖（查找顺序：`--core-bin` → `ANF_CORE_BIN` → 同目录 → `../core/build/` → `PATH`）。 |
| `ANF_THREADS` | `1..32` 显式工作线程数；未设置或 `0` 表示 `min(16, max(1, hardware_concurrency - 2))`（预留 2 个逻辑核余量）。 |
| `ANF_OOC` | `0`/`false`/`off`/`no` 关闭 OOC 多核并行；默认 `1`（开启）。 |
| `ANF_OOC_MEM_MB` | `64..8192` 的 OOC 内存预算上限（MB），默认 `512`；CLI `--ooc-mem-mb` 优先级高于环境变量。 |
| 配置 / 环境变量 / CLI 优先级 | `内置默认值 < ~/.anf/compiler_cfg.json < ./.anf/compiler_cfg.json < 环境变量 < CLI 参数`（Go 前端对未显式覆盖的运行时环境变量原样透传给 `anf-cc`）。 |
| 版本与 ABI 单一真源 | 根目录 `compat.json` 定义发布版本、ISA/硬件 ABI 范围与能力位；变更后必须运行 `python3 scripts/check_compat.py --strict-all`。 |

运行时执行开关（`ooc_parallel`、`ooc_mem_mb`、`no_cache`）**不会**写入 `quant_profile.json`，也**不参与**增量缓存指纹计算；切换它们不会引发缓存失效，且输出逐字节一致。

---

## 2. C++17 量化引擎流水线与确定性不变量

### 多阶段执行流程

1. **Pass A1（`calibrate_range`）**：对校准集执行 FP32 前向，采集每层 `min_v`、`max_v` 与 `absmax`。
2. **Pass A2（`calibrate_hist`）**：采集固定分桶的 `uint64_t` 绝对值直方图（启用缓存时总是采集，确保后续切换校准算法直接命中 L1）。
3. **Pass B（参数求解）**：求解满足 WP486 `[-127, +127]` 的逐通道权重（`per_channel_minmax` / `per_channel_mse`）、激活 scale（`minmax` / `percentile` / `entropy` / `mse` 或 QDQ/冻结覆写）、`INT32` 偏置、移位与 256 项 LUT。OOC 开启时并行预计算独立的 `EntropyKL`/`MSE` 激活 scale 及 `PerChannelMSE` 通道循环（`co >= 16`）。
4. **Pass B2（`bias_correction`）**：对最多 16 个校准样本统计 FP32 激活前与 INT8 量化累加的逐通道均值漂移，直接补偿进 `bias_i32`。
5. **Pass C（`quantize_eval`）**：成对执行 FP32 与硬件精确 INT8 仿真，产出 `QuantReport` 指标、32 桶直方图、可选 `--dump-outputs` `.npz` 及步进式二进制边界断点。
6. **Pass D（`--sensitivity`）**：逐层隔离扫描——基于 sample 0 每次仅量化单个算子，对比纯 FP32 输出计算敏感度 SQNR/Cosine。

### 两级增量缓存（`quant_cache`）

- **Level 1（FP32 统计与直方图）**：按图拓扑/权重、校准集指纹、管线、CLE 开关及 `histogram_bins` 哈希。仅修改激活校准算法或逐层覆写时直接命中 L1，跳过 Pass A1/A2。
- **Level 2（累积前缀哈希与二进制断点）**：每层将前置哈希与自身有效量化策略串联哈希。尾部单层覆写时：
  - 全命中（`first_dirty == num_ops` 且无 `--sensitivity`/`--dump-outputs`）：直接返回缓存档案与报告；
  - 部分命中：从最大的合法断点 `ckpt_k <= first_dirty` 恢复 Pass B/B2/C，上游结果原样复用；
  - 缓存文件损坏时安全回退为 miss 重算，绝不崩溃。

### OOC 并行必须守住的 4 条 `0.000E+000` 工程不变量

后续改动 `quant_engine.cpp` 时**必须**保持以下不变量，确保 `OOC=ON` 与 `OOC=OFF` 严格逐比特一致（0 ULP）：

1. **两级确定性归约（防浮点结合律漂移）**：
   - `LayerMetricAccum::observe()` 先在局部 `double` 变量内完成单次张量累加，再统一写回；Pass C 在 `OOC=ON` 与 `OOC=OFF` 两条路径上均按样本序号 `0..n-1` 顺序调用 `merge_from()`。
   - `bias_correction` 先按样本写入独立槽位 `drift_sums`，再在两条路径上均按 `0..bc_samples-1` 固定顺序归约。
   - Pass A1 归约满足结合/交换律的 `min`/`max`；Pass A2 归约精确整数 `uint64_t` 直方图分桶。
2. **线程局部嵌套守卫与只读共享**：
   - OOC worker 线程进入 RAII `ScopedOOCWorker`，置位 `thread_local bool g_in_ooc_worker = true`。
   - `ConvThreadPool::parallel_for_rows()` 检测到 `g_in_ooc_worker` 为真时直接短路为单线程执行，消除嵌套线程争抢与 `api_mu_` 锁竞争。
   - 并发期共享映射（`fp_weights_ohwi`、`solved_convs`、`solved_qw_ohwi`、`fp32_all`、`eval_lu`、`bc_lu`）均严格只读；进度回调由 `prog_mu` 保护。
3. **敏感度旁路剪枝边界安全**：
   - Pass D（`OOC=ON`）先对 sample 0 执行一次纯 FP32 前向并将全部输出张量缓存于 `fp32_all`（含多输出 `Split` 的每一个子输出 `so.name`）。
   - 每个 worker 直接从 `oi = target_k` 起跑，仅把受污染张量写入线程局部 `ov_live`，跳过输入与 `ov_live` 无交集的旁路算子；死张量释放仅作用于 `ov_live`，绝不修改 `fp32_all`。
   - 网络最终输出 `qg.output_names` 在 `eval_lu` 中钉死于 `qg.ops.size()`，防止提前回收。
4. **内存峰值封顶与安全回退**：
   - Pass C 计入 FP32 与 INT8 同时驻留（`eval_sample_bytes = (sample_peak_bytes * 5 + 3) / 4`），以 `ooc_eval_workers` 微批波次流式推进样本 `1..n-1`。
   - Pass D 零分配估算 `fp32_all_bytes`：若 `fp32_all_bytes * 4 >= ooc_mem_budget * 3` 自动安全回退至低内存串行路径；否则按 `(ooc_mem_budget - fp32_all_bytes) / sample_peak_bytes` 限制 `sens_workers`。

---

## 3. 可复用终端工作台框架（`compiler/cli/pkg/workbench/`）

`pkg/workbench` 与具体业务解耦，后续 ANF SDK 工具（如 **ANF Builder**）可直接接入自己的页面插件与弹窗，无需重复造壳。

- **核心抽象**：
  - `Workbench` / `WorkbenchHost`：承载顶栏菜单（`F`/`E`/`V`/`T`/`S`/`H` + 强调色上下文菜单）、左侧流程导航（`1..6`）、可折叠日志抽屉（`L`）、6 套配色主题、语言切换与可取消子进程调度。
  - `PagePlugin`：声明页面窗格、键盘/鼠标事件处理、上下文菜单项与流程状态徽章（`idle` / `running` / `pass` / `warn` / `fail`）。
  - `ActionSpec`：命令单一真源，同时驱动 `编辑(E)` 兜底菜单、上下文菜单以及可搜索可执行的命令面板（`?` / `Ctrl+P`）。
  - `SplitTree`：支持鼠标拖拽分割线、双击复原、键盘调宽（`[`/`]` / `Alt+方向键`）与窗格最大化（`z`）的自适应磁贴布局。
  - `CustomModal` 与 `PathPicker`：居中浮层模态框与文件/目录选择器，均支持键盘与全局鼠标点击/滚轮/点外部关闭。

### 几何定位与输入交互不变量

1. **模态框 1:1 鼠标命中**：所有模态框的尺寸 `(mw, mh)` 必须由同一辅助函数计算并同时用于 `Render` 与 `HandleMouse`，左上角坐标统一通过 `workbench.CenterBounds(w, h, mw, mh)` 获取（与 `CenterOverlay` 完全一致），严禁手写 `(w-mw)/2` 导致奇数终端高度偏移 1 行。
2. **内容感知内联输入提示**：所有文本/数值编辑框统一调用 `workbench.InlineEditValue(buf, avail, hint)`：短输入或宽列直接显示 `  (Enter 确认)` / `  (Enter to confirm)`；窄列长路径优先保留至少 21 列文件名尾部，逐级降级为 `(Enter)` 或仅光标 `█`。
3. **表单内点击自动提交**：在同一表单或弹窗内未按 `Enter` 直接点击其他行或确认/应用/创建/导出/完成按钮时，自动提交当前编辑缓冲；`Esc` 与点击弹窗外部仍保持取消语义。
4. **跑马灯保护**：`MarqueeLine` 固定单行键值标签前缀、仅滚动溢出值，并冻结包含编辑光标（`█` 或 `▏`）与分隔线的行。

---

## 4. 分层持久配置与工程生命周期

### 持久 JSONC 配置（`internal/config/`）

- 配置文件路径：`~/.anf/compiler_cfg.json`（全局）与 `./.anf/compiler_cfg.json`（工作区）。
- 通过 `workbench.StripJSONC` 支持 `//` 注释与尾逗号。
- 所有字段使用指针类型：`null`（或空字符串 `""`）表示未配置/继承默认，显式 `false` 或 `0` 覆盖默认值。
- `RenderTemplate(nil)` 生成包含全部键名（值为 `null`）与中英文/枚举值注释的自说明模板。

### 工程生命周期（`internal/project/`）

- **工程清单**：`anf_compiler.proj.json` 强制校验 `"tool": "anf-compiler"`（拒绝打开其他 SDK 工程文件，无旧名 `anf_project.json` 回退）；保留未知字段保障前向兼容；打开工程仅加载至内存，不自动改写磁盘。
- **工程目录隔离**：绑定工程后产物统一隔离在 `<project_dir>/quant_out/`、`bundle_out/` 与 `.anf_quant_cache/`。
- **覆写防呆**：
  - 在已有工程上新建工程提供三选一：**软覆写**（备份清单、保留资产）、**硬覆写**（备份清单 + 白名单 `CleanManagedEntries` 清理）或**取消**；
  - 导出 `.anfc.zip` 撞名提供三选一：**带时间戳另存新包**、**覆写并留 `.bak`** 或**取消**。
- **脏标记、撤回与前置门禁**：
  - 未保存改动时顶栏高亮显示 `[工程名* Ctrl+S]`；支持 `Ctrl+S` 原子快存及默认关闭的 `settings.auto_save_project` 自动保存。
  - `.history/` 滚动保留最近 10 份轻量快照（剥离直方图数组）支撑 Diff 基线选择；按 `u` 支持最近一次量化策略的 A↔B 往返撤回/重做。
  - `model.inspected_sha256` 守卫下游量化/编译步骤；跳步或模型变更时弹出前置检查提示并在检查完成后无缝续接原操作。

---

## 5. 反漂移验证护栏与扩展清单

| 自动护栏 | 自动拦截的问题 |
| --- | --- |
| `TestConfigSchemaReflectNoDrift` | `CompilerConfig`、`knownSchemaMap`、`RenderTemplate`、`mergeConfig`、`CapturePersistentConfig` 五处双向漏同步。 |
| `TestProjectManifestReflectNoDrift` | `project.Manifest` 字段与 `knownProjectKeys` 双向漏同步。 |
| `TestAntiDriftContractsAndNewFeatures` | 全量审计 6 页面 × 7 顶栏菜单（无重复热键、无 `j`/`k` 冲突、无空标签、无过时提示）及脏标记/自动保存/覆写/撤回/弹窗契约。 |
| `test_ooc_bit_exact_parity()` | 验证 `Conv+Split+Concat` 分支拓扑下 `OOC=OFF` / `OOC=ON` / `ooc_mem_mb=64` 严格 `0.0` 一致且 `quant_profile.json` 逐字节相等。 |
| `scripts/check_compat.py --strict-all` | 校验 `compat.json` 与 RTL / Tcl / C++ / Go / 运行时零漂移。 |
| i18n 双语校验单测 | 校验 `en-US.json` 与 `zh-CN.json` 键名及占位符 100% 一致。 |

### 扩展检查清单

- **新增持久配置键**：在 `config.CompilerConfig` 加指针字段 → 同步登记 `knownSchemaMap`、`validateConfig`、`mergeConfig` 与 `RenderTemplate` → 在 `config_bridge.go` 接通读写 → 跑 `go test ./internal/config ./internal/tui`。
- **新增 TUI 弹窗或页面插件**：尺寸 `(mw, mh)` 共用辅助函数 + `CenterBounds` → 输入框用 `InlineEditValue` 且表单内点击自动提交 → 通过 `ActionSpec` 注册并在中英文词典同步补键 → 跑 `go test ./pkg/workbench ./internal/tui`。
- **新增 C++ 量化特性或硬件后端**：运行时开关不进 `quant_profile.json` 与缓存指纹 → 并发内层用 `g_in_ooc_worker` 防嵌套并按固定顺序归约浮点累加器 → 新增硬件后端实现 `TargetBackend` 并在 `register_builtin_targets()` 注册 → 在空 `PATH` 下跑通 `test_native_core`。
