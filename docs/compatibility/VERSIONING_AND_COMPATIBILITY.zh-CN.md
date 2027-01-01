# 版本兼容性与硬件指纹规范

[English](VERSIONING_AND_COMPATIBILITY.md) · **简体中文** · [返回仓库 README](../overview/README.zh-CN.md) · [RTL 架构指南](../rtl/README.zh-CN.md)

本文档定义 **NPU4FPGA** 如何管理 SemVer 版本号、在软硬件边界执行 `min <= ver <= max` 兼容性校验、为 FPGA 比特流自动注入构建指纹，并通过自动化手段防止后续开发出现版本漂移。

---

## 1. 设计原则：发布版本与接口契约解耦

NPU4FPGA 不将所有组件强行绑定到同一个仓库发布标签，而是将**产品发布版本**（如 `v1.1.0`）与**五条独立接口契约**解耦：

| 契约 | 生产端 → 消费端 | 校验方式 |
| --- | --- | --- |
| **Core-CLI 协议（`core_schema`）** | `anf-cc` → `anf`（Go 前端） | `anf` 启动握手校验（`compat.Analyze()`） |
| **量化档案协议（`quant_profile_schema`）** | `anf-cc` → `anf` / `anf-cc` | `compat.Analyze()` 范围校验（拦截返回 `0` 的旧版 `v1.1.0` `anf-cc`） |
| **量化报告协议（`quant_report_schema`）** | `anf-cc` → `anf`（`quantreport`） | `compat.Analyze()` 与 `quantreport.LoadReport()` 范围校验 |
| **模型包规范与 ISA（`bundle_schema`、`isa`）** | `anf-cc` → `ANF-Runner` / 硬件 | 范围校验（`min_hw_version <= hw_ver <= max_hw_version`）+ ISA 主/次版本 + 必需能力位 |
| **硬件 ABI（`hw_abi`）** | PL RTL CSR（`0x1C`、`0x24..0x34`）→ `ANF-Runner` | 范围校验（`HW_ABI_MIN <= csr_ver <= HW_ABI_MAX`）+ `hw_manifest.json` 交叉校验 |

> **`next` 发版前兼容说明：** 在下一次正式发版标签前，`next` 分支暂保留版本号 `1.1.0`，由 `quant_profile_schema` 与 `quant_report_schema` 握手校验兜底拦截缺少量化引擎的旧版 `v1.1.0` `anf-cc`。

仓库根目录的 [`compat.json`](../../compat.json) 是全部契约、能力位编号与组件版本的**单一真源（Single Source of Truth）**。

---

## 2. 门禁策略与 `--ignore-compat` 逃生开关

所有运行期与离线校验遵循统一规则：

- **跨 Major 不匹配**（如硬件 `2.0.0` 对运行时 `1.x`，或 `ANF-ISA-v2` 对 `v1`）：**强拦截**（抛出 `CompatError`）。
- **Minor 越界**（如硬件 `1.2.0` 超出运行时上限 `1.1.999`，或 `min_hw_version: "1.1"` 模型跑在旧版 `1.0.0` 硬件上）：**强拦截**（抛出 `CompatError`）。
- **同 `(major, minor)` 内 Patch 差异**：**放行**。
- **缺少必需能力位**（如模型要求 `required_capabilities: ["DYN_LUT_8PAGE"]` 但硬件未置位 bit 2）：**强拦截**（抛出 `CompatError`）。
- **逃生开关（`--ignore-compat`）**：`runtime/bench.py --ignore-compat`（或 `ANFGraphRunner(..., ignore_compat=True)`）允许研发调试时强行忽略拦截，但会打印醒目的 `RuntimeWarning` 与 `stderr` 告警（`[COMPAT WARNING --ignore-compat] ...`）。

旧版 **v1.0.0** 比特流在 `0x24` 返回 `0x0001_0000`，在 `0x28..0x34` 返回 `0x0000_0000`（`CAPS_VALID == 0`）。运行时会自动识别 `legacy_v1_0 = True` 并保持对 v1.0 模型包的完全兼容。

---

## 3. 硬件指纹 CSR 寄存器映射（`0x1C`、`0x24..0x34`）

由 [`hw/rtl/pkg/anf_version_pkg.sv`](../../hw/rtl/pkg/anf_version_pkg.sv) 统一定义，在 [`hw/rtl/frontend/npu_ctrl_csr.sv`](../../hw/rtl/frontend/npu_ctrl_csr.sv) 中以只读常量方式提供，对 300 MHz 数据通路零时序影响：

| 偏移 | 寄存器名 | 编码格式 | v1.1.0 默认值（仿真） |
| --- | --- | --- | --- |
| `0x1C` | `REG_SIGNATURE` | 静态 ASCII 魔数 `"ANF1"` | `0x414E_4631` |
| `0x24` | `REG_HW_VERSION` | `[31:16]=MAJOR`、`[15:8]=MINOR`、`[7:0]=PATCH` | `0x0001_0100` |
| `0x28` | `REG_ABI_CAPS` | 32-bit 能力位掩码（见下表） | `0x0000_006F` |
| `0x2C` | `REG_ISA_COMPAT` | `[31:16]=ISA_MAJOR`、`[15:8]=ISA_MINOR`、`[7:0]=MIN_SW_MINOR` | `0x0001_0000` |
| `0x30` | `REG_BUILD_GIT` | 32-bit Git 短 SHA（`{BUILD_GIT_HI[15:0], BUILD_GIT_LO[15:0]}`） | `0x0000_0000` |
| `0x34` | `REG_BUILD_META` | `[31:16]=FREQ_MHZ`、`[15:8]=BOARD_ID`（`1`=KV260）、`[1]=USE_MMCM`、`[0]=DUAL_HP` | `0x00FA_0101` |

### 能力位掩码定义（`REG_ABI_CAPS`，`0x28`）

| 位号 | 名称 | 掩码 | 含义 |
| ---: | --- | --- | --- |
| 0 | `CAPS_VALID` | `0x0000_0001` | `1` 表示已实现 `0x28..0x34` 指纹寄存器（旧版 v1.0 为 `0`） |
| 1 | `DUAL_ACT_BANK` | `0x0000_0002` | 双 512 KiB 4-SubBank 真双口激活 URAM Bank |
| 2 | `DYN_LUT_8PAGE` | `0x0000_0004` | 支持 8 页动态激活 LUT 换页 |
| 3 | `DUAL_HP` | `0x0000_0008` | 构建期双 AXI HP 端口（`HP0` 读 + `HP1` 写） |
| 4 | `MMCM_CLK` | `0x0000_0010` | 构建期 MMCM（`clk_wiz`）时钟生成 |
| 5 | `TIMING_300MHZ_ARCH` | `0x0000_0020` | 3 周期 ACT 读解复用 / 300 MHz 时序收敛 RTL 架构 |
| 6 | `ST_COMPACT` | `0x0000_0040` | ST 子操作 3，筛选并写回候选记录 |

300 MHz 双 HP、MMCM 配置的能力掩码为 `0x7F`。即使两端 ABI 都是 1.1.0，也要核对能力位。硬件缺少位 6 时，运行时仍会拒绝筛选包，即使指定 `--ignore-compat`。TUI 的“待验证”表示输出包或清单尚不可用。文件就绪后可执行 `anf compat --bundle PATH --hw-manifest FILE` 复核。

---

## 4. 配套 `hw_manifest.json`

[`hw/fpga/kv260/tcl/build_kv260.tcl`](../../hw/fpga/kv260/tcl/build_kv260.tcl) 会自动解析 `compat.json`，采集 `git rev-parse --short=8 HEAD` 与工作区脏状态，将 `BUILD_GIT_HI`、`BUILD_GIT_LO`、`BUILD_FREQ_MHZ`、`BUILD_BOARD_ID`、`BUILD_DUAL_HP`、`BUILD_USE_MMCM` 注入 `npu_0`，并在导出 `.bit`/`.hwh` 的同时自动生成带 SHA-256 的 `<bit_stem>.hw_manifest.json`。

`runtime/bench.py --check` 无需烧写 FPGA 即可基于该文件完成离线兼容性预检；上板运行时，`ANFGraphRunner` 会把 `hw_manifest.json` 与实板 CSR（`0x24..0x30`）做交叉比对，任何不一致都会触发告警或拦截。

---

## 5. 四层自动化防漂移机制

为确保后续开发绝不遗漏硬件指纹与版本契约：

1. **单一真源**：由 [`compat.json`](../../compat.json) 集中维护版本号、兼容范围与能力位。
2. **构建期自动注入**：`build_kv260.tcl` 在缺少 `compat.json` 时直接中止构建，并强制注入 CSR 参数与导出 `hw_manifest.json`。
3. **自动化测试与 CI 门禁**：
   - UVM [`anf_smoke_test`](../../verif/uvm/anf_tests.svh) 断言全部 6 个只读 CSR（`0x1C`、`0x24..0x34`）严格等于 `anf_version_pkg.sv`；
   - [`scripts/check_compat.py`](../../scripts/check_compat.py) 校验 `compat.json`、`anf_version_pkg.sv`、`rtl.tcl`、`build_kv260.tcl`、`runtime/anf_runtime.py` 及编译器版本头文件的一致性（`--strict-all` 同步校验全部编译器与量化 Schema 文件）；
   - [`runtime/test_compat.py`](../../runtime/test_compat.py) 覆盖旧版 v1.0 回退、范围校验、跨 Major/Minor 拦截、能力位校验、`hw_manifest.json` 与 CSR 交叉校验及 `--ignore-compat`。
4. **运行期与离线双核验**：`ANFGraphRunner` 与 `bench.py --check` 在执行推理前统一核对模型包、`hw_manifest.json` 与实板 CSR。

### 常用校验命令

```bash
python3 scripts/check_compat.py --strict-all
python3 -m unittest -v runtime/test_compat.py
./runtime/run.sh --bit hw/anf_npu_dualhp_300mhz.bit <model> --check
```
