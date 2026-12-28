# NPU4FPGA 验证套件（`verif/`）

[English](../../verif/README.md) · **简体中文** · [返回仓库 README](../overview/README.zh-CN.md) · [RTL 架构指南](../rtl/README.zh-CN.md)

本目录包含面向 [`anf_npu_top`](../../hw/rtl/top/anf_npu_top.sv) 的独立、**周期解耦（cycle-decoupled）UVM 1.2 验证框架**，专为 **Vivado 2023.2 XSim**（`xvlog`/`xelab`/`xsim`，搭配预编译 `-L uvm -L xpm` 与 `glbl`）构建。

该平台定位为可复用的验证基座：开发者在重构内部 RTL 接口、增删流水级或重调时序（例如从 250 MHz 推进至 300 MHz）时，无需维护脆弱的逐周期波形黄金文件。

---

## 1. 设计理念

1. **周期解耦校验**：计分板（Scoreboard）校验 **CSR 状态/故障码**、**AXI 协议与事务完整性** 以及 **最终 DDR 内存镜像**，而不依赖逐周期内部波形。任何保持 ISA 语义不变的 RTL 重定时或流水深度改动均可直接通过回归。
2. **两级黄金模型**：
   - **第一级——功能 / ISA / 端到端模型回归**：离线复用本仓库的 C++17 功能解释器 [`AnfVm`](../../compiler/core/src/vm_interpreter.cpp)，通过 [`verif/tools/anf_micro_gen.cpp`](../../verif/tools/anf_micro_gen.cpp)（用于定向微指令包）与 `anf-cc --verify`（用于 ResNet-18 等完整 ONNX 网络）生成初始 DDR 镜像及逐位精确的黄金 DDR 输出。
   - **第二级——硬件协议与异常边界**：[`anf_fault_test`](../../verif/uvm/anf_tests.svh) 覆盖功能 VM 抽象层之下的硬件专属安全语义，包括 CSR 误配置、译码故障、指令流/DDR 越界与重叠校验、AXI 读/写 `SLVERR`、运行中 `CANCEL` 排空以及故障后的干净恢复。
3. **Vivado 2023.2 XSim 安全子集**：严格规避 XSim 不支持的语法与特性（`constraint` 块内不使用系统函数、`UVM_NO_DPI` 下不依赖 `uvm_hdl` DPI 后门、`covergroup` 隔离在非参数化 `uvm_subscriber` 中，以及使用原生 `-L xpm` + `glbl` 链接 `xpm_memory_*`）。

---

## 2. 框架架构与目录结构

```text
                       +-----------------------------------------+
                       |         anf_base_test / Subtests        |
                       | (anf_smoke_test, anf_fault_test,        |
                       |  anf_bundle_test)                       |
                       +--------------------+--------------------+
                                            |
                       +--------------------v--------------------+
                       |                 anf_env                 |
                       |  +---------------+   +---------------+  |
                       |  | anf_axil_agent|   | anf_mem_model |  |
                       |  | (CSR master)  |   | (sparse DDR)  |  |
                       |  +-------+-------+   +-------+-------+  |
                       |          |                   |          |
                       |  +-------v-------+   +-------v-------+  |
                       |  | anf_axi_rd/wr |   | anf_scoreboard|  |
                       |  | slave agents  |-->| (CSR+AXI+DDR) |  |
                       |  | (stall/err)   |   +-------+-------+  |
                       |  +-------+-------+           |          |
                       |          |           +-------v-------+  |
                       |          |           | anf_axi_cov_  |  |
                       |          |           | sub (xcrg)    |  |
                       +----------|-----------+---------------+--+
                                  | virtual interfaces
                       +----------v------------------------------+
                       |        tb_anf_npu_top (DUT + glbl)      |
                       |  anf_ctrl_if / anf_axil_if /            |
                       |  anf_axi_rd_if / anf_axi_wr_if          |
                       +-----------------------------------------+
```

| 路径 | 职责 |
| --- | --- |
| [`tb/tb_anf_npu_top.sv`](../../verif/tb/tb_anf_npu_top.sv) | 顶层测试平台，例化 `anf_npu_top`、时钟发生器、虚拟接口、`uvm_config_db` 注册与 `run_test()`。 |
| [`tb/anf_ctrl_if.sv`](../../verif/tb/anf_ctrl_if.sv) | 复位与 `irq_done` 控制接口。 |
| [`tb/anf_axil_if.sv`](../../verif/tb/anf_axil_if.sv) | 32-bit AXI4-Lite CSR 控制总线接口。 |
| [`tb/anf_axi_rd_if.sv`](../../verif/tb/anf_axi_rd_if.sv) | 128-bit AXI4 读通道接口（HP0，指令与数据双 ID）。 |
| [`tb/anf_axi_wr_if.sv`](../../verif/tb/anf_axi_wr_if.sv) | 128-bit AXI4 写通道接口（HP1）。 |
| [`uvm/anf_uvm_pkg.sv`](../../verif/uvm/anf_uvm_pkg.sv) | UVM 1.2 包，导入 `uvm_pkg::*` 与 `anf_isa_pkg::*`，按依赖顺序包含全部 `.svh` 组件。 |
| [`uvm/anf_mem_model.svh`](../../verif/uvm/anf_mem_model.svh) | 稀疏按字节寻址的 DDR4 内存模型，支持二进制镜像加载、黄金比对与 256-bit 指令字写入。 |
| [`uvm/anf_axil_agent.svh`](../../verif/uvm/anf_axil_agent.svh) | AXI4-Lite 主端驱动/序列器/监视器，支持可配置 `AW`/`W` 到达偏斜（`skew` 字段）以压测 CSR 写握手。 |
| [`uvm/anf_axi_slave_agent.svh`](../../verif/uvm/anf_axi_slave_agent.svh) | 由 `anf_mem_model` 支撑的 AXI4 读/写从端代理，通过 `anf_axi_slave_cfg` 配置随机 ready/valid 反压、突发延迟抖动与定向 `SLVERR` 故障注入。 |
| [`uvm/anf_scoreboard.svh`](../../verif/uvm/anf_scoreboard.svh) | 周期解耦计分板，比对 CSR 状态字段（`completed`、`busy`、`err`、`locked`、`cause`）、AXI 突发计数/响应以及 DDR 输出字节区间（对比黄金文件或内存区域）。 |
| [`uvm/anf_cov_subscriber.svh`](../../verif/uvm/anf_cov_subscriber.svh) | 非参数化 `uvm_subscriber`，承载 `cg_axi` 功能覆盖率（`cp_dir`、`cp_id`、`cp_len`、`cp_resp`、`cx_dir_len`）。 |
| [`uvm/anf_env.svh`](../../verif/uvm/anf_env.svh) | 顶层 UVM 环境，连接各代理、内存模型、计分板与覆盖率订阅器，提供复位辅助方法（`apply_reset`）与中断等待方法（`wait_irq_done`）。 |
| [`uvm/anf_base_seq.svh`](../../verif/uvm/anf_base_seq.svh) | 可复用 AXI4-Lite CSR 读/写序列（`anf_csr_rd_seq`、`anf_csr_wr_seq`）。 |
| [`uvm/anf_tests.svh`](../../verif/uvm/anf_tests.svh) | 测试基类（`anf_base_test`，含 CSR/ISA 辅助方法）及 `anf_smoke_test`、`anf_fault_test`、`anf_bundle_test`。 |
| [`tools/anf_micro_gen.cpp`](../../verif/tools/anf_micro_gen.cpp) | 独立 C++17 激励生成器，通过 `#include` 复用 `compiler/core/src/vm_interpreter.cpp` 并链接 `compiler/core/src/anf_isa.cpp`，生成 11 套附带 VM 黄金 DDR 镜像的微指令包。 |
| [`scripts/run_xsim.sh`](../../verif/scripts/run_xsim.sh) | 单测例 Vivado 2023.2 XSim 编译（`xvlog`）、展开（`xelab`）、仿真（`xsim`）与 UVM 错误检查驱动脚本。 |
| [`scripts/run_regression.sh`](../../verif/scripts/run_regression.sh) | 全量回归脚本，依次运行冒烟测试、故障测试套件、全部 11 套微指令包（`OVERLAP+STRESS` 与 `SERIAL` 两种模式）及可选真实 ONNX 模型包。 |

---

## 3. 快速开始（Linux + Vivado 2023.2）

### 环境前提

- **Vivado 2023.2**（通过 `settings64.sh` 将 `xvlog`、`xelab`、`xsim`、`xcrg` 加入 `PATH`）
- 支持 C++17 的 **GCC / G++**（`g++ >= 9`），用于构建 `anf_micro_gen`

### 步骤 1 — 生成 VM 黄金微指令包

```bash
source /tools/Xilinx/Vitis/2023.2/settings64.sh

# 构建离线微指令生成器（anf_micro_gen.cpp 已直接 #include vm_interpreter.cpp）
g++ -std=c++17 -O2 -Icompiler/core/include \
    verif/tools/anf_micro_gen.cpp \
    compiler/core/src/anf_isa.cpp \
    -o /tmp/anf_micro_gen

# 生成 11 套微指令包 + meta.env + ddr_init.bin + ddr_golden.bin
/tmp/anf_micro_gen /tmp/anf_bundles
```

### 步骤 2 — 运行完整 UVM 1.2 回归

```bash
WORK_DIR=/tmp/xsim_reg \
BUNDLE_DIR=/tmp/anf_bundles \
./verif/scripts/run_regression.sh
```

该命令仅编译一次 XSim 快照，并运行 **24 项内置测试**（`anf_smoke_test`、`anf_fault_test` 以及 11 套微指令包 × 2 种调度模式）。

另行使用 5 个合成 ONNX 检测头各运行两种调度，这 10 次不计入脚本内置的 24 项。详见 [KV260 验收与复核命令](#kv260)。

### 步骤 3 — 加入真实编译的 ONNX 模型（可选）

使用 `anf-cc --verify`（或 `anf compile --verify`）编译任意支持的 ONNX 模型以生成 `ddr_image.bin` 与 `golden_raw.bin`，补充包含 `DDR_SIZE`、`CMD_OFF`、`NUM_INS`、`OUT_OFF`、`OUT_LEN` 的 `meta.env` 文件，并通过 `MODEL_DIR` 传入：

```bash
WORK_DIR=/tmp/xsim_reg \
BUNDLE_DIR=/tmp/anf_bundles \
MODEL_DIR=/path/to/compiled_resnet18 \
./verif/scripts/run_regression.sh
```

### 步骤 4 — 运行单个测例（快速迭代）

```bash
# 首次运行编译快照并执行冒烟测试
WORK_DIR=/tmp/xsim_reg ./verif/scripts/run_xsim.sh anf_smoke_test

# 后续运行通过 SKIP_COMPILE=1 跳过 xvlog/xelab
SKIP_COMPILE=1 WORK_DIR=/tmp/xsim_reg ./verif/scripts/run_xsim.sh anf_fault_test
```

### 步骤 5 — 查看功能覆盖率（`xcrg`）

```bash
xcrg -dir /tmp/xsim_reg/cov_db -report_format text -report_dir /tmp/xsim_reg/cov_rpt
cat /tmp/xsim_reg/cov_rpt/xcrg_func_cov_report.txt
```

> **多测例覆盖率合并提示**：`run_xsim.sh` 传入 `-cov_db_name "${TEST_NAME}"`。当 `run_regression.sh` 多次调用 `anf_bundle_test` 时，各次运行会复用同名数据库 `anf_bundle_test`。如需保留每个微指令包独立的覆盖率库以便跨测例合并（`xcrg -merge_dir`），请在每次调用时覆盖 `-cov_db_name`。

---

### KV260

以下数据来自清理检测头格式前的 300 MHz 双 HP 位流。使用随包 `crowd.jpg`、置信度 0.35 和 IoU 阈值 0.45，YOLOv5s CrowdHuman 写回 37 条记录（592 字节），PS 精筛后剩 36 个候选，NMS 输出 3 个框。ResNet-18 分类直接比对分类结果。修改 RTL 后需重新构建位流并复测。

在发行包的 `qiuckstart/` 目录执行以下命令。第一条命令只检查文件和版本，其余命令需要 KV260。

```bash
bash bench.sh --check
sudo bash bench.sh resnet18 yolov5s_crowdhuman --iters 5
sudo bash classify.sh --no-preview --iters 5
sudo bash detection.sh --no-preview --no-save --iters 5
```

## 4. 内置测试套件清单

| 测例名称 | 调度 / 压测模式 | 验证内容 |
| --- | --- | --- |
| `anf_smoke_test` | `SERIAL` + `OVERLAP`，AXI-Lite `AW`/`W` 偏斜 | `MAGIC`（`0x414E4631`）/ `VERSION`（`0x00010100`）CSR 回读、最小 `LD -> ST -> END` 闭环、`irq_done` 与 `perf[0]`。 |
| `anf_fault_test` | 故障注入及筛选写回中途取消 | 零 `count`、未对齐 `stream_off`、越界 `stream_off`、未知操作码译码故障、未对齐 DMA 偏移、DMA 越界、AXI 读 `SLVERR`、AXI 写 `SLVERR`、运行中 `CANCEL` 排空及故障后干净恢复。 |
| `anf_bundle_test`（`micro_conv_s1`） | `OVERLAP+STRESS` 与 `SERIAL` | 步幅 1 的 3×3 卷积、偏置/缩放尾处理及 URAM Bank 加载/写回。 |
| `anf_bundle_test`（`micro_conv_s2_tdp_lut`） | `OVERLAP+STRESS` 与 `SERIAL` | 基于 4-SubBank TDP 单拍取数的步幅 2 卷积，以及 8 页激活 LUT 加载与查表。 |
| `anf_bundle_test`（`micro_vec_all`） | `OVERLAP+STRESS` 与 `SERIAL` | `nhwc_vec_engine` 算子：MaxPool、AvgPool、逐元素 Add/Sub/Min/Max/Mul（含 `MODE_EW_MUL` 广播）、ReLU 与共享 LUT 路径。 |
| `anf_bundle_test`（`micro_repack_strided`） | `OVERLAP+STRESS` 与 `SERIAL` | `nhwc_repack` 4 像素高速拷贝/切片/拼接路径，以及单像素跨步 / Resize / DepthToSpace 路径。 |
| `anf_bundle_test`（`micro_overlap_chain`） | `OVERLAP+STRESS` 与 `SERIAL` | 多引擎 DAE 依赖链（`LD` + `CONV` + `VEC` + `REPACK` + `ST`），在 AXI 反压下验证并发执行。 |
| `anf_bundle_test`（`micro_lut_reload`） | `OVERLAP+STRESS` 与 `SERIAL` | 超 8 表（12 张 LUT）动态换页、槽位驱逐与重访，交替压测 `CONV(FLAG_ACT_LUT)` 与 `VEC(OP_G_ACT_LUT)`。 |
| `anf_bundle_test`（`micro_add_post_lut`） | `OVERLAP+STRESS` 与 `SERIAL` | 双尺度 `OP_G_EW_ADD` 融合 `FLAG_ACT_LUT` 尾表，覆盖正负饱和与半整数偶舍入边界。 |
| `anf_bundle_test`（`micro_lut_prefetch`） | `OVERLAP+STRESS` 与 `SERIAL` | `K=2` 乒乓暂存预取，在 AXI 反压下压测 10 张 LUT 的驱逐与重访。 |
| `micro_compact` | `OVERLAP+STRESS` 与 `SERIAL` | 部分命中及候选记录内容 |
| `micro_compact_empty` | 两种调度 | 零命中，有效拍数为零 |
| `micro_compact_overflow` | 两种调度 | 完整记录边界和溢出标志 |
| `anf_bundle_test`（经 `MODEL_DIR` 传入真实 ONNX） | `OVERLAP+STRESS` | 端到端神经网络推理（如 ResNet-18），逐字节比对 `anf-cc --verify` 生成的 `golden_raw.bin`。 |

---

## 5. 配置与 Plusarg 参考

### Shell 环境变量（`run_xsim.sh` / `run_regression.sh`）

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RTL_DIR` | `<repo>/hw/rtl` | 覆盖 RTL 源码路径，可将同一套 UVM 回归运行于其他 RTL 快照（例如与 `v1.0.0` 做 A/B 对比）。 |
| `WORK_DIR` | `./xsim_work` 或 `./xsim_reg` | 编译快照、日志（`xsim_<test>.log`）与 `cov_db/` 的工作目录。 |
| `SNAP_NAME` | `anf_uvm_snap` | 展开后的 XSim 快照名。 |
| `SKIP_COMPILE` | `0` | 设为 `1` 可在仅切换 `UVM_TESTNAME` 或 plusarg 时跳过 `xvlog`/`xelab`。 |
| `UVM_VERBOSITY` | `UVM_LOW` | 传递给 `--testplusarg UVM_VERBOSITY=...`（`UVM_LOW`、`UVM_MEDIUM`、`UVM_HIGH`）。 |
| `BUNDLE_DIR` | `${WORK_DIR}/bundles` | 存放 `anf_micro_gen` 生成的 11 套微指令包子目录的路径。 |
| `MODEL_DIR` | *（空）* | 可选目录，包含真实模型编译包（`ddr_image.bin`、`golden_raw.bin`、`meta.env`）。 |

### 运行期 Plusarg（`anf_bundle_test`）

| Plusarg | 类型 | 说明 |
| --- | --- | --- |
| `BUNDLE_DDR=<path>` | 字符串 | 加载至 `ddr_base` 的初始 DDR 二进制镜像路径。 |
| `BUNDLE_GOLDEN=<path>` | 字符串 | 运行结束后用于输出比对的黄金二进制文件路径。 |
| `DDR_SIZE=<bytes>` | 十进制/十六进制 | 分配的 DDR 窗口总字节数（写入 `CSR_DDR_LIMIT`）。 |
| `CMD_OFF=<bytes>` | 十进制/十六进制 | 256-bit ANF-ISA v1 指令流字节偏移（`CSR_STREAM_OFF`）。 |
| `NUM_INS=<count>` | 十进制 | 256-bit 指令条数（`CSR_COUNT`）。 |
| `OUT_OFF=<bytes>` | 十进制/十六进制 | `irq_done` 后需要校验的 DDR 起始字节偏移。 |
| `OUT_LEN=<bytes>` | 十进制 | 需要逐位比对的输出字节长度。 |
| `GOLDEN_OFF=<bytes>` | 十进制/十六进制 | `BUNDLE_GOLDEN` 内部的起始偏移（完整 DDR 黄金镜像为 `OUT_OFF`，原始输出黄金文件为 `0`）。 |
| `OVERLAP=<0\|1>` | 位值 | `0` = `SERIAL`，`1` = `OVERLAP` 调度模式。 |
| `STRESS=<0\|1>` | 位值 | 在 `anf_axi_slave_agent` 中开启随机 AXI4 读/写反压与延迟抖动。 |

---

## 6. 扩展与复用指南

### 新增定向或随机 UVM 测例

1. 在 [`uvm/anf_tests.svh`](../../verif/uvm/anf_tests.svh) 中继承 `anf_base_test`（或新增 `.svh` 并从 [`uvm/anf_uvm_pkg.sv`](../../verif/uvm/anf_uvm_pkg.sv) 引入），使用 `` `uvm_component_utils(my_custom_test) `` 注册。
2. 复用 `anf_base_test` 提供的辅助方法：
   - `env.apply_reset(cycles)`
   - `env.mem.allocate(ddr_base, ddr_limit)`、`env.mem.write_byte(...)`、`env.mem.write_word256(...)`
   - `csr_read(...)`、`csr_write(...)`、`program_and_start(...)`
   - `env.wait_irq_done(timeout_cycles, timed_out)`
   - `env.scb.check_status(...)`、`env.scb.check_ddr_range_eq(...)`、`env.scb.check_ddr_against_file(...)`
3. 通过 `env.rd_cfg` / `env.wr_cfg`（`anf_axi_slave_cfg`）按阶段控制 AXI 压测或故障注入：
   - 设置 `ar_stall_pct`、`r_stall_pct`、`aw_stall_pct`、`w_stall_pct`、`b_delay_max` 启用反压压测。
   - 置位 `inject_err_en = 1` 并配置 `inject_err_beat` / `inject_err_resp = 2'b10`（`SLVERR`）注入总线错误。
4. 立即运行：
   ```bash
   WORK_DIR=/tmp/xsim_reg ./verif/scripts/run_xsim.sh my_custom_test
   ```

### 新增 VM 黄金微指令包

1. 在 [`tools/anf_micro_gen.cpp`](../../verif/tools/anf_micro_gen.cpp) 中新增生成函数：调用 `anf_isa.hpp` 辅助接口构造指令序列，运行 `AnfVm` 生成 `ddr_golden.bin` 并写出 `meta.env`。
2. 重新编译 `anf_micro_gen`、重新生成 `/tmp/anf_bundles`，并将新包名追加至 [`scripts/run_regression.sh`](../../verif/scripts/run_regression.sh) 中的 `MICRO_BUNDLES`。

### 针对其他 RTL 分支/快照执行 A/B 回归

无需复制文件，直接将 `RTL_DIR` 指向任意其他 `hw/rtl` 检出目录即可：

```bash
RTL_DIR=/path/to/rtl_v100/hw/rtl WORK_DIR=/tmp/xsim_v100 BUNDLE_DIR=/tmp/anf_bundles \
    ./verif/scripts/run_regression.sh
```

---

## 7. Vivado 2023.2 XSim 兼容性说明

以下行为已在 **Vivado 2023.2（Build 4029153）** 上实测确认，扩展测试平台时须严格遵守：

- **预编译 UVM 1.2 + XPM**：始终向 `xvlog` 传入 `-L uvm -L xpm`，向 `xelab` 传入 `-L uvm -L xpm -L unisims_ver -L unimacro_ver` 与 `glbl`，以确保 `xpm_memory_sdpram` / `xpm_memory_tdpram` 直接解析，无需手动编译 `xpm_memory.sv`。
- **`UVM_NO_DPI`**：Vivado 2023.2 预编译 UVM 1.2 库默认以 `UVM_NO_DPI` 构建（会打印无害的 `[NO_DPI_TSTNAME]` 与 `[UVM/COMP/NAMECHECK]` 提示）。请**勿**依赖 `uvm_hdl_read`/`uvm_hdl_force` 等 RAL 后门接口；CSR 访问走 AXI4-Lite 前门，信号观测通过虚拟接口完成。
- **约束求解器限制**：禁止在 `constraint` 块内调用 SystemVerilog 系统函数（`$countones`、`$clog2`、`$onehot`，否则会触发 `[XSIM 43-3980]`）；应在 `pre_randomize()` / `post_randomize()` 中计算辅助字段。
- **内置库无害告警**：XSim 2023.2 会打印指向 Xilinx 自带 `xlnx_uvm_package.sv:25994` 的 `[XSIM 43-4468]`（`RANDC variable size more than 8 bits`），源自 Vivado 内置 UVM 库，属无害提示。
- **RTL 包编译顺序**：[`run_xsim.sh`](../../verif/scripts/run_xsim.sh) 会先编译 `hw/rtl/pkg/*.sv` 与 `hw/rtl/if/*.sv`，再编译全部 RTL 模块，与 [`hw/fpga/kv260/tcl/rtl.tcl`](../../hw/fpga/kv260/tcl/rtl.tcl) 保持一致。新增包或接口请统一放在 `hw/rtl/pkg/` 或 `hw/rtl/if/` 下。
