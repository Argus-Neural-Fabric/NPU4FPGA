# NPU4FPGA 可综合 RTL（`hw/rtl/`）

[English](../../hw/rtl/README.md) · **简体中文** · [返回仓库 README](../overview/README.zh-CN.md) · [UVM 1.2 验证指南](../verif/README.zh-CN.md)

本目录包含面向 **NPU4FPGA**（`ANF-ISA v1`）神经网络加速器的板卡无关、可综合 **SystemVerilog RTL**，核心顶层为 [`anf_npu_top`](../../hw/rtl/top/anf_npu_top.sv)。

全部 RTL 严格遵循 **Vivado 2023.2 综合安全子集**，并已通过 **300 MHz OOC（Out-of-Context）** 与 **300 MHz 完整 AMD Kria KV260 Block Design** 时序收敛验证（`xck26-sfvc784-2LV-c`，双 HP AXI4 + MMCM，零时序与 DRC 错误）。

---

## 1. 架构概览

```text
                       +-------------------------------------------+
  AXI4-Lite (CSR) ---->|  npu_ctrl_csr / npu_ifetch_ring /         |
  (from PS HPM0)       |  npu_dae_decode / npu_dae_sched (4 queues)|
                       +-----+--------+-----------+-----------+----+
                             | LD/ST  | CONV      | VEC/LUT   | REPACK
                             v        v           v           v
  AXI4 RD (HP0) <===> npu_data_bridge  ws_conv_engine  nhwc_vec_engine  nhwc_repack
  AXI4 WR (HP1) <===>  (nhwc16_dma_    |  |-- act_4pix_fetcher          |
                       subbank_bridge) |  |-- ws_systolic_pp4_16x16     |
                             |         |  |   (2 x pp2 x 16 cols)       |
                             |         |  |-- ws_epilogue_64lane        |
                             |         |          |                     |
                             |         +----+-----+----+----------------+
                             |              |          |
                             |              v          v
                             |         act_lut_64lane_8page (32 x RAMB18E2)
                             |              |
                             +------+-------+--------------------------+
                                    v                                  v
                       ACT_BANK0 / ACT_BANK1                   WGT_URAM (512 KiB)
                       (2 x 512 KiB, 4-SubBank TDP,            uram_dp_256b_be
                        32 x URAM288, +1-cyc top demux reg)    (16 x URAM288)
```

### 关键硬件参数

| 子系统 | 配置 |
| --- | --- |
| **计算阵列** | `PP=4 × ICP=16 × OCP=16` WP486 双 INT8 MAC 脉动阵列（`512` 颗阵列 DSP48E2，`1,024` INT8 MACs/cycle），集中式 2 级 `-128`（`8'h80`）非法权重守卫 |
| **后处理单元** | 64 路尾处理（`ws_epilogue_64lane`）、8 页 × 256 项 64 路激活 LUT（`32 × RAMB18E2`）、64 字节并行向量/池化引擎（`nhwc_vec_engine`）、4 像素 / 单像素 NHWC16 重排引擎（`nhwc_repack`） |
| **片上存储** | `1 MiB` 双 Bank 4-SubBank 真双口激活 URAM（`32 × URAM288`）+ `512 KiB` 权重 URAM（`16 × URAM288`）+ `512 × 256-bit` 环形取指缓存（`4 × RAMB36E2`） |
| **主机与存储总线** | 32-bit AXI4-Lite CSR 控制、128-bit AXI4 读接口（HP0，指令与数据双 ID 仲裁）、128-bit AXI4 写接口（HP1）、硬件故障排空与看门狗锁定 |
| **Vivado 2023.2 300 MHz 签核** | 完整 KV260 BD（`anf_kv260_bd`）：`WNS +0.006 ns`、`WHS +0.009 ns`、`60,930 LUTs`、`69,602 FFs`、`52` BRAM tiles、`48 URAM288`、`668 DSP48E2`、`0` DRC Error / Critical Warning |

---

## 2. 目录与模块映射

`pkg/` 与 `if/` 中的文件必须在所有导入或连接它们的模块**之前**编译（由 [`hw/fpga/kv260/tcl/rtl.tcl`](../../hw/fpga/kv260/tcl/rtl.tcl) 与 [`verif/scripts/run_xsim.sh`](../../verif/scripts/run_xsim.sh) 统一维护）。

### `pkg/` — 包定义与打包结构体
| 文件 | 说明 |
| --- | --- |
| [`pkg/anf_version_pkg.sv`](../../hw/rtl/pkg/anf_version_pkg.sv) | 硬件 ABI 版本（`REG_HW_VERSION`）、ISA 兼容字段（`REG_ISA_COMPAT`）、能力位掩码（`REG_ABI_CAPS`）与 KV260 板型 ID，与根目录 [`compat.json`](../../compat.json) 保持一致。 |
| [`pkg/anf_isa_pkg.sv`](../../hw/rtl/pkg/anf_isa_pkg.sv) | 256-bit `ANF-ISA v1` 指令结构体（`anf_ctrl_t`、`anf_ld_t`、`anf_st_t`、`anf_conv_t`、`anf_vec_t`、`anf_repack_t`）与操作码定义。 |
| [`pkg/anf_rtl_types_pkg.sv`](../../hw/rtl/pkg/anf_rtl_types_pkg.sv) | 从 `anf_npu_top` 下发至各引擎的可综合打包内部命令结构体（`anf_conv_cmd_t`、`anf_vec_cmd_t`、`anf_repack_cmd_t`、`anf_dma_cmd_t`）。 |

### `if/` — 内部可综合接口
| 文件 | 说明 |
| --- | --- |
| [`if/anf_mem_if.sv`](../../hw/rtl/if/anf_mem_if.sv) | 单实例参数化 SV `interface` 定义，配备显式 `modport` 与打包二维子体数组（`anf_act_rd_if`、`anf_act_wr_if`、`anf_wgt_rd_if`、`anf_wgt_wr_if`、`anf_ext_lut_if`、`anf_dma_rd_if`、`anf_dma_wr_if`）。 |

### `top/` — 顶层集成
| 文件 | 说明 |
| --- | --- |
| [`top/anf_npu_top.sv`](../../hw/rtl/top/anf_npu_top.sv) | 顶层 NPU，集成前端、4 个计算/搬运引擎、URAM Bank、激活 LUT、5 域局部复位树及寄存化 ACT Bank 读解复用。外部端口保持扁平，以兼容 Verilog-2001 封装层。 |

### `frontend/` — 控制、预取与 DAE 调度器
| 文件 | 说明 |
| --- | --- |
| [`frontend/npu_ctrl_csr.sv`](../../hw/rtl/frontend/npu_ctrl_csr.sv) | AXI4-Lite CSR 寄存器组（`DOORBELL`、`STATUS`、`DDR_BASE`、`COUNT`、`STREAM_OFF`、`OVERLAP`、`MAGIC` `0x1C`、`DDR_LIMIT`、`VERSION` `0x24`、`ABI_CAPS` `0x28`、`ISA_COMPAT` `0x2C`、`BUILD_GIT` `0x30`、`BUILD_META` `0x34`、`PERF[0..15]`），支持 `BUILD_GIT_HI/LO`、`BUILD_FREQ_MHZ`、`BUILD_BOARD_ID`、`BUILD_DUAL_HP`、`BUILD_USE_MMCM` 参数注入。 |
| [`frontend/npu_ifetch_ring.sv`](../../hw/rtl/frontend/npu_ifetch_ring.sv) | 512 项 × 256-bit XPM SDPRAM 环形指令预取器，具备 4 KiB 边界截断与预寄存 AXI 突发长度（`n_q`、`len_q`）。 |
| [`frontend/npu_dae_decode.sv`](../../hw/rtl/frontend/npu_dae_decode.sv) | 指令合法性、边界、对齐及指令流结束检查器。 |
| [`frontend/npu_dae_sched.sv`](../../hw/rtl/frontend/npu_dae_sched.sv) | 四队列（`LD`、`ST`、`CONV`、`VEC`）依赖感知调度器，支持 `SERIAL` 与 `OVERLAP` 发射及 Bank/资源冲突检测。 |

### `axi/` — AXI4 主接口与数据桥
| 文件 | 说明 |
| --- | --- |
| [`axi/npu_axi_rd_arb.sv`](../../hw/rtl/axi/npu_axi_rd_arb.sv) | 共享 HP0 的双 ID（`IFETCH` 与 `DATA`）AXI4 读通道仲裁器。 |
| [`axi/npu_axi_rd_master.sv`](../../hw/rtl/axi/npu_axi_rd_master.sv) | 支持多未完成事务的 128-bit AXI4 读主接口，带 `SLVERR`/`DECERR` 异常上报。 |
| [`axi/npu_axi_wr_master.sv`](../../hw/rtl/axi/npu_axi_wr_master.sv) | 驱动 HP1 的多未完成事务 128-bit AXI4 写主接口。 |
| [`axi/nhwc16_dma_subbank_bridge.sv`](../../hw/rtl/axi/nhwc16_dma_subbank_bridge.sv) | 地址生成器，将线性或跨步 DDR 传输映射为 NHWC16 四子体 URAM 坐标。 |
| [`axi/npu_data_bridge.sv`](../../hw/rtl/axi/npu_data_bridge.sv) | 协调 DDR ↔ ACT_BANK0/1 与 WGT_URAM 搬运的 DMA 数据桥，配备寄存化 URAM 写端口与 8 深度写回缓冲 FIFO（skid FIFO）。 |

### `mem/` — 片上 URAM 与 4 像素取数器
| 文件 | 说明 |
| --- | --- |
| [`mem/uram_act_4subbank.sv`](../../hw/rtl/mem/uram_act_4subbank.sv) | 512 KiB 激活 Bank，由 4 × 128-bit 真双口子体构成（基于 `xpm_memory_tdpram` 的 `16 × URAM288`，启用 OREG 时原生读延迟为 2 周期）。 |
| [`mem/uram_dp_256b_be.sv`](../../hw/rtl/mem/uram_dp_256b_be.sv) | 512 KiB 256-bit 字节使能权重 URAM（基于 `xpm_memory_sdpram` 的 `16 × URAM288`）。 |
| [`mem/act_4pix_fetcher.sv`](../../hw/rtl/mem/act_4pix_fetcher.sv) | 4 像素 NHWC16 取数器，集成 4×4 128-bit 桶形旋转器、1 周期 TDP stride-2 模式及 2 周期 stride-2 回退模式。 |

### `compute/` — WP486 脉动卷积引擎
| 文件 | 说明 |
| --- | --- |
| [`compute/ws_conv_engine.sv`](../../hw/rtl/compute/ws_conv_engine.sv) | 卷积/GEMM 主控，调度权重与偏置预装载、空间分块、`act_4pix_fetcher`、`ws_systolic_pp4_16x16` 与 `ws_epilogue_64lane`。 |
| [`compute/ws_systolic_pp4_16x16.sv`](../../hw/rtl/compute/ws_systolic_pp4_16x16.sv) | 四像素（`PP=4`）脉动阵列封装，组合两个 `PP=2` 16×16 阵列并集成 2 级流水化 `-128`（`8'h80`）非法权重守卫。 |
| [`compute/ws_systolic_pp2_16x16.sv`](../../hw/rtl/compute/ws_systolic_pp2_16x16.sv) | 双像素（`PP=2`）16×16 阵列，具备分组控制复制与每列 4 路影子权重扇出寄存器。 |
| [`compute/ws_dsp_dual_mac.sv`](../../hw/rtl/compute/ws_dsp_dual_mac.sv) | 16 行 WP486 双 INT8 MAC DSP48E2 列单元，带双缓冲影子权重（`w_bank0`/`w_bank1`）与四分列独立写端口。 |

### `postproc/` — 尾处理、激活 LUT、向量与重排引擎
| 文件 | 说明 |
| --- | --- |
| [`postproc/ws_epilogue_64lane.sv`](../../hw/rtl/postproc/ws_epilogue_64lane.sv) | 64 路偏置加、重量化（缩放 + 移位 + 偶舍入）、ReLU 与共享激活 LUT 写回级。 |
| [`postproc/act_lut_64lane_8page.sv`](../../hw/rtl/postproc/act_lut_64lane_8page.sv) | 基于 32 × `RAMB18E2` 实现的 8 页 × 256 项 LUT（每周期 64 路查表），配备 8 簇复制写与旁路流水线。 |
| [`postproc/nhwc_vec_engine.sv`](../../hw/rtl/postproc/nhwc_vec_engine.sv) | 64 字节逐元素运算（`ADD`、`SUB`、`MIN`、`MAX`、`MUL` 含 `MODE_EW_MUL` 可选广播、`ACT_LUT`）与 16 通道 `MAXPOOL`/`AVGPOOL` 引擎。 |
| [`postproc/nhwc_repack.sv`](../../hw/rtl/postproc/nhwc_repack.sv) | NHWC16 张量重排引擎（4 像素高速拷贝/切片/拼接 + 单像素 Resize / DepthToSpace）。 |

---

### 候选记录写回

[`nhwc_anchor_compactor.sv`](../../hw/rtl/axi/nhwc_anchor_compactor.sv) 位于 `npu_data_bridge` 的存储通路，从 `st_fifo` 取数，在送入写 DMA 前筛选 INT8 分数并打包完整记录。PS 负责几何解码和 IoU 计算。编译器沿用 256 位指令，使用 ST 子操作 3，要求硬件能力位 6。

- `0x38` 的位 8 使能全局覆盖值，低 8 位为有符号 INT8。关闭后使用各检测头的编译阈值。
- `0x3C` 低 20 位记录有效拍数，每拍 16 字节。位 31 置位表示溢出，应丢弃本帧。空间不足时不会写入半条记录。
- 检测头格式调整前的 300 MHz 实现使用 63,003 个 LUT、70,563 个 FF，WNS 为 0.000 ns。该构建的建立时间余量按报告精度为零。当前 RTL 需重新签核。详见[KV260 验收记录](../verif/README.zh-CN.md#kv260)。

## 3. Vivado 2023.2 边界与综合规范

修改 `hw/rtl/` 时须严格保持以下经 Vivado 2023.2 综合与完整 KV260 Block Design 实测确认的边界约束：

1. **扁平 Block Design 边界**：Vivado IP Integrator（Module Reference）拒绝 `.sv` 顶层，且拒绝端口上出现 `interface` / `struct`（触发 `[IP_Flow 19-4824]` / `[IP_Flow 19-4837]`）。请保持 [`hw/fpga/kv260/wrapper/anf_npu_wrapper.v`](../../hw/fpga/kv260/wrapper/anf_npu_wrapper.v) 为携带 `X_INTERFACE_INFO` 的扁平 Verilog-2001 外壳，并保持 `anf_npu_top.sv` 外部端口扁平。
2. **禁止经 `modport` 传递接口数组**：切勿将接口数组传入子模块 `modport`（在 Vivado 2023.2 中会触发 `[Synth 8-6038]`）。应始终声明具名单个接口实例，并在接口内部使用打包二维数组（如 `logic [3:0][SB_AW-1:0] addr`）。
3. **编译顺序**：在 `rtl.tcl` 与 `verif/scripts/run_xsim.sh` 中，`anf_isa_pkg.sv`、`anf_rtl_types_pkg.sv` 与 `anf_mem_if.sv` 必须位于全部 RTL 模块之前。

---

## 4. 300 MHz 时序架构与修改护栏

RTL 中包含若干刻意设计的重定时、扇出复制与流水对齐结构，将 KV260 时序从 `250 MHz (+0.002 ns)` 提升至 `300 MHz (+0.006 ns)` 并同时降低了 LUT 与 DSP 占用。源码中每处关键位置均标注有 **`[TIMING-CRITICAL @ 300 MHz]`** Doxygen 警示横幅。**编辑以下任何模块前，请务必先核对下列不变量：**

| 不变量 / 护栏 | 涉及模块 | 设计原因与破坏后果 |
| --- | --- | --- |
| **3 周期 ACT URAM 读延迟契约** | `anf_npu_top.sv`、`act_4pix_fetcher.sv`、`ws_conv_engine.sv`、`nhwc_repack.sv`、`nhwc_vec_engine.sv`、`npu_data_bridge.sv` | `comp_act_dout_r`、`cv_rd1_dout_r` 与 `dma_act_dout_r` 在 2 周期 `URAM288` OREG 之后增加 1 级寄存（`2 + 1 = 3` 周期 Bank 读延迟）。全部 5 个消费端（`act_4pix_fetcher.d0..d3`、`ws_conv_engine.ad1..ad5` 与 1 周期 `ST_PRE_W0`、`nhwc_repack.d0..d3` 与 `drain_cnt=5`、`nhwc_vec_engine.pd0..pd4` 与 `ST_POOL_D0`/`ST_EW_WAIT`/`ST_EW_WAIT2`、`npu_data_bridge.st_pipe0..3`）均逐周期锁定于该深度；仅改一侧将导致数据错位。 |
| **5 域复位树与 `max_fanout = 64`** | `anf_npu_top.sv` 及各引擎数据阵列 | 将软复位拆分为 `rst_{conv,vec,repack,dma,bank}_n` 并移除宽数据通路阵列的异步复位（`>4,600` FFs）。**切勿**将 `(* max_fanout = 64 *)` 替换为 `(* dont_touch = "yes" *)`：在 Vivado 2023.2 中 `dont_touch` 会阻止自动复制，导致 WNS 恶化 `>0.25 ns`。 |
| **4 路 / 8 路复制控制信号（`dont_touch`）** | `nhwc_vec_engine.sv`、`act_lut_64lane_8page.sv`、`ws_systolic_pp2_16x16.sv`、`ws_dsp_dual_mac.sv` | 保持 `r_bcast_sb[0:3]`、`r_mode_g[0:3]`、`r_kw_g[0:7]`、`mul_round_g[0:7]`、LUT `wr_*_g[0:7]`/`bypass_en_g[0:7]` 与脉动阵列 `w_{lo,hi}_g{0,1}` 独立，防止 Vivado 将等价触发器重新合并为跨芯片高扇出网络。注意 `act_lut_64lane_8page` 需要额外的 `WRITE_DRAIN` 状态冲刷每页装载的最后 2 字节。 |
| **2 级 `-128` 权重检查** | `ws_systolic_pp4_16x16.sv` | 在 A/B 扇出寄存器之前将 32 字节 `8'h80` 检测拆为 8 × 4 字节分组（`neg128_grp`），寄存后再归约，在不增加任何装载周期的前提下打断 6-LUT 的 `WGT_URAM -> w_we` 关键路径。 |
| **移位/饱和拆分与递推池化累加器** | `nhwc_vec_engine.sv` | `ST_MUL_SHIFT` → `ST_MUL_SAT` 打断 8 级 64 路移位+比较组合链；`win_y_base`/`win_x_base` 替代 `ST_POOL_INIT1` 中的两颗 DSP48E2 乘法器。 |
| **寄存化请求/忙标志与预计算边界** | `ws_conv_engine.sv`、`nhwc_repack.sv`、`nhwc_vec_engine.sv`、`npu_data_bridge.sv`、`npu_ifetch_ring.sv`、`anf_npu_top.sv` | 专用 `busy_r`（`dont_touch`）、寄存化 `wgt_wr_*_r`/`act_rd_*_r`、`RP_SETUP3` DSP 拆分、`r_last_grp`、`at_last` 以及 `npu_ifetch_ring` 的 `n_q`/`len_q` 消除 URAM/AXI 边界上的深组合逻辑锥。 |

---

## 5. 验证与构建入口

- **功能与协议回归（Vivado 2023.2 XSim UVM 1.2）**：参阅 [UVM 1.2 验证指南](../verif/README.zh-CN.md)。
- **OOC 时序检查（Vivado 2023.2）**：
  ```bash
  vivado -mode batch -source hw/fpga/kv260/tcl/ooc.tcl
  ```
- **完整 KV260 Block Design 与位流构建（`250 MHz` 原生 `pl_clk0` 或 `300 MHz` MMCM）**：
  ```bash
  vivado -mode batch -source hw/fpga/kv260/tcl/build_kv260.tcl -tclargs 300 1
  ```
