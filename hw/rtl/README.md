# NPU4FPGA Synthesizable RTL (`hw/rtl/`)

**English** · [简体中文](../../docs/rtl/README.zh-CN.md) · [Back to Repository README](../../README.md) · [UVM 1.2 Verification Guide](../../verif/README.md)

This directory contains the board-agnostic, synthesizable **SystemVerilog RTL** for the **NPU4FPGA** (`ANF-ISA v1`) neural processing accelerator, centered on [`anf_npu_top`](top/anf_npu_top.sv).

All RTL adheres strictly to the **Vivado 2023.2 Synthesis safe subset** and is verified for both **300 MHz Out-of-Context (OOC)** and **300 MHz full AMD Kria KV260 Block Design** closure (`xck26-sfvc784-2LV-c`, dual-HP AXI4 + MMCM, zero timing/DRC errors).

---

## 1. Architecture Overview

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

### Key Hardware Parameters

| Subsystem | Configuration |
| --- | --- |
| **Compute Array** | `PP=4 × ICP=16 × OCP=16` WP486 dual-INT8 MAC systolic array (`512` systolic DSP48E2, `1,024` INT8 MACs/cycle), centralized 2-stage `-128` (`8'h80`) illegal-weight guard |
| **Post-Processing** | 64-lane epilogue (`ws_epilogue_64lane`), 8-page × 256-entry 64-lane activation LUT (`32 × RAMB18E2`), 64-byte parallel vector/pooling engine (`nhwc_vec_engine`), 4-pixel / 1-pixel NHWC16 repack engine (`nhwc_repack`) |
| **On-Chip Memory** | `1 MiB` dual-bank 4-SubBank True Dual-Port activation URAM (`32 × URAM288`) + `512 KiB` weight URAM (`16 × URAM288`) + `512 × 256-bit` instruction ring (`4 × RAMB36E2`) |
| **Host & Memory Bus** | 32-bit AXI4-Lite CSR control, 128-bit AXI4 read (HP0, dual-ID instruction + data arbitration), 128-bit AXI4 write (HP1), hardware fault draining & watchdog lock |
| **Vivado 2023.2 300 MHz Signoff** | Full KV260 BD (`anf_kv260_bd`): `WNS +0.006 ns`, `WHS +0.009 ns`, `60,930 LUTs`, `69,602 FFs`, `52 BRAM tiles`, `48 URAM288`, `668 DSP48E2`, `0` DRC errors / critical warnings |

---

## 2. Directory & Module Map

Files must be compiled with `pkg/` and `if/` **before** modules that import or connect them (maintained in [`hw/fpga/kv260/tcl/rtl.tcl`](../fpga/kv260/tcl/rtl.tcl) and [`verif/scripts/run_xsim.sh`](../../verif/scripts/run_xsim.sh)).

### `pkg/` — Packages & Packed Types
| File | Description |
| --- | --- |
| [`pkg/anf_version_pkg.sv`](pkg/anf_version_pkg.sv) | Hardware ABI version (`REG_HW_VERSION`), ISA compatibility (`REG_ISA_COMPAT`), capability bit masks (`REG_ABI_CAPS`), and KV260 board ID mirrored from root [`compat.json`](../../compat.json). |
| [`pkg/anf_isa_pkg.sv`](pkg/anf_isa_pkg.sv) | 256-bit `ANF-ISA v1` instruction structs (`anf_ctrl_t`, `anf_ld_t`, `anf_st_t`, `anf_conv_t`, `anf_vec_t`, `anf_repack_t`) and opcode definitions. |
| [`pkg/anf_rtl_types_pkg.sv`](pkg/anf_rtl_types_pkg.sv) | Synthesizable packed internal command structs (`anf_conv_cmd_t`, `anf_vec_cmd_t`, `anf_repack_cmd_t`, `anf_dma_cmd_t`) passed from `anf_npu_top` to engines. |

### `if/` — Internal Synthesizable Interfaces
| File | Description |
| --- | --- |
| [`if/anf_mem_if.sv`](if/anf_mem_if.sv) | Single-instance parameterized SV `interface` definitions with explicit `modport`s and packed 2D subbank arrays (`anf_act_rd_if`, `anf_act_wr_if`, `anf_wgt_rd_if`, `anf_wgt_wr_if`, `anf_ext_lut_if`, `anf_dma_rd_if`, `anf_dma_wr_if`). |

### `top/` — Top-Level Integration
| File | Description |
| --- | --- |
| [`top/anf_npu_top.sv`](top/anf_npu_top.sv) | Top-level NPU integrating frontend, 4 engines, URAM banks, ACT LUT, 5-domain local reset tree, and registered ACT bank read demuxes. External ports remain flat for Verilog-2001 wrapper compatibility. |

### `frontend/` — Control, Prefetch & DAE Scheduler
| File | Description |
| --- | --- |
| [`frontend/npu_ctrl_csr.sv`](frontend/npu_ctrl_csr.sv) | AXI4-Lite CSR bank (`DOORBELL`, `STATUS`, `DDR_BASE`, `COUNT`, `STREAM_OFF`, `OVERLAP`, `MAGIC` `0x1C`, `DDR_LIMIT`, `VERSION` `0x24`, `ABI_CAPS` `0x28`, `ISA_COMPAT` `0x2C`, `BUILD_GIT` `0x30`, `BUILD_META` `0x34`, `PERF[0..15]`), parameterized by `BUILD_GIT_HI/LO`, `BUILD_FREQ_MHZ`, `BUILD_BOARD_ID`, `BUILD_DUAL_HP`, `BUILD_USE_MMCM`. |
| [`frontend/npu_ifetch_ring.sv`](frontend/npu_ifetch_ring.sv) | 512-entry × 256-bit XPM SDPRAM ring prefetcher with 4 KiB boundary clamping and pre-registered AXI burst length (`n_q`, `len_q`). |
| [`frontend/npu_dae_decode.sv`](frontend/npu_dae_decode.sv) | Instruction legality, bounds, alignment, and stream-end validator. |
| [`frontend/npu_dae_sched.sv`](frontend/npu_dae_sched.sv) | 4-queue (`LD`, `ST`, `CONV`, `VEC`) Dependency-Aware Execution scheduler supporting `SERIAL` and `OVERLAP` issue with bank/resource hazard checks. |

### `axi/` — AXI4 Masters & Data Bridge
| File | Description |
| --- | --- |
| [`axi/npu_axi_rd_arb.sv`](axi/npu_axi_rd_arb.sv) | Dual-ID (`IFETCH` vs `DATA`) AXI4 read channel arbiter sharing HP0. |
| [`axi/npu_axi_rd_master.sv`](axi/npu_axi_rd_master.sv) | Multi-outstanding 128-bit AXI4 read master with `SLVERR`/`DECERR` reporting. |
| [`axi/npu_axi_wr_master.sv`](axi/npu_axi_wr_master.sv) | Multi-outstanding 128-bit AXI4 write master driving HP1. |
| [`axi/nhwc16_dma_subbank_bridge.sv`](axi/nhwc16_dma_subbank_bridge.sv) | Address generator mapping linear/strided DDR transfers to NHWC16 4-SubBank URAM coordinates. |
| [`axi/npu_data_bridge.sv`](axi/npu_data_bridge.sv) | DMA bridge coordinating DDR ↔ ACT_BANK0/1 & WGT_URAM loads/stores, with registered URAM write ports and an 8-entry store skid FIFO. |

### `mem/` — On-Chip URAM & 4-Pixel Fetcher
| File | Description |
| --- | --- |
| [`mem/uram_act_4subbank.sv`](mem/uram_act_4subbank.sv) | 512 KiB activation bank built from 4 × 128-bit True Dual-Port subbanks (`16 × URAM288` via `xpm_memory_tdpram`, 2-cycle native read latency with OREG). |
| [`mem/uram_dp_256b_be.sv`](mem/uram_dp_256b_be.sv) | 512 KiB 256-bit byte-enabled weight URAM (`16 × URAM288` via `xpm_memory_sdpram`). |
| [`mem/act_4pix_fetcher.sv`](mem/act_4pix_fetcher.sv) | 4-pixel NHWC16 fetcher with 4×4 128-bit barrel rotator, 1-cycle TDP stride-2 mode, and 2-cycle stride-2 fallback. |

### `compute/` — WP486 Systolic Convolution Engine
| File | Description |
| --- | --- |
| [`compute/ws_conv_engine.sv`](compute/ws_conv_engine.sv) | Convolution/GEMM controller orchestrating weight/bias preload, spatial tiling, `act_4pix_fetcher`, `ws_systolic_pp4_16x16`, and `ws_epilogue_64lane`. |
| [`compute/ws_systolic_pp4_16x16.sv`](compute/ws_systolic_pp4_16x16.sv) | Quad-pixel (`PP=4`) systolic wrapper pairing two `PP=2` 16×16 arrays with a 2-stage pipelined `-128` (`8'h80`) illegal-weight guard. |
| [`compute/ws_systolic_pp2_16x16.sv`](compute/ws_systolic_pp2_16x16.sv) | Dual-pixel (`PP=2`) 16×16 array with per-group control replication and 4-way per-column shadow weight fanout registers. |
| [`compute/ws_dsp_dual_mac.sv`](compute/ws_dsp_dual_mac.sv) | 16-row WP486 dual-INT8 MAC DSP48E2 column with double-buffered shadow weights (`w_bank0`/`w_bank1`) and split quarter-column write ports. |

### `postproc/` — Epilogue, Activation LUT, Vector & Repack Engines
| File | Description |
| --- | --- |
| [`postproc/ws_epilogue_64lane.sv`](postproc/ws_epilogue_64lane.sv) | 64-lane bias add, requantize (scale + shift + round-half-to-even), ReLU, and shared activation LUT writeback stage. |
| [`postproc/act_lut_64lane_8page.sv`](postproc/act_lut_64lane_8page.sv) | 8-page × 256-entry LUT implemented in 32 × `RAMB18E2` (64 lookups/cycle) with 8-cluster replicated write & bypass pipelines. |
| [`postproc/nhwc_vec_engine.sv`](postproc/nhwc_vec_engine.sv) | 64-byte elementwise (`ADD`, `SUB`, `MIN`, `MAX`, `MUL` with optional broadcast on `MODE_EW_MUL`, `ACT_LUT`) and 16-channel `MAXPOOL`/`AVGPOOL` engine. |
| [`postproc/nhwc_repack.sv`](postproc/nhwc_repack.sv) | NHWC16 tensor repack engine (4-pixel fast copy/slice/concat + 1-pixel Resize / DepthToSpace). |

---

### Candidate writeback

[`nhwc_anchor_compactor.sv`](axi/nhwc_anchor_compactor.sv) sits in the store path of `npu_data_bridge`. It filters INT8 scores between `st_fifo` and the write DMA and packs whole records. The PS decodes geometry and evaluates IoU. The compiler uses ST suboperation 3 in the existing 256-bit instruction and requires capability bit 6.

- `0x38` bit 8 enables a global signed INT8 override in bits 7–0. Clear it to use per-head compiled thresholds.
- `0x3C` bits 19–0 count valid 16-byte beats. Discard a frame if bit 31 indicates overflow. A record that would exceed capacity is never partially emitted.
- The 300 MHz build before the detection format changes used 63,003 LUTs and 70,563 FFs. WNS was 0.000 ns. Setup slack was zero at report precision. Repeat timing sign-off for the current RTL. See [KV260 results](../../verif/README.md#kv260).

## 3. Vivado 2023.2 Boundary & Synthesis Rules

When modifying `hw/rtl/`, preserve these Vivado 2023.2 constraints (empirically verified in synthesis and full KV260 Block Design):

1. **Flat Block Design Boundary**: Vivado IP Integrator (Module Reference) rejects `.sv` tops and rejects `interface` / `struct` ports (`[IP_Flow 19-4824]` / `[IP_Flow 19-4837]`). Keep [`hw/fpga/kv260/wrapper/anf_npu_wrapper.v`](../fpga/kv260/wrapper/anf_npu_wrapper.v) as a flat Verilog-2001 shell carrying `X_INTERFACE_INFO`, and keep `anf_npu_top.sv` external ports flat.
2. **No Interface Arrays Across `modport`**: Never instantiate an array of interfaces passed into a submodule `modport` (triggers `[Synth 8-6038]` in Vivado 2023.2). Always declare single named interface instances and place packed 2D arrays inside the interface (`logic [3:0][SB_AW-1:0] addr`).
3. **Compile Order**: `anf_isa_pkg.sv`, `anf_rtl_types_pkg.sv`, and `anf_mem_if.sv` must precede all RTL modules in both `rtl.tcl` and `verif/scripts/run_xsim.sh`.

---

## 4. 300 MHz Timing Architecture & Modification Guardrails

The RTL contains intentional retiming, fanout-replication, and pipeline-alignment structures that lifted KV260 timing from `250 MHz (+0.002 ns)` to `300 MHz (+0.006 ns)` while reducing LUTs and DSPs. Every critical site is annotated in source with a **`[TIMING-CRITICAL @ 300 MHz]`** Doxygen banner. **Review the invariants below before editing any of these modules:**

| Invariant / Guardrail | Affected Modules | Why It Exists & What Breaks If Removed |
| --- | --- | --- |
| **3-Cycle ACT URAM Read Latency Contract** | `anf_npu_top.sv`, `act_4pix_fetcher.sv`, `ws_conv_engine.sv`, `nhwc_repack.sv`, `nhwc_vec_engine.sv`, `npu_data_bridge.sv` | `comp_act_dout_r`, `cv_rd1_dout_r`, and `dma_act_dout_r` add 1 register stage after the 2-cycle `URAM288` OREG (`2 + 1 = 3` cycles bank read latency). All 5 consumers (`act_4pix_fetcher.d0..d3`, `ws_conv_engine.ad1..ad5` & 1-cycle `ST_PRE_W0`, `nhwc_repack.d0..d3` & `drain_cnt=5`, `nhwc_vec_engine.pd0..pd4` & `ST_POOL_D0`/`ST_EW_WAIT`/`ST_EW_WAIT2`, `npu_data_bridge.st_pipe0..3`) are cycle-locked to this exact depth. Changing one side without the others corrupts data alignment. |
| **5-Domain Reset Tree with `max_fanout = 64`** | `anf_npu_top.sv` + data arrays across engines | Splits soft-reset into `rst_{conv,vec,repack,dma,bank}_n` and removes async resets from wide datapath arrays (`>4,600` FFs). **Never** replace `(* max_fanout = 64 *)` with `(* dont_touch = "yes" *)`: in Vivado 2023.2, `dont_touch` blocks auto-cloning and degrades WNS by `>0.25 ns`. |
| **4-Way / 8-Way Replicated Controls (`dont_touch`)** | `nhwc_vec_engine.sv`, `act_lut_64lane_8page.sv`, `ws_systolic_pp2_16x16.sv`, `ws_dsp_dual_mac.sv` | Keeps `r_bcast_sb[0:3]`, `r_mode_g[0:3]`, `r_kw_g[0:7]`, `mul_round_g[0:7]`, LUT `wr_*_g[0:7]`/`bypass_en_g[0:7]`, and systolic `w_{lo,hi}_g{0,1}` separate so Vivado does not re-merge identical flops into chip-spanning high-fanout nets. Note `act_lut_64lane_8page` requires the extra `WRITE_DRAIN` state to flush the last 2 bytes of every page load. |
| **2-Stage `-128` Weight Check** | `ws_systolic_pp4_16x16.sv` | Splits 32-byte `8'h80` detection into 8 × 4-byte groups (`neg128_grp`) before the A/B fanout register and reduces after it, breaking a 6-LUT `WGT_URAM -> w_we` path with zero extra load cycles. |
| **Split Shift/Saturate & Running Pool Accumulators** | `nhwc_vec_engine.sv` | `ST_MUL_SHIFT` → `ST_MUL_SAT` breaks an 8-level 64-lane shift+compare chain; `win_y_base`/`win_x_base` replace two DSP48E2 multiplies in `ST_POOL_INIT1`. |
| **Registered Request/Busy & Precomputed Bounds** | `ws_conv_engine.sv`, `nhwc_repack.sv`, `nhwc_vec_engine.sv`, `npu_data_bridge.sv`, `npu_ifetch_ring.sv`, `anf_npu_top.sv` | Dedicated `busy_r` (`dont_touch`), registered `wgt_wr_*_r`/`act_rd_*_r`, `RP_SETUP3` DSP split, `r_last_grp`, `at_last`, and `npu_ifetch_ring` `n_q`/`len_q` remove deep combinational cones on URAM/AXI boundaries. |

---

## 5. Verification & Build Entry Points

- **Functional & Protocol Regression (Vivado 2023.2 XSim UVM 1.2)**: See [`verif/README.md`](../../verif/README.md).
- **Out-of-Context Timing Check (Vivado 2023.2)**:
  ```bash
  vivado -mode batch -source hw/fpga/kv260/tcl/ooc.tcl
  ```
- **Full KV260 Block Design & Bitstream (`250 MHz` direct `pl_clk0` or `300 MHz` via MMCM)**:
  ```bash
  vivado -mode batch -source hw/fpga/kv260/tcl/build_kv260.tcl -tclargs 300 1
  ```
