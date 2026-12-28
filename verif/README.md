# NPU4FPGA Verification Suite (`verif/`)

**English** · [简体中文](../docs/verif/README.zh-CN.md) · [Back to Repository README](../README.md) · [RTL Architecture Guide](../hw/rtl/README.md)

This directory contains a standalone, **cycle-decoupled UVM 1.2 verification framework** for [`anf_npu_top`](../hw/rtl/top/anf_npu_top.sv), engineered specifically for **Vivado 2023.2 XSim** (`xvlog`/`xelab`/`xsim` with precompiled `-L uvm -L xpm` and `glbl`).

It is designed as a reusable verification harness so developers can refactor internal RTL interfaces, add pipeline stages, or retune timing (e.g., 250 MHz → 300 MHz) without maintaining brittle cycle-exact waveform golden files.

---

## 1. Design Philosophy

1. **Cycle-Decoupled Checking**: The scoreboard validates **CSR status/fault codes**, **AXI protocol & transaction integrity**, and **final DDR memory images** rather than cycle-by-cycle internal waveforms. Any RTL retiming or pipeline-depth change that preserves ISA semantics passes regression automatically.
2. **Two-Tier Golden Model**:
   - **Tier 1 — Functional / ISA / End-to-End Model Regression**: Reuses the repository's C++17 functional interpreter [`AnfVm`](../compiler/core/src/vm_interpreter.cpp) offline via [`verif/tools/anf_micro_gen.cpp`](tools/anf_micro_gen.cpp) (for targeted ISA micro-bundles) and `anf-cc --verify` (for full ONNX networks such as ResNet-18) to generate initial DDR images and bit-exact golden DDR outputs.
   - **Tier 2 — Hardware Protocol & Exception Boundaries**: [`anf_fault_test`](uvm/anf_tests.svh) exercises hardware-only safety semantics (CSR misconfiguration, decode faults, stream/DDR overlap checks, AXI read/write `SLVERR`, mid-flight `CANCEL` draining, and clean post-fault recovery) that sit below the functional VM abstraction.
3. **Vivado 2023.2 XSim Safe Subset**: Strictly avoids unsupported XSim constructs (no system functions inside `constraint` blocks, no `uvm_hdl` DPI backdoor under `UVM_NO_DPI`, `covergroup` isolated in a non-parameterized `uvm_subscriber`, and native `-L xpm` + `glbl` linkage for `xpm_memory_*`).

---

## 2. Framework Architecture & Directory Layout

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

| Path | Role |
| --- | --- |
| [`tb/tb_anf_npu_top.sv`](tb/tb_anf_npu_top.sv) | Top-level testbench instantiating `anf_npu_top`, clock generator, virtual interfaces, `uvm_config_db` registration, and `run_test()`. |
| [`tb/anf_ctrl_if.sv`](tb/anf_ctrl_if.sv) | Reset and `irq_done` control interface. |
| [`tb/anf_axil_if.sv`](tb/anf_axil_if.sv) | 32-bit AXI4-Lite CSR control bus interface. |
| [`tb/anf_axi_rd_if.sv`](tb/anf_axi_rd_if.sv) | 128-bit AXI4 read channel interface (HP0, dual-ID instruction + data). |
| [`tb/anf_axi_wr_if.sv`](tb/anf_axi_wr_if.sv) | 128-bit AXI4 write channel interface (HP1). |
| [`uvm/anf_uvm_pkg.sv`](uvm/anf_uvm_pkg.sv) | UVM 1.2 package importing `uvm_pkg::*` and `anf_isa_pkg::*`, including all `.svh` components in dependency order. |
| [`uvm/anf_mem_model.svh`](uvm/anf_mem_model.svh) | Sparse byte-addressable DDR4 memory model supporting binary file load, golden comparison, and 256-bit instruction word writes. |
| [`uvm/anf_axil_agent.svh`](uvm/anf_axil_agent.svh) | AXI4-Lite master driver/sequencer/monitor supporting configurable `AW`/`W` arrival skew (`skew` field) to stress CSR write handshakes. |
| [`uvm/anf_axi_slave_agent.svh`](uvm/anf_axi_slave_agent.svh) | AXI4 read & write slave agents backed by `anf_mem_model`, with configurable `anf_axi_slave_cfg` for randomized ready/valid backpressure, burst latency jitter, and targeted `SLVERR` fault injection. |
| [`uvm/anf_scoreboard.svh`](uvm/anf_scoreboard.svh) | Cycle-decoupled checker comparing CSR status fields (`completed`, `busy`, `err`, `locked`, `cause`), AXI burst counts/responses, and DDR output byte ranges against golden files or in-memory regions. |
| [`uvm/anf_cov_subscriber.svh`](uvm/anf_cov_subscriber.svh) | Non-parameterized `uvm_subscriber` holding `cg_axi` functional coverage (`cp_dir`, `cp_id`, `cp_len`, `cp_resp`, `cx_dir_len`). |
| [`uvm/anf_env.svh`](uvm/anf_env.svh) | Top UVM environment wiring agents, memory model, scoreboard, coverage subscriber, reset helper (`apply_reset`), and IRQ waiter (`wait_irq_done`). |
| [`uvm/anf_base_seq.svh`](uvm/anf_base_seq.svh) | Reusable AXI4-Lite CSR read/write sequences (`anf_csr_rd_seq`, `anf_csr_wr_seq`). |
| [`uvm/anf_tests.svh`](uvm/anf_tests.svh) | Base test class (`anf_base_test`) with CSR/ISA helpers plus `anf_smoke_test`, `anf_fault_test`, and `anf_bundle_test`. |
| [`tools/anf_micro_gen.cpp`](tools/anf_micro_gen.cpp) | Standalone C++17 stimulus generator reusing `compiler/core/src/vm_interpreter.cpp` (via `#include`) and linking `compiler/core/src/anf_isa.cpp` to emit 11 micro-ISA bundles with VM-computed golden DDR images. |
| [`scripts/run_xsim.sh`](scripts/run_xsim.sh) | Single-test Vivado 2023.2 XSim compile (`xvlog`), elaborate (`xelab`), simulate (`xsim`), and UVM error-check driver. |
| [`scripts/run_regression.sh`](scripts/run_regression.sh) | Full regression runner executing smoke, fault suite, all 11 micro-ISA bundles (`OVERLAP+STRESS` and `SERIAL`), and optional real ONNX bundles. |

---

## 3. Quick Start (Linux + Vivado 2023.2)

### Prerequisites

- **Vivado 2023.2** (with `xvlog`, `xelab`, `xsim`, `xcrg` on `PATH` via `settings64.sh`)
- **GCC / G++** with C++17 support (`g++ >= 9`) for building `anf_micro_gen`

### Step 1 — Generate VM-Golden Micro-ISA Bundles

```bash
source /tools/Xilinx/Vitis/2023.2/settings64.sh

# Build offline micro-ISA generator (anf_micro_gen.cpp directly includes vm_interpreter.cpp)
g++ -std=c++17 -O2 -Icompiler/core/include \
    verif/tools/anf_micro_gen.cpp \
    compiler/core/src/anf_isa.cpp \
    -o /tmp/anf_micro_gen

# Emit 11 micro-ISA bundles + meta.env + ddr_init.bin + ddr_golden.bin
/tmp/anf_micro_gen /tmp/anf_bundles
```

### Step 2 — Run the Full UVM 1.2 Regression

```bash
WORK_DIR=/tmp/xsim_reg \
BUNDLE_DIR=/tmp/anf_bundles \
./verif/scripts/run_regression.sh
```

This compiles the XSim snapshot once and runs **24 built-in tests** (`anf_smoke_test`, `anf_fault_test`, and 11 micro-ISA bundles × 2 scheduling modes).

Five synthetic ONNX fixtures were run separately under both schedules. These ten runs are additional to the built-in 24. See [KV260 validation and reproduction commands](#kv260).

### Step 3 — Include a Real Compiled ONNX Model (Optional)

Compile any supported ONNX model with `anf-cc --verify` (or `anf compile --verify`) so that `ddr_image.bin` and `golden_raw.bin` are emitted, add a `meta.env` file (`DDR_SIZE`, `CMD_OFF`, `NUM_INS`, `OUT_OFF`, `OUT_LEN`), and pass `MODEL_DIR`:

```bash
WORK_DIR=/tmp/xsim_reg \
BUNDLE_DIR=/tmp/anf_bundles \
MODEL_DIR=/path/to/compiled_resnet18 \
./verif/scripts/run_regression.sh
```

### Step 4 — Run a Single Test (Fast Iteration)

```bash
# First run compiles snapshot and runs smoke test
WORK_DIR=/tmp/xsim_reg ./verif/scripts/run_xsim.sh anf_smoke_test

# Subsequent runs skip xvlog/xelab via SKIP_COMPILE=1
SKIP_COMPILE=1 WORK_DIR=/tmp/xsim_reg ./verif/scripts/run_xsim.sh anf_fault_test
```

### Step 5 — Inspect Functional Coverage (`xcrg`)

```bash
xcrg -dir /tmp/xsim_reg/cov_db -report_format text -report_dir /tmp/xsim_reg/cov_rpt
cat /tmp/xsim_reg/cov_rpt/xcrg_func_cov_report.txt
```

> **Note on multi-test coverage merging**: `run_xsim.sh` passes `-cov_db_name "${TEST_NAME}"`. When `anf_bundle_test` is invoked multiple times in `run_regression.sh`, each run reuses the database name `anf_bundle_test`. To preserve per-bundle coverage databases for cross-test merging (`xcrg -merge_dir`), override `-cov_db_name` per invocation.

---

### KV260

These results used the 300 MHz dual-HP overlay built before the detection format cleanup. With the bundled `crowd.jpg`, confidence 0.35 and IoU 0.45, YOLOv5s CrowdHuman wrote 37 records (592 bytes). The PS retained 36 candidates and NMS returned three boxes. ResNet-18 compares classification outputs directly. Rebuild the overlay and repeat the checks after RTL changes.

Run these commands from the distribution’s `qiuckstart/` directory. The first checks files and versions. The remaining commands require a KV260.

```bash
bash bench.sh --check
sudo bash bench.sh resnet18 yolov5s_crowdhuman --iters 5
sudo bash classify.sh --no-preview --iters 5
sudo bash detection.sh --no-preview --no-save --iters 5
```

## 4. Built-In Test Suite Catalog

| Test Name | Scheduling / Stress | What It Verifies |
| --- | --- | --- |
| `anf_smoke_test` | `SERIAL` + `OVERLAP`, AXI-Lite `AW`/`W` skew | `MAGIC` (`0x414E4631`) / `VERSION` (`0x00010100`) CSR readback, minimal `LD -> ST -> END` round-trip, `irq_done` & `perf[0]`. |
| `anf_fault_test` | Fault injection and compact-store cancellation | Zero `count`, unaligned `stream_off`, out-of-range `stream_off`, unknown opcode decode fault, unaligned DMA offset, DMA out-of-bounds, AXI read `SLVERR`, AXI write `SLVERR`, mid-flight `CANCEL` drain, and clean post-fault recovery. |
| `anf_bundle_test` (`micro_conv_s1`) | `OVERLAP+STRESS` & `SERIAL` | Stride-1 3×3 convolution, bias/scale epilogue, URAM bank load/store. |
| `anf_bundle_test` (`micro_conv_s2_tdp_lut`) | `OVERLAP+STRESS` & `SERIAL` | Stride-2 convolution using 4-SubBank TDP 1-cycle fetch + 8-page activation LUT load & lookup. |
| `anf_bundle_test` (`micro_vec_all`) | `OVERLAP+STRESS` & `SERIAL` | `nhwc_vec_engine` operators: MaxPool, AvgPool, EW Add/Sub/Min/Max/Mul (including broadcast on `MODE_EW_MUL`), ReLU, and shared LUT path. |
| `anf_bundle_test` (`micro_repack_strided`) | `OVERLAP+STRESS` & `SERIAL` | `nhwc_repack` 4-pixel fast copy/slice/concat and 1-pixel strided / Resize / DepthToSpace paths. |
| `anf_bundle_test` (`micro_overlap_chain`) | `OVERLAP+STRESS` & `SERIAL` | Multi-engine DAE dependency chain (`LD` + `CONV` + `VEC` + `REPACK` + `ST`) exercising concurrent execution under AXI backpressure. |
| `anf_bundle_test` (`micro_lut_reload`) | `OVERLAP+STRESS` & `SERIAL` | Dynamic LUT paging across >8 distinct tables (12 LUTs, slot eviction + reload) alternating `CONV(FLAG_ACT_LUT)` and `VEC(OP_G_ACT_LUT)`. |
| `anf_bundle_test` (`micro_add_post_lut`) | `OVERLAP+STRESS` & `SERIAL` | Dual-scale `OP_G_EW_ADD` with fused `FLAG_ACT_LUT` post-LUT covering saturation and round-half-to-even boundaries. |
| `anf_bundle_test` (`micro_lut_prefetch`) | `OVERLAP+STRESS` & `SERIAL` | `K=2` ping-pong LUT staging prefetch across 10 distinct LUTs with eviction and revisit under AXI stress. |
| `micro_compact` | `OVERLAP+STRESS` & `SERIAL` | Mixed hits and candidate payloads |
| `micro_compact_empty` | Both schedules | No hits and zero valid beats |
| `micro_compact_overflow` | Both schedules | Whole-record boundary and overflow status |
| `anf_bundle_test` (Real ONNX via `MODEL_DIR`) | `OVERLAP+STRESS` | End-to-end neural network inference (e.g., ResNet-18) compared byte-for-byte against `anf-cc --verify` `golden_raw.bin`. |

---

## 5. Configuration & Plusarg Reference

### Shell Environment Variables (`run_xsim.sh` / `run_regression.sh`)

| Variable | Default | Description |
| --- | --- | --- |
| `RTL_DIR` | `<repo>/hw/rtl` | Override to run the same UVM suite against an alternate RTL snapshot (e.g., A/B comparison against `v1.0.0`). |
| `WORK_DIR` | `./xsim_work` or `./xsim_reg` | Working directory for compiled snapshot, logs (`xsim_<test>.log`), and `cov_db/`. |
| `SNAP_NAME` | `anf_uvm_snap` | Elaborated XSim snapshot name. |
| `SKIP_COMPILE` | `0` | Set to `1` to skip `xvlog`/`xelab` when only switching `UVM_TESTNAME` or plusargs. |
| `UVM_VERBOSITY` | `UVM_LOW` | Passed to `--testplusarg UVM_VERBOSITY=...` (`UVM_LOW`, `UVM_MEDIUM`, `UVM_HIGH`). |
| `BUNDLE_DIR` | `${WORK_DIR}/bundles` | Directory containing the 11 micro-ISA subdirectories generated by `anf_micro_gen`. |
| `MODEL_DIR` | *(empty)* | Optional directory containing a real compiled bundle (`ddr_image.bin`, `golden_raw.bin`, `meta.env`). |

### Runtime Plusargs (`anf_bundle_test`)

| Plusarg | Type | Description |
| --- | --- | --- |
| `BUNDLE_DDR=<path>` | String | Initial DDR binary image loaded at `ddr_base`. |
| `BUNDLE_GOLDEN=<path>` | String | Golden binary file for post-run output comparison. |
| `DDR_SIZE=<bytes>` | Decimal/Hex | Total allocated DDR window size (programmed into `CSR_DDR_LIMIT`). |
| `CMD_OFF=<bytes>` | Decimal/Hex | Byte offset of the 256-bit ANF-ISA v1 instruction stream (`CSR_STREAM_OFF`). |
| `NUM_INS=<count>` | Decimal | Number of 256-bit instructions (`CSR_COUNT`). |
| `OUT_OFF=<bytes>` | Decimal/Hex | Starting byte offset in DDR to verify after `irq_done`. |
| `OUT_LEN=<bytes>` | Decimal | Number of output bytes to verify bit-for-bit. |
| `GOLDEN_OFF=<bytes>` | Decimal/Hex | Starting offset inside `BUNDLE_GOLDEN` (`OUT_OFF` for full-DDR golden, `0` for raw output golden). |
| `OVERLAP=<0\|1>` | Bit | `0` = `SERIAL`, `1` = `OVERLAP` scheduling. |
| `STRESS=<0\|1>` | Bit | Enables randomized AXI4 read/write backpressure & latency jitter in `anf_axi_slave_agent`. |

---

## 6. Extending & Reusing the Framework

### Adding a New Directed or Randomized UVM Test

1. Subclass `anf_base_test` in [`uvm/anf_tests.svh`](uvm/anf_tests.svh) (or a new `.svh` included from [`uvm/anf_uvm_pkg.sv`](uvm/anf_uvm_pkg.sv)) and register it with `` `uvm_component_utils(my_custom_test) ``.
2. Reuse `anf_base_test` helpers:
   - `env.apply_reset(cycles)`
   - `env.mem.allocate(ddr_base, ddr_limit)`, `env.mem.write_byte(...)`, `env.mem.write_word256(...)`
   - `csr_read(...)`, `csr_write(...)`, `program_and_start(...)`
   - `env.wait_irq_done(timeout_cycles, timed_out)`
   - `env.scb.check_status(...)`, `env.scb.check_ddr_range_eq(...)`, `env.scb.check_ddr_against_file(...)`
3. Control AXI stress or error injection per phase through `env.rd_cfg` / `env.wr_cfg` (`anf_axi_slave_cfg`):
   - Set `ar_stall_pct`, `r_stall_pct`, `aw_stall_pct`, `w_stall_pct`, `b_delay_max` for backpressure stress.
   - Arm `inject_err_en = 1` + `inject_err_beat` / `inject_err_resp = 2'b10` (`SLVERR`) for fault injection.
4. Run immediately with:
   ```bash
   WORK_DIR=/tmp/xsim_reg ./verif/scripts/run_xsim.sh my_custom_test
   ```

### Adding a New VM-Golden Micro-ISA Bundle

1. Add a generator function in [`tools/anf_micro_gen.cpp`](tools/anf_micro_gen.cpp) that builds an instruction sequence using `anf_isa.hpp` helpers, executes `AnfVm` to produce `ddr_golden.bin`, and writes `meta.env`.
2. Recompile `anf_micro_gen`, regenerate `/tmp/anf_bundles`, and append the new bundle name to `MICRO_BUNDLES` in [`scripts/run_regression.sh`](scripts/run_regression.sh).

### A/B Regression Against Another RTL Branch/Snapshot

Point `RTL_DIR` to any alternate `hw/rtl` checkout without copying files:

```bash
RTL_DIR=/path/to/rtl_v100/hw/rtl WORK_DIR=/tmp/xsim_v100 BUNDLE_DIR=/tmp/anf_bundles \
    ./verif/scripts/run_regression.sh
```

---

## 7. Vivado 2023.2 XSim Compatibility Notes

The following behaviors were verified directly on **Vivado 2023.2 (Build 4029153)** and must be respected when extending this testbench:

- **Precompiled UVM 1.2 + XPM**: Always pass `-L uvm -L xpm` to `xvlog` and `-L uvm -L xpm -L unisims_ver -L unimacro_ver` plus `glbl` to `xelab` so `xpm_memory_sdpram` / `xpm_memory_tdpram` resolve cleanly without manually compiling `xpm_memory.sv`.
- **`UVM_NO_DPI`**: Vivado 2023.2's precompiled UVM 1.2 library is built with `UVM_NO_DPI` (prints benign `[NO_DPI_TSTNAME]` and `[UVM/COMP/NAMECHECK]`). Do **not** rely on `uvm_hdl_read`/`uvm_hdl_force` RAL backdoor routines; access CSRs via AXI4-Lite frontdoor and probe signals via virtual interfaces.
- **Constraint Solver Limits**: Never call SystemVerilog system functions (`$countones`, `$clog2`, `$onehot`) inside `constraint` blocks (fails with `[XSIM 43-3980]`); compute helper fields in `pre_randomize()` / `post_randomize()`.
- **Benign Built-in Warning**: XSim 2023.2 prints `[XSIM 43-4468]` referencing Xilinx's own `xlnx_uvm_package.sv:25994` (`RANDC variable size more than 8 bits`). This originates inside the Vivado UVM library and is harmless.
- **RTL Package Compilation Order**: [`run_xsim.sh`](scripts/run_xsim.sh) compiles `hw/rtl/pkg/*.sv` and `hw/rtl/if/*.sv` before all RTL modules, mirroring [`hw/fpga/kv260/tcl/rtl.tcl`](../hw/fpga/kv260/tcl/rtl.tcl). Keep new packages/interfaces under `hw/rtl/pkg/` or `hw/rtl/if/`.
