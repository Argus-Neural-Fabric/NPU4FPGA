# NPU4FPGA Vivado 2023.2 XSim UVM 1.2 Verification Suite

This directory provides a standalone, cycle-decoupled UVM 1.2 verification testbench targeting Vivado 2023.2 XSim (`-L uvm -L xpm` + `glbl`) for `anf_npu_top`.

## Architecture

- **Golden Model (Two-Tier)**:
  - **Functional / ISA / Real Model Regression**: Uses the repository's C++17 `AnfVm` (`compiler/core/src/vm_interpreter.cpp`) offline via `verif/tools/anf_micro_gen.cpp` (and `anf-cc --verify` for ONNX bundles) to emit initial DDR images, instruction streams, and bit-exact golden DDR images.
  - **Hardware Exception / Protocol Boundaries**: `anf_fault_test` validates bad CSR config, decode faults, stream overlap protection, AXI read/write `SLVERR`, mid-flight `CANCEL` draining, and post-fault recovery against `v1.0.0` hardware semantics.
- **Cycle-Decoupled Scoreboard**: Compares CSR status (`completed`/`busy`/`err`/`locked`/`cause`), AXI transaction integrity, and final DDR output memory ranges — allowing RTL pipeline/retiming optimizations without brittle cycle-exact waveform lock-in.
- **Vivado 2023.2 XSim Safe Subset**: Avoids system functions in `constraint` blocks, avoids `uvm_hdl` DPI backdoor (`UVM_NO_DPI`), isolates `covergroup` inside a non-parameterized `uvm_subscriber`, and links XPM + `glbl`.

## Quick Usage (Linux with Vivado 2023.2)

```bash
source /tools/Xilinx/Vitis/2023.2/settings64.sh

# 1. Build micro-ISA VM golden generator
g++ -std=c++17 -O2 -Icompiler/core/include \
    verif/tools/anf_micro_gen.cpp compiler/core/src/anf_isa.cpp \
    -o /tmp/anf_micro_gen
/tmp/anf_micro_gen /tmp/anf_bundles

# 2. Run full XSim UVM 1.2 regression
WORK_DIR=/tmp/xsim_reg BUNDLE_DIR=/tmp/anf_bundles ./verif/scripts/run_regression.sh
```
