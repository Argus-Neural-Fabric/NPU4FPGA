#!/usr/bin/env bash
# Standalone Vivado 2023.2 XSim + UVM 1.2 runner for anf_npu_top
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERIF_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_DIR="$(cd "${VERIF_DIR}/.." && pwd)"
RTL_DIR="${RTL_DIR:-${REPO_DIR}/hw/rtl}"
WORK_DIR="${WORK_DIR:-$(pwd)/xsim_work}"
SNAP_NAME="${SNAP_NAME:-anf_uvm_snap}"
TEST_NAME="${1:-anf_smoke_test}"
shift || true

EXTRA_PLUSARGS=()
for arg in "$@"; do
    EXTRA_PLUSARGS+=(--testplusarg "${arg%$'\r'}")
done

if [[ -z "${XILINX_VIVADO:-}" ]]; then
    echo "ERROR: XILINX_VIVADO is not set. Source Vivado 2023.2 settings64.sh first." >&2
    exit 1
fi

mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"

if [[ "${SKIP_COMPILE:-0}" != "1" ]]; then
    echo "=== [1/3] xvlog: compiling RTL + glbl + UVM 1.2 TB (RTL_DIR=${RTL_DIR}) ==="
    xvlog -L uvm -L xpm "${XILINX_VIVADO}/data/verilog/src/glbl.v"

    # Build ordered RTL list matching hw/fpga/kv260/tcl/rtl.tcl (package first!)
    RTL_FILES=(
        "${RTL_DIR}/pkg/anf_isa_pkg.sv"
        "${RTL_DIR}/mem/act_4pix_fetcher.sv"
        "${RTL_DIR}/postproc/act_lut_64lane_8page.sv"
        "${RTL_DIR}/axi/nhwc16_dma_subbank_bridge.sv"
        "${RTL_DIR}/postproc/nhwc_repack.sv"
        "${RTL_DIR}/postproc/nhwc_vec_engine.sv"
        "${RTL_DIR}/axi/npu_axi_rd_arb.sv"
        "${RTL_DIR}/axi/npu_axi_rd_master.sv"
        "${RTL_DIR}/axi/npu_axi_wr_master.sv"
        "${RTL_DIR}/frontend/npu_ctrl_csr.sv"
        "${RTL_DIR}/frontend/npu_dae_decode.sv"
        "${RTL_DIR}/frontend/npu_dae_sched.sv"
        "${RTL_DIR}/axi/nhwc_anchor_compactor.sv"
        "${RTL_DIR}/axi/npu_data_bridge.sv"
        "${RTL_DIR}/frontend/npu_ifetch_ring.sv"
        "${RTL_DIR}/top/anf_npu_top.sv"
        "${RTL_DIR}/mem/uram_act_4subbank.sv"
        "${RTL_DIR}/mem/uram_dp_256b_be.sv"
        "${RTL_DIR}/compute/ws_conv_engine.sv"
        "${RTL_DIR}/compute/ws_conv_engine_2x.sv"
        "${RTL_DIR}/compute/ws_dsp_dual_mac.sv"
        "${RTL_DIR}/compute/ws_dsp_dual_mac_2x.sv"
        "${RTL_DIR}/postproc/ws_epilogue_64lane.sv"
        "${RTL_DIR}/postproc/ws_epilogue_64lane_2x.sv"
        "${RTL_DIR}/compute/ws_systolic_pp2_16x16.sv"
        "${RTL_DIR}/compute/ws_systolic_pp2_16x16_2x.sv"
        "${RTL_DIR}/compute/ws_systolic_pp4_16x16.sv"
        "${RTL_DIR}/compute/ws_systolic_pp4_16x16_2x.sv"
    )

    # Include any additional RTL packages/interfaces if present
    EXTRA_RTL_PKGS=()
    for f in "${RTL_DIR}"/pkg/*.sv "${RTL_DIR}"/if/*.sv; do
        if [[ -f "$f" && "$f" != "${RTL_DIR}/pkg/anf_isa_pkg.sv" ]]; then
            EXTRA_RTL_PKGS+=("$f")
        fi
    done

    XVLOG_DEFINES=()
    if [[ "${ENABLE_2X:-0}" != "0" ]]; then
        XVLOG_DEFINES+=(-d "ANF_ENABLE_2X=1")
    fi

    xvlog -sv -L uvm -L xpm \
        "${XVLOG_DEFINES[@]}" \
        -i "${VERIF_DIR}/uvm" \
        "${RTL_DIR}/pkg/anf_isa_pkg.sv" \
        "${EXTRA_RTL_PKGS[@]}" \
        "${RTL_FILES[@]:1}" \
        "${VERIF_DIR}/tb/anf_ctrl_if.sv" \
        "${VERIF_DIR}/tb/anf_axil_if.sv" \
        "${VERIF_DIR}/tb/anf_axi_rd_if.sv" \
        "${VERIF_DIR}/tb/anf_axi_wr_if.sv" \
        "${VERIF_DIR}/uvm/anf_uvm_pkg.sv" \
        "${VERIF_DIR}/tb/tb_anf_npu_top.sv"

    echo "=== [2/3] xelab: elaborating ${SNAP_NAME} ==="
    xelab -L uvm -L xpm -L unisims_ver -L unimacro_ver \
        --timescale 1ns/1ps \
        tb_anf_npu_top glbl \
        -s "${SNAP_NAME}"
fi

echo "=== [3/3] xsim: running ${TEST_NAME} ==="
xsim "${SNAP_NAME}" -R \
    --testplusarg "UVM_TESTNAME=${TEST_NAME}" \
    --testplusarg "UVM_VERBOSITY=${UVM_VERBOSITY:-UVM_LOW}" \
    "${EXTRA_PLUSARGS[@]}" \
    -cov_db_dir "${WORK_DIR}/cov_db" \
    -cov_db_name "${TEST_NAME}" \
    -log "${WORK_DIR}/xsim_${TEST_NAME}.log"

if grep -qE "UVM_ERROR\s*:\s*[1-9]|UVM_FATAL\s*:\s*[1-9]" "${WORK_DIR}/xsim_${TEST_NAME}.log"; then
    echo "FAIL: UVM_ERROR or UVM_FATAL detected in ${TEST_NAME}" >&2
    exit 1
fi
for severity in UVM_ERROR UVM_FATAL; do
    if ! grep -qE "^${severity}[[:space:]]*:[[:space:]]*0[[:space:]]*$" "${WORK_DIR}/xsim_${TEST_NAME}.log"; then
        echo "FAIL: missing clean ${severity} summary for ${TEST_NAME}" >&2
        exit 1
    fi
done
echo "PASS: ${TEST_NAME}"
