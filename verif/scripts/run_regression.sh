#!/usr/bin/env bash
# Full Vivado 2023.2 XSim UVM 1.2 + C++17 VM Golden Regression Suite
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERIF_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${WORK_DIR:-$(pwd)/xsim_reg}"
BUNDLE_DIR="${BUNDLE_DIR:-${WORK_DIR}/bundles}"
MODEL_DIR="${MODEL_DIR:-}"

mkdir -p "${WORK_DIR}"

echo "================================================================"
echo "  NPU4FPGA Vivado 2023.2 XSim UVM 1.2 Regression"
echo "  WORK_DIR   = ${WORK_DIR}"
echo "  BUNDLE_DIR = ${BUNDLE_DIR}"
echo "================================================================"

# 1. Compile snapshot once and run smoke test
WORK_DIR="${WORK_DIR}" "${SCRIPT_DIR}/run_xsim.sh" anf_smoke_test

# 2. Fault / Exception / Cancel / Drain / Recovery suite
SKIP_COMPILE=1 WORK_DIR="${WORK_DIR}" "${SCRIPT_DIR}/run_xsim.sh" anf_fault_test

# 3. All C++17 VM-golden micro-ISA bundles (OVERLAP+STRESS and SERIAL)
MICRO_BUNDLES=(
    micro_conv_s1
    micro_conv_s2_tdp_lut
    micro_vec_all
    micro_repack_strided
    micro_overlap_chain
    micro_lut_reload
    micro_add_post_lut
    micro_lut_prefetch
    micro_compact
    micro_compact_overflow
    micro_compact_empty
    micro_conv_2x_oc_odd_even
    micro_conv_2x_short_tile_s2
    micro_conv_2x_multitile
)

for b in "${MICRO_BUNDLES[@]}"; do
    bdir="${BUNDLE_DIR}/${b}"
    if [[ ! -f "${bdir}/meta.env" ]]; then
        echo "ERROR: Missing micro bundle ${bdir}/meta.env (run anf_micro_gen first)" >&2
        exit 1
    fi
    # shellcheck disable=SC1090
    source "${bdir}/meta.env"

    echo "--- Running ${b} [OVERLAP=1, STRESS=1] ---"
    SKIP_COMPILE=1 WORK_DIR="${WORK_DIR}" "${SCRIPT_DIR}/run_xsim.sh" anf_bundle_test \
        "BUNDLE_DDR=${bdir}/ddr_init.bin" \
        "BUNDLE_GOLDEN=${bdir}/ddr_golden.bin" \
        "DDR_SIZE=${DDR_SIZE}" \
        "CMD_OFF=${CMD_OFF}" \
        "NUM_INS=${NUM_INS}" \
        "OUT_OFF=${OUT_OFF}" \
        "OUT_LEN=${OUT_LEN}" \
        "COMPACT_STATUS=${COMPACT_STATUS:-0}" \
        "GOLDEN_OFF=${OUT_OFF}" \
        "OVERLAP=1" \
        "STRESS=1"

    echo "--- Running ${b} [OVERLAP=0, STRESS=0] ---"
    SKIP_COMPILE=1 WORK_DIR="${WORK_DIR}" "${SCRIPT_DIR}/run_xsim.sh" anf_bundle_test \
        "BUNDLE_DDR=${bdir}/ddr_init.bin" \
        "BUNDLE_GOLDEN=${bdir}/ddr_golden.bin" \
        "DDR_SIZE=${DDR_SIZE}" \
        "CMD_OFF=${CMD_OFF}" \
        "NUM_INS=${NUM_INS}" \
        "OUT_OFF=${OUT_OFF}" \
        "OUT_LEN=${OUT_LEN}" \
        "COMPACT_STATUS=${COMPACT_STATUS:-0}" \
        "GOLDEN_OFF=${OUT_OFF}" \
        "OVERLAP=0" \
        "STRESS=0"
done

# 4. Optional compiled real ONNX bundle (e.g., ResNet-18 from anf-cc --verify)
if [[ -n "${MODEL_DIR}" && -f "${MODEL_DIR}/meta.env" ]]; then
    # shellcheck disable=SC1090
    source "${MODEL_DIR}/meta.env"
    echo "--- Running real model bundle ${MODEL_DIR} [OVERLAP=1, STRESS=1] ---"
    SKIP_COMPILE=1 WORK_DIR="${WORK_DIR}" "${SCRIPT_DIR}/run_xsim.sh" anf_bundle_test \
        "BUNDLE_DDR=${MODEL_DIR}/ddr_image.bin" \
        "BUNDLE_GOLDEN=${MODEL_DIR}/golden_raw.bin" \
        "DDR_SIZE=${DDR_SIZE}" \
        "CMD_OFF=${CMD_OFF}" \
        "NUM_INS=${NUM_INS}" \
        "OUT_OFF=${OUT_OFF}" \
        "OUT_LEN=${OUT_LEN}" \
        "GOLDEN_OFF=0" \
        "OVERLAP=1" \
        "STRESS=1"
fi

echo "================================================================"
echo "  ALL UVM REGRESSION TESTS PASSED"
echo "================================================================"
