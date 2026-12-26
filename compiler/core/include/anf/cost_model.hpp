#ifndef ANF_COST_MODEL_HPP
#define ANF_COST_MODEL_HPP

#include "anf/anf_isa.hpp"
#include "anf/json.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace anf {

struct LutWaitRecord {
    size_t load_lut_pc = 0;
    size_t source_ld_pc = 0;
    size_t actual_dep_ld_pc = 0;
    uint64_t dep_ld_code = 0;
    uint64_t wait_cycles = 0;
    bool conservative_fallback = false;
};

struct CostSimResult {
    uint64_t serial_cycles = 0;
    uint64_t overlap_cycles = 0;
    std::array<uint64_t, 4> queue_finish_cycles = {0, 0, 0, 0};  // LD, ST, CONV, VEC
    uint64_t total_dma_cycles = 0;
    uint64_t total_compute_cycles = 0;
    uint64_t compute_busy_cycles = 0;
    uint64_t dma_exposed_cycles = 0;
    uint64_t idle_gap_cycles = 0;
    uint64_t logical_macs = 0;
    uint64_t physical_macs = 0;
    uint64_t lut_wait_cycles_est = 0;
    uint64_t lut_wait_fallback_count = 0;
    std::vector<LutWaitRecord> lut_waits;
};

// Shared RTL-calibrated primitive cycle models used by both scheduler search and analyzer.
uint64_t estimate_dma_transfer_cycles(uint64_t bytes, int axi_latency_cycles = 32);
uint64_t estimate_conv_op_cycles(uint64_t oh, uint64_t ow, uint64_t ci_blks, uint64_t co_blks,
                                 uint64_t kh, uint64_t kw, uint64_t sw, bool cross_bank);
uint64_t estimate_repack_op_cycles(uint64_t dst_words);
uint64_t estimate_vec_add_cycles(uint64_t words, bool relu_en, bool lut_en);
uint64_t estimate_vec_lut_cycles(uint64_t words);

// Cycle estimate for a single decoded ANF-ISA v1 instruction calibrated to RTL state machines.
uint64_t estimate_cmd_cycles(const isa::DecodedCmd& d, int axi_latency_cycles = 32);

// Event-driven 4-queue DAE simulator matching hw/rtl/frontend/npu_dae_sched.sv.
CostSimResult simulate_stream_cycles(const std::vector<isa::DecodedCmd>& stream,
                                     int axi_latency_cycles = 32);

}  // namespace anf

#endif  // ANF_COST_MODEL_HPP
