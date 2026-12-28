#ifndef ANF_MEMORY_PLANNER_HPP
#define ANF_MEMORY_PLANNER_HPP

#include "anf/json.hpp"
#include "anf/quant_fusion.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace anf {

// On-chip Add fused directly onto the tail of a ConvChain (eliminates Conv ST + Add LD).
struct TailAddPlan {
    size_t add_op_idx = 0;
    std::string conv_out_name;
    std::string skip_name;
    std::string add_out_name;
    bool conv_is_in0 = true;
    uint64_t bytes_wr_saved = 0;
    uint64_t bytes_rd_saved = 0;
};

enum class ConcatBranchSource {
    DirectDdr = 0,      // Normal DDR branch (direct LD_2D or stage+rescale+CONCAT)
    InlineResize = 1,   // Inline nearest-neighbor Resize directly into cat at dst_cb_off
    InlineConv1x1 = 2,  // Inline single-chunk 1x1 Conv directly into cat via dst_c_blks
};

struct ConcatBranchPlan {
    ConcatBranchSource kind = ConcatBranchSource::DirectDdr;
    std::string branch_tensor_name;  // Original branch tensor name in Concat inputs
    std::string ddr_source_name;     // Actual tensor read from DDR (may differ for inline ops)
    size_t producer_op_idx = 0;      // Valid for InlineResize / InlineConv1x1
    int resize_sy = 1;
    int resize_sx = 1;
    bool resize_apply_pre_lut = false;
    std::array<int8_t, 256> resize_pre_lut{};
    double emitted_scale = 1.0;      // Emitted scale arriving at Concat (after inline op)
    uint64_t bytes_wr_saved = 0;
    uint64_t bytes_rd_saved = 0;
};

struct ConcatChainPlan {
    size_t concat_op_idx = 0;
    std::string concat_out_name;
    int sy_lcm = 1;  // Strip height must be a multiple of sy_lcm when InlineResize is present
    std::vector<ConcatBranchPlan> branches;
    std::vector<size_t> inline_conv_op_idxs;
    std::vector<size_t> inline_resize_op_idxs;
    uint64_t bytes_wr_saved = 0;
    uint64_t bytes_rd_saved = 0;
};

struct OnChipChainRecord {
    std::string kind;  // "tail_add", "inline_resize_concat", "inline_conv1x1_concat"
    std::string bypassed_tensor;
    int producer_op_idx = -1;
    int consumer_op_idx = -1;
    uint64_t rd_saved_bytes = 0;
    uint64_t wr_saved_bytes = 0;
};

struct OnChipMemoryPlan {
    bool enabled = false;
    uint64_t intermediate_rd_saved_bytes = 0;
    uint64_t intermediate_wr_saved_bytes = 0;
    size_t tail_add_count = 0;
    size_t inline_resize_count = 0;
    size_t inline_conv1x1_count = 0;
    std::vector<OnChipChainRecord> records;

    void record_bypass(const std::string& kind,
                       const std::string& tensor_name,
                       int prod_idx,
                       int cons_idx,
                       uint64_t rd_saved,
                       uint64_t wr_saved);

    JsonValue to_json() const;
};

int lcm_int(int a, int b);

}  // namespace anf

#endif  // ANF_MEMORY_PLANNER_HPP
