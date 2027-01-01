#ifndef ANF_QUANT_FUSION_HPP
#define ANF_QUANT_FUSION_HPP

#include "anf/json.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace anf {

// Identity 256-byte INT8 LUT: tbl[u] == static_cast<int8_t>(u)
std::array<int8_t, 256> identity_lut();
bool is_identity_lut(const std::array<int8_t, 256>& tbl);

// Exact unary composition: fused[i] = second[uint8_t(first[i])]
std::array<int8_t, 256> compose_unary_lut(const std::array<int8_t, 256>& first,
                                          const std::array<int8_t, 256>& second);

// Dual-scale Add execution specification separating compute_scale from output_scale.
struct AddScaleSpec {
    int op_idx = -1;
    std::string out_name;
    std::string in0_name;
    std::string in1_name;
    double orig_scale_a = 1.0;
    double orig_scale_b = 1.0;
    double emitted_scale_a = 1.0;
    double emitted_scale_b = 1.0;
    double compute_scale = 1.0;
    double output_scale = 1.0;
    bool in0_aligned_upstream = false;
    bool in1_aligned_upstream = false;
    bool has_relu = false;
    bool use_post_lut = false;
    std::array<int8_t, 256> post_lut{};
    int post_lut_id = -1;
};

// Independent exact reference for dual-scale Add:
//   a = R(A, scale_a, compute_scale)
//   b = R(B, scale_b, compute_scale)
//   q = sat_i8(int16(a) + int16(b))
//   [optional ReLU]
//   Y = R(q, compute_scale, output_scale)
int8_t eval_add_dual_scale_ref(int8_t a, int8_t b,
                               double scale_a, double scale_b,
                               double compute_scale, double output_scale,
                               bool relu = false);

// Simulates hardware OP_G_EW_ADD (+ optional FLAG_RELU + optional FLAG_ACT_LUT)
// assuming inputs arrive at spec.emitted_scale_a / spec.emitted_scale_b.
int8_t eval_add_dual_scale_hw(int8_t a_emitted, int8_t b_emitted, const AddScaleSpec& spec);

// Intentionally broken transformation (distributing output_scale onto inputs) used by
// negative tests to verify the A=B=100, sA=sB=compute=1, out=2 counterexample.
int8_t eval_add_broken_input_rescale(int8_t a, int8_t b,
                                     double scale_a, double scale_b,
                                     double output_scale);

// Lightweight descriptor of a frozen quantized detection op for M2 planning.
struct QuantNodeDesc {
    int idx = -1;
    std::string kind;  // "Conv", "Concat", "MaxPool", "Add", "Resize", "Split"
    std::string out_name;
    std::vector<std::string> inputs;
    int h = 0;
    int w = 0;
    int c = 0;
    int in_h = 0;
    int in_w = 0;
    int in_c = 0;
    int conv_block = 1;  // 1 (Conv / ConvT s=1), 2 or 4 (ConvT -> 1x1 + D2S)
    bool conv_relu = false;
    bool conv_use_lut = false;
    std::array<int8_t, 256> conv_lut{};
    bool add_relu = false;
    double orig_scale = 1.0;
    int8_t orig_pad_value = 0;
    int resize_sy = 1;
    int resize_sx = 1;
    // For Split (multi-output):
    struct SplitOutDesc {
        std::string name;
        int h = 0, w = 0, c = 0;
        double orig_scale = 1.0;
        int8_t orig_pad_value = 0;
    };
    std::vector<SplitOutDesc> split_outs;
};

struct ConvFusionOverride {
    bool use_lut = false;
    std::array<int8_t, 256> lut{};
    double emitted_scale = 1.0;
    int8_t emitted_pad_value = 0;
    bool identity_elided = false;
};

struct ResizePreLutOverride {
    bool apply_pre_lut = false;
    std::array<int8_t, 256> lut{};
    double emitted_scale = 1.0;
    int8_t emitted_pad_value = 0;
    bool hoisted_to_producer = false;
};

struct FusedEdgeRecord {
    std::string tensor_name;
    int producer_op_idx = -1;
    std::string producer_kind;
    int consumer_op_idx = -1;
    std::string consumer_kind;
    double orig_scale = 1.0;
    double target_scale = 1.0;
    uint64_t words_removed = 0;
    bool identity_elided = false;
    std::string mode;  // "conv_lut", "convt_lut", "add_post_lut", "resize_hoist_conv", "resize_hoist_add", "resize_pre_lut", "identity_elided"
};

struct DdrBypassCandidate {
    std::string tensor_name;
    int producer_op_idx = -1;
    std::string producer_kind;
    int consumer_op_idx = -1;
    std::string consumer_kind;
    uint64_t tensor_bytes = 0;
    uint64_t roundtrip_bytes = 0;
    bool fits_single_row_sram = false;
};

struct QuantFusionPlan {
    bool enabled = false;
    std::map<std::string, double> orig_scale;
    std::map<std::string, double> emitted_scale;
    std::map<std::string, int8_t> emitted_pad_value;

    std::map<int, ConvFusionOverride> conv_overrides;
    std::map<int, AddScaleSpec> add_specs;
    std::map<int, ResizePreLutOverride> resize_overrides;

    std::vector<FusedEdgeRecord> fused_edges;
    std::vector<DdrBypassCandidate> ddr_bypass_candidates;

    uint64_t rescale_words_removed = 0;
    uint64_t conv_edges_fused = 0;
    uint64_t convt_edges_fused = 0;
    uint64_t add_post_edges_fused = 0;
    uint64_t resize_pre_edges_fused = 0;
    uint64_t ddr_bypass_total_roundtrip_bytes = 0;

    double get_emitted_scale(const std::string& name, double fallback) const {
        auto it = emitted_scale.find(name);
        return (it != emitted_scale.end()) ? it->second : fallback;
    }
    int8_t get_emitted_pad(const std::string& name, int8_t fallback) const {
        auto it = emitted_pad_value.find(name);
        return (it != emitted_pad_value.end()) ? it->second : fallback;
    }

    JsonValue add_scales_to_json() const;
    JsonValue ddr_bypass_to_json() const;
    JsonValue fusion_summary_to_json() const;
};

// Plan M2 bit-exact rescale fusion and M4 intermediate DDR bypass candidates
// over a frozen quantized detection graph.
QuantFusionPlan plan_quant_fusion(
    const std::vector<QuantNodeDesc>& nodes,
    const std::map<std::string, double>& graph_input_scales,
    const std::map<std::string, int8_t>& graph_input_pads,
    const std::set<std::string>& output_set,
    bool enable_fusion,
    int act_bank_size = 524288);

}  // namespace anf

#endif  // ANF_QUANT_FUSION_HPP
