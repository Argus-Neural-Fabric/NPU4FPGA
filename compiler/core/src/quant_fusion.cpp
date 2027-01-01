#include "anf/quant_fusion.hpp"
#include "anf/diagnostics.hpp"
#include "anf/math_quant.hpp"

#include <algorithm>
#include <cmath>

namespace anf {

namespace {

uint64_t tensor_words_64b(int h, int w, int c) {
    if (h <= 0 || w <= 0 || c <= 0) return 0ULL;
    return static_cast<uint64_t>(h) *
           static_cast<uint64_t>(ceil_div(w, 4)) *
           static_cast<uint64_t>(ceil_div(c, 16));
}

uint64_t tensor_ddr_bytes(int h, int w, int c) {
    if (h <= 0 || w <= 0 || c <= 0) return 0ULL;
    return static_cast<uint64_t>(h) *
           static_cast<uint64_t>(w) *
           static_cast<uint64_t>(align16(c));
}

int tensor_sram_row_bytes(int w, int c) {
    return ceil_div(w, 4) * ceil_div(c, 16) * 64;
}

}  // namespace

std::array<int8_t, 256> identity_lut() {
    std::array<int8_t, 256> tbl{};
    for (int u = 0; u < 256; ++u) {
        tbl[static_cast<size_t>(u)] = static_cast<int8_t>(static_cast<uint8_t>(u));
    }
    return tbl;
}

bool is_identity_lut(const std::array<int8_t, 256>& tbl) {
    for (int u = 0; u < 256; ++u) {
        if (tbl[static_cast<size_t>(u)] != static_cast<int8_t>(static_cast<uint8_t>(u))) {
            return false;
        }
    }
    return true;
}

std::array<int8_t, 256> compose_unary_lut(const std::array<int8_t, 256>& first,
                                          const std::array<int8_t, 256>& second) {
    std::array<int8_t, 256> fused{};
    for (size_t i = 0; i < 256; ++i) {
        fused[i] = second[static_cast<uint8_t>(first[i])];
    }
    return fused;
}

int8_t eval_add_dual_scale_ref(int8_t a, int8_t b,
                               double scale_a, double scale_b,
                               double compute_scale, double output_scale,
                               bool relu) {
    int8_t qa = (scale_a == compute_scale)
                    ? a
                    : rescale_table(scale_a, compute_scale)[static_cast<uint8_t>(a)];
    int8_t qb = (scale_b == compute_scale)
                    ? b
                    : rescale_table(scale_b, compute_scale)[static_cast<uint8_t>(b)];
    int32_t sum = static_cast<int32_t>(qa) + static_cast<int32_t>(qb);
    int8_t q = static_cast<int8_t>(std::max<int32_t>(-128, std::min<int32_t>(127, sum)));
    if (relu && q < 0) q = 0;
    if (compute_scale == output_scale) return q;
    return rescale_table(compute_scale, output_scale)[static_cast<uint8_t>(q)];
}

int8_t eval_add_dual_scale_hw(int8_t a_emitted, int8_t b_emitted, const AddScaleSpec& spec) {
    int8_t qa = (spec.emitted_scale_a == spec.compute_scale)
                    ? a_emitted
                    : rescale_table(spec.emitted_scale_a, spec.compute_scale)[static_cast<uint8_t>(a_emitted)];
    int8_t qb = (spec.emitted_scale_b == spec.compute_scale)
                    ? b_emitted
                    : rescale_table(spec.emitted_scale_b, spec.compute_scale)[static_cast<uint8_t>(b_emitted)];
    int32_t sum = static_cast<int32_t>(qa) + static_cast<int32_t>(qb);
    int8_t q = static_cast<int8_t>(std::max<int32_t>(-128, std::min<int32_t>(127, sum)));
    if (spec.has_relu && q < 0) q = 0;
    if (spec.use_post_lut) {
        q = spec.post_lut[static_cast<uint8_t>(q)];
    }
    return q;
}

int8_t eval_add_broken_input_rescale(int8_t a, int8_t b,
                                     double scale_a, double scale_b,
                                     double output_scale) {
    int8_t qa = (scale_a == output_scale)
                    ? a
                    : rescale_table(scale_a, output_scale)[static_cast<uint8_t>(a)];
    int8_t qb = (scale_b == output_scale)
                    ? b
                    : rescale_table(scale_b, output_scale)[static_cast<uint8_t>(b)];
    int32_t sum = static_cast<int32_t>(qa) + static_cast<int32_t>(qb);
    return static_cast<int8_t>(std::max<int32_t>(-128, std::min<int32_t>(127, sum)));
}

JsonValue QuantFusionPlan::add_scales_to_json() const {
    JsonValue arr = JsonValue::array();
    for (const auto& kv : add_specs) {
        const auto& sp = kv.second;
        JsonValue j = JsonValue::object();
        j.set("op_idx", sp.op_idx);
        j.set("out_name", sp.out_name);
        j.set("in0_name", sp.in0_name);
        j.set("in1_name", sp.in1_name);
        j.set("orig_scale_a", sp.orig_scale_a);
        j.set("orig_scale_b", sp.orig_scale_b);
        j.set("emitted_scale_a", sp.emitted_scale_a);
        j.set("emitted_scale_b", sp.emitted_scale_b);
        j.set("compute_scale", sp.compute_scale);
        j.set("output_scale", sp.output_scale);
        j.set("in0_aligned_upstream", sp.in0_aligned_upstream);
        j.set("in1_aligned_upstream", sp.in1_aligned_upstream);
        j.set("use_post_lut", sp.use_post_lut);
        j.set("post_lut_id", sp.post_lut_id);
        arr.push_back(std::move(j));
    }
    return arr;
}

JsonValue QuantFusionPlan::ddr_bypass_to_json() const {
    JsonValue arr = JsonValue::array();
    for (const auto& c : ddr_bypass_candidates) {
        JsonValue j = JsonValue::object();
        j.set("tensor_name", c.tensor_name);
        j.set("producer_op_idx", c.producer_op_idx);
        j.set("producer_kind", c.producer_kind);
        j.set("consumer_op_idx", c.consumer_op_idx);
        j.set("consumer_kind", c.consumer_kind);
        j.set("tensor_bytes", c.tensor_bytes);
        j.set("roundtrip_bytes", c.roundtrip_bytes);
        j.set("fits_single_row_sram", c.fits_single_row_sram);
        arr.push_back(std::move(j));
    }
    return arr;
}

JsonValue QuantFusionPlan::fusion_summary_to_json() const {
    JsonValue j = JsonValue::object();
    j.set("enabled", enabled);
    j.set("rescale_words_removed", rescale_words_removed);
    j.set("conv_edges_fused", conv_edges_fused);
    j.set("convt_edges_fused", convt_edges_fused);
    j.set("add_post_edges_fused", add_post_edges_fused);
    j.set("resize_pre_edges_fused", resize_pre_edges_fused);
    j.set("ddr_bypass_candidate_count", ddr_bypass_candidates.size());
    j.set("ddr_bypass_total_roundtrip_bytes", ddr_bypass_total_roundtrip_bytes);
    JsonValue edges = JsonValue::array();
    for (const auto& e : fused_edges) {
        JsonValue ej = JsonValue::object();
        ej.set("tensor_name", e.tensor_name);
        ej.set("producer_op_idx", e.producer_op_idx);
        ej.set("producer_kind", e.producer_kind);
        ej.set("consumer_op_idx", e.consumer_op_idx);
        ej.set("consumer_kind", e.consumer_kind);
        ej.set("orig_scale", e.orig_scale);
        ej.set("target_scale", e.target_scale);
        ej.set("words_removed", e.words_removed);
        ej.set("identity_elided", e.identity_elided);
        ej.set("mode", e.mode);
        edges.push_back(std::move(ej));
    }
    j.set("fused_edges", std::move(edges));
    return j;
}

QuantFusionPlan plan_quant_fusion(
    const std::vector<QuantNodeDesc>& nodes,
    const std::map<std::string, double>& graph_input_scales,
    const std::map<std::string, int8_t>& graph_input_pads,
    const std::set<std::string>& output_set,
    bool enable_fusion,
    int act_bank_size) {
    QuantFusionPlan plan;
    plan.enabled = enable_fusion;

    // 1. Record frozen original scales, pad values, producer map, and consumer map
    std::map<std::string, int> producer_op;
    std::map<std::string, std::vector<int>> consumers;

    for (const auto& kv : graph_input_scales) {
        plan.orig_scale[kv.first] = kv.second;
        plan.emitted_scale[kv.first] = kv.second;
    }
    for (const auto& kv : graph_input_pads) {
        plan.emitted_pad_value[kv.first] = kv.second;
    }

    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        int op_id = static_cast<int>(i);
        if (n.kind == "Split") {
            for (const auto& so : n.split_outs) {
                plan.orig_scale[so.name] = so.orig_scale;
                plan.emitted_scale[so.name] = so.orig_scale;
                plan.emitted_pad_value[so.name] = so.orig_pad_value;
                producer_op[so.name] = op_id;
            }
        } else {
            plan.orig_scale[n.out_name] = n.orig_scale;
            plan.emitted_scale[n.out_name] = n.orig_scale;
            plan.emitted_pad_value[n.out_name] = n.orig_pad_value;
            producer_op[n.out_name] = op_id;
        }
        for (const auto& in_k : n.inputs) {
            consumers[in_k].push_back(op_id);
        }
    }

    // 2. Always initialize AddScaleSpec with frozen compute_scale for every Add node
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        if (n.kind != "Add" || n.inputs.size() < 2) continue;
        AddScaleSpec sp;
        sp.op_idx = n.idx >= 0 ? n.idx : static_cast<int>(i);
        sp.out_name = n.out_name;
        sp.in0_name = n.inputs[0];
        sp.in1_name = n.inputs[1];
        sp.orig_scale_a = plan.orig_scale.at(sp.in0_name);
        sp.orig_scale_b = plan.orig_scale.at(sp.in1_name);
        sp.emitted_scale_a = sp.orig_scale_a;
        sp.emitted_scale_b = sp.orig_scale_b;
        sp.compute_scale = n.orig_scale;  // Frozen max(orig_scale_a, orig_scale_b)
        sp.output_scale = sp.compute_scale;
        sp.has_relu = n.add_relu;
        sp.in0_aligned_upstream = (sp.orig_scale_a == sp.compute_scale);
        sp.in1_aligned_upstream = (sp.orig_scale_b == sp.compute_scale);
        plan.add_specs[static_cast<int>(i)] = sp;
    }

    // 3. Identify M4 intermediate DDR bypass candidates (single-consumer non-output edges
    //    where at least one side is Add / Resize / Concat / MaxPool).
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& prod = nodes[i];
        if (prod.kind == "Split") continue;
        const std::string& tname = prod.out_name;
        if (output_set.count(tname)) continue;
        auto cit = consumers.find(tname);
        if (cit == consumers.end() || cit->second.size() != 1) continue;
        int c_idx = cit->second[0];
        const auto& cons = nodes[static_cast<size_t>(c_idx)];

        bool involves_non_conv =
            (prod.kind == "Add" || prod.kind == "Resize" || prod.kind == "Concat" || prod.kind == "MaxPool") ||
            (cons.kind == "Add" || cons.kind == "Resize" || cons.kind == "Concat" || cons.kind == "MaxPool");
        if (!involves_non_conv) continue;

        uint64_t tbytes = tensor_ddr_bytes(prod.h, prod.w, prod.c);
        int prod_row = tensor_sram_row_bytes(prod.w, prod.c);
        int cons_row = tensor_sram_row_bytes(cons.w, cons.c);
        int extra_row = (cons.kind == "Add") ? prod_row : 0;
        bool fits = (prod_row + cons_row + extra_row <= act_bank_size);

        DdrBypassCandidate cand;
        cand.tensor_name = tname;
        cand.producer_op_idx = prod.idx >= 0 ? prod.idx : static_cast<int>(i);
        cand.producer_kind = (prod.kind == "Conv" && prod.conv_block > 1) ? "ConvTranspose" : prod.kind;
        cand.consumer_op_idx = cons.idx >= 0 ? cons.idx : c_idx;
        cand.consumer_kind = (cons.kind == "Conv" && cons.conv_block > 1) ? "ConvTranspose" : cons.kind;
        cand.tensor_bytes = tbytes;
        cand.roundtrip_bytes = 2ULL * tbytes;
        cand.fits_single_row_sram = fits;
        plan.ddr_bypass_total_roundtrip_bytes += cand.roundtrip_bytes;
        plan.ddr_bypass_candidates.push_back(std::move(cand));
    }

    if (!enable_fusion) {
        return plan;
    }

    // 4. Reverse topological pass: collect single-consumer rescale requests and absorb them
    //    into Conv, ConvTranspose (block=1/2/4), Add (post-LUT), or pre-Resize LUT.
    struct RescaleRequest {
        double target_scale = 1.0;
        int consumer_op_idx = -1;
        std::string consumer_kind;
        uint64_t downstream_words = 0;  // 64B words of the eliminated downstream rescale
        int via_resize_op_idx = -1;
    };
    std::map<std::string, RescaleRequest> requests;

    auto is_single_consumer_non_output = [&](const std::string& tname, int expected_consumer) -> bool {
        if (output_set.count(tname)) return false;
        auto cit = consumers.find(tname);
        if (cit == consumers.end() || cit->second.size() != 1) return false;
        return cit->second[0] == expected_consumer;
    };

    for (size_t rev = nodes.size(); rev > 0; --rev) {
        size_t i = rev - 1;
        const auto& n = nodes[i];
        int op_pos = static_cast<int>(i);
        int report_idx = (n.idx >= 0) ? n.idx : op_pos;

        if (n.kind == "Concat") {
            double s_tgt = n.orig_scale;
            for (const auto& in_k : n.inputs) {
                double s_in = plan.orig_scale.at(in_k);
                if (s_in == s_tgt) continue;
                if (!is_single_consumer_non_output(in_k, op_pos)) continue;
                auto pit = producer_op.find(in_k);
                if (pit == producer_op.end()) continue;
                const auto& pn = nodes[static_cast<size_t>(pit->second)];
                uint64_t wds = tensor_words_64b(pn.h, pn.w, pn.c);
                requests[in_k] = {s_tgt, report_idx, "Concat", wds, -1};
            }
        } else if (n.kind == "Add") {
            auto& sp = plan.add_specs.at(op_pos);
            // First check if downstream consumer requested rescaling this Add's output
            auto rit = requests.find(n.out_name);
            if (rit != requests.end()) {
                const auto& req = rit->second;
                if (req.target_scale != sp.compute_scale) {
                    auto tbl = rescale_table(sp.compute_scale, req.target_scale);
                    bool id = is_identity_lut(tbl);
                    sp.output_scale = req.target_scale;
                    sp.use_post_lut = !id;
                    sp.post_lut = tbl;
                    plan.emitted_scale[n.out_name] = req.target_scale;
                    int8_t relu_pad = sp.has_relu ? std::max<int8_t>(0, n.orig_pad_value) : n.orig_pad_value;
                    int8_t new_pad = tbl[static_cast<uint8_t>(relu_pad)];
                    plan.emitted_pad_value[n.out_name] = new_pad;

                    if (req.via_resize_op_idx >= 0) {
                        const auto& rn = nodes[static_cast<size_t>(req.via_resize_op_idx)];
                        plan.emitted_scale[rn.out_name] = req.target_scale;
                        plan.emitted_pad_value[rn.out_name] = new_pad;
                        plan.resize_overrides[req.via_resize_op_idx].emitted_scale = req.target_scale;
                        plan.resize_overrides[req.via_resize_op_idx].emitted_pad_value = new_pad;
                    }

                    plan.rescale_words_removed += req.downstream_words;
                    ++plan.add_post_edges_fused;
                    plan.fused_edges.push_back({
                        n.out_name,
                        report_idx,
                        "Add",
                        req.consumer_op_idx,
                        req.consumer_kind,
                        sp.compute_scale,
                        req.target_scale,
                        req.downstream_words,
                        id,
                        id ? "identity_elided"
                           : ((req.via_resize_op_idx >= 0) ? "resize_hoist_add" : "add_post_lut"),
                    });
                }
            }

            // Next, request input alignment strictly toward frozen compute_scale (NEVER output_scale!)
            for (const auto& in_k : n.inputs) {
                double s_in = plan.orig_scale.at(in_k);
                if (s_in == sp.compute_scale) continue;
                if (!is_single_consumer_non_output(in_k, op_pos)) continue;
                auto pit = producer_op.find(in_k);
                if (pit == producer_op.end()) continue;
                const auto& pn = nodes[static_cast<size_t>(pit->second)];
                uint64_t wds = tensor_words_64b(pn.h, pn.w, pn.c);
                requests[in_k] = {sp.compute_scale, report_idx, "Add", wds, -1};
            }
        } else if (n.kind == "Resize") {
            auto rit = requests.find(n.out_name);
            if (rit == requests.end() || n.inputs.empty()) continue;
            const auto& req = rit->second;
            if (req.target_scale == n.orig_scale) continue;

            const std::string& in_k = n.inputs[0];
            auto tbl = rescale_table(n.orig_scale, req.target_scale);
            if (is_identity_lut(tbl)) {
                ResizePreLutOverride ro;
                ro.apply_pre_lut = false;
                ro.emitted_scale = req.target_scale;
                ro.emitted_pad_value = n.orig_pad_value;
                plan.resize_overrides[op_pos] = ro;
                plan.emitted_scale[n.out_name] = req.target_scale;
                plan.emitted_pad_value[n.out_name] = n.orig_pad_value;
                plan.rescale_words_removed += req.downstream_words;
                plan.fused_edges.push_back({
                    n.out_name, report_idx, "Resize", req.consumer_op_idx, req.consumer_kind,
                    n.orig_scale, req.target_scale, req.downstream_words, true, "identity_elided",
                });
                continue;
            }

            // Case A: Hoist rescale through Resize into single-consumer upstream Conv or Add
            bool can_hoist = false;
            if (is_single_consumer_non_output(in_k, op_pos)) {
                auto pit = producer_op.find(in_k);
                if (pit != producer_op.end()) {
                    const auto& pn = nodes[static_cast<size_t>(pit->second)];
                    bool valid_conv = (pn.kind == "Conv") &&
                                      (pn.conv_block == 1 ||
                                       ((pn.conv_block == 2 || pn.conv_block == 4) && (pn.c % 16 == 0)));
                    if (valid_conv || pn.kind == "Add") {
                        can_hoist = true;
                    }
                }
            }
            if (can_hoist) {
                ResizePreLutOverride ro;
                ro.apply_pre_lut = false;
                ro.hoisted_to_producer = true;
                ro.emitted_scale = req.target_scale;
                ro.emitted_pad_value = tbl[static_cast<uint8_t>(n.orig_pad_value)];
                plan.resize_overrides[op_pos] = ro;
                requests[in_k] = {
                    req.target_scale,
                    req.consumer_op_idx,
                    req.consumer_kind,
                    req.downstream_words,
                    op_pos,
                };
            } else if (n.resize_sy * n.resize_sx > 1) {
                // Case B: Shared/non-fusable input -> apply OP_G_ACT_LUT on Resize's own smaller
                // input SRAM copy BEFORE OP_G_RESIZE_NEAREST (never touches shared DDR branch,
                // never sets FLAG_ACT_LUT on RESIZE_NEAREST!).
                uint64_t in_words = tensor_words_64b(n.in_h, n.in_w, n.in_c);
                uint64_t out_words = req.downstream_words;
                if (out_words > in_words) {
                    ResizePreLutOverride ro;
                    ro.apply_pre_lut = true;
                    ro.lut = tbl;
                    ro.emitted_scale = req.target_scale;
                    ro.emitted_pad_value = tbl[static_cast<uint8_t>(n.orig_pad_value)];
                    plan.resize_overrides[op_pos] = ro;
                    plan.emitted_scale[n.out_name] = req.target_scale;
                    plan.emitted_pad_value[n.out_name] = ro.emitted_pad_value;

                    uint64_t net_saved = out_words - in_words;
                    plan.rescale_words_removed += net_saved;
                    ++plan.resize_pre_edges_fused;
                    plan.fused_edges.push_back({
                        n.out_name, report_idx, "Resize", req.consumer_op_idx, req.consumer_kind,
                        n.orig_scale, req.target_scale, net_saved, false, "resize_pre_lut",
                    });
                }
            }
        } else if (n.kind == "Conv") {
            auto rit = requests.find(n.out_name);
            if (rit == requests.end()) continue;
            const auto& req = rit->second;
            if (req.target_scale == n.orig_scale) continue;
            if (n.conv_block != 1 && n.conv_block != 2 && n.conv_block != 4) continue;
            if (n.conv_block > 1 && (n.c % 16 != 0)) continue;

            auto r_tbl = rescale_table(n.orig_scale, req.target_scale);
            auto a_tbl = n.conv_use_lut ? n.conv_lut : identity_lut();
            auto fused = compose_unary_lut(a_tbl, r_tbl);
            bool id = is_identity_lut(fused);

            ConvFusionOverride ov;
            ov.use_lut = !id;
            ov.lut = fused;
            ov.emitted_scale = req.target_scale;
            ov.emitted_pad_value = (ov.use_lut && n.conv_block == 1) ? fused[0] : int8_t(0);
            ov.identity_elided = id && !n.conv_use_lut;
            plan.conv_overrides[op_pos] = ov;
            plan.emitted_scale[n.out_name] = req.target_scale;
            plan.emitted_pad_value[n.out_name] = ov.emitted_pad_value;

            if (req.via_resize_op_idx >= 0) {
                const auto& rn = nodes[static_cast<size_t>(req.via_resize_op_idx)];
                plan.emitted_scale[rn.out_name] = req.target_scale;
                plan.emitted_pad_value[rn.out_name] = ov.emitted_pad_value;
                plan.resize_overrides[req.via_resize_op_idx].emitted_scale = req.target_scale;
                plan.resize_overrides[req.via_resize_op_idx].emitted_pad_value = ov.emitted_pad_value;
            }

            plan.rescale_words_removed += req.downstream_words;
            bool is_convt = (n.conv_block > 1);
            if (is_convt) ++plan.convt_edges_fused;
            else ++plan.conv_edges_fused;

            std::string mode = ov.identity_elided
                                   ? "identity_elided"
                                   : ((req.via_resize_op_idx >= 0)
                                          ? "resize_hoist_conv"
                                          : (is_convt ? "convt_lut" : "conv_lut"));
            plan.fused_edges.push_back({
                n.out_name,
                report_idx,
                is_convt ? "ConvTranspose" : "Conv",
                req.consumer_op_idx,
                req.consumer_kind,
                n.orig_scale,
                req.target_scale,
                req.downstream_words,
                ov.identity_elided,
                mode,
            });
        }
    }

    // 5. Finalize upstream alignment flags on all AddScaleSpecs now that all upstream producers resolved
    for (auto& kv : plan.add_specs) {
        auto& sp = kv.second;
        sp.emitted_scale_a = plan.get_emitted_scale(sp.in0_name, sp.orig_scale_a);
        sp.emitted_scale_b = plan.get_emitted_scale(sp.in1_name, sp.orig_scale_b);
        sp.in0_aligned_upstream = (sp.emitted_scale_a == sp.compute_scale);
        sp.in1_aligned_upstream = (sp.emitted_scale_b == sp.compute_scale);
    }

    std::reverse(plan.fused_edges.begin(), plan.fused_edges.end());
    return plan;
}

}  // namespace anf
