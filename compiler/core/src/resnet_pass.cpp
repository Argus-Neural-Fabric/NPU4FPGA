#include "anf/compiler.hpp"
#include "anf/diagnostics.hpp"
#include "anf/math_quant.hpp"
#include "anf/npy_npz.hpp"
#include "anf/program_builder.hpp"
#include "anf/quant_engine.hpp"
#include "anf/quant_fusion.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <random>
#include <set>
#include <variant>

namespace anf {

namespace {

void emit_progress(const EventCallback& cb, const std::string& stage, int pct, const std::string& msg_key) {
    if (!cb) return;
    JsonValue p = JsonValue::object();
    p.set("stage", stage);
    p.set("percent", pct);
    p.set("i18n_key", msg_key);
    cb("progress", p);
}

struct PlanOp {
    std::string kind;  // Conv, MaxPool, AvgPool, Add, GAP, Alias, Gemm
    std::string in0;
    std::string in1;
    std::string out_name;
    std::vector<int8_t> w_q;
    std::vector<int32_t> bias_i32;
    std::vector<uint8_t> scales_u8;
    int h_in = 0, w_in = 0, c_in = 0;
    int h_out = 0, w_out = 0, c_out = 0;
    int kh = 0, kw = 0, sh = 1, sw = 1, pt = 0, pl = 0;
    int shf = 0;
    bool do_relu = false;
    bool use_lut = false;
    std::array<int8_t, 256> lut{};
    double scale_a = 1.0;
    double scale_b = 1.0;
    double out_scale = 1.0;
    int8_t pad_value = 0;
};

}  // namespace

std::string detect_pipeline(const onnx::Model& model) {
    if (model.graph.outputs.size() > 1) return "detection";
    bool has_det = false;
    bool has_cls = false;
    for (const auto& n : model.graph.nodes) {
        if (n.op_type == "ConvTranspose" || n.op_type == "Concat" ||
            n.op_type == "Resize" || n.op_type == "Split") {
            has_det = true;
        }
        if (n.op_type == "GlobalAveragePool" || n.op_type == "AveragePool" ||
            n.op_type == "Reshape" || n.op_type == "Gemm") {
            has_cls = true;
        }
    }
    if (has_det) return "detection";
    if (has_cls) return "classification";
    return "detection";
}

namespace {

std::vector<IssueDetail> collect_issues(const onnx::Model& model, const std::string& pipeline_req) {
    std::string effective = (pipeline_req.empty() || pipeline_req == "auto")
        ? detect_pipeline(model)
        : pipeline_req;

    const auto& nodes = model.graph.nodes;
    std::map<std::string, size_t> producer_idx;
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (const auto& o : nodes[i].outputs) {
            if (!o.empty()) producer_idx[o] = i;
        }
    }

    auto is_fused_silu_mul = [&](size_t idx) -> bool {
        const auto& n = nodes[idx];
        if (n.op_type != "Mul" || n.inputs.size() != 2) return false;
        for (int s = 0; s < 2; ++s) {
            const std::string& sig_in = n.inputs[s];
            const std::string& other = n.inputs[1 - s];
            auto it = producer_idx.find(sig_in);
            if (it == producer_idx.end()) continue;
            const auto& sig = nodes[it->second];
            if (sig.op_type == "Sigmoid" && sig.inputs.size() == 1 && sig.inputs[0] == other) {
                return true;
            }
        }
        return false;
    };

    auto unsupported_hint_key = [](const std::string& op) -> std::string {
        if (op == "Softmax" || op == "LogSoftmax") return "compat.hint.softmax";
        if (op == "Gelu" || op == "QuickGelu" || op == "Mish" || op == "Elu" ||
            op == "Selu" || op == "Tanh" || op == "Softplus" || op == "Clip") {
            return "compat.hint.activation";
        }
        if (op == "LayerNormalization" || op == "GroupNormalization" ||
            op == "InstanceNormalization" || op == "RMSNormalization") {
            return "compat.hint.norm";
        }
        if (op == "MatMul") return "compat.hint.matmul";
        if (op == "Transpose" || op == "Squeeze" || op == "Unsqueeze" || op == "Slice" || op == "Gather") {
            return "compat.hint.layout";
        }
        if (op == "Sub" || op == "Div" || op == "Pow" || op == "ReduceMean" || op == "ReduceSum") {
            return "compat.hint.elementwise";
        }
        return "compat.hint.generic";
    };

    static const std::set<std::string> kKnownOps = {
        "Conv", "ConvTranspose", "BatchNormalization", "Relu", "Sigmoid",
        "HardSwish", "LeakyRelu", "SiLU", "Add", "MaxPool", "AveragePool",
        "GlobalAveragePool", "Flatten", "Reshape", "Gemm", "Resize",
        "Split", "Concat", "Constant", "QuantizeLinear", "DequantizeLinear"
    };
    static const std::set<std::string> kDetectionOnlyOps = {
        "ConvTranspose", "Resize", "Split", "Concat"
    };
    static const std::set<std::string> kClassificationOnlyOps = {
        "Gemm", "GlobalAveragePool", "AveragePool", "Flatten", "Reshape"
    };

    std::vector<IssueDetail> issues;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        std::string out0 = n.outputs.empty() ? "" : n.outputs[0];

        if (n.op_type == "Mul") {
            if (!is_fused_silu_mul(i)) {
                IssueDetail d;
                d.node_index = static_cast<int>(i);
                d.node_name = n.name;
                d.op_type = n.op_type;
                d.output = out0;
                d.reason_key = "compat.reason.mul_not_silu";
                d.hint_key = "compat.hint.mul_not_silu";
                d.detail = "Standalone Mul is not supported (only Sigmoid(x)*x SiLU fusion is supported)";
                issues.push_back(std::move(d));
            }
            continue;
        }

        if (!kKnownOps.count(n.op_type)) {
            IssueDetail d;
            d.node_index = static_cast<int>(i);
            d.node_name = n.name;
            d.op_type = n.op_type;
            d.output = out0;
            d.reason_key = "compat.reason.unsupported_op";
            d.hint_key = unsupported_hint_key(n.op_type);
            d.detail = "Operator '" + n.op_type + "' is not supported by kv260";
            issues.push_back(std::move(d));
            continue;
        }

        if (effective == "classification" && kDetectionOnlyOps.count(n.op_type)) {
            IssueDetail d;
            d.node_index = static_cast<int>(i);
            d.node_name = n.name;
            d.op_type = n.op_type;
            d.output = out0;
            d.reason_key = "compat.reason.pipeline_mismatch";
            d.hint_key = "compat.hint.switch_detection";
            d.detail = "Operator '" + n.op_type + "' requires the detection pipeline";
            issues.push_back(std::move(d));
            continue;
        }
        if (effective == "detection" && kClassificationOnlyOps.count(n.op_type)) {
            IssueDetail d;
            d.node_index = static_cast<int>(i);
            d.node_name = n.name;
            d.op_type = n.op_type;
            d.output = out0;
            d.reason_key = "compat.reason.pipeline_mismatch";
            d.hint_key = "compat.hint.switch_classification";
            d.detail = "Operator '" + n.op_type + "' requires the classification pipeline";
            issues.push_back(std::move(d));
            continue;
        }

        if (n.op_type == "Conv" || n.op_type == "ConvTranspose") {
            int64_t group = n.get_int("group", 1);
            if (group != 1) {
                IssueDetail d;
                d.node_index = static_cast<int>(i);
                d.node_name = n.name;
                d.op_type = n.op_type;
                d.output = out0;
                d.reason_key = "compat.reason.conv_groups";
                d.hint_key = "compat.hint.conv_groups";
                d.detail = n.op_type + " has group=" + std::to_string(group) + " (only group=1 is supported)";
                issues.push_back(std::move(d));
            }
            auto dil = n.get_ints("dilations", {1, 1});
            bool bad_dil = false;
            for (int64_t v : dil) {
                if (v != 1) bad_dil = true;
            }
            if (bad_dil) {
                IssueDetail d;
                d.node_index = static_cast<int>(i);
                d.node_name = n.name;
                d.op_type = n.op_type;
                d.output = out0;
                d.reason_key = "compat.reason.conv_dilation";
                d.hint_key = "compat.hint.conv_dilation";
                d.detail = n.op_type + " has dilations != [1, 1] (only dilation=1 is supported)";
                issues.push_back(std::move(d));
            }
        } else if (n.op_type == "Resize") {
            std::string mode = n.get_string("mode", "nearest");
            if (mode != "nearest") {
                IssueDetail d;
                d.node_index = static_cast<int>(i);
                d.node_name = n.name;
                d.op_type = n.op_type;
                d.output = out0;
                d.reason_key = "compat.reason.resize_mode";
                d.hint_key = "compat.hint.resize_mode";
                d.detail = "Resize mode='" + mode + "' is not supported (only mode='nearest' is supported)";
                issues.push_back(std::move(d));
            }
        } else if (n.op_type == "QuantizeLinear" || n.op_type == "DequantizeLinear") {
            if (n.inputs.size() >= 3 && !n.inputs[2].empty()) {
                const onnx::TensorData* zp_t = nullptr;
                auto it = model.graph.initializers.find(n.inputs[2]);
                if (it != model.graph.initializers.end()) {
                    zp_t = &it->second;
                } else {
                    auto pit = producer_idx.find(n.inputs[2]);
                    if (pit != producer_idx.end() && nodes[pit->second].op_type == "Constant") {
                        auto* va = nodes[pit->second].find_attr("value");
                        if (va) zp_t = &va->t;
                    }
                }
                if (zp_t != nullptr) {
                    auto zps = zp_t->to_double();
                    bool non_zero = false;
                    for (double v : zps) {
                        if (v != 0.0) { non_zero = true; break; }
                    }
                    if (non_zero) {
                        IssueDetail d;
                        d.node_index = static_cast<int>(i);
                        d.node_name = n.name;
                        d.op_type = n.op_type;
                        d.output = out0;
                        d.reason_key = "compat.reason.qdq_asymmetric";
                        d.hint_key = "compat.hint.qdq_symmetric";
                        d.detail = n.op_type + " has non-zero zero_point (ANF-ISA v1 requires symmetric zero_point == 0)";
                        issues.push_back(std::move(d));
                    }
                }
            }
        }
    }
    return issues;
}

JsonValue issues_to_json(const std::vector<IssueDetail>& issues) {
    JsonValue arr = JsonValue::array();
    for (const auto& d : issues) {
        JsonValue j = JsonValue::object();
        j.set("node_index", d.node_index);
        j.set("node_name", d.node_name);
        j.set("op_type", d.op_type);
        j.set("output", d.output);
        j.set("severity", d.severity);
        j.set("reason_key", d.reason_key);
        j.set("hint_key", d.hint_key);
        j.set("detail", d.detail);
        arr.push_back(std::move(j));
    }
    return arr;
}

}  // namespace

JsonValue check_compatibility(const onnx::Model& model, const std::string& pipeline) {
    std::string effective = (pipeline.empty() || pipeline == "auto")
        ? detect_pipeline(model)
        : pipeline;
    auto issues = collect_issues(model, effective);

    JsonValue c = JsonValue::object();
    c.set("compatible", issues.empty());
    c.set("pipeline", effective);
    c.set("unsupported_count", static_cast<int64_t>(issues.size()));

    std::set<std::string> uniq_ops;
    for (const auto& d : issues) uniq_ops.insert(d.op_type);
    JsonValue op_arr = JsonValue::array();
    for (const auto& op : uniq_ops) op_arr.push_back(op);
    c.set("unsupported_ops", op_arr);
    c.set("issues", issues_to_json(issues));
    return c;
}

void validate_compatibility_or_throw(const onnx::Model& model, const std::string& pipeline) {
    auto issues = collect_issues(model, pipeline);
    if (issues.empty()) return;

    std::set<std::string> uniq_ops;
    for (const auto& d : issues) uniq_ops.insert(d.op_type);
    std::string ops_str;
    for (const auto& op : uniq_ops) {
        if (!ops_str.empty()) ops_str += ", ";
        ops_str += op;
    }
    std::string msg = "Found " + std::to_string(issues.size()) +
        " incompatible node(s) for kv260 (" + pipeline + "): " + ops_str;
    throw CompilerError("ANF_E_UNSUPPORTED_OP", msg, {}, std::move(issues));
}

JsonValue inspect_onnx_json(const std::string& onnx_path) {
    auto model = onnx::load_onnx(onnx_path);
    std::map<std::string, std::vector<int64_t>> shapes;
    onnx::infer_shapes(model, shapes);

    JsonValue res = JsonValue::object();
    res.set("path", onnx_path);
    res.set("ir_version", model.ir_version);
    res.set("opset_version", model.opset_version);
    res.set("graph_name", model.graph.name);
    std::string suggested = detect_pipeline(model);
    res.set("suggested_pipeline", suggested);

    JsonValue inputs = JsonValue::array();
    for (const auto& vi : model.graph.inputs) {
        if (model.graph.initializers.count(vi.name)) continue;
        JsonValue iv = JsonValue::object();
        iv.set("name", vi.name);
        JsonValue sh = JsonValue::array();
        if (shapes.count(vi.name)) {
            for (auto d : shapes.at(vi.name)) sh.push_back(d);
        }
        iv.set("shape", sh);
        inputs.push_back(iv);
    }
    res.set("inputs", inputs);

    JsonValue outputs = JsonValue::array();
    for (const auto& vo : model.graph.outputs) {
        JsonValue ov = JsonValue::object();
        ov.set("name", vo.name);
        JsonValue sh = JsonValue::array();
        if (shapes.count(vo.name)) {
            for (auto d : shapes.at(vo.name)) sh.push_back(d);
        }
        ov.set("shape", sh);
        outputs.push_back(ov);
    }
    res.set("outputs", outputs);

    std::map<std::string, int> op_counts;
    int64_t weight_params = 0;
    for (const auto& n : model.graph.nodes) op_counts[n.op_type]++;
    for (const auto& kv : model.graph.initializers) weight_params += kv.second.numel();

    JsonValue ops = JsonValue::object();
    for (const auto& kv : op_counts) ops.set(kv.first, kv.second);
    res.set("op_counts", ops);
    res.set("node_count", model.graph.nodes.size());
    res.set("initializer_count", model.graph.initializers.size());
    res.set("parameter_count", weight_params);
    res.set("compatibility", check_compatibility(model, suggested));
    return res;
}

JsonValue compile_resnet18(const CompileOptions& opts, const EventCallback& on_event) {
    auto t0 = std::chrono::steady_clock::now();
    emit_progress(on_event, "parse", 5, "log.stage.parse");

    auto model = onnx::load_onnx(opts.onnx_path);
    std::map<std::string, std::vector<int64_t>> shapes;
    onnx::infer_shapes(model, shapes);
    validate_compatibility_or_throw(model, "classification");
    const auto& graph = model.graph;

    QuantConfig qcfg;
    qcfg.pipeline = "classification";
    qcfg.calib_path = opts.sample_path;
    qcfg.act_method = parse_act_calib_method(opts.quant_method);
    qcfg.percentile = opts.quant_percentile;
    qcfg.weight_method = parse_weight_quant_method(opts.quant_weight_method);
    qcfg.max_samples = opts.calib_max_samples;
    qcfg.bias_correction = opts.quant_bias_correction;
    qcfg.cle = opts.quant_cle;
    qcfg.ooc_parallel = opts.ooc_parallel;
    qcfg.ooc_mem_mb = opts.ooc_mem_mb;
    for (const auto& spec : opts.layer_overrides) {
        qcfg.overrides.push_back(parse_layer_override_spec(spec));
    }

    std::optional<QuantProfile> loaded_prof;
    if (!opts.quant_profile_path.empty()) {
        loaded_prof = QuantProfile::load_file(opts.quant_profile_path);
    }

    emit_progress(on_event, "quantize", 20, "log.stage.quantize");
    EventCallback quant_ev = nullptr;
    if (on_event) {
        quant_ev = [&](const std::string& ev_name, const JsonValue& payload) {
            if (ev_name == "progress" && payload.contains("percent")) {
                int p = static_cast<int>(payload.at("percent").as_int());
                int mapped = 20 + (p * 35) / 100; // [20%, 55%]
                emit_progress(on_event, "quantize", mapped, "log.stage.quantize");
            } else {
                on_event(ev_name, payload);
            }
        };
    }
    auto qres = run_quantization(
        model, shapes, qcfg, opts.onnx_path,
        loaded_prof ? &(*loaded_prof) : nullptr,
        quant_ev,
        /*need_sample0_tensors=*/true);

    const std::string& inp_name = qres.graph.input_name;
    const auto& inp_shape = qres.graph.input_shape;
    int in_c = static_cast<int>(inp_shape[1]);
    int in_h = static_cast<int>(inp_shape[2]);
    int in_w = static_cast<int>(inp_shape[3]);
    double x_scale = qres.profile.input_scale;
    const std::string& cal_mode = qres.profile.calib_mode;
    const auto& x_fp = qres.sample0_fp32_nchw;
    const auto& act_in = qres.sample0_int8_tensors.at(inp_name);

    // Build NCHW int8 input copy for optional S2D stem folding
    std::vector<int8_t> x_q_nchw(static_cast<size_t>(in_c) * in_h * in_w);
    for (int c = 0; c < in_c; ++c) {
        for (int y = 0; y < in_h; ++y) {
            for (int x = 0; x < in_w; ++x) {
                x_q_nchw[(static_cast<size_t>(c) * in_h + y) * in_w + x] = act_in.at(y, x, c);
            }
        }
    }

    const bool can_s2d = (opts.dual_bank && in_c == 3 && in_h == 224 && in_w == 224 &&
                          in_h % 2 == 0 && in_w % 2 == 0 &&
                          !qres.graph.ops.empty() && qres.graph.ops[0].kind == "Conv");
    TensorI8 x_s2d;
    std::vector<int8_t> x_s2d_p16;
    if (can_s2d) {
        x_s2d = fold_conv1_s2d_input(x_q_nchw.data(), in_c, in_h, in_w);
        x_s2d_p16 = pad_nhwc_c16(x_s2d);
    }
    auto act_in_p16 = pad_nhwc_c16(act_in);

    std::vector<PlanOp> ops_plan;
    ops_plan.reserve(qres.graph.ops.size());
    for (size_t oi = 0; oi < qres.graph.ops.size(); ++oi) {
        const auto& qop = qres.graph.ops[oi];
        const auto& lp = qres.profile.layers[oi];
        PlanOp op;
        op.kind = qop.kind;
        op.in0 = qop.inputs[0];
        if (qop.inputs.size() > 1) op.in1 = qop.inputs[1];
        op.out_name = qop.out_name;
        op.out_scale = lp.out_scale;
        op.pad_value = lp.pad_value;
        op.do_relu = qop.relu;

        const auto& x_in_t = qres.sample0_int8_tensors.at(op.in0);
        op.h_in = x_in_t.h; op.w_in = x_in_t.w; op.c_in = x_in_t.c;
        op.h_out = qop.out_h; op.w_out = qop.out_w; op.c_out = qop.out_c;

        if (qop.kind == "Conv" || qop.kind == "Gemm") {
            const auto& sc = qres.solved_convs.at(qop.idx);
            op.w_q = sc.qw;
            op.bias_i32 = sc.bias_i32;
            op.scales_u8 = sc.scales_u8;
            op.shf = sc.shift;
            op.use_lut = sc.use_lut;
            op.lut = sc.lut;
            op.kh = qop.folded.kh; op.kw = qop.folded.kw;
            op.sh = qop.folded.sh; op.sw = qop.folded.sw;
            op.pt = qop.folded.pads[0]; op.pl = qop.folded.pads[1];
        } else if (qop.kind == "MaxPool" || qop.kind == "AvgPool" || qop.kind == "GAP") {
            op.kh = qop.kh; op.kw = qop.kw;
            op.sh = qop.sh; op.sw = qop.sw;
            op.pt = qop.pt; op.pl = qop.pl;
        } else if (qop.kind == "Add") {
            op.scale_a = qres.profile.tensor_scales.at(op.in0);
            op.scale_b = qres.profile.tensor_scales.at(op.in1);
        } else if (qop.kind != "Alias") {
            throw CompilerError("ANF_E_UNSUPPORTED_OP",
                                "Unsupported op in classification compiler: " + qop.kind);
        }
        ops_plan.push_back(std::move(op));
    }

    emit_progress(on_event, "schedule", 60, "log.stage.schedule");
    ProgramBuilder pb(opts.dual_bank);
    const bool use_s2d_stem = (can_s2d && ops_plan.size() >= 2 &&
                               ops_plan[0].kind == "Conv" && ops_plan[1].kind == "MaxPool" &&
                               ops_plan[0].out_name == ops_plan[1].in0 &&
                               ops_plan[0].h_in == 224 && ops_plan[0].w_in == 224 && ops_plan[0].c_in == 3 &&
                               ops_plan[0].kh == 7 && ops_plan[0].kw == 7 &&
                               ops_plan[0].sh == 2 && ops_plan[0].sw == 2 &&
                               ops_plan[0].pt == 3 && ops_plan[0].pl == 3 &&
                               ops_plan[0].pad_value == 0);
    uint64_t in_ddr = pb.alloc_act_ddr(use_s2d_stem ? x_s2d_p16.size() : act_in_p16.size());
    std::string out_name_final = graph.outputs[0].name;
    const auto& golden_raw = qres.sample0_int8_tensors.at(out_name_final);
    int c_out_final = static_cast<int>(golden_raw.data.size());
    int out_ddr_sz = align16(c_out_final);
    uint64_t out_ddr = pb.alloc_act_ddr(out_ddr_sz);

    std::map<std::string, int> last_use;
    for (int oi = 0; oi < static_cast<int>(ops_plan.size()); ++oi) {
        const auto& op = ops_plan[oi];
        last_use[op.in0] = oi;
        if (op.kind == "Add") last_use[op.in1] = oi;
    }
    last_use[out_name_final] = static_cast<int>(ops_plan.size());

    struct LiveEntry { int addr; int span; int h, w, c; };
    struct SpilledEntry { uint64_t ddr; int h, w, c; };
    std::map<std::string, LiveEntry> act_live;
    std::map<std::string, SpilledEntry> act_spilled;

    auto try_alloc_in_bank = [&](int bank, int span_bytes) -> int {
        int base = (bank == 0) ? ACT_BANK0_BASE : ACT_BANK1_BASE;
        std::vector<std::pair<int, int>> used;
        for (const auto& kv : act_live) {
            if (((kv.second.addr >> 20) & 1) == bank) {
                used.emplace_back(kv.second.addr - base, kv.second.addr - base + kv.second.span);
            }
        }
        std::sort(used.begin(), used.end());
        int cand = 0;
        for (const auto& [u0, u1] : used) {
            if (cand + span_bytes <= u0) return base + cand;
            cand = std::max(cand, align64(u1));
        }
        if (cand + span_bytes <= ACT_BANK_SIZE) return base + cand;
        return -1;
    };

    std::function<int(int, int, int, int, const std::set<std::string>&)> act_alloc;
    act_alloc = [&](int h, int w, int c, int prefer_bank, const std::set<std::string>& prot) -> int {
        int span = sram_span_bytes(h, w, c);
        int banks[2] = {opts.dual_bank ? prefer_bank : 0, opts.dual_bank ? (1 - prefer_bank) : 0};
        int n_banks = opts.dual_bank ? 2 : 1;
        for (int bi = 0; bi < n_banks; ++bi) {
            int addr = try_alloc_in_bank(banks[bi], span);
            if (addr >= 0) return addr;
        }
        std::string victim;
        std::pair<int, int> best_key = {-1, -1};
        for (const auto& kv : act_live) {
            if (prot.count(kv.first)) continue;
            auto lu = last_use.count(kv.first) ? last_use.at(kv.first) : 0;
            std::pair<int, int> key = {lu, kv.second.span};
            if (victim.empty() || key > best_key) {
                best_key = key;
                victim = kv.first;
            }
        }
        if (victim.empty()) throw CompilerError("ANF_E_ACT_OVERFLOW", "ACT_URAM overflow");
        auto v = act_live.at(victim);
        act_live.erase(victim);
        uint64_t v_ddr = pb.alloc_act_ddr(ddr_tensor_bytes(v.h, v.w, v.c));
        pb.store_act(v_ddr, v.addr, v.h, v.w, v.c);
        act_spilled[victim] = {v_ddr, v.h, v.w, v.c};
        return act_alloc(h, w, c, prefer_bank, prot);
    };

    auto ensure_resident = [&](const std::string& name, int prefer_bank, const std::set<std::string>& prot) -> int {
        auto lit = act_live.find(name);
        if (lit != act_live.end()) return lit->second.addr;
        auto sit = act_spilled.find(name);
        if (sit == act_spilled.end()) throw CompilerError("ANF_E_MISSING_TENSOR", "Missing tensor: " + name);
        auto sp = sit->second;
        act_spilled.erase(sit);
        int sram_a = act_alloc(sp.h, sp.w, sp.c, prefer_bank, prot);
        pb.load_act(sp.ddr, sram_a, sp.h, sp.w, sp.c);
        act_live[name] = {sram_a, sram_span_bytes(sp.h, sp.w, sp.c), sp.h, sp.w, sp.c};
        return sram_a;
    };

    auto free_dead = [&](int oi) {
        for (auto it = act_live.begin(); it != act_live.end();) {
            int lu = last_use.count(it->first) ? last_use.at(it->first) : -1;
            if (lu <= oi) it = act_live.erase(it);
            else ++it;
        }
    };

    size_t start_idx = 0;
    if (use_s2d_stem) {
        const auto& c1 = ops_plan[0];
        const auto& mp = ops_plan[1];
        auto w1_s2d = fold_conv1_s2d_weight(c1.w_q, c1.c_out, c1.c_in, c1.kh, c1.kw);
        const int A_IN_FULL = ACT_BANK0_BASE;
        const int A_MP_FULL = ACT_BANK0_BASE + 0x40000;
        const int A_C1_TMP  = ACT_BANK1_BASE;

        pb.load_act(in_ddr, A_IN_FULL, 112, 112, 12);
        auto w1_packed = pack_weights(w1_s2d, c1.c_out, 12, 4, 4, nullptr, &c1.bias_i32, &c1.scales_u8);
        uint64_t w1_ddr = pb.alloc_const(w1_packed.bytes);
        int w1_sram = pb.next_wgt_base();
        pb.emit_wgt_load(w1_ddr, w1_sram, static_cast<int>(w1_packed.bytes.size()));

        uint8_t flags_c1 = isa::FLAG_BIAS_EN | isa::FLAG_REQUANT | isa::FLAG_PER_CH |
                           (c1.do_relu ? isa::FLAG_RELU : 0) |
                           (c1.use_lut ? isa::FLAG_ACT_LUT : 0);
        LutId lid_c1 = c1.use_lut ? pb.register_lut(c1.lut) : kNoLut;
        int row_in_span = sram_span_bytes(1, 112, 16);
        int row_mp_span = sram_span_bytes(1, 56, 64);

        for (int s = 0; s < 4; ++s) {
            int mp_oh0 = s * 14;
            int mp_h = 14;
            int c1_y0 = std::max(0, 2 * mp_oh0 - 1);
            int c1_y1 = std::min(111, 2 * (mp_oh0 + mp_h - 1) + 1);
            int c1_h = c1_y1 - c1_y0 + 1;
            int mp_pt = (mp_oh0 == 0) ? 1 : 0;

            int in_y0 = std::max(0, c1_y0 - 2);
            int in_y1 = std::min(111, c1_y1 + 1);
            int in_h = in_y1 - in_y0 + 1;
            int c1_pt = std::max(0, 2 - c1_y0);

            pb.conv(A_IN_FULL + in_y0 * row_in_span, A_C1_TMP, in_h, 112, c1_h, 112, 1,
                    w1_packed.oc_blks, 4, w1_sram, w1_sram + w1_packed.w_only_bytes,
                    4, 4, 1, 1, c1_pt, 2, c1.shf, 1, flags_c1, lid_c1);
            pb.emit_maxpool(A_C1_TMP, c1_h, 112, 64, A_MP_FULL + mp_oh0 * row_mp_span,
                            mp_h, 56, mp.kh, mp.kw, mp.sh, mp.sw, mp_pt, mp.pl);
        }
        act_live[mp.out_name] = {A_MP_FULL, sram_span_bytes(56, 56, 64), 56, 56, 64};
        start_idx = 2;
    } else {
        int s0 = act_alloc(in_h, in_w, in_c, 0, {inp_name});
        pb.load_act(in_ddr, s0, in_h, in_w, in_c);
        act_live[inp_name] = {s0, sram_span_bytes(in_h, in_w, in_c), in_h, in_w, in_c};
    }

    for (size_t oi = start_idx; oi < ops_plan.size(); ++oi) {
        const auto& op = ops_plan[oi];
        if (op.kind == "Conv") {
            int in_sram = ensure_resident(op.in0, 0, {op.in0});
            int in_bank = (in_sram >> 20) & 1;
            int out_sram = act_alloc(op.h_out, op.w_out, op.c_out, 1 - in_bank, {op.in0});
            LutId lid = op.use_lut ? pb.register_lut(op.lut) : kNoLut;
            pb.emit_conv_chunked(in_sram, op.h_in, op.w_in, op.c_in,
                                 out_sram, op.h_out, op.w_out, op.c_out,
                                 op.w_q, nullptr,
                                 op.kh, op.kw, op.sh, op.sw, op.pt, op.pl,
                                 1, op.shf, true, op.do_relu, -1, -1,
                                 &op.bias_i32, &op.scales_u8, op.use_lut, lid);
            act_live[op.out_name] = {out_sram, sram_span_bytes(op.h_out, op.w_out, op.c_out),
                                     op.h_out, op.w_out, op.c_out};
            free_dead(static_cast<int>(oi));
        } else if (op.kind == "MaxPool") {
            int in_sram = ensure_resident(op.in0, 0, {op.in0});
            int out_sram = act_alloc(op.h_out, op.w_out, op.c_out, 1 - ((in_sram >> 20) & 1), {op.in0});
            pb.emit_maxpool(in_sram, op.h_in, op.w_in, op.c_in, out_sram, op.h_out, op.w_out,
                            op.kh, op.kw, op.sh, op.sw, op.pt, op.pl);
            act_live[op.out_name] = {out_sram, sram_span_bytes(op.h_out, op.w_out, op.c_out),
                                     op.h_out, op.w_out, op.c_out};
            free_dead(static_cast<int>(oi));
        } else if (op.kind == "AvgPool") {
            int in_sram = ensure_resident(op.in0, 0, {op.in0});
            int out_sram = act_alloc(op.h_out, op.w_out, op.c_out, 1 - ((in_sram >> 20) & 1), {op.in0});
            pb.emit_avgpool(in_sram, op.h_in, op.w_in, op.c_in, out_sram, op.h_out, op.w_out,
                            op.kh, op.kw, op.sh, op.sw, op.pt, op.pl);
            act_live[op.out_name] = {out_sram, sram_span_bytes(op.h_out, op.w_out, op.c_out),
                                     op.h_out, op.w_out, op.c_out};
            free_dead(static_cast<int>(oi));
        } else if (op.kind == "Add") {
            int a_sram = ensure_resident(op.in0, 0, {op.in0, op.in1});
            int b_sram = ensure_resident(op.in1, 0, {op.in0, op.in1});
            bool a_dead = (last_use.count(op.in0) ? last_use.at(op.in0) : -1) <= static_cast<int>(oi);
            bool b_dead = (last_use.count(op.in1) ? last_use.at(op.in1) : -1) <= static_cast<int>(oi);

            std::set<std::string> prot = {op.in0, op.in1};
            int a_eff = a_sram;
            bool a_eff_reusable = a_dead;
            bool self_add = (op.in0 == op.in1);
            if (op.scale_a != op.out_scale) {
                auto tbl = rescale_table(op.scale_a, op.out_scale);
                if (!is_identity_lut(tbl)) {
                    LutId lid = pb.register_lut(tbl);
                    if (a_dead && !self_add) {
                        pb.emit_vector(isa::OP_G_ACT_LUT, a_sram, a_sram, op.h_in, op.w_in, op.c_in,
                                       -1, false, 0, false, false, lid);
                    } else {
                        std::string tmp_a = "__add_ra_" + std::to_string(oi);
                        a_eff = act_alloc(op.h_in, op.w_in, op.c_in, 1 - ((a_sram >> 20) & 1), prot);
                        act_live[tmp_a] = {a_eff, sram_span_bytes(op.h_in, op.w_in, op.c_in), op.h_in, op.w_in, op.c_in};
                        last_use[tmp_a] = static_cast<int>(oi);
                        prot.insert(tmp_a);
                        a_eff_reusable = true;
                        pb.emit_vector(isa::OP_G_ACT_LUT, a_sram, a_eff, op.h_in, op.w_in, op.c_in,
                                       -1, false, 0, false, false, lid);
                    }
                }
            }

            int b_eff = self_add ? a_eff : b_sram;
            bool b_eff_reusable = self_add ? a_eff_reusable : b_dead;
            if (!self_add && op.scale_b != op.out_scale) {
                auto tbl = rescale_table(op.scale_b, op.out_scale);
                if (!is_identity_lut(tbl)) {
                    LutId lid = pb.register_lut(tbl);
                    if (b_dead) {
                        pb.emit_vector(isa::OP_G_ACT_LUT, b_sram, b_sram, op.h_in, op.w_in, op.c_in,
                                       -1, false, 0, false, false, lid);
                    } else {
                        std::string tmp_b = "__add_rb_" + std::to_string(oi);
                        b_eff = act_alloc(op.h_in, op.w_in, op.c_in, 1 - ((b_sram >> 20) & 1), prot);
                        act_live[tmp_b] = {b_eff, sram_span_bytes(op.h_in, op.w_in, op.c_in), op.h_in, op.w_in, op.c_in};
                        last_use[tmp_b] = static_cast<int>(oi);
                        prot.insert(tmp_b);
                        b_eff_reusable = true;
                        pb.emit_vector(isa::OP_G_ACT_LUT, b_sram, b_eff, op.h_in, op.w_in, op.c_in,
                                       -1, false, 0, false, false, lid);
                    }
                }
            }

            int dst_sram;
            if (a_eff_reusable) {
                dst_sram = a_eff;
            } else if (b_eff_reusable) {
                dst_sram = b_eff;
            } else {
                dst_sram = act_alloc(op.h_in, op.w_in, op.c_in, 1 - ((a_eff >> 20) & 1), prot);
            }
            pb.emit_vector(isa::OP_G_EW_ADD, a_eff, dst_sram, op.h_in, op.w_in, op.c_in,
                           b_eff, false, 0, op.do_relu, false);
            free_dead(static_cast<int>(oi));
            act_live[op.out_name] = {dst_sram, sram_span_bytes(op.h_in, op.w_in, op.c_in),
                                     op.h_in, op.w_in, op.c_in};
        } else if (op.kind == "GAP") {
            int in_sram = ensure_resident(op.in0, 0, {op.in0});
            int out_sram = act_alloc(1, 1, op.c_in, 1 - ((in_sram >> 20) & 1), {op.in0});
            pb.emit_avgpool(in_sram, op.h_in, op.w_in, op.c_in, out_sram, 1, 1,
                            op.h_in, op.w_in, op.h_in, op.w_in);
            act_live[op.out_name] = {out_sram, sram_span_bytes(1, 1, op.c_in), 1, 1, op.c_in};
            free_dead(static_cast<int>(oi));
        } else if (op.kind == "Alias") {
            if (act_live.count(op.in0)) act_live[op.out_name] = act_live.at(op.in0);
            else if (act_spilled.count(op.in0)) act_spilled[op.out_name] = act_spilled.at(op.in0);
            free_dead(static_cast<int>(oi));
        } else if (op.kind == "Gemm") {
            int in_sram = ensure_resident(op.in0, 0, {op.in0});
            int out_sram = act_alloc(1, 1, op.c_out, 1 - ((in_sram >> 20) & 1), {op.in0});
            int kh = op.kh > 0 ? op.kh : 1;
            int kw = op.kw > 0 ? op.kw : 1;
            LutId lid = op.use_lut ? pb.register_lut(op.lut) : kNoLut;
            pb.emit_conv_chunked(in_sram, op.h_in, op.w_in, op.c_in, out_sram, 1, 1, op.c_out,
                                 op.w_q, nullptr,
                                 kh, kw, 1, 1, 0, 0, 1, op.shf, true, false,
                                 -1, -1, &op.bias_i32, &op.scales_u8, op.use_lut, lid);
            act_live[op.out_name] = {out_sram, sram_span_bytes(1, 1, op.c_out), 1, 1, op.c_out};
            free_dead(static_cast<int>(oi));
        }
    }

    int final_sram = ensure_resident(out_name_final, 0, {});
    pb.store_act(out_ddr, final_sram, 1, 1, c_out_final);

    emit_progress(on_event, "emit", 85, "log.stage.emit");
    auto golden_p16 = pad_nhwc_c16(golden_raw);

    JsonValue in_meta = JsonValue::object();
    in_meta.set("name", inp_name);
    if (use_s2d_stem) {
        JsonValue s2d_sh = JsonValue::array();
        s2d_sh.push_back(x_s2d.h); s2d_sh.push_back(x_s2d.w); s2d_sh.push_back(align16(x_s2d.c));
        in_meta.set("shape", s2d_sh);
        JsonValue raw_sh = JsonValue::array();
        for (auto d : inp_shape) raw_sh.push_back(d);
        in_meta.set("raw_nchw_shape", raw_sh);
        in_meta.set("layout", "nhwc16_s2d");
        in_meta.set("dtype", "int8");
        in_meta.set("scale", x_scale);
        in_meta.set("ddr_offset", in_ddr);
        in_meta.set("size_bytes", x_s2d_p16.size());
    } else {
        JsonValue sh = JsonValue::array();
        for (auto d : inp_shape) sh.push_back(d);
        in_meta.set("shape", sh);
        JsonValue ssh = JsonValue::array();
        ssh.push_back(1); ssh.push_back(in_h); ssh.push_back(in_w); ssh.push_back(align16(in_c));
        in_meta.set("storage_shape", ssh);
        in_meta.set("layout", "nhwc16");
        in_meta.set("dtype", "int8");
        in_meta.set("scale", x_scale);
        in_meta.set("ddr_offset", in_ddr);
        in_meta.set("size_bytes", act_in_p16.size());
    }

    JsonValue out_meta = JsonValue::object();
    out_meta.set("name", out_name_final);
    JsonValue osh = JsonValue::array();
    osh.push_back(1); osh.push_back(c_out_final);
    out_meta.set("shape", osh);
    JsonValue ossh = JsonValue::array();
    ossh.push_back(1); ossh.push_back(1); ossh.push_back(1); ossh.push_back(align16(c_out_final));
    out_meta.set("storage_shape", ossh);
    out_meta.set("layout", "nhwc16");
    out_meta.set("dtype", "int8");
    out_meta.set("scale", qres.profile.tensor_scales.at(out_name_final));
    out_meta.set("ddr_offset", out_ddr);
    out_meta.set("size_bytes", c_out_final);
    out_meta.set("storage_bytes", out_ddr_sz);

    JsonValue extra = JsonValue::object();
    extra.set("calibration", cal_mode);
    extra.set("quant_summary", qres.report.summary_json());

    auto manifest = pb.save_bundle(
        opts.out_dir, in_meta, out_meta,
        use_s2d_stem ? x_s2d_p16 : act_in_p16,
        use_s2d_stem ? std::vector<int64_t>{x_s2d.h, x_s2d.w, align16(x_s2d.c)}
                     : std::vector<int64_t>{1, in_h, in_w, align16(in_c)},
        golden_raw.data, extra);

    namespace fs = std::filesystem;
    write_npy((fs::path(opts.out_dir) / "input_nchw.npy").string(), "<f4",
              inp_shape, x_fp.data(), x_fp.size() * sizeof(float));
    write_npy((fs::path(opts.out_dir) / "golden_p16.npy").string(), "|i1",
              {static_cast<int64_t>(golden_p16.size())}, golden_p16.data(), golden_p16.size());

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    manifest.set("compile_time_s", elapsed_s);
    emit_progress(on_event, "done", 100, "log.stage.done");
    return manifest;
}

}  // namespace anf
