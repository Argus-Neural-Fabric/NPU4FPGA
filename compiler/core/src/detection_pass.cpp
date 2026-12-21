#include "anf/compiler.hpp"
#include "anf/diagnostics.hpp"
#include "anf/math_quant.hpp"
#include "anf/npy_npz.hpp"
#include "anf/program_builder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <tuple>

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

struct DetTensor {
    TensorI8 data;
    double scale = 1.0;
    int64_t addr = -1;
    int8_t pad_value = 0;

    int row() const { return data.w * align16(data.c); }
    int sram_row() const { return sram_span_bytes(1, data.w, data.c); }
    int total_bytes() const { return row() * data.h; }

    JsonValue meta(const std::string& name) const {
        JsonValue m = JsonValue::object();
        m.set("name", name);
        JsonValue sh = JsonValue::array();
        sh.push_back(1); sh.push_back(data.c); sh.push_back(data.h); sh.push_back(data.w);
        m.set("shape", sh);
        JsonValue ssh = JsonValue::array();
        ssh.push_back(1); ssh.push_back(data.h); ssh.push_back(data.w); ssh.push_back(align16(data.c));
        m.set("storage_shape", ssh);
        m.set("layout", "nhwc16");
        m.set("dtype", "int8");
        m.set("scale", scale);
        m.set("ddr_offset", addr);
        m.set("size_bytes", static_cast<int64_t>(row()) * data.h);
        return m;
    }
};

struct ConvSpec {
    int idx = 0;
    std::string in_name;
    std::string out_name;
    std::array<int, 3> in_shape = {0, 0, 0};   // H, W, C
    std::array<int, 3> out_shape = {0, 0, 0};  // H*block, W*block, C_out/block^2
    int conv_h = 0, conv_w = 0, conv_co = 0;
    int block = 1;
    int kh = 1, kw = 1, sh = 1, sw = 1;
    std::array<int, 4> pads = {0, 0, 0, 0};
    std::vector<int8_t> qw;
    std::vector<int32_t> bias;
    std::vector<uint8_t> scales;
    int shift = 0;
    bool relu = false;
    bool use_lut = false;
    std::array<int8_t, 256> lut{};
    DetTensor out_tensor;
    std::vector<uint8_t> wgt_packed;
    int wgt_only_bytes = 0;
    int wgt_nb = 0;
    bool single_chunk = false;
};

struct DetOp {
    std::string kind;  // Conv, Concat, MaxPool, Add, Resize, Split
    ConvSpec conv;
    std::vector<std::string> inputs;
    std::string in0, in1;
    std::string out_name;
    DetTensor out_tensor;
    int kh = 0, kw = 0, sh = 1, sw = 1, pt = 0, pl = 0;
    int sy = 1, sx = 1;
    struct SplitOut { std::string key; int offset; int cnt; DetTensor out_t; };
    std::vector<SplitOut> split_outs;
};

struct StageTrace {
    int out_first = 0;
    int out_rows = 0;
    int in_lo = 0;
    int in_count = 0;
    int pad_top = 0;
};

struct PlanResult {
    bool valid = false;
    int r_step = 0;
    std::vector<std::vector<StageTrace>> strips;
    double halo_overhead = 0.0;
    // For stem:
    double cost = 0.0;
    bool drain = false;
};

std::tuple<int, int, int> row_window(int out_first, int out_rows, int h_in, int kh, int sh, int pt) {
    int start = out_first * sh - pt;
    int lo = std::max(0, start);
    int hi = std::min(h_in, (out_first + out_rows - 1) * sh - pt + kh);
    int top = lo - start;
    return {lo, hi - lo, top};
}

bool chain_strip_trace(const std::vector<const ConvSpec*>& chain, int first_last, int rows_last,
                       std::vector<StageTrace>& stages) {
    int n = static_cast<int>(chain.size());
    stages.assign(n, StageTrace{});
    int cur_first = first_last, cur_rows = rows_last;
    for (int k = n - 1; k >= 0; --k) {
        const auto* sp = chain[k];
        auto [lo, cnt, top] = row_window(cur_first, cur_rows, sp->in_shape[0], sp->kh, sp->sh, sp->pads[0]);
        if (cnt <= 0) return false;
        stages[k] = {cur_first, cur_rows, lo, cnt, top};
        cur_first = lo;
        cur_rows = cnt;
    }
    return true;
}

PlanResult plan_chain_strips(const std::vector<const ConvSpec*>& chain, int bank_size,
                             bool cross_bank, bool stem = false) {
    const auto* last = chain.back();
    int h_last = last->conv_h;
    int in0_sram_row = sram_span_bytes(1, chain[0]->in_shape[1], chain[0]->in_shape[2]);
    std::vector<int> out_sram_rows(chain.size());
    for (size_t k = 0; k < chain.size(); ++k) {
        out_sram_rows[k] = sram_span_bytes(1, chain[k]->conv_w, chain[k]->conv_co);
    }
    int fin_sram_row = last->out_tensor.sram_row() * last->block;

    auto fits_rows = [&](int r_step, std::vector<std::vector<StageTrace>>& strips, double& halo_ov) -> bool {
        double total_macs = 0.0;
        double base_macs = 0.0;
        strips.clear();
        int first = 0;
        while (first < h_last) {
            int rows = std::min(r_step, h_last - first);
            std::vector<StageTrace> tr;
            if (!chain_strip_trace(chain, first, rows, tr)) return false;
            for (size_t k = 0; k < chain.size(); ++k) {
                const auto* sp = chain[k];
                const auto& st = tr[k];
                int in_b = st.in_count * (k == 0 ? in0_sram_row : out_sram_rows[k - 1]);
                int conv_b = st.out_rows * out_sram_rows[k];
                if (k == chain.size() - 1 && sp->block > 1) {
                    int d2s_b = st.out_rows * fin_sram_row;
                    if (cross_bank) {
                        if (in_b > bank_size || conv_b > bank_size || d2s_b > bank_size) return false;
                    } else {
                        if (in_b + conv_b + d2s_b > bank_size) return false;
                    }
                } else {
                    if (cross_bank) {
                        if (in_b > bank_size || conv_b > bank_size) return false;
                    } else {
                        if (in_b + conv_b > bank_size) return false;
                    }
                }
                int cin_p = align16(sp->in_shape[2]);
                int cout_p = align16(sp->conv_co);
                int wq = ceil_div(sp->conv_w, 4) * 4;
                total_macs += static_cast<double>(st.out_rows) * wq * cin_p * cout_p * sp->kh * sp->kw;
            }
            int in0_b = tr[0].in_count * in0_sram_row;
            int fin_b = tr.back().out_rows * fin_sram_row;
            if (!cross_bank && (in0_b + fin_b > bank_size)) return false;
            strips.push_back(std::move(tr));
            first += rows;
        }
        for (const auto* sp : chain) {
            int cin_p = align16(sp->in_shape[2]);
            int cout_p = align16(sp->conv_co);
            int wq = ceil_div(sp->conv_w, 4) * 4;
            base_macs += static_cast<double>(sp->conv_h) * wq * cin_p * cout_p * sp->kh * sp->kw;
        }
        halo_ov = (total_macs - base_macs) / std::max(1.0, base_macs);
        return true;
    };

    if (stem) {
        bool found = false;
        PlanResult best;
        for (int step = 1; step <= h_last; ++step) {
            std::vector<std::vector<StageTrace>> strips;
            double halo = 0.0;
            if (!fits_rows(step, strips, halo)) continue;
            bool ok_mid = true;
            for (const auto& tr : strips) {
                if (tr[1].out_rows * out_sram_rows[1] + tr[2].out_rows * fin_sram_row > bank_size) {
                    ok_mid = false;
                    break;
                }
            }
            if (!ok_mid) continue;

            std::vector<std::array<int64_t, 3>> mac(strips.size());
            std::vector<int64_t> loads(strips.size()), stores(strips.size());
            for (size_t i = 0; i < strips.size(); ++i) {
                for (int k = 0; k < 3; ++k) {
                    mac[i][k] = static_cast<int64_t>(strips[i][k].out_rows) *
                                (out_sram_rows[k] / 64) *
                                ceil_div(chain[k]->in_shape[2], 16) *
                                chain[k]->kh * chain[k]->kw;
                }
                loads[i] = static_cast<int64_t>(strips[i][0].in_count) *
                           chain[0]->in_shape[1] *
                           ceil_div(chain[0]->in_shape[2], 16);
                stores[i] = static_cast<int64_t>(strips[i][2].out_rows) *
                            last->out_tensor.row() / 16;
            }
            for (bool drain : {false, true}) {
                if (!drain) {
                    bool ok_ov = true;
                    for (size_t i = 0; i + 1 < strips.size(); ++i) {
                        if (strips[i + 1][0].out_rows * out_sram_rows[0] +
                                strips[i][2].out_rows * fin_sram_row > bank_size) {
                            ok_ov = false;
                            break;
                        }
                    }
                    if (!ok_ov) continue;
                }
                int64_t cycles = loads[0] + stores.back();
                for (size_t i = 0; i < strips.size(); ++i) {
                    cycles += mac[i][0] + mac[i][1] + mac[i][2];
                }
                for (size_t i = 0; i + 1 < strips.size(); ++i) {
                    cycles += std::max<int64_t>(0, loads[i + 1] - mac[i][2]);
                    cycles += drain ? stores[i] : std::max<int64_t>(0, stores[i] - mac[i + 1][0]);
                }
                if (!found || static_cast<double>(cycles) < best.cost) {
                    found = true;
                    best.valid = true;
                    best.cost = static_cast<double>(cycles);
                    best.r_step = step;
                    best.drain = drain;
                    best.strips = strips;
                    best.halo_overhead = halo;
                }
            }
        }
        return best;
    }

    int lo_r = 1, hi_r = h_last;
    PlanResult best;
    while (lo_r <= hi_r) {
        int mid = (lo_r + hi_r) / 2;
        std::vector<std::vector<StageTrace>> strips;
        double halo = 0.0;
        if (fits_rows(mid, strips, halo)) {
            best.valid = true;
            best.r_step = mid;
            best.strips = std::move(strips);
            best.halo_overhead = halo;
            lo_r = mid + 1;
        } else {
            hi_r = mid - 1;
        }
    }
    return best;
}

double estimate_chain_cycles(const std::vector<const ConvSpec*>& chain,
                             const std::vector<std::vector<StageTrace>>& strips,
                             bool dual_bank, bool cross_bank) {
    int in0_ddr_row = ddr_row_bytes(chain[0]->in_shape[1], chain[0]->in_shape[2]);
    const auto* last = chain.back();
    int fin_ddr_row = last->out_tensor.row() * last->block;
    double tot = 0.0;
    for (size_t idx = 0; idx < strips.size(); ++idx) {
        const auto& tr = strips[idx];
        double in_cyc = (static_cast<double>(tr[0].in_count) * in0_ddr_row) / 16.0;
        double out_cyc = (static_cast<double>(tr.back().out_rows) * fin_ddr_row) / 16.0;
        double comp_cyc = 0.0;
        for (size_t k = 0; k < chain.size(); ++k) {
            const auto* sp = chain[k];
            const auto& st = tr[k];
            int cin_b = ceil_div(sp->in_shape[2], 16);
            int cout_b = ceil_div(sp->conv_co, 16);
            int out_grps = st.out_rows * ceil_div(sp->conv_w, 4);
            double s2_mult = (sp->sw == 2 && !cross_bank) ? 2.0 : 1.0;
            comp_cyc += static_cast<double>(out_grps) * s2_mult * cin_b * cout_b * sp->kh * sp->kw;
            if (sp->block > 1) {
                comp_cyc += (static_cast<double>(st.out_rows) * fin_ddr_row) / 16.0;
            }
        }
        if (dual_bank && !cross_bank) {
            if (idx == 0) tot += in_cyc + comp_cyc;
            else tot += std::max({comp_cyc, in_cyc, out_cyc});
            if (idx + 1 == strips.size()) tot += out_cyc;
        } else {
            tot += in_cyc + comp_cyc + out_cyc;
        }
    }
    return tot;
}

void emit_rescale(ProgramBuilder& pb, const DetTensor& source, int base,
                  int rows, int w, int c, double target) {
    if (source.scale == target) return;
    auto table = rescale_table(source.scale, target);
    pb.emit_load_lut(table);
    pb.emit_vector(isa::OP_G_ACT_LUT, base, base, rows, w, c);
}

FoldedConvWeights fold_conv_weights(const onnx::Node& node, const onnx::Node* bn,
                                    const std::map<std::string, onnx::TensorData>& const_map) {
    int64_t group = node.get_int("group", 1);
    auto dil = node.get_ints("dilations", {1, 1});
    std::string auto_pad = node.get_string("auto_pad", "NOTSET");
    if (group != 1 || dil != std::vector<int64_t>{1, 1} ||
        (auto_pad != "NOTSET" && auto_pad != "VALID")) {
        throw CompilerError("ANF_E_CONV_GEOM", "Unsupported convolution geometry: " + node.name);
    }

    const auto& wt = const_map.at(node.inputs[1]);
    auto w = wt.to_double();
    bool transpose = (node.op_type == "ConvTranspose");
    int d0 = static_cast<int>(wt.dims[0]);
    int d1 = static_cast<int>(wt.dims[1]);
    int d2 = static_cast<int>(wt.dims[2]);
    int d3 = static_cast<int>(wt.dims[3]);
    int co = transpose ? d1 : d0;

    std::vector<double> b(co, 0.0);
    if (node.inputs.size() > 2 && !node.inputs[2].empty() && const_map.count(node.inputs[2])) {
        b = const_map.at(node.inputs[2]).to_double();
    }

    if (bn != nullptr) {
        auto gamma = const_map.at(bn->inputs[1]).to_double();
        auto beta  = const_map.at(bn->inputs[2]).to_double();
        auto mean  = const_map.at(bn->inputs[3]).to_double();
        auto var   = const_map.at(bn->inputs[4]).to_double();
        double eps = bn->get_float_as_double("epsilon", 1e-5);
        for (int c = 0; c < co; ++c) {
            double gain = gamma[c] / std::sqrt(var[c] + eps);
            b[c] = (b[c] - mean[c]) * gain + beta[c];
            if (transpose) {
                for (int ic = 0; ic < d0; ++ic) {
                    for (int hw = 0; hw < d2 * d3; ++hw) {
                        w[(static_cast<size_t>(ic) * d1 + c) * (d2 * d3) + hw] *= gain;
                    }
                }
            } else {
                for (int rem = 0; rem < d1 * d2 * d3; ++rem) {
                    w[static_cast<size_t>(c) * (d1 * d2 * d3) + rem] *= gain;
                }
            }
        }
    }

    auto st = node.get_ints("strides", {1, 1});
    auto pd = node.get_ints("pads", {0, 0, 0, 0});
    FoldedConvWeights out;
    out.pads = {static_cast<int>(pd[0]), static_cast<int>(pd[1]),
                static_cast<int>(pd.size() > 2 ? pd[2] : pd[0]),
                static_cast<int>(pd.size() > 3 ? pd[3] : pd[1])};
    out.sh = static_cast<int>(st[0]);
    out.sw = static_cast<int>(st[1]);

    if (transpose) {
        int block = d2;
        auto op = node.get_ints("output_padding");
        bool any_pad = (out.pads[0] || out.pads[1] || out.pads[2] || out.pads[3]);
        bool any_op = std::any_of(op.begin(), op.end(), [](int64_t v) { return v != 0; });
        if ((block != 1 && block != 2 && block != 4) || d3 != block ||
            out.sh != block || out.sw != block || any_pad || any_op ||
            node.find_attr("output_shape") != nullptr ||
            (block > 1 && (co % 16 != 0))) {
            throw CompilerError("ANF_E_CONVT", "ConvTranspose requires non-overlapping k=s=1/2/4 and no padding");
        }
        // IOHW [ic, oc, dy, dx] -> [dy, dx, oc, ic] -> [block*block*co, ic, 1, 1]
        out.block = block;
        out.co_eff = block * block * co;
        out.ci = d0;
        out.kh = 1;
        out.kw = 1;
        out.w.resize(static_cast<size_t>(out.co_eff) * d0);
        for (int dy = 0; dy < block; ++dy) {
            for (int dx = 0; dx < block; ++dx) {
                for (int oc = 0; oc < co; ++oc) {
                    int r = ((dy * block + dx) * co) + oc;
                    for (int ic = 0; ic < d0; ++ic) {
                        out.w[static_cast<size_t>(r) * d0 + ic] =
                            w[((static_cast<size_t>(ic) * co + oc) * block + dy) * block + dx];
                    }
                }
            }
        }
        out.b.resize(out.co_eff);
        for (int t = 0; t < block * block; ++t) {
            for (int oc = 0; oc < co; ++oc) out.b[t * co + oc] = b[oc];
        }
        out.sh = 1;
        out.sw = 1;
    } else {
        out.block = 1;
        out.co_eff = d0;
        out.ci = d1;
        out.kh = d2;
        out.kw = d3;
        out.w = std::move(w);
        out.b = std::move(b);
    }
    return out;
}

ConvSpec prepare_conv_spec(int idx, const std::string& in_name, const std::string& out_name,
                           const DetTensor& x, int64_t addr, const FoldedConvWeights& fw,
                           bool has_act, const std::string& act_kind, double act_alpha) {
    bool relu = has_act && (act_kind == "Relu");
    auto qr = quant_conv_per_ch(x.data, x.scale, fw.w, fw.co_eff, fw.ci, fw.kh, fw.kw,
                                fw.b, fw.sh, fw.sw, fw.pads[0], fw.pads[1], fw.pads[2], fw.pads[3],
                                relu);
    TensorI8 q = std::move(qr.out);
    double step = qr.out_scale;
    int h = q.h, width = q.w, co = q.c;
    int channels = co / (fw.block * fw.block);
    if (width > 2048 || fw.kh > 255 || fw.kw > 255 || fw.sh > 255 || fw.sw > 255) {
        throw CompilerError("ANF_E_CONV_DIM", "Convolution dimensions exceed ANF-ISA v1 fields");
    }

    bool use_lut = has_act && !relu;
    std::array<int8_t, 256> lut{};
    if (use_lut) {
        double out_step = (act_kind == "Sigmoid") ? (1.0 / 127.0) : step;
        lut = activation_table(act_kind, step, out_step, act_alpha);
        for (auto& v : q.data) v = lut[static_cast<uint8_t>(v)];
        step = out_step;
    }

    if (fw.block > 1) {
        // q: [h, width, block, block, channels] -> [h, block, width, block, channels] -> [h*block, width*block, channels]
        TensorI8 d2s;
        d2s.h = h * fw.block;
        d2s.w = width * fw.block;
        d2s.c = channels;
        d2s.data.resize(q.data.size());
        for (int y = 0; y < h; ++y) {
            for (int xw = 0; xw < width; ++xw) {
                for (int dy = 0; dy < fw.block; ++dy) {
                    for (int dx = 0; dx < fw.block; ++dx) {
                        for (int ch = 0; ch < channels; ++ch) {
                            int src_c = (dy * fw.block + dx) * channels + ch;
                            d2s.at(y * fw.block + dy, xw * fw.block + dx, ch) = q.at(y, xw, src_c);
                        }
                    }
                }
            }
        }
        q = std::move(d2s);
    }

    ConvSpec sp;
    sp.idx = idx;
    sp.in_name = in_name;
    sp.out_name = out_name;
    sp.in_shape = {x.data.h, x.data.w, x.data.c};
    sp.out_shape = {q.h, q.w, q.c};
    sp.conv_h = h;
    sp.conv_w = width;
    sp.conv_co = co;
    sp.block = fw.block;
    sp.kh = fw.kh;
    sp.kw = fw.kw;
    sp.sh = fw.sh;
    sp.sw = fw.sw;
    sp.pads = fw.pads;
    sp.qw = std::move(qr.qw);
    sp.bias = std::move(qr.bias);
    sp.scales = std::move(qr.scales);
    sp.shift = qr.shift;
    sp.relu = relu;
    sp.use_lut = use_lut;
    sp.lut = lut;
    sp.out_tensor = {std::move(q), step, addr, (use_lut && fw.block == 1) ? lut[0] : int8_t(0)};

    int cin_blks = ceil_div(x.data.c, 16);
    int cout_blks = ceil_div(co, 16);
    int bytes_per_oc_blk = cin_blks * fw.kh * fw.kw * 256 + 96;
    int total_wgt_bytes = cout_blks * bytes_per_oc_blk;
    sp.single_chunk = (total_wgt_bytes <= (WGT_PING_USABLE - 1024));
    if (sp.single_chunk) {
        auto pw = pack_weights(sp.qw, co, x.data.c, fw.kh, fw.kw,
                                  nullptr, &sp.bias, &sp.scales);
        sp.wgt_packed = std::move(pw.bytes);
        sp.wgt_only_bytes = pw.w_only_bytes;
        sp.wgt_nb = pw.oc_blks;
    }
    return sp;
}

void emit_chain_single_or_mode_a(ProgramBuilder& pb, const std::vector<const ConvSpec*>& chain,
                                  const DetTensor& x,
                                  const std::vector<std::vector<StageTrace>>& strips,
                                  const std::vector<WeightBundleItem>* wgt_items,
                                  bool needs_clean_tail, bool dual_bank, bool opt_wgt_cache,
                                  const std::vector<WeightBundleItem>* next_wgt_items) {
    const auto* last = chain.back();
    int in0_ddr_row = x.row();
    int in0_sram_row = sram_span_bytes(1, chain[0]->in_shape[1], chain[0]->in_shape[2]);
    std::vector<int> out_sram_rows(chain.size());
    for (size_t k = 0; k < chain.size(); ++k) {
        out_sram_rows[k] = sram_span_bytes(1, chain[k]->conv_w, chain[k]->conv_co);
    }
    int fin_ddr_row = last->out_tensor.row() * last->block;
    int fin_sram_row = last->out_tensor.sram_row() * last->block;
    size_t n_stages = chain.size();

    bool use_cached_wgt = opt_wgt_cache && wgt_items != nullptr && !wgt_items->empty();
    int wgt_half = 0;
    std::map<std::string, CachedWeightLoc> wgt_map;

    auto ensure_weights_staged = [&]() {
        if (use_cached_wgt) {
            auto r = pb.stage_weight_bundle(*wgt_items);
            wgt_half = r.first;
            wgt_map = std::move(r.second);
        }
    };

    auto run_strip_stages = [&](int bank_base, bool in_at_top, const std::vector<StageTrace>& tr) -> int {
        int in0_b = tr[0].in_count * in0_sram_row;
        int cur_off = in_at_top ? ((ACT_BANK_SIZE - in0_b) & ~63) : 0;
        int cur_sz = in0_b;
        for (size_t k = 0; k < n_stages; ++k) {
            const auto* sp = chain[k];
            const auto& st = tr[k];
            bool is_last = (k + 1 == n_stages);
            int conv_b = st.out_rows * out_sram_rows[k];
            int conv_off, d2s_off;
            if (is_last && sp->block > 1) {
                int d2s_b = st.out_rows * fin_sram_row;
                if (cur_off == 0) {
                    conv_off = align64(cur_sz);
                    d2s_off = (ACT_BANK_SIZE - d2s_b) & ~63;
                } else {
                    d2s_off = 0;
                    conv_off = align64(d2s_b);
                }
            } else {
                if (cur_off == 0) conv_off = (ACT_BANK_SIZE - conv_b) & ~63;
                else conv_off = 0;
                d2s_off = conv_off;
            }
            if (sp->use_lut) pb.emit_load_lut(sp->lut);
            if (use_cached_wgt) {
                auto loc = wgt_map.at("L" + std::to_string(sp->idx));
                pb.emit_conv_resident(bank_base + cur_off, st.in_count, sp->in_shape[1], sp->in_shape[2],
                                      bank_base + conv_off, st.out_rows, sp->conv_w, sp->conv_co,
                                      loc.w_sram, loc.b_sram, loc.nb,
                                      sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                      sp->shift, sp->relu, sp->use_lut);
            } else {
                pb.emit_conv_chunked(bank_base + cur_off, st.in_count, sp->in_shape[1], sp->in_shape[2],
                                     bank_base + conv_off, st.out_rows, sp->conv_w, sp->conv_co,
                                     sp->qw, nullptr, sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                     1, sp->shift, true, sp->relu, -1, -1, &sp->bias, &sp->scales, sp->use_lut);
            }
            if (is_last && sp->block > 1) {
                int oh = st.out_rows * sp->block;
                int ow = sp->conv_w * sp->block;
                if (needs_clean_tail) pb.clear_tail(bank_base + d2s_off, oh, ow, last->out_shape[2]);
                pb.emit_repack(isa::OP_G_DEPTH2SPACE, bank_base + conv_off, bank_base + d2s_off,
                               st.out_rows, sp->conv_w, last->out_shape[2],
                               -1, -1, 0, 0, sp->block, sp->block);
                return d2s_off;
            }
            cur_off = conv_off;
            cur_sz = conv_b;
        }
        return cur_off;
    };

    if (!dual_bank || strips.size() == 1) {
        for (size_t s_idx = 0; s_idx < strips.size(); ++s_idx) {
            const auto& tr = strips[s_idx];
            ensure_weights_staged();
            pb.load_act(x.addr + static_cast<int64_t>(tr[0].in_lo) * in0_ddr_row,
                        ACT_BANK0_BASE, tr[0].in_count, x.data.w, x.data.c);
            int out_off = run_strip_stages(ACT_BANK0_BASE, false, tr);
            if (s_idx + 1 == strips.size() && opt_wgt_cache && next_wgt_items && !next_wgt_items->empty()) {
                (void)pb.stage_weight_bundle(*next_wgt_items, -1, wgt_half);
            }
            pb.store_act(last->out_tensor.addr + static_cast<int64_t>(tr.back().out_first) * fin_ddr_row,
                         ACT_BANK0_BASE + out_off,
                         tr.back().out_rows * last->block, last->out_shape[1], last->out_shape[2]);
        }
        return;
    }

    int bank_bases[2] = {ACT_BANK0_BASE, ACT_BANK1_BASE};
    int bank_out_at_top[2] = {-1, -1};  // -1 None, 0 False, 1 True
    auto choose_in_at_top = [&](int b) { return bank_out_at_top[b] < 0 ? false : (bank_out_at_top[b] == 0); };

    ensure_weights_staged();
    int b_cur = 0;
    bool in_top_cur = false;
    {
        const auto& tr0 = strips[0];
        int in0_sram = tr0[0].in_count * in0_sram_row;
        int in0_off = in_top_cur ? ((ACT_BANK_SIZE - in0_sram) & ~63) : 0;
        pb.load_act(x.addr + static_cast<int64_t>(tr0[0].in_lo) * in0_ddr_row,
                    bank_bases[b_cur] + in0_off, tr0[0].in_count, x.data.w, x.data.c);
    }

    for (size_t s_idx = 0; s_idx < strips.size(); ++s_idx) {
        const auto& tr = strips[s_idx];
        bool can_continue = (s_idx + 1 < strips.size());
        int out_off = run_strip_stages(bank_bases[b_cur], in_top_cur, tr);
        bank_out_at_top[b_cur] = (out_off > 0) ? 1 : 0;
        bool in_top_nxt = false;
        if (can_continue) {
            int nb = 1 - b_cur;
            in_top_nxt = choose_in_at_top(nb);
            const auto& tr_nxt = strips[s_idx + 1];
            int in_nxt_sram = tr_nxt[0].in_count * in0_sram_row;
            int in_nxt_off = in_top_nxt ? ((ACT_BANK_SIZE - in_nxt_sram) & ~63) : 0;
            pb.load_act(x.addr + static_cast<int64_t>(tr_nxt[0].in_lo) * in0_ddr_row,
                        bank_bases[nb] + in_nxt_off, tr_nxt[0].in_count, x.data.w, x.data.c);
        } else if (opt_wgt_cache && next_wgt_items && !next_wgt_items->empty()) {
            (void)pb.stage_weight_bundle(*next_wgt_items, -1, wgt_half);
        }
        pb.store_act(last->out_tensor.addr + static_cast<int64_t>(tr.back().out_first) * fin_ddr_row,
                     bank_bases[b_cur] + out_off,
                     tr.back().out_rows * last->block, last->out_shape[1], last->out_shape[2]);
        if (can_continue) {
            b_cur = 1 - b_cur;
            in_top_cur = in_top_nxt;
        }
    }
}

void emit_stem(ProgramBuilder& pb, const std::vector<const ConvSpec*>& chain,
               const DetTensor& x, const std::vector<std::vector<StageTrace>>& strips,
               const std::vector<WeightBundleItem>& items, bool drain) {
    auto weights = pb.stage_weight_bundle(items).second;
    for (size_t i = 0; i < strips.size(); ++i) {
        const auto& tr = strips[i];
        int a = static_cast<int>(i % 2) << 20;
        int b = static_cast<int>(1 - i % 2) << 20;
        int out = a + ACT_BANK_SIZE - tr[2].out_rows * chain[2]->out_tensor.sram_row();
        pb.load_act(x.addr + static_cast<int64_t>(tr[0].in_lo) * x.row(),
                    a, tr[0].in_count, x.data.w, x.data.c);
        int srcs[3] = {a, b, a};
        int dsts[3] = {b, a, out};
        for (int k = 0; k < 3; ++k) {
            const auto* sp = chain[k];
            const auto& st = tr[k];
            if (sp->use_lut) pb.emit_load_lut(sp->lut);
            auto loc = weights.at("L" + std::to_string(sp->idx));
            pb.emit_conv_resident(srcs[k], st.in_count, sp->in_shape[1], sp->in_shape[2],
                                  dsts[k], st.out_rows, sp->conv_w, sp->conv_co,
                                  loc.w_sram, loc.b_sram, loc.nb,
                                  sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                  sp->shift, sp->relu, sp->use_lut);
        }
        const auto& y = chain.back()->out_tensor;
        pb.store_act(y.addr + static_cast<int64_t>(tr[2].out_first) * y.row(),
                     out, tr[2].out_rows, y.data.w, y.data.c);
        if (drain && i + 1 < strips.size()) {
            pb.drain_before_conv = true;
        }
    }
}

void emit_chain_mode_b(ProgramBuilder& pb, const std::vector<const ConvSpec*>& chain,
                       const DetTensor& x, const std::vector<std::vector<StageTrace>>& strips,
                       const std::vector<WeightBundleItem>* wgt_items,
                       bool needs_clean_tail, bool opt_wgt_cache,
                       const std::vector<WeightBundleItem>* next_wgt_items) {
    const auto* last = chain.back();
    int in0_ddr_row = x.row();
    int fin_ddr_row = last->out_tensor.row() * last->block;
    int bank_bases[2] = {ACT_BANK0_BASE, ACT_BANK1_BASE};
    bool use_cached_wgt = opt_wgt_cache && wgt_items && !wgt_items->empty();
    int wgt_half = 0;
    std::map<std::string, CachedWeightLoc> wgt_map;

    for (size_t s_idx = 0; s_idx < strips.size(); ++s_idx) {
        const auto& tr = strips[s_idx];
        if (use_cached_wgt) {
            auto r = pb.stage_weight_bundle(*wgt_items);
            wgt_half = r.first;
            wgt_map = std::move(r.second);
        }
        pb.load_act(x.addr + static_cast<int64_t>(tr[0].in_lo) * in0_ddr_row,
                    bank_bases[0], tr[0].in_count, x.data.w, x.data.c);
        int cur_bank = 0;
        for (size_t k = 0; k < chain.size(); ++k) {
            const auto* sp = chain[k];
            const auto& st = tr[k];
            int nxt_bank = 1 - cur_bank;
            if (sp->use_lut) pb.emit_load_lut(sp->lut);
            if (use_cached_wgt) {
                auto loc = wgt_map.at("L" + std::to_string(sp->idx));
                pb.emit_conv_resident(bank_bases[cur_bank], st.in_count, sp->in_shape[1], sp->in_shape[2],
                                      bank_bases[nxt_bank], st.out_rows, sp->conv_w, sp->conv_co,
                                      loc.w_sram, loc.b_sram, loc.nb,
                                      sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                      sp->shift, sp->relu, sp->use_lut);
            } else {
                pb.emit_conv_chunked(bank_bases[cur_bank], st.in_count, sp->in_shape[1], sp->in_shape[2],
                                     bank_bases[nxt_bank], st.out_rows, sp->conv_w, sp->conv_co,
                                     sp->qw, nullptr, sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                     1, sp->shift, true, sp->relu, -1, -1, &sp->bias, &sp->scales, sp->use_lut);
            }
            cur_bank = nxt_bank;
            if (k + 1 == chain.size() && sp->block > 1) {
                int d2s_bank = 1 - cur_bank;
                if (needs_clean_tail) {
                    pb.clear_tail(bank_bases[d2s_bank], st.out_rows * sp->block, last->out_shape[1], last->out_shape[2]);
                }
                pb.emit_repack(isa::OP_G_DEPTH2SPACE, bank_bases[cur_bank], bank_bases[d2s_bank],
                               st.out_rows, sp->conv_w, last->out_shape[2], -1, -1, 0, 0, sp->block, sp->block);
                cur_bank = d2s_bank;
            }
        }
        if (s_idx + 1 == strips.size() && opt_wgt_cache && next_wgt_items && !next_wgt_items->empty()) {
            (void)pb.stage_weight_bundle(*next_wgt_items, -1, wgt_half);
        }
        pb.store_act(last->out_tensor.addr + static_cast<int64_t>(tr.back().out_first) * fin_ddr_row,
                     bank_bases[cur_bank],
                     tr.back().out_rows * last->block, last->out_shape[1], last->out_shape[2]);
    }
}

int emit_fused_concat_heads(ProgramBuilder& pb,
                            const std::vector<const DetTensor*>& branch_tensors,
                            const DetTensor& concat_tensor,
                            const std::vector<const ConvSpec*>& head_specs,
                            bool dual_bank, bool opt_wgt_cache,
                            const std::vector<WeightBundleItem>* next_wgt_items) {
    int h = concat_tensor.data.h;
    int w = concat_tensor.data.w;
    int c_tot = concat_tensor.data.c;
    int c_sram_row = concat_tensor.sram_row();
    int max_b_sram = 0, max_h_sram = 0, sum_h_sram = 0, stage_row = 0;
    for (const auto* t : branch_tensors) {
        max_b_sram = std::max(max_b_sram, t->sram_row());
        if (t->scale != concat_tensor.scale) stage_row += t->sram_row();
    }
    for (const auto* sp : head_specs) {
        int sr = sp->out_tensor.sram_row();
        max_h_sram = std::max(max_h_sram, sr);
        sum_h_sram += sr;
    }
    int scratch_sram = std::max(max_b_sram, max_h_sram);

    std::vector<WeightBundleItem> head_wgt_items;
    bool has_head_wgt = false;
    if (opt_wgt_cache && std::all_of(head_specs.begin(), head_specs.end(),
                                     [](const ConvSpec* sp) { return sp->single_chunk; })) {
        int tot_wb = 0;
        for (const auto* sp : head_specs) tot_wb += align32(static_cast<int>(sp->wgt_packed.size()));
        if (tot_wb <= WGT_PING_USABLE) {
            has_head_wgt = true;
            for (const auto* sp : head_specs) {
                head_wgt_items.push_back({"L" + std::to_string(sp->idx), sp->wgt_packed, sp->wgt_only_bytes, sp->wgt_nb});
            }
        }
    }

    int step = std::min({h, ACT_BANK_SIZE / (2 * c_sram_row + stage_row),
                         ACT_BANK_SIZE / (2 * sum_h_sram)});
    bool all_aligned16 = std::all_of(branch_tensors.begin(), branch_tensors.end(),
                                     [](const DetTensor* t) { return t->data.c % 16 == 0; });
    if (step > 0 && dual_bank && has_head_wgt && all_aligned16) {
        auto weights = pb.stage_weight_bundle(head_wgt_items).second;
        struct StoreArgs { uint64_t ddr; int sram; int rows; int ow; int oc; };
        std::vector<isa::RawWord> delayed;
        std::vector<StoreArgs> previous, waiting;

        int strip_i = 0;
        for (int first = 0; first < h; first += step, ++strip_i) {
            int rows = std::min(step, h - first);
            int cat = (strip_i % 2) * step * c_sram_row;
            int dst = ACT_BANK1_BASE + (strip_i % 2) * step * sum_h_sram;
            int stage = 2 * step * c_sram_row;
            struct Pending { const DetTensor* t; int base; int offset; };
            std::vector<Pending> pending;
            int offset = 0;
            for (size_t bi = 0; bi < branch_tensors.size(); ++bi) {
                const auto* t = branch_tensors[bi];
                bool wait_vec = (strip_i > 0 && bi == 0 && stage_row > 0);
                int c = t->data.c;
                if (t->scale == concat_tensor.scale) {
                    pb.load_act(t->addr + static_cast<int64_t>(first) * t->row(),
                                cat, rows, w, c, c_tot, offset, wait_vec);
                } else {
                    pb.load_act(t->addr + static_cast<int64_t>(first) * t->row(),
                                stage, rows, w, c, 0, 0, wait_vec);
                    pending.push_back({t, stage, offset});
                    stage += step * t->sram_row();
                }
                offset += c / 16;
            }
            for (size_t j = 0; j < delayed.size(); ++j) {
                pb.commands.push_back(delayed[j]);
                if (!previous.empty()) {
                    const auto& st = previous[j];
                    pb.store_act(st.ddr, st.sram, st.rows, st.ow, st.oc);
                }
            }
            for (const auto& p : pending) {
                emit_rescale(pb, *p.t, p.base, rows, w, p.t->data.c, concat_tensor.scale);
                pb.emit_repack(isa::OP_G_CONCAT, p.base, cat, rows, w, p.t->data.c,
                               -1, c_tot, 0, p.offset);
            }
            std::vector<StoreArgs> stores;
            size_t begin = pb.commands.size();
            for (const auto* sp : head_specs) {
                if (sp->use_lut) pb.emit_load_lut(sp->lut);
                auto loc = weights.at("L" + std::to_string(sp->idx));
                pb.emit_conv_resident(cat, rows, w, c_tot, dst, rows, sp->conv_w, sp->conv_co,
                                      loc.w_sram, loc.b_sram, loc.nb,
                                      1, 1, 1, 1, 0, 0, sp->shift, sp->relu, sp->use_lut);
                stores.push_back({static_cast<uint64_t>(sp->out_tensor.addr + static_cast<int64_t>(first) * sp->out_tensor.row()),
                                  dst, rows, w, sp->conv_co});
                dst += step * sp->out_tensor.sram_row();
            }
            previous = std::move(waiting);
            waiting = std::move(stores);
            delayed.assign(pb.commands.begin() + static_cast<ptrdiff_t>(begin), pb.commands.end());
            pb.commands.erase(pb.commands.begin() + static_cast<ptrdiff_t>(begin), pb.commands.end());
        }
        for (size_t j = 0; j < delayed.size(); ++j) {
            pb.commands.push_back(delayed[j]);
            if (!previous.empty()) {
                const auto& st = previous[j];
                pb.store_act(st.ddr, st.sram, st.rows, st.ow, st.oc);
            }
        }
        for (const auto& st : waiting) {
            pb.store_act(st.ddr, st.sram, st.rows, st.ow, st.oc);
        }
        return step;
    }

    int max_rows = 0;
    bool use_cross_bank = false;
    if (dual_bank) {
        int rows_b = std::min({h, ACT_BANK_SIZE / c_sram_row,
                               ACT_BANK_SIZE / std::max(max_b_sram, sum_h_sram)});
        if (rows_b >= 1) { max_rows = rows_b; use_cross_bank = true; }
        else { max_rows = ACT_BANK_SIZE / (c_sram_row + scratch_sram); use_cross_bank = false; }
    } else {
        max_rows = ACT_BANK_SIZE / (c_sram_row + scratch_sram);
        use_cross_bank = false;
    }
    if (max_rows < 1) throw CompilerError("ANF_E_ACT_OVERFLOW", "Cannot fit fused Concat+Heads row into ACT URAM");

    int wgt_half = 0;
    std::map<std::string, CachedWeightLoc> wgt_map;
    for (int first = 0; first < h; first += max_rows) {
        int rows = std::min(max_rows, h - first);
        bool is_last_strip = (first + rows >= h);
        if (has_head_wgt) {
            auto r = pb.stage_weight_bundle(head_wgt_items);
            wgt_half = r.first;
            wgt_map = std::move(r.second);
        }
        int concat_base = ACT_BANK0_BASE;
        int scratch_base = use_cross_bank ? ACT_BANK1_BASE : (ACT_BANK0_BASE + rows * c_sram_row);
        int cb_off = 0;
        for (const auto* t : branch_tensors) {
            pb.load_act(t->addr + static_cast<int64_t>(first) * t->row(), scratch_base, rows, w, t->data.c);
            emit_rescale(pb, *t, scratch_base, rows, w, t->data.c, concat_tensor.scale);
            pb.emit_repack(isa::OP_G_CONCAT, scratch_base, concat_base, rows, w, t->data.c,
                           -1, c_tot, 0, cb_off);
            cb_off += t->data.c / 16;
        }
        if (use_cross_bank) {
            int h_off = 0;
            struct SA { uint64_t ddr; int sram; int r; int ow; int oc; };
            std::vector<SA> stores;
            for (size_t hi = 0; hi < head_specs.size(); ++hi) {
                const auto* sp = head_specs[hi];
                if (sp->use_lut) pb.emit_load_lut(sp->lut);
                int out_sz = rows * sp->out_tensor.sram_row();
                int dst_sram = scratch_base + h_off;
                if (has_head_wgt) {
                    auto loc = wgt_map.at("L" + std::to_string(sp->idx));
                    pb.emit_conv_resident(concat_base, rows, w, c_tot, dst_sram, rows, sp->conv_w, sp->conv_co,
                                          loc.w_sram, loc.b_sram, loc.nb, 1, 1, 1, 1, 0, 0,
                                          sp->shift, sp->relu, sp->use_lut);
                } else {
                    pb.emit_conv_chunked(concat_base, rows, w, c_tot, dst_sram, rows, sp->conv_w, sp->conv_co,
                                         sp->qw, nullptr, 1, 1, 1, 1, 0, 0, 1, sp->shift,
                                         true, sp->relu, -1, -1, &sp->bias, &sp->scales, sp->use_lut);
                }
                if (is_last_strip && hi + 1 == head_specs.size() && opt_wgt_cache && next_wgt_items && !next_wgt_items->empty()) {
                    (void)pb.stage_weight_bundle(*next_wgt_items, -1, wgt_half);
                }
                stores.push_back({static_cast<uint64_t>(sp->out_tensor.addr + static_cast<int64_t>(first) * sp->out_tensor.row()),
                                  dst_sram, rows, sp->conv_w, sp->conv_co});
                h_off += out_sz;
            }
            for (const auto& s : stores) pb.store_act(s.ddr, s.sram, s.r, s.ow, s.oc);
        } else {
            for (size_t hi = 0; hi < head_specs.size(); ++hi) {
                const auto* sp = head_specs[hi];
                if (sp->use_lut) pb.emit_load_lut(sp->lut);
                if (has_head_wgt) {
                    auto loc = wgt_map.at("L" + std::to_string(sp->idx));
                    pb.emit_conv_resident(concat_base, rows, w, c_tot, scratch_base, rows, sp->conv_w, sp->conv_co,
                                          loc.w_sram, loc.b_sram, loc.nb, 1, 1, 1, 1, 0, 0,
                                          sp->shift, sp->relu, sp->use_lut);
                } else {
                    pb.emit_conv_chunked(concat_base, rows, w, c_tot, scratch_base, rows, sp->conv_w, sp->conv_co,
                                         sp->qw, nullptr, 1, 1, 1, 1, 0, 0, 1, sp->shift,
                                         true, sp->relu, -1, -1, &sp->bias, &sp->scales, sp->use_lut);
                }
                if (is_last_strip && hi + 1 == head_specs.size() && opt_wgt_cache && next_wgt_items && !next_wgt_items->empty()) {
                    (void)pb.stage_weight_bundle(*next_wgt_items, -1, wgt_half);
                }
                pb.store_act(sp->out_tensor.addr + static_cast<int64_t>(first) * sp->out_tensor.row(),
                             scratch_base, rows, sp->conv_w, sp->conv_co);
            }
        }
    }
    return 0;
}

}  // namespace

JsonValue compile_detection(const CompileOptions& opts, const EventCallback& on_event) {
    auto t0 = std::chrono::steady_clock::now();
    emit_progress(on_event, "parse", 5, "log.stage.parse");

    auto model = onnx::load_onnx(opts.onnx_path);
    std::map<std::string, std::vector<int64_t>> dims;
    onnx::infer_shapes(model, dims);
    validate_compatibility_or_throw(model, "detection");
    const auto& graph = model.graph;
    const auto& nodes = graph.nodes;
    auto const_map = graph.initializers;

    std::vector<std::string> outputs;
    std::set<std::string> output_set;
    for (const auto& o : graph.outputs) { outputs.push_back(o.name); output_set.insert(o.name); }
    std::string inp;
    for (const auto& vi : graph.inputs) {
        if (!const_map.count(vi.name)) { inp = vi.name; break; }
    }
    if (inp.empty()) throw CompilerError("ANF_E_ONNX_INPUT", "No graph input found");

    auto shape_hwc = [&](const std::string& name) -> std::array<int, 3> {
        const auto& d = dims.at(name);
        if (d.size() != 4 || d[0] != 1 || d[1] < 1 || d[2] < 1 || d[3] < 1) {
            throw CompilerError("ANF_E_SHAPE", "Expected static batch-one NCHW for " + name);
        }
        return {static_cast<int>(d[2]), static_cast<int>(d[3]), static_cast<int>(d[1])};
    };
    auto nbytes = [&](const std::string& name) -> uint64_t {
        auto [h, w, c] = shape_hwc(name);
        return static_cast<uint64_t>(ddr_tensor_bytes(h, w, c));
    };

    ProgramBuilder pb(opts.dual_bank);
    auto [ih0, iw0, ic0] = shape_hwc(inp);
    std::vector<float> raw;
    std::string cal_mode;
    if (!opts.sample_path.empty()) {
        auto arr = read_npy(opts.sample_path);
        if (arr.descr != "<f4" || arr.shape != std::vector<int64_t>{1, ic0, ih0, iw0}) {
            throw CompilerError("ANF_E_SAMPLE", "Calibration sample shape/dtype mismatch");
        }
        raw.resize(static_cast<size_t>(arr.numel()));
        std::memcpy(raw.data(), arr.data.data(), arr.data.size());
        cal_mode = "single_sample";
    } else {
        std::mt19937 rng(31);
        std::normal_distribution<double> dist(0.0, 1.0);
        raw.resize(static_cast<size_t>(ic0) * ih0 * iw0);
        for (auto& v : raw) v = static_cast<float>(dist(rng));
        cal_mode = "synthetic_seed31";
    }

    emit_progress(on_event, "quantize", 20, "log.stage.quantize");
    // Transpose [1, C, H, W] -> [H, W, C] then symmetric quantize
    std::vector<double> x_hwc_f(raw.size());
    for (int y = 0; y < ih0; ++y) {
        for (int x = 0; x < iw0; ++x) {
            for (int c = 0; c < ic0; ++c) {
                x_hwc_f[(static_cast<size_t>(y) * iw0 + x) * ic0 + c] =
                    static_cast<double>(raw[(static_cast<size_t>(c) * ih0 + y) * iw0 + x]);
            }
        }
    }
    auto [x0_data, step0] = quantize_symmetric_int8(x_hwc_f.data(), x_hwc_f.size(), false);
    DetTensor source;
    source.data = {ih0, iw0, ic0, x0_data};
    source.scale = step0;
    source.addr = static_cast<int64_t>(pb.alloc_act_ddr(nbytes(inp)));

    std::map<std::string, DetTensor*> tensors;
    tensors[inp] = &source;

    uint64_t out_total = 0;
    for (const auto& name : outputs) out_total += nbytes(name);
    uint64_t out_start = pb.alloc_act_ddr(out_total);
    std::map<std::string, int64_t> out_addresses;
    for (const auto& name : outputs) {
        out_addresses[name] = static_cast<int64_t>(out_start);
        out_start += nbytes(name);
    }
    auto alloc_ddr = [&](const std::string& name) -> int64_t {
        auto it = out_addresses.find(name);
        if (it != out_addresses.end()) return it->second;
        return static_cast<int64_t>(pb.alloc_act_ddr(nbytes(name)));
    };

    std::map<std::string, std::vector<size_t>> raw_consumers;
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (const auto& k : nodes[i].inputs) raw_consumers[k].push_back(i);
        if (nodes[i].op_type == "Constant") {
            auto* va = nodes[i].find_attr("value");
            if (va) const_map[nodes[i].outputs[0]] = va->t;
        }
    }

    auto following_raw = [&](const std::string& key) -> int {
        auto it = raw_consumers.find(key);
        if (it != raw_consumers.end() && it->second.size() == 1 && !output_set.count(key)) {
            return static_cast<int>(it->second[0]);
        }
        return -1;
    };

    std::set<size_t> skip;
    std::vector<DetOp> ops;
    ops.reserve(nodes.size());

    // Pass 1: Fuse BN/Activation and compute exact INT8 golden tensors
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (skip.count(i) || nodes[i].op_type == "Constant") continue;
        const auto& node = nodes[i];
        std::string op_type = node.op_type;
        std::string name = node.outputs[0];
        const DetTensor& t_in = *tensors.at(node.inputs[0]);

        if (op_type == "Conv" || op_type == "ConvTranspose") {
            const onnx::Node* bn = nullptr;
            int j = following_raw(name);
            if (j >= 0 && nodes[j].op_type == "BatchNormalization") {
                bn = &nodes[j];
                if (bn->get_int("training_mode", 0)) {
                    throw CompilerError("ANF_E_BN_TRAIN", "Training mode BatchNormalization unsupported");
                }
                skip.insert(static_cast<size_t>(j));
                name = bn->outputs[0];
            }
            j = following_raw(name);
            bool has_act = false;
            std::string act_kind;
            double act_alpha = 0.01;
            if (j >= 0) {
                const auto& an = nodes[j];
                if (an.op_type == "Relu" || an.op_type == "Sigmoid" ||
                    an.op_type == "HardSwish" || an.op_type == "LeakyRelu" ||
                    an.op_type == "SiLU") {
                    has_act = true;
                    act_kind = an.op_type;
                    if (act_kind != "Relu") act_alpha = an.get_float_as_double("alpha", 0.01);
                    skip.insert(static_cast<size_t>(j));
                    name = an.outputs[0];
                }
            }
            if (!has_act && raw_consumers[name].size() == 2 && !output_set.count(name)) {
                auto u = raw_consumers[name][0];
                auto z = raw_consumers[name][1];
                if (u > z) std::swap(u, z);
                if (nodes[u].op_type == "Sigmoid" && nodes[z].op_type == "Mul" &&
                    following_raw(nodes[u].outputs[0]) == static_cast<int>(z)) {
                    std::set<std::string> mul_in(nodes[z].inputs.begin(), nodes[z].inputs.end());
                    if (mul_in == std::set<std::string>{name, nodes[u].outputs[0]}) {
                        has_act = true;
                        act_kind = "SiLU";
                        act_alpha = 0.0;
                        skip.insert(u);
                        skip.insert(z);
                        name = nodes[z].outputs[0];
                    }
                }
            }
            auto fw = fold_conv_weights(node, bn, const_map);
            DetOp dop;
            dop.kind = "Conv";
            dop.conv = prepare_conv_spec(static_cast<int>(ops.size()), node.inputs[0], name,
                                         t_in, -1, fw, has_act, act_kind, act_alpha);
            if (dop.conv.out_shape != shape_hwc(name)) {
                throw CompilerError("ANF_E_SHAPE_MISMATCH", "Shape mismatch at " + name);
            }
            ops.push_back(std::move(dop));
            tensors[name] = &ops.back().conv.out_tensor;
        } else if (op_type == "Concat") {
            int64_t axis = node.get_int("axis", 0);
            if (axis != 1 && axis != -3) throw CompilerError("ANF_E_CONCAT", "Concat axis must be channel");
            std::vector<const DetTensor*> xs;
            for (const auto& k : node.inputs) xs.push_back(tensors.at(k));
            int ch = xs[0]->data.h, cw = xs[0]->data.w, cc = 0;
            double step = 0.0;
            for (const auto* t : xs) {
                if (t->data.h != ch || t->data.w != cw || (t->data.c % 16) != 0) {
                    throw CompilerError("ANF_E_CONCAT", "Concat requires equal H,W and 16-aligned channels");
                }
                cc += t->data.c;
                if (t->scale > step) step = t->scale;
            }
            DetOp dop;
            dop.kind = "Concat";
            dop.inputs = node.inputs;
            dop.out_name = name;
            dop.out_tensor.scale = step;
            dop.out_tensor.addr = -1;
            dop.out_tensor.data = {ch, cw, cc, std::vector<int8_t>(static_cast<size_t>(ch) * cw * cc)};
            for (int y = 0; y < ch; ++y) {
                for (int x = 0; x < cw; ++x) {
                    int co_off = 0;
                    for (const auto* t : xs) {
                        for (int c = 0; c < t->data.c; ++c) {
                            double q = rint_even(static_cast<double>(t->data.at(y, x, c)) * t->scale / step);
                            dop.out_tensor.data.at(y, x, co_off + c) = static_cast<int8_t>(q);
                        }
                        co_off += t->data.c;
                    }
                }
            }
            ops.push_back(std::move(dop));
            tensors[name] = &ops.back().out_tensor;
        } else if (op_type == "MaxPool") {
            auto ks = node.get_ints("kernel_shape");
            auto st = node.get_ints("strides", {1, 1});
            auto pd = node.get_ints("pads", {0, 0, 0, 0});
            int kh = static_cast<int>(ks[0]), kw = static_cast<int>(ks[1]);
            int sh = static_cast<int>(st[0]), sw = static_cast<int>(st[1]);
            int pt = static_cast<int>(pd[0]), pl = static_cast<int>(pd[1]);
            int pb_p = static_cast<int>(pd.size() > 2 ? pd[2] : pt);
            int pr_p = static_cast<int>(pd.size() > 3 ? pd[3] : pl);
            int ho = (t_in.data.h + pt + pb_p - kh) / sh + 1;
            int wo = (t_in.data.w + pl + pr_p - kw) / sw + 1;
            DetOp dop;
            dop.kind = "MaxPool";
            dop.in0 = node.inputs[0];
            dop.out_name = name;
            dop.kh = kh; dop.kw = kw; dop.sh = sh; dop.sw = sw; dop.pt = pt; dop.pl = pl;
            dop.out_tensor.data = hw_maxpool_nhwc(t_in.data, ho, wo, kh, kw, sh, sw, pt, pl);
            dop.out_tensor.scale = t_in.scale;
            dop.out_tensor.addr = -1;
            dop.out_tensor.pad_value = t_in.pad_value;
            ops.push_back(std::move(dop));
            tensors[name] = &ops.back().out_tensor;
        } else if (op_type == "Add") {
            const DetTensor& y_t = *tensors.at(node.inputs[1]);
            double step = std::max(t_in.scale, y_t.scale);
            DetOp dop;
            dop.kind = "Add";
            dop.in0 = node.inputs[0];
            dop.in1 = node.inputs[1];
            dop.out_name = name;
            dop.out_tensor.scale = step;
            dop.out_tensor.addr = -1;
            dop.out_tensor.data.h = t_in.data.h;
            dop.out_tensor.data.w = t_in.data.w;
            dop.out_tensor.data.c = t_in.data.c;
            dop.out_tensor.data.data.resize(t_in.data.data.size());
            for (size_t k = 0; k < t_in.data.data.size(); ++k) {
                double sum = rint_even(static_cast<double>(t_in.data.data[k]) * t_in.scale / step) +
                             rint_even(static_cast<double>(y_t.data.data[k]) * y_t.scale / step);
                sum = std::max(-128.0, std::min(127.0, sum));
                dop.out_tensor.data.data[k] = static_cast<int8_t>(sum);
            }
            double tail = rint_even(static_cast<double>(t_in.pad_value) * t_in.scale / step) +
                          rint_even(static_cast<double>(y_t.pad_value) * y_t.scale / step);
            dop.out_tensor.pad_value = static_cast<int8_t>(std::max(-128.0, std::min(127.0, tail)));
            ops.push_back(std::move(dop));
            tensors[name] = &ops.back().out_tensor;
        } else if (op_type == "Resize") {
            auto [oh, ow, oc] = shape_hwc(name);
            int ih = t_in.data.h, iw = t_in.data.w, ic = t_in.data.c;
            int sy = oh / ih, sx = ow / iw;
            DetOp dop;
            dop.kind = "Resize";
            dop.in0 = node.inputs[0];
            dop.out_name = name;
            dop.sy = sy; dop.sx = sx;
            dop.out_tensor.scale = t_in.scale;
            dop.out_tensor.addr = -1;
            dop.out_tensor.pad_value = t_in.pad_value;
            dop.out_tensor.data = {oh, ow, oc, std::vector<int8_t>(static_cast<size_t>(oh) * ow * oc)};
            for (int y = 0; y < oh; ++y) {
                for (int x = 0; x < ow; ++x) {
                    std::memcpy(&dop.out_tensor.data.at(y, x, 0),
                                t_in.data.data.data() + t_in.data.idx(y / sy, x / sx, 0),
                                static_cast<size_t>(ic));
                }
            }
            ops.push_back(std::move(dop));
            tensors[name] = &ops.back().out_tensor;
        } else if (op_type == "Split") {
            int offset = 0;
            DetOp dop;
            dop.kind = "Split";
            dop.in0 = node.inputs[0];
            for (const auto& key : node.outputs) {
                int cnt = shape_hwc(key)[2];
                if (offset % 16 != 0) {
                    throw CompilerError("ANF_E_SPLIT", "Split requires 16-aligned channel offsets");
                }
                DetTensor out_t;
                out_t.scale = t_in.scale;
                out_t.addr = -1;
                out_t.data = {t_in.data.h, t_in.data.w, cnt,
                              std::vector<int8_t>(static_cast<size_t>(t_in.data.h) * t_in.data.w * cnt)};
                for (int y = 0; y < t_in.data.h; ++y) {
                    for (int x = 0; x < t_in.data.w; ++x) {
                        std::memcpy(&out_t.data.at(y, x, 0),
                                    t_in.data.data.data() + t_in.data.idx(y, x, offset),
                                    static_cast<size_t>(cnt));
                    }
                }
                dop.split_outs.push_back({key, offset, cnt, std::move(out_t)});
                offset += cnt;
            }
            ops.push_back(std::move(dop));
            for (auto& so : ops.back().split_outs) {
                tensors[so.key] = &so.out_t;
            }
        } else {
            throw CompilerError("ANF_E_UNSUPPORTED_OP", "Unsupported detection node " + op_type + ": " + node.name);
        }
    }

    // Pass 2: Consumer map + backward clean_tail analysis
    emit_progress(on_event, "fuse", 45, "log.stage.fuse");
    std::map<std::string, std::vector<size_t>> op_consumers;
    for (size_t idx = 0; idx < ops.size(); ++idx) {
        const auto& op = ops[idx];
        if (op.kind == "Conv") op_consumers[op.conv.in_name].push_back(idx);
        else if (op.kind == "Concat") {
            for (const auto& k : op.inputs) op_consumers[k].push_back(idx);
        } else if (op.kind == "Add") {
            op_consumers[op.in0].push_back(idx);
            op_consumers[op.in1].push_back(idx);
        } else {
            op_consumers[op.in0].push_back(idx);
        }
    }

    std::map<std::string, bool> clean_tail;
    if (!opts.opt_clear_tail) {
        for (const auto& kv : tensors) clean_tail[kv.first] = true;
    } else {
        for (const auto& name : outputs) clean_tail[name] = true;
        for (int idx = static_cast<int>(ops.size()) - 1; idx >= 0; --idx) {
            const auto& op = ops[idx];
            if (op.kind == "MaxPool" || op.kind == "Resize") {
                if (clean_tail[op.out_name]) clean_tail[op.in0] = true;
            } else if (op.kind == "Add") {
                if (clean_tail[op.out_name]) {
                    clean_tail[op.in0] = true;
                    clean_tail[op.in1] = true;
                }
            }
        }
    }

    // Pass 3: Execution groups
    struct ExecGroup {
        std::string gtype;  // FusedConcatHeads, ConvChain, Concat, MaxPool, Add, Resize, Split
        size_t op_idx = 0;
        std::vector<size_t> chain_idxs;
        std::vector<size_t> head_idxs;
    };
    std::vector<ExecGroup> exec_groups;
    std::set<size_t> consumed_ops;

    for (size_t idx = 0; idx < ops.size(); ++idx) {
        if (consumed_ops.count(idx)) continue;
        auto& op = ops[idx];
        if (opts.opt_concat_fuse && op.kind == "Concat" && !output_set.count(op.out_name)) {
            auto cit = op_consumers.find(op.out_name);
            if (cit != op_consumers.end() && !cit->second.empty()) {
                bool all_1x1 = true;
                for (size_t u : cit->second) {
                    const auto& uop = ops[u];
                    if (!(uop.kind == "Conv" && uop.conv.block == 1 &&
                          uop.conv.kh == 1 && uop.conv.kw == 1 &&
                          uop.conv.sh == 1 && uop.conv.sw == 1 &&
                          uop.conv.pads == std::array<int, 4>{0, 0, 0, 0})) {
                        all_1x1 = false;
                        break;
                    }
                }
                if (all_1x1) {
                    ExecGroup g;
                    g.gtype = "FusedConcatHeads";
                    g.op_idx = idx;
                    g.head_idxs = cit->second;
                    consumed_ops.insert(idx);
                    for (size_t u : cit->second) {
                        consumed_ops.insert(u);
                        ops[u].conv.out_tensor.addr = alloc_ddr(ops[u].conv.out_name);
                    }
                    exec_groups.push_back(std::move(g));
                    continue;
                }
            }
        }
        if (op.kind == "Conv") {
            ExecGroup g;
            g.gtype = "ConvChain";
            g.chain_idxs.push_back(idx);
            consumed_ops.insert(idx);
            if (opts.opt_strip_fuse && op.conv.block == 1) {
                size_t cur_idx = idx;
                while (true) {
                    const auto& cur_sp = ops[cur_idx].conv;
                    if (output_set.count(cur_sp.out_name)) break;
                    auto cit = op_consumers.find(cur_sp.out_name);
                    if (cit == op_consumers.end() || cit->second.size() != 1) break;
                    size_t nxt_idx = cit->second[0];
                    if (consumed_ops.count(nxt_idx) || ops[nxt_idx].kind != "Conv") break;
                    const auto& nxt_sp = ops[nxt_idx].conv;
                    if (cur_sp.out_tensor.pad_value != 0) break;

                    std::vector<const ConvSpec*> cand;
                    for (size_t ci : g.chain_idxs) cand.push_back(&ops[ci].conv);
                    cand.push_back(&nxt_sp);

                    if (opts.opt_wgt_cache) {
                        bool ok_w = true;
                        int tot_wb = 0;
                        for (const auto* s : cand) {
                            if (!s->single_chunk) { ok_w = false; break; }
                            tot_wb += align32(static_cast<int>(s->wgt_packed.size()));
                        }
                        if (!ok_w || tot_wb > WGT_PING_USABLE) break;
                    }
                    auto plan_a = plan_chain_strips(cand, ACT_BANK_SIZE, false);
                    auto plan_b = opts.dual_bank ? plan_chain_strips(cand, ACT_BANK_SIZE, true) : PlanResult{};
                    bool ok_a = plan_a.valid && plan_a.halo_overhead <= opts.max_halo_overhead;
                    bool ok_b = plan_b.valid && plan_b.halo_overhead <= opts.max_halo_overhead;
                    if (!ok_a && !ok_b) break;
                    g.chain_idxs.push_back(nxt_idx);
                    consumed_ops.insert(nxt_idx);
                    cur_idx = nxt_idx;
                    if (nxt_sp.block > 1) break;
                }
            }
            size_t last_idx = g.chain_idxs.back();
            ops[last_idx].conv.out_tensor.addr = alloc_ddr(ops[last_idx].conv.out_name);
            exec_groups.push_back(std::move(g));
            continue;
        }
        consumed_ops.insert(idx);
        if (op.kind == "Split") {
            for (auto& so : op.split_outs) so.out_t.addr = alloc_ddr(so.key);
        } else {
            op.out_tensor.addr = alloc_ddr(op.out_name);
        }
        ExecGroup g;
        g.gtype = op.kind;
        g.op_idx = idx;
        exec_groups.push_back(std::move(g));
    }

    auto group_wgt_items = [&](const ExecGroup& grp) -> std::vector<WeightBundleItem> {
        std::vector<WeightBundleItem> items;
        if (!opts.opt_wgt_cache) return items;
        const std::vector<size_t>* list = nullptr;
        if (grp.gtype == "ConvChain") list = &grp.chain_idxs;
        else if (grp.gtype == "FusedConcatHeads") list = &grp.head_idxs;
        if (!list) return items;
        int tot = 0;
        for (size_t i : *list) {
            const auto& sp = ops[i].conv;
            if (!sp.single_chunk) return {};
            tot += align32(static_cast<int>(sp.wgt_packed.size()));
        }
        if (tot > WGT_PING_USABLE) return {};
        for (size_t i : *list) {
            const auto& sp = ops[i].conv;
            items.push_back({"L" + std::to_string(sp.idx), sp.wgt_packed, sp.wgt_only_bytes, sp.wgt_nb});
        }
        return items;
    };

    // Pass 4: Emit instructions
    emit_progress(on_event, "schedule", 68, "log.stage.schedule");
    JsonValue sched_summary = JsonValue::array();

    for (size_t gi = 0; gi < exec_groups.size(); ++gi) {
        const auto& grp = exec_groups[gi];
        std::vector<WeightBundleItem> nxt_wgt;
        for (size_t k = gi + 1; k < exec_groups.size(); ++k) {
            nxt_wgt = group_wgt_items(exec_groups[k]);
            if (!nxt_wgt.empty()) break;
        }
        const auto* nxt_ptr = nxt_wgt.empty() ? nullptr : &nxt_wgt;

        if (grp.gtype == "ConvChain") {
            std::vector<const ConvSpec*> chain;
            for (size_t ci : grp.chain_idxs) chain.push_back(&ops[ci].conv);
            const auto& x_in = *tensors.at(chain[0]->in_name);
            auto w_items = group_wgt_items(grp);
            const auto* w_ptr = w_items.empty() ? nullptr : &w_items;
            bool need_tail = clean_tail[chain.back()->out_name];

            auto plan_a = plan_chain_strips(chain, ACT_BANK_SIZE, false);
            auto plan_b = opts.dual_bank ? plan_chain_strips(chain, ACT_BANK_SIZE, true) : PlanResult{};
            if (plan_a.valid && chain.size() > 1 && plan_a.halo_overhead > opts.max_halo_overhead && plan_b.valid) {
                plan_a.valid = false;
            }
            bool use_mode_b = false;
            if (opts.dual_bank) {
                if (!plan_a.valid && plan_b.valid) use_mode_b = true;
                else if (plan_a.valid && plan_b.valid) {
                    double ca = estimate_chain_cycles(chain, plan_a.strips, true, false);
                    double cb = estimate_chain_cycles(chain, plan_b.strips, true, true);
                    use_mode_b = (cb < ca);
                }
            }

            PlanResult stem;
            if (opts.dual_bank && opts.opt_wgt_cache && !w_items.empty() &&
                chain.size() == 3 &&
                chain[0]->idx == 0 && chain[1]->idx == 1 && chain[2]->idx == 2 &&
                chain[0]->sw == 1 && chain[1]->sw == 2 && chain[2]->sw == 1 &&
                chain.back()->block == 1) {
                stem = plan_chain_strips(chain, ACT_BANK_SIZE, true, true);
            }

            std::string sched_mode;
            int r_step = 0, n_strips = 0;
            double halo_ov = 0.0;
            if (stem.valid) {
                emit_stem(pb, chain, x_in, stem.strips, w_items, stem.drain);
                sched_mode = stem.drain ? "Drain-ST" : "Overlap-ST";
                r_step = stem.r_step; n_strips = static_cast<int>(stem.strips.size()); halo_ov = stem.halo_overhead;
            } else if (use_mode_b) {
                emit_chain_mode_b(pb, chain, x_in, plan_b.strips, w_ptr, need_tail, opts.opt_wgt_cache, nxt_ptr);
                sched_mode = "ModeB_CrossBank_TDP";
                r_step = plan_b.r_step; n_strips = static_cast<int>(plan_b.strips.size()); halo_ov = plan_b.halo_overhead;
            } else {
                if (!plan_a.valid) {
                    throw CompilerError("ANF_E_ACT_OVERFLOW", "Cannot fit chain ending at " + chain.back()->out_name);
                }
                emit_chain_single_or_mode_a(pb, chain, x_in, plan_a.strips, w_ptr, need_tail,
                                            opts.dual_bank, opts.opt_wgt_cache, nxt_ptr);
                sched_mode = (opts.dual_bank && plan_a.strips.size() > 1) ? "ModeA_PingPong" : "SingleBank";
                r_step = plan_a.r_step; n_strips = static_cast<int>(plan_a.strips.size()); halo_ov = plan_a.halo_overhead;
            }

            JsonValue entry = JsonValue::object();
            entry.set("type", "ConvChain");
            JsonValue lay = JsonValue::array();
            for (const auto* s : chain) lay.push_back(s->idx);
            entry.set("layers", lay);
            entry.set("out", chain.back()->out_name);
            entry.set("mode", sched_mode);
            entry.set("strips", n_strips);
            entry.set("r_step", r_step);
            entry.set("halo_overhead", rint_even(halo_ov * 10000.0) / 10000.0);
            sched_summary.push_back(entry);
        } else if (grp.gtype == "FusedConcatHeads") {
            const auto& op = ops[grp.op_idx];
            std::vector<const DetTensor*> b_tensors;
            for (const auto& k : op.inputs) b_tensors.push_back(tensors.at(k));
            std::vector<const ConvSpec*> heads;
            for (size_t hi : grp.head_idxs) heads.push_back(&ops[hi].conv);
            int step = emit_fused_concat_heads(pb, b_tensors, op.out_tensor, heads,
                                               opts.dual_bank, opts.opt_wgt_cache, nxt_ptr);
            JsonValue entry = JsonValue::object();
            entry.set("type", "FusedConcatHeads");
            JsonValue hnames = JsonValue::array();
            for (const auto* s : heads) hnames.push_back(s->out_name);
            entry.set("out", hnames);
            entry.set("mode", step ? "TwoPhase" : (opts.dual_bank ? "DualBank" : "SingleBank"));
            entry.set("r_step", step);
            sched_summary.push_back(entry);
        } else if (grp.gtype == "Concat") {
            const auto& op = ops[grp.op_idx];
            std::vector<const DetTensor*> xs;
            int max_r = 0;
            for (const auto& k : op.inputs) {
                const auto* t = tensors.at(k);
                xs.push_back(t);
                max_r = std::max(max_r, t->sram_row());
            }
            const auto& out_t = op.out_tensor;
            int ch = out_t.data.h, cw = out_t.data.w, cc = out_t.data.c;
            bool need_tail = clean_tail[op.out_name];
            int rows_step = ACT_BANK_SIZE / (out_t.sram_row() + max_r);
            for (int first = 0; first < ch; first += rows_step) {
                int rows = std::min(rows_step, ch - first);
                int cb_off = 0;
                int out_sram_sz = rows * out_t.sram_row();
                if (need_tail) pb.clear_tail(ACT_BANK0_BASE, rows, cw, cc);
                for (const auto* t : xs) {
                    pb.load_act(t->addr + static_cast<int64_t>(first) * t->row(),
                                ACT_BANK0_BASE + out_sram_sz, rows, cw, t->data.c);
                    emit_rescale(pb, *t, ACT_BANK0_BASE + out_sram_sz, rows, cw, t->data.c, out_t.scale);
                    pb.emit_repack(isa::OP_G_CONCAT, ACT_BANK0_BASE + out_sram_sz, ACT_BANK0_BASE,
                                   rows, cw, t->data.c, -1, cc, 0, cb_off);
                    cb_off += t->data.c / 16;
                }
                pb.store_act(out_t.addr + static_cast<int64_t>(first) * out_t.row(), ACT_BANK0_BASE, rows, cw, cc);
            }
        } else if (grp.gtype == "MaxPool") {
            const auto& op = ops[grp.op_idx];
            const auto& t_in = *tensors.at(op.in0);
            const auto& out_t = op.out_tensor;
            int oh = out_t.data.h, ow = out_t.data.w, oc = out_t.data.c;
            int ih = t_in.data.h, iw = t_in.data.w, ic = t_in.data.c;
            int first = 0;
            while (first < oh) {
                int rows = std::min(oh - first, ACT_BANK_SIZE / out_t.sram_row());
                int lo = 0, cnt = 0, top = 0;
                while (rows > 0) {
                    std::tie(lo, cnt, top) = row_window(first, rows, ih, op.kh, op.sh, op.pt);
                    if (cnt > 0 && cnt * t_in.sram_row() + rows * out_t.sram_row() <= ACT_BANK_SIZE) break;
                    --rows;
                }
                int tmp_sram = cnt * t_in.sram_row();
                pb.load_act(t_in.addr + static_cast<int64_t>(lo) * t_in.row(), ACT_BANK0_BASE, cnt, iw, ic);
                pb.emit_maxpool(ACT_BANK0_BASE, cnt, iw, ic, ACT_BANK0_BASE + tmp_sram,
                                rows, ow, op.kh, op.kw, op.sh, op.sw, top, op.pl);
                pb.store_act(out_t.addr + static_cast<int64_t>(first) * out_t.row(),
                             ACT_BANK0_BASE + tmp_sram, rows, ow, oc);
                first += rows;
            }
        } else if (grp.gtype == "Add" || grp.gtype == "Resize") {
            const auto& op = ops[grp.op_idx];
            bool is_add = (grp.gtype == "Add");
            const auto& t_in = *tensors.at(op.in0);
            const DetTensor* t_y = is_add ? tensors.at(op.in1) : nullptr;
            const auto& out_t = op.out_tensor;
            int ih = t_in.data.h, iw = t_in.data.w, ic = t_in.data.c;
            int ow = out_t.data.w, oc = out_t.data.c;
            int sy = is_add ? 1 : op.sy;
            int sx = is_add ? 1 : op.sx;
            int row_cost = t_in.sram_row() + out_t.sram_row() * sy + (is_add ? t_in.sram_row() : 0);
            int rows_step = ACT_BANK_SIZE / row_cost;
            for (int first = 0; first < ih; first += rows_step) {
                int rows = std::min(rows_step, ih - first);
                int in_span = rows * t_in.sram_row();
                pb.load_act(t_in.addr + static_cast<int64_t>(first) * t_in.row(), ACT_BANK0_BASE, rows, iw, ic);
                int dst = ACT_BANK0_BASE + in_span;
                if (is_add) {
                    pb.load_act(t_y->addr + static_cast<int64_t>(first) * t_y->row(),
                                ACT_BANK0_BASE + in_span, rows, iw, ic);
                    emit_rescale(pb, t_in, ACT_BANK0_BASE, rows, iw, ic, out_t.scale);
                    emit_rescale(pb, *t_y, ACT_BANK0_BASE + in_span, rows, iw, ic, out_t.scale);
                    dst = ACT_BANK0_BASE + 2 * in_span;
                    pb.emit_vector(isa::OP_G_EW_ADD, ACT_BANK0_BASE, dst, rows, iw, ic,
                                   ACT_BANK0_BASE + in_span);
                } else {
                    pb.emit_repack(isa::OP_G_RESIZE_NEAREST, ACT_BANK0_BASE, dst, rows, iw, ic,
                                   -1, -1, 0, 0, sy, sx);
                }
                pb.store_act(out_t.addr + static_cast<int64_t>(first) * sy * out_t.row(),
                             dst, rows * sy, ow, oc);
            }
        } else if (grp.gtype == "Split") {
            const auto& op = ops[grp.op_idx];
            const auto& t_in = *tensors.at(op.in0);
            int ih = t_in.data.h, iw = t_in.data.w, ic = t_in.data.c;
            for (const auto& so : op.split_outs) {
                bool need_tail = clean_tail[so.key];
                int rows_step = ACT_BANK_SIZE / (t_in.sram_row() + so.out_t.sram_row());
                for (int first = 0; first < ih; first += rows_step) {
                    int rows = std::min(rows_step, ih - first);
                    int in_span = rows * t_in.sram_row();
                    pb.load_act(t_in.addr + static_cast<int64_t>(first) * t_in.row(), ACT_BANK0_BASE, rows, iw, ic);
                    if (need_tail) pb.clear_tail(ACT_BANK0_BASE + in_span, rows, iw, so.cnt);
                    pb.emit_repack(isa::OP_G_SLICE, ACT_BANK0_BASE, ACT_BANK0_BASE + in_span,
                                   rows, iw, so.cnt, ic, -1, so.offset / 16, 0);
                    pb.store_act(so.out_t.addr + static_cast<int64_t>(first) * so.out_t.row(),
                                 ACT_BANK0_BASE + in_span, rows, iw, so.cnt);
                }
            }
        }
    }

    emit_progress(on_event, "emit", 86, "log.stage.emit");
    JsonValue out_metas = JsonValue::array();
    std::vector<int8_t> gold;
    std::vector<NpzEntry> head_entries;
    for (const auto& k : outputs) {
        const auto& t = *tensors.at(k);
        out_metas.push_back(t.meta(k));
        auto phys = pad_nhwc_c16(t.data, t.pad_value);
        gold.insert(gold.end(), phys.begin(), phys.end());

        // Transpose [H, W, C] -> [1, C, H, W] for golden_heads.npz
        std::vector<uint8_t> nchw(t.data.data.size());
        for (int c = 0; c < t.data.c; ++c) {
            for (int y = 0; y < t.data.h; ++y) {
                for (int x = 0; x < t.data.w; ++x) {
                    nchw[(static_cast<size_t>(c) * t.data.h + y) * t.data.w + x] =
                        static_cast<uint8_t>(t.data.at(y, x, c));
                }
            }
        }
        head_entries.push_back({k, "|i1", {1, t.data.c, t.data.h, t.data.w}, std::move(nchw)});
    }

    auto x0_p16 = pad_nhwc_c16(source.data, 0);
    JsonValue opts_j = JsonValue::object();
    opts_j.set("dual_bank", opts.dual_bank);
    opts_j.set("opt_clear_tail", opts.opt_clear_tail);
    opts_j.set("opt_concat_fuse", opts.opt_concat_fuse);
    opts_j.set("opt_strip_fuse", opts.opt_strip_fuse);
    opts_j.set("opt_wgt_cache", opts.opt_wgt_cache);
    opts_j.set("max_halo_overhead", opts.max_halo_overhead);

    JsonValue extra = JsonValue::object();
    extra.set("calibration", cal_mode);
    extra.set("golden_layout", "outputs_in_manifest_order_nhwc16");
    extra.set("compile_opts", opts_j);
    extra.set("schedule", sched_summary);

    auto manifest = pb.save_bundle(
        opts.out_dir, source.meta(inp), out_metas,
        x0_p16, {1, ih0, iw0, align16(ic0)}, gold, extra);

    namespace fs = std::filesystem;
    write_npy((fs::path(opts.out_dir) / "input_nchw.npy").string(), "<f4",
              {1, ic0, ih0, iw0}, raw.data(), raw.size() * sizeof(float));
    write_npz_stored((fs::path(opts.out_dir) / "golden_heads.npz").string(), head_entries);

    double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    manifest.set("compile_time_s", elapsed_s);
    emit_progress(on_event, "done", 100, "log.stage.done");
    return manifest;
}

JsonValue compile_kv260(const CompileOptions& opts, const EventCallback& on_event) {
    std::string pipe = opts.pipeline;
    if (pipe == "auto" || pipe.empty()) {
        auto m = onnx::load_onnx(opts.onnx_path);
        pipe = detect_pipeline(m);
    }
    if (pipe == "classification" || pipe == "resnet18") {
        return compile_resnet18(opts, on_event);
    }
    return compile_detection(opts, on_event);
}

}  // namespace anf
