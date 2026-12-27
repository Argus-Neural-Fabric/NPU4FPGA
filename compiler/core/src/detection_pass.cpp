#include "anf/analyzer.hpp"
#include "anf/compiler.hpp"
#include "anf/compact.hpp"
#include "anf/cost_model.hpp"
#include "anf/diagnostics.hpp"
#include "anf/dma_planner.hpp"
#include "anf/math_quant.hpp"
#include "anf/memory_planner.hpp"
#include "anf/npy_npz.hpp"
#include "anf/program_builder.hpp"
#include "anf/quant_fusion.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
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

// Compact output plans bind only terminal tensors. Fused branches write a shared
// pitched ACT strip; single-output heads keep their existing ACT producer.
struct CompactHead {
    std::string kind;
    std::vector<std::string> names;
    int mode, scores, payload, blocks;
    int anchors() const { return kind == "vfe" ? 6 : kind == "yolov5" ? 3 : 1; }
    int bytes() const { return mode == isa::PIXEL_MULTI_BEAT ? 16*(blocks+1) : 16; }
};

struct CompactPlan {
    std::vector<CompactHead> heads;
    double confidence = 0.10;
    uint64_t capacity = 0;
};

using TensorMap = std::map<std::string, DetTensor*>;
static void require_compact(bool ok, const std::string& why) {
    if (!ok) throw CompilerError("ANF_E_COMPACT", why);
}

CompactPlan plan_compact(const std::vector<std::string>& outputs, const TensorMap& tensors) {
    CompactPlan plan;
    auto channels = [&](const std::string& k) {return tensors.at(k)->data.c;};
    std::set<std::string> names(outputs.begin(),outputs.end());
    if (names == std::set<std::string>{"cls","box","dir"}) {
        require_compact(channels("cls")==18 && channels("box")==42 && channels("dir")==12,
                        "Expected VFE cls18/box42/dir12");
        plan.heads.push_back({"vfe",{"cls","box","dir"},isa::ANCHOR_3D_6A,18,4,6});
    } else if (names == std::set<std::string>{"hm","reg"} ||
               names == std::set<std::string>{"cls","dfl"}) {
        const bool cp = names.count("hm");
        std::string s = cp ? "hm" : "cls", p = cp ? "reg" : "dfl";
        int n = channels(s), m = channels(p);
        plan.heads.push_back({cp ? "centerpoint":"dfl",{s,p}, n+m<=12 ? 0:1,n,m,
                              ceil_div(n,16)+ceil_div(m,16)});
    } else {
        for (const auto& k : outputs) {
            int c = channels(k);
            if ((k=="p3" || k=="p4" || k=="p5") && c==18) {
                plan.heads.push_back({"yolov5",{k},0,3,6,2});
            } else {
                // Exported packed heads: cp3_p3 or dfl80_p4. The score prefix
                // is padded to a multiple of 16 channels before regression.
                bool cp = k.rfind("cp",0)==0;
                size_t i = cp ? 2 : 3;
                require_compact(cp || k.rfind("dfl",0)==0, "Unsupported compact output: "+k);
                int n = 0;
                while (i<k.size() && k[i]>='0' && k[i]<='9' && n<=128) n=n*10+k[i++]-'0';
                require_compact(n>0 && n<=128 && i<k.size() && k[i]=='_', "Invalid score prefix: "+k);
                int m = c-align16(n);
                plan.heads.push_back({cp ? "centerpoint":"dfl",{k},n+m<=12 ? 0:1,n,m,ceil_div(c,16)});
            }
        }
    }
    require_compact(!plan.heads.empty() && plan.heads.size()<=8, "Expected 1..8 heads");
    for (const auto& head : plan.heads) {
        const auto& a = tensors.at(head.names.front())->data;
        require_compact(head.scores>0 && head.scores<=128 && head.payload>0 && head.blocks<=16 &&
                        a.w<=1024 && a.h<=1024, "Unsupported compact head dimensions");
        if (head.kind=="dfl") require_compact(head.payload==64, "Expected 64-channel DFL");
        if (head.kind=="centerpoint") require_compact(head.payload>=8 && head.payload<=11, "Expected 8..11 regression channels");
        for (const auto& key : head.names) {
            const auto& b = tensors.at(key)->data;
            require_compact(b.w==a.w && b.h==a.h, "Mismatched compact branch dimensions");
        }
        plan.capacity += uint64_t(a.w)*a.h*head.anchors()*head.bytes();
    }
    return plan;
}

void lower_compact(ProgramBuilder& pb, const CompactPlan& plan, const TensorMap& tensors,
                   uint64_t base, bool interleaved) {
    std::vector<int> next_row(plan.heads.size());
    bool first = true;
    for (auto& vc : pb.vcommands) {
        if ((vc.raw[0]&15) != isa::ST) continue;
        auto d = isa::decode(vc.raw);
        for (unsigned i=0;i<plan.heads.size();++i) {
            const auto& head = plan.heads[i];
            auto& t = *tensors.at(head.names.front());
            int row = t.data.w*head.blocks*16;
            uint64_t off = d.get("ddr_offset");
            uint64_t start = interleaved ? base : uint64_t(t.addr);
            if (off < start || off >= start+uint64_t(row)*t.data.h) continue;
            int rows = int(d.get("xfer_bytes")/row);
            require_compact(d.sub_op()==1 && d.get("w")==unsigned(t.data.w) &&
                            d.get("cb")==unsigned(head.blocks) && !d.get("cb0") &&
                            off==start+uint64_t(next_row[i])*row && rows && d.get("xfer_bytes")==uint64_t(rows)*row,
                            "Expected contiguous full-width output strips");
            // Quantize one shared probability separately for each head's INT8 scale.
            const double logit = std::log(plan.confidence / (1.0 - plan.confidence));
            const int threshold = static_cast<int>(std::clamp(std::floor(logit / t.scale), -128.0, 127.0));
            d.set("ddr_offset",base);
            d.set("xfer_bytes",plan.capacity);
            d.set("op_flags",(head.mode<<2) | (first?isa::COMPACT_RESET:0) |
                             (head.kind=="yolov5"?isa::COMPACT_YOLO5:0));
            d.set("lut_slot",i);
            d.set("cb0",ceil_div(head.scores,16));
            d.set("cb_start",head.scores);
            d.set("cb_end",head.payload);
            d.set("count",rows);
            d.set("y0",next_row[i]);
            d.set("ddr_stride",uint8_t(threshold));
            vc.raw = isa::encode(isa::ST,isa::ST_COMPACT,d.fields);
            next_row[i]+=rows;
            first=false;
            break;
        }
    }
    for (unsigned i=0;i<plan.heads.size();++i)
        require_compact(next_row[i]==tensors.at(plan.heads[i].names[0])->data.h, "Incomplete head writes");
}

void compact_bundle(const CompactPlan& plan, const TensorMap& tensors, const ProgramBuilder& pb,
                    JsonValue& outputs, JsonValue& extra, std::vector<int8_t>& gold) {
    JsonValue meta=JsonValue::object(), heads=JsonValue::array();
    for (const auto& h:plan.heads) {
        JsonValue item=JsonValue::object(), branches=JsonValue::array();
        for (const auto& name:h.names) {
            auto m=tensors.at(name)->meta(name);
            m.set("ddr_offset",-1); // logical reference only, no dense DDR output
            branches.push_back(m);
        }
        item.set("branches",branches);
        item.set("kind",h.kind);
        item.set("mode",h.mode);
        item.set("scores",h.scores);
        item.set("payload",h.payload);
        item.set("record_bytes",h.bytes());
        heads.push_back(item);
    }
    meta.set("heads",heads);
    meta.set("format",1);
    meta.set("confidence",plan.confidence);
    extra.set("compact",meta);
    extra.set("golden_layout","compact_v1");
    JsonValue caps=JsonValue::array();
    if (pb.uses_act_bank1) caps.push_back("DUAL_ACT_BANK");
    caps.push_back("ST_COMPACT");
    extra.set("required_capabilities",caps);
    extra.set("min_hw_version","1.1.0");
    gold.clear();
    uint64_t base=0;
    for (const auto& d:pb.finalized.decoded) {
        if (d.q_class()!=isa::ST || d.sub_op()!=isa::ST_COMPACT) continue;
        base=d.get("ddr_offset");
        auto& h=plan.heads.at(d.get("lut_slot"));
        for (unsigned y=d.get("y0");y<d.get("y0")+d.get("count");++y) {
            for (unsigned x=0;x<d.get("w");++x) {
                int8_t pixel[256]={};
                int pos=0;
                for (const auto& k:h.names) {
                    auto& data=tensors.at(k)->data;
                    for (int c=0;c<data.c;++c) pixel[pos+c]=data.at(y,x,c);
                    pos+=align16(data.c);
                }
                compact::pack(d,y,x,pixel,[&](const int8_t* r, unsigned n){gold.insert(gold.end(),r,r+n);});
            }
        }
    }
    require_compact(base && gold.size()<=plan.capacity, "Invalid compact output capacity");
    JsonValue output=JsonValue::object(), shape=JsonValue::array();
    shape.push_back(plan.capacity);
    output.set("name","compact_candidates");
    output.set("layout","anf_compact_v1");
    output.set("dtype","uint8");
    output.set("ddr_offset",base);
    output.set("storage_shape",shape);
    output.set("shape",shape);
    output.set("size_bytes",plan.capacity);
    output.set("storage_bytes",plan.capacity);
    outputs=JsonValue::array();
    outputs.push_back(output);
}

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
    int total_wgt_bytes = 0;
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
                             bool cross_bank, bool stem = false, bool has_tail_add = false) {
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
            // For SingleBank/ModeA with TailAdd, conv output + skip reside at opposite ends of same bank
            if (!cross_bank && has_tail_add && (2 * fin_b > bank_size)) return false;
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
                             bool dual_bank, bool cross_bank,
                             bool has_tail_add = false, bool tail_add_post_lut = false) {
    int in0_ddr_row = ddr_row_bytes(chain[0]->in_shape[1], chain[0]->in_shape[2]);
    const auto* last = chain.back();
    int fin_ddr_row = last->out_tensor.row() * last->block;
    double tot = 0.0;
    for (size_t idx = 0; idx < strips.size(); ++idx) {
        const auto& tr = strips[idx];
        uint64_t in_bytes = static_cast<uint64_t>(tr[0].in_count) * static_cast<uint64_t>(in0_ddr_row);
        uint64_t out_bytes = static_cast<uint64_t>(tr.back().out_rows) * static_cast<uint64_t>(fin_ddr_row);
        double in_cyc = static_cast<double>(estimate_dma_transfer_cycles(in_bytes));
        double out_cyc = static_cast<double>(estimate_dma_transfer_cycles(out_bytes));
        if (has_tail_add) {
            // TailAdd also loads skip tensor strip from DDR before OP_G_EW_ADD
            in_cyc += static_cast<double>(estimate_dma_transfer_cycles(out_bytes));
        }
        double comp_cyc = 0.0;
        for (size_t k = 0; k < chain.size(); ++k) {
            const auto* sp = chain[k];
            const auto& st = tr[k];
            uint64_t cin_b = static_cast<uint64_t>(ceil_div(sp->in_shape[2], 16));
            uint64_t cout_b = static_cast<uint64_t>(ceil_div(sp->conv_co, 16));
            comp_cyc += static_cast<double>(estimate_conv_op_cycles(
                static_cast<uint64_t>(st.out_rows), static_cast<uint64_t>(sp->conv_w),
                cin_b, cout_b, static_cast<uint64_t>(sp->kh), static_cast<uint64_t>(sp->kw),
                static_cast<uint64_t>(sp->sw), cross_bank));
            if (sp->block > 1) {
                uint64_t d2s_words = static_cast<uint64_t>(st.out_rows) *
                                     static_cast<uint64_t>(last->out_tensor.sram_row() * last->block) / 64ULL;
                comp_cyc += static_cast<double>(estimate_repack_op_cycles(d2s_words));
            }
        }
        if (has_tail_add) {
            uint64_t add_words = static_cast<uint64_t>(tr.back().out_rows) *
                                 static_cast<uint64_t>(last->out_tensor.sram_row()) / 64ULL;
            comp_cyc += static_cast<double>(estimate_vec_add_cycles(add_words, false, tail_add_post_lut));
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

void emit_rescale(ProgramBuilder& pb, double src_scale, int base,
                  int rows, int w, int c, double target, bool elide_identity = false) {
    if (src_scale == target) return;
    auto table = rescale_table(src_scale, target);
    if (elide_identity && is_identity_lut(table)) return;
    LutId lid = pb.register_lut(table);
    pb.emit_vector(isa::OP_G_ACT_LUT, base, base, rows, w, c, -1, false, 0, false, false, lid);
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
                           bool has_act, const std::string& act_kind, double act_alpha,
                           int wgt_ping_usable = WGT_PING_USABLE) {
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
    sp.total_wgt_bytes = total_wgt_bytes;
    sp.single_chunk = (total_wgt_bytes <= (wgt_ping_usable - 1024));
    if (sp.single_chunk) {
        auto pw = pack_weights(sp.qw, co, x.data.c, fw.kh, fw.kw,
                                  nullptr, &sp.bias, &sp.scales);
        sp.wgt_packed = std::move(pw.bytes);
        sp.wgt_only_bytes = pw.w_only_bytes;
        sp.wgt_nb = pw.oc_blks;
    }
    return sp;
}

struct TailAddRuntime {
    const DetTensor* skip_tensor = nullptr;
    const DetTensor* out_tensor = nullptr;
    AddScaleSpec* add_spec = nullptr;
    double emitted_scale_conv = 1.0;
    double emitted_scale_skip = 1.0;
    bool opt_quant_fusion = true;
};

void emit_tail_add_onchip(ProgramBuilder& pb, const TailAddRuntime& ta,
                          int conv_base, int skip_base, int first, int rows, int w, int c) {
    pb.current_layer_idx = ta.add_spec->op_idx;
    pb.load_act(ta.skip_tensor->addr + static_cast<int64_t>(first) * ta.skip_tensor->row(),
                skip_base, rows, w, c);
    emit_rescale(pb, ta.emitted_scale_conv, conv_base, rows, w, c,
                 ta.add_spec->compute_scale, ta.opt_quant_fusion);
    emit_rescale(pb, ta.emitted_scale_skip, skip_base, rows, w, c,
                 ta.add_spec->compute_scale, ta.opt_quant_fusion);
    LutId post_lid = ta.add_spec->use_post_lut ? pb.register_lut(ta.add_spec->post_lut) : kNoLut;
    if (ta.add_spec->use_post_lut) ta.add_spec->post_lut_id = post_lid;
    pb.emit_vector(isa::OP_G_EW_ADD, conv_base, conv_base, rows, w, c,
                   skip_base, false, 0,
                   ta.add_spec->has_relu, ta.add_spec->use_post_lut, post_lid);
}

void emit_chain_single_or_mode_a(ProgramBuilder& pb, const std::vector<const ConvSpec*>& chain,
                                  const DetTensor& x,
                                  const std::vector<std::vector<StageTrace>>& strips,
                                  const std::vector<WeightBundleItem>* wgt_items,
                                  bool needs_clean_tail, bool dual_bank, bool opt_wgt_cache,
                                  const std::vector<WeightBundleItem>* next_wgt_items,
                                  const TailAddRuntime* tail_add = nullptr) {
    const auto* last = chain.back();
    const DetTensor& store_t = tail_add ? *tail_add->out_tensor : last->out_tensor;
    int in0_ddr_row = x.row();
    int in0_sram_row = sram_span_bytes(1, chain[0]->in_shape[1], chain[0]->in_shape[2]);
    std::vector<int> out_sram_rows(chain.size());
    for (size_t k = 0; k < chain.size(); ++k) {
        out_sram_rows[k] = sram_span_bytes(1, chain[k]->conv_w, chain[k]->conv_co);
    }
    int fin_ddr_row = store_t.row() * last->block;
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
            pb.current_layer_idx = sp->idx;
            LutId lid = sp->use_lut ? pb.register_lut(sp->lut) : kNoLut;
            if (use_cached_wgt) {
                auto loc = wgt_map.at("L" + std::to_string(sp->idx));
                pb.emit_conv_resident(bank_base + cur_off, st.in_count, sp->in_shape[1], sp->in_shape[2],
                                      bank_base + conv_off, st.out_rows, sp->conv_w, sp->conv_co,
                                      loc.w_sram, loc.b_sram, loc.nb,
                                      sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                      sp->shift, sp->relu, sp->use_lut, -1, lid);
            } else {
                pb.emit_conv_chunked(bank_base + cur_off, st.in_count, sp->in_shape[1], sp->in_shape[2],
                                     bank_base + conv_off, st.out_rows, sp->conv_w, sp->conv_co,
                                     sp->qw, nullptr, sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                     1, sp->shift, true, sp->relu, -1, -1, &sp->bias, &sp->scales,
                                     sp->use_lut, lid);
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
            pb.current_strip_idx = static_cast<int>(s_idx);
            const auto& tr = strips[s_idx];
            ensure_weights_staged();
            pb.load_act(x.addr + static_cast<int64_t>(tr[0].in_lo) * in0_ddr_row,
                        ACT_BANK0_BASE, tr[0].in_count, x.data.w, x.data.c);
            int out_off = run_strip_stages(ACT_BANK0_BASE, false, tr);
            if (tail_add) {
                int out_b = tr.back().out_rows * fin_sram_row;
                int skip_off = (out_off == 0) ? ((ACT_BANK_SIZE - out_b) & ~63) : 0;
                emit_tail_add_onchip(pb, *tail_add, ACT_BANK0_BASE + out_off, ACT_BANK0_BASE + skip_off,
                                     tr.back().out_first, tr.back().out_rows, last->out_shape[1], last->out_shape[2]);
            }
            if (s_idx + 1 == strips.size() && opt_wgt_cache && next_wgt_items && !next_wgt_items->empty()) {
                (void)pb.stage_weight_bundle(*next_wgt_items, -1, wgt_half);
            }
            pb.store_act(store_t.addr + static_cast<int64_t>(tr.back().out_first) * fin_ddr_row,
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
        pb.current_strip_idx = static_cast<int>(s_idx);
        const auto& tr = strips[s_idx];
        bool can_continue = (s_idx + 1 < strips.size());
        int out_off = run_strip_stages(bank_bases[b_cur], in_top_cur, tr);
        bank_out_at_top[b_cur] = (out_off > 0) ? 1 : 0;
        if (tail_add) {
            int out_b = tr.back().out_rows * fin_sram_row;
            int skip_off = (out_off == 0) ? ((ACT_BANK_SIZE - out_b) & ~63) : 0;
            emit_tail_add_onchip(pb, *tail_add, bank_bases[b_cur] + out_off, bank_bases[b_cur] + skip_off,
                                 tr.back().out_first, tr.back().out_rows, last->out_shape[1], last->out_shape[2]);
        }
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
        pb.store_act(store_t.addr + static_cast<int64_t>(tr.back().out_first) * fin_ddr_row,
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
            pb.current_layer_idx = sp->idx;
            pb.current_strip_idx = static_cast<int>(i);
            LutId lid = sp->use_lut ? pb.register_lut(sp->lut) : kNoLut;
            auto loc = weights.at("L" + std::to_string(sp->idx));
            pb.emit_conv_resident(srcs[k], st.in_count, sp->in_shape[1], sp->in_shape[2],
                                  dsts[k], st.out_rows, sp->conv_w, sp->conv_co,
                                  loc.w_sram, loc.b_sram, loc.nb,
                                  sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                  sp->shift, sp->relu, sp->use_lut, -1, lid);
        }
        const auto& y = chain.back()->out_tensor;
        pb.store_act(y.addr + static_cast<int64_t>(tr[2].out_first) * y.row(),
                     out, tr[2].out_rows, y.data.w, y.data.c);
        if (drain && i + 1 < strips.size()) {
            pb.mark_drain_before_conv();
        }
    }
}

void emit_chain_mode_b(ProgramBuilder& pb, const std::vector<const ConvSpec*>& chain,
                       const DetTensor& x, const std::vector<std::vector<StageTrace>>& strips,
                       const std::vector<WeightBundleItem>* wgt_items,
                       bool needs_clean_tail, bool opt_wgt_cache,
                       const std::vector<WeightBundleItem>* next_wgt_items,
                       const TailAddRuntime* tail_add = nullptr) {
    const auto* last = chain.back();
    const DetTensor& store_t = tail_add ? *tail_add->out_tensor : last->out_tensor;
    int in0_ddr_row = x.row();
    int fin_ddr_row = store_t.row() * last->block;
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
            pb.current_layer_idx = sp->idx;
            pb.current_strip_idx = static_cast<int>(s_idx);
            LutId lid = sp->use_lut ? pb.register_lut(sp->lut) : kNoLut;
            if (use_cached_wgt) {
                auto loc = wgt_map.at("L" + std::to_string(sp->idx));
                pb.emit_conv_resident(bank_bases[cur_bank], st.in_count, sp->in_shape[1], sp->in_shape[2],
                                      bank_bases[nxt_bank], st.out_rows, sp->conv_w, sp->conv_co,
                                      loc.w_sram, loc.b_sram, loc.nb,
                                      sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                      sp->shift, sp->relu, sp->use_lut, -1, lid);
            } else {
                pb.emit_conv_chunked(bank_bases[cur_bank], st.in_count, sp->in_shape[1], sp->in_shape[2],
                                     bank_bases[nxt_bank], st.out_rows, sp->conv_w, sp->conv_co,
                                     sp->qw, nullptr, sp->kh, sp->kw, sp->sh, sp->sw, st.pad_top, sp->pads[1],
                                     1, sp->shift, true, sp->relu, -1, -1, &sp->bias, &sp->scales,
                                     sp->use_lut, lid);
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
        if (tail_add) {
            emit_tail_add_onchip(pb, *tail_add, bank_bases[cur_bank], bank_bases[1 - cur_bank],
                                 tr.back().out_first, tr.back().out_rows, last->out_shape[1], last->out_shape[2]);
        }
        if (s_idx + 1 == strips.size() && opt_wgt_cache && next_wgt_items && !next_wgt_items->empty()) {
            (void)pb.stage_weight_bundle(*next_wgt_items, -1, wgt_half);
        }
        pb.store_act(store_t.addr + static_cast<int64_t>(tr.back().out_first) * fin_ddr_row,
                     bank_bases[cur_bank],
                     tr.back().out_rows * last->block, last->out_shape[1], last->out_shape[2]);
    }
}

int emit_fused_concat_heads(ProgramBuilder& pb,
                            const std::vector<DetOp>& ops,
                            const std::map<std::string, DetTensor*>& tensors,
                            const ConcatChainPlan& cplan,
                            const DetTensor& concat_tensor,
                            const std::vector<const ConvSpec*>& head_specs,
                            bool dual_bank, bool opt_wgt_cache, bool opt_quant_fusion,
                            const std::vector<WeightBundleItem>* next_wgt_items, int pitch) {
    int h = concat_tensor.data.h;
    int w = concat_tensor.data.w;
    int c_tot = concat_tensor.data.c;
    int c_sram_row = concat_tensor.sram_row();
    int sy_lcm = std::max(1, cplan.sy_lcm);

    auto branch_in_tensor = [&](const ConcatBranchPlan& b) -> const DetTensor* {
        return tensors.at(b.ddr_source_name);
    };
    auto branch_out_c = [&](const ConcatBranchPlan& b) -> int {
        return tensors.at(b.branch_tensor_name)->data.c;
    };
    auto branch_stage_bytes = [&](const ConcatBranchPlan& b, int st_rows) -> int {
        if (b.kind == ConcatBranchSource::DirectDdr) {
            if (b.emitted_scale == concat_tensor.scale) return 0;
            return st_rows * tensors.at(b.branch_tensor_name)->sram_row();
        }
        if (b.kind == ConcatBranchSource::InlineResize) {
            int in_r = st_rows / b.resize_sy;
            return in_r * branch_in_tensor(b)->sram_row();
        }
        // InlineConv1x1
        return st_rows * branch_in_tensor(b)->sram_row();
    };
    auto branch_scratch_bytes = [&](const ConcatBranchPlan& b, int st_rows) -> int {
        if (b.kind == ConcatBranchSource::InlineResize) {
            return (st_rows / b.resize_sy) * branch_in_tensor(b)->sram_row();
        }
        return st_rows * branch_in_tensor(b)->sram_row();
    };

    int max_h_sram = 0, sum_h_sram = 0;
    for (const auto* sp : head_specs) {
        int sr = sp->out_tensor.sram_row();
        max_h_sram = std::max(max_h_sram, sr);
        sum_h_sram += sr;
    }

    // Collect combined WGT bundle: all detection heads + all InlineConv1x1 branches
    std::vector<const ConvSpec*> all_wgt_convs = head_specs;
    for (size_t ci : cplan.inline_conv_op_idxs) {
        all_wgt_convs.push_back(&ops[ci].conv);
    }

    std::vector<WeightBundleItem> head_wgt_items;
    bool has_head_wgt = false;
    if (opt_wgt_cache && std::all_of(all_wgt_convs.begin(), all_wgt_convs.end(),
                                     [](const ConvSpec* sp) { return sp->single_chunk; })) {
        int tot_wb = 0;
        for (const auto* sp : all_wgt_convs) tot_wb += align32(static_cast<int>(sp->wgt_packed.size()));
        if (tot_wb <= pb.wgt_half_usable(0)) {
            has_head_wgt = true;
            for (const auto* sp : all_wgt_convs) {
                head_wgt_items.push_back({"L" + std::to_string(sp->idx), sp->wgt_packed, sp->wgt_only_bytes, sp->wgt_nb});
            }
        }
    }

    // Find maximum valid TwoPhase strip height (multiple of sy_lcm)
    int step = 0;
    bool has_any_stage = false;
    for (int cand = (h / sy_lcm) * sy_lcm; cand >= sy_lcm; cand -= sy_lcm) {
        int stg_b = 0;
        for (const auto& b : cplan.branches) stg_b += branch_stage_bytes(b, cand);
        if (2 * cand * c_sram_row + stg_b <= ACT_BANK_SIZE &&
            2 * cand * sum_h_sram <= ACT_BANK_SIZE) {
            step = cand;
            has_any_stage = (stg_b > 0);
            break;
        }
    }
    bool all_aligned16 = std::all_of(cplan.branches.begin(), cplan.branches.end(),
                                     [&](const ConcatBranchPlan& b) { return branch_out_c(b) % 16 == 0; });

    auto flush = [&](const std::vector<DelayedStoreArgs>& stores) {
        for (const auto& st:stores) pb.store_act(st.ddr, st.sram, st.rows, st.ow, st.oc);
    };
    auto replay = [&](const std::vector<std::vector<VirtualCommand>>& delayed,
                      const std::vector<DelayedStoreArgs>& previous) {
        if (pitch>0) {
            pb.replay_delayed_heads(delayed,{});
            flush(previous);
        } else pb.replay_delayed_heads(delayed,previous);
    };
    if (step > 0 && dual_bank && has_head_wgt && all_aligned16) {
        auto weights = pb.stage_weight_bundle(head_wgt_items).second;
        std::vector<std::vector<VirtualCommand>> delayed_heads;
        std::vector<DelayedStoreArgs> previous, waiting;
        VCmdId prev_strip_last_stage = kNoVCmd;

        int strip_i = 0;
        for (int first = 0; first < h; first += step, ++strip_i) {
            pb.current_layer_idx = -1;
            pb.current_strip_idx = strip_i;
            int rows = std::min(step, h - first);
            int cat = (strip_i % 2) * step * c_sram_row;
            int dst = ACT_BANK1_BASE + (strip_i % 2) * step * sum_h_sram;
            int stage = 2 * step * c_sram_row;

            struct Pending {
                const ConcatBranchPlan* bp;
                int base;
                int offset;
                int in_rows;
            };
            std::vector<Pending> pending;
            int offset = 0;
            for (size_t bi = 0; bi < cplan.branches.size(); ++bi) {
                const auto& b = cplan.branches[bi];
                const DetTensor* src_t = branch_in_tensor(b);
                int out_c = branch_out_c(b);
                bool wait_stage = (strip_i > 0 && bi == 0 && has_any_stage);
                VCmdId wait_id = wait_stage ? prev_strip_last_stage : kNoVCmd;

                if (b.kind == ConcatBranchSource::DirectDdr && b.emitted_scale == concat_tensor.scale) {
                    pb.load_act(src_t->addr + static_cast<int64_t>(first) * src_t->row(),
                                cat, rows, w, out_c, c_tot, offset, false, wait_id);
                } else if (b.kind == ConcatBranchSource::DirectDdr) {
                    pb.load_act(src_t->addr + static_cast<int64_t>(first) * src_t->row(),
                                stage, rows, w, out_c, 0, 0, false, wait_id);
                    pending.push_back({&b, stage, offset, rows});
                    stage += step * src_t->sram_row();
                } else if (b.kind == ConcatBranchSource::InlineResize) {
                    int in_first = first / b.resize_sy;
                    int in_rows = rows / b.resize_sy;
                    pb.load_act(src_t->addr + static_cast<int64_t>(in_first) * src_t->row(),
                                stage, in_rows, src_t->data.w, src_t->data.c, 0, 0, false, wait_id);
                    pending.push_back({&b, stage, offset, in_rows});
                    stage += (step / b.resize_sy) * src_t->sram_row();
                } else {
                    // InlineConv1x1: load Conv input strip into stage
                    pb.load_act(src_t->addr + static_cast<int64_t>(first) * src_t->row(),
                                stage, rows, src_t->data.w, src_t->data.c, 0, 0, false, wait_id);
                    pending.push_back({&b, stage, offset, rows});
                    stage += step * src_t->sram_row();
                }
                offset += out_c / 16;
            }
            replay(delayed_heads, previous);
            VCmdId strip_last_stage = kNoVCmd;
            for (const auto& p : pending) {
                const auto& b = *p.bp;
                const DetTensor* src_t = branch_in_tensor(b);
                int out_c = branch_out_c(b);
                if (b.kind == ConcatBranchSource::DirectDdr) {
                    emit_rescale(pb, b.emitted_scale, p.base, rows, w, out_c, concat_tensor.scale, opt_quant_fusion);
                    strip_last_stage = pb.emit_repack(isa::OP_G_CONCAT, p.base, cat, rows, w, out_c,
                                                      -1, c_tot, 0, p.offset);
                } else if (b.kind == ConcatBranchSource::InlineResize) {
                    pb.current_layer_idx = static_cast<int>(b.producer_op_idx);
                    if (b.resize_apply_pre_lut) {
                        LutId lid = pb.register_lut(b.resize_pre_lut);
                        pb.emit_vector(isa::OP_G_ACT_LUT, p.base, p.base, p.in_rows, src_t->data.w, src_t->data.c,
                                       -1, false, 0, false, false, lid);
                    } else if (b.emitted_scale != concat_tensor.scale) {
                        emit_rescale(pb, b.emitted_scale, p.base, p.in_rows, src_t->data.w, src_t->data.c,
                                     concat_tensor.scale, opt_quant_fusion);
                    }
                    strip_last_stage = pb.emit_repack(isa::OP_G_RESIZE_NEAREST, p.base, cat,
                                                      p.in_rows, src_t->data.w, src_t->data.c,
                                                      -1, c_tot, 0, p.offset, b.resize_sy, b.resize_sx);
                } else {
                    const auto& isp = ops[b.producer_op_idx].conv;
                    pb.current_layer_idx = isp.idx;
                    LutId lid = isp.use_lut ? pb.register_lut(isp.lut) : kNoLut;
                    auto loc = weights.at("L" + std::to_string(isp.idx));
                    pb.emit_conv_resident(p.base, rows, src_t->data.w, src_t->data.c,
                                          cat + 64 * p.offset, rows, isp.conv_w, isp.conv_co,
                                          loc.w_sram, loc.b_sram, loc.nb,
                                          1, 1, 1, 1, 0, 0, isp.shift, isp.relu, isp.use_lut,
                                          c_tot / 16, lid);
                    strip_last_stage = pb.vcommands.back().id;
                }
            }
            if (strip_last_stage != kNoVCmd) {
                prev_strip_last_stage = strip_last_stage;
            }
            std::vector<DelayedStoreArgs> stores;
            std::vector<std::vector<VirtualCommand>> next_delayed;
            next_delayed.reserve(head_specs.size());
            for (const auto* sp : head_specs) {
                pb.current_layer_idx = sp->idx;
                size_t h_begin = pb.vcommands.size();
                LutId lid = sp->use_lut ? pb.register_lut(sp->lut) : kNoLut;
                auto loc = weights.at("L" + std::to_string(sp->idx));
                pb.emit_conv_resident(cat, rows, w, c_tot, dst, rows, sp->conv_w, sp->conv_co,
                                      loc.w_sram, loc.b_sram, loc.nb,
                                      1, 1, 1, 1, 0, 0, sp->shift, sp->relu, sp->use_lut, pitch, lid);
                next_delayed.push_back(pb.take_vcmds_since(h_begin));
                if (pitch>0) {
                    if (stores.empty()) stores.push_back({uint64_t(sp->out_tensor.addr)+uint64_t(first)*w*pitch*16,
                                                          dst,rows,w,pitch*16});
                    dst += 64*ceil_div(sp->conv_co,16);
                    continue;
                }
                stores.push_back({static_cast<uint64_t>(sp->out_tensor.addr + static_cast<int64_t>(first) * sp->out_tensor.row()),
                                  dst, rows, w, sp->conv_co});
                dst += step * sp->out_tensor.sram_row();
            }
            previous = std::move(waiting);
            waiting = std::move(stores);
            delayed_heads = std::move(next_delayed);
        }
        replay(delayed_heads, previous);
        for (const auto& st : waiting) {
            pb.store_act(st.ddr, st.sram, st.rows, st.ow, st.oc);
        }
        return step;
    }
    require_compact(pitch<0, "Interleaved heads need dual-bank aligned fused 1x1 convolutions");

    int max_rows = 0;
    bool use_cross_bank = false;
    auto fits_fallback = [&](int cand, bool xbank) -> bool {
        int max_b = 0;
        for (const auto& b : cplan.branches) max_b = std::max(max_b, branch_scratch_bytes(b, cand));
        if (xbank) {
            return (cand * c_sram_row <= ACT_BANK_SIZE) &&
                   (std::max(max_b, cand * sum_h_sram) <= ACT_BANK_SIZE);
        }
        return (cand * c_sram_row + std::max(max_b, cand * max_h_sram) <= ACT_BANK_SIZE);
    };
    if (dual_bank) {
        for (int cand = (h / sy_lcm) * sy_lcm; cand >= sy_lcm; cand -= sy_lcm) {
            if (fits_fallback(cand, true)) { max_rows = cand; use_cross_bank = true; break; }
        }
    }
    if (max_rows == 0) {
        for (int cand = (h / sy_lcm) * sy_lcm; cand >= sy_lcm; cand -= sy_lcm) {
            if (fits_fallback(cand, false)) { max_rows = cand; use_cross_bank = false; break; }
        }
    }
    if (max_rows < 1) throw CompilerError("ANF_E_ACT_OVERFLOW", "Cannot fit fused Concat+Heads row into ACT URAM");

    int wgt_half = 0;
    std::map<std::string, CachedWeightLoc> wgt_map;
    int fb_strip = 0;
    for (int first = 0; first < h; first += max_rows, ++fb_strip) {
        pb.current_layer_idx = -1;
        pb.current_strip_idx = fb_strip;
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
        for (size_t bi = 0; bi < cplan.branches.size(); ++bi) {
            const auto& b = cplan.branches[bi];
            const DetTensor* src_t = branch_in_tensor(b);
            int out_c = branch_out_c(b);
            if (b.kind == ConcatBranchSource::DirectDdr) {
                pb.load_act(src_t->addr + static_cast<int64_t>(first) * src_t->row(), scratch_base, rows, w, out_c);
                emit_rescale(pb, b.emitted_scale, scratch_base, rows, w, out_c, concat_tensor.scale, opt_quant_fusion);
                pb.emit_repack(isa::OP_G_CONCAT, scratch_base, concat_base, rows, w, out_c,
                               -1, c_tot, 0, cb_off);
            } else if (b.kind == ConcatBranchSource::InlineResize) {
                int in_first = first / b.resize_sy;
                int in_rows = rows / b.resize_sy;
                pb.current_layer_idx = static_cast<int>(b.producer_op_idx);
                pb.load_act(src_t->addr + static_cast<int64_t>(in_first) * src_t->row(),
                            scratch_base, in_rows, src_t->data.w, src_t->data.c);
                if (b.resize_apply_pre_lut) {
                    LutId lid = pb.register_lut(b.resize_pre_lut);
                    pb.emit_vector(isa::OP_G_ACT_LUT, scratch_base, scratch_base, in_rows, src_t->data.w, src_t->data.c,
                                   -1, false, 0, false, false, lid);
                } else if (b.emitted_scale != concat_tensor.scale) {
                    emit_rescale(pb, b.emitted_scale, scratch_base, in_rows, src_t->data.w, src_t->data.c,
                                 concat_tensor.scale, opt_quant_fusion);
                }
                pb.emit_repack(isa::OP_G_RESIZE_NEAREST, scratch_base, concat_base,
                               in_rows, src_t->data.w, src_t->data.c,
                               -1, c_tot, 0, cb_off, b.resize_sy, b.resize_sx);
            } else {
                const auto& isp = ops[b.producer_op_idx].conv;
                pb.current_layer_idx = isp.idx;
                LutId lid = isp.use_lut ? pb.register_lut(isp.lut) : kNoLut;
                pb.load_act(src_t->addr + static_cast<int64_t>(first) * src_t->row(),
                            scratch_base, rows, src_t->data.w, src_t->data.c);
                if (has_head_wgt) {
                    auto loc = wgt_map.at("L" + std::to_string(isp.idx));
                    pb.emit_conv_resident(scratch_base, rows, src_t->data.w, src_t->data.c,
                                          concat_base + 64 * cb_off, rows, isp.conv_w, isp.conv_co,
                                          loc.w_sram, loc.b_sram, loc.nb, 1, 1, 1, 1, 0, 0,
                                          isp.shift, isp.relu, isp.use_lut, c_tot / 16, lid);
                } else {
                    pb.emit_conv_chunked(scratch_base, rows, src_t->data.w, src_t->data.c,
                                         concat_base + 64 * cb_off, rows, isp.conv_w, isp.conv_co,
                                         isp.qw, nullptr, 1, 1, 1, 1, 0, 0, 1, isp.shift,
                                         true, isp.relu, c_tot / 16, -1, &isp.bias, &isp.scales, isp.use_lut, lid);
                }
            }
            cb_off += out_c / 16;
        }
        if (use_cross_bank) {
            int h_off = 0;
            struct SA { uint64_t ddr; int sram; int r; int ow; int oc; };
            std::vector<SA> stores;
            for (size_t hi = 0; hi < head_specs.size(); ++hi) {
                const auto* sp = head_specs[hi];
                pb.current_layer_idx = sp->idx;
                LutId lid = sp->use_lut ? pb.register_lut(sp->lut) : kNoLut;
                int out_sz = rows * sp->out_tensor.sram_row();
                int dst_sram = scratch_base + h_off;
                if (has_head_wgt) {
                    auto loc = wgt_map.at("L" + std::to_string(sp->idx));
                    pb.emit_conv_resident(concat_base, rows, w, c_tot, dst_sram, rows, sp->conv_w, sp->conv_co,
                                          loc.w_sram, loc.b_sram, loc.nb, 1, 1, 1, 1, 0, 0,
                                          sp->shift, sp->relu, sp->use_lut, -1, lid);
                } else {
                    pb.emit_conv_chunked(concat_base, rows, w, c_tot, dst_sram, rows, sp->conv_w, sp->conv_co,
                                         sp->qw, nullptr, 1, 1, 1, 1, 0, 0, 1, sp->shift,
                                         true, sp->relu, -1, -1, &sp->bias, &sp->scales, sp->use_lut, lid);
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
                pb.current_layer_idx = sp->idx;
                LutId lid = sp->use_lut ? pb.register_lut(sp->lut) : kNoLut;
                if (has_head_wgt) {
                    auto loc = wgt_map.at("L" + std::to_string(sp->idx));
                    pb.emit_conv_resident(concat_base, rows, w, c_tot, scratch_base, rows, sp->conv_w, sp->conv_co,
                                          loc.w_sram, loc.b_sram, loc.nb, 1, 1, 1, 1, 0, 0,
                                          sp->shift, sp->relu, sp->use_lut, -1, lid);
                } else {
                    pb.emit_conv_chunked(concat_base, rows, w, c_tot, scratch_base, rows, sp->conv_w, sp->conv_co,
                                         sp->qw, nullptr, 1, 1, 1, 1, 0, 0, 1, sp->shift,
                                         true, sp->relu, -1, -1, &sp->bias, &sp->scales, sp->use_lut, lid);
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
    source.addr = -1;

    std::map<std::string, DetTensor*> tensors;
    tensors[inp] = &source;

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
                                         t_in, -1, fw, has_act, act_kind, act_alpha,
                                         WGT_HALF_SIZE - kLutBytes);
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

    // Pass 2.5 (M2): Freeze original quantization reference, plan equivalent rescale fusion
    // (Conv / ConvTranspose unary composition, Add dual-scale compute_scale + output_scale + post-LUT,
    // pre-Resize LUT / hoist) and identify M4 intermediate DDR bypass candidates.
    std::vector<QuantNodeDesc> qnodes;
    qnodes.reserve(ops.size());
    for (size_t idx = 0; idx < ops.size(); ++idx) {
        const auto& op = ops[idx];
        QuantNodeDesc nd;
        nd.idx = static_cast<int>(idx);
        nd.kind = op.kind;
        if (op.kind == "Conv") {
            nd.idx = op.conv.idx;
            nd.out_name = op.conv.out_name;
            nd.inputs = {op.conv.in_name};
            nd.h = op.conv.out_tensor.data.h;
            nd.w = op.conv.out_tensor.data.w;
            nd.c = op.conv.out_tensor.data.c;
            nd.in_h = op.conv.in_shape[0];
            nd.in_w = op.conv.in_shape[1];
            nd.in_c = op.conv.in_shape[2];
            nd.conv_block = op.conv.block;
            nd.conv_relu = op.conv.relu;
            nd.conv_use_lut = op.conv.use_lut;
            nd.conv_lut = op.conv.lut;
            nd.orig_scale = op.conv.out_tensor.scale;
            nd.orig_pad_value = op.conv.out_tensor.pad_value;
        } else if (op.kind == "Concat") {
            nd.out_name = op.out_name;
            nd.inputs = op.inputs;
            nd.h = op.out_tensor.data.h;
            nd.w = op.out_tensor.data.w;
            nd.c = op.out_tensor.data.c;
            nd.orig_scale = op.out_tensor.scale;
            nd.orig_pad_value = op.out_tensor.pad_value;
        } else if (op.kind == "Add") {
            nd.out_name = op.out_name;
            nd.inputs = {op.in0, op.in1};
            nd.h = op.out_tensor.data.h;
            nd.w = op.out_tensor.data.w;
            nd.c = op.out_tensor.data.c;
            nd.in_h = nd.h; nd.in_w = nd.w; nd.in_c = nd.c;
            nd.orig_scale = op.out_tensor.scale;
            nd.orig_pad_value = op.out_tensor.pad_value;
        } else if (op.kind == "Resize") {
            nd.out_name = op.out_name;
            nd.inputs = {op.in0};
            nd.h = op.out_tensor.data.h;
            nd.w = op.out_tensor.data.w;
            nd.c = op.out_tensor.data.c;
            const auto& tin = *tensors.at(op.in0);
            nd.in_h = tin.data.h; nd.in_w = tin.data.w; nd.in_c = tin.data.c;
            nd.orig_scale = op.out_tensor.scale;
            nd.orig_pad_value = op.out_tensor.pad_value;
            nd.resize_sy = op.sy;
            nd.resize_sx = op.sx;
        } else if (op.kind == "MaxPool") {
            nd.out_name = op.out_name;
            nd.inputs = {op.in0};
            nd.h = op.out_tensor.data.h;
            nd.w = op.out_tensor.data.w;
            nd.c = op.out_tensor.data.c;
            const auto& tin = *tensors.at(op.in0);
            nd.in_h = tin.data.h; nd.in_w = tin.data.w; nd.in_c = tin.data.c;
            nd.orig_scale = op.out_tensor.scale;
            nd.orig_pad_value = op.out_tensor.pad_value;
        } else if (op.kind == "Split") {
            nd.inputs = {op.in0};
            for (const auto& so : op.split_outs) {
                nd.split_outs.push_back({so.key, so.out_t.data.h, so.out_t.data.w, so.out_t.data.c,
                                         so.out_t.scale, so.out_t.pad_value});
            }
        }
        qnodes.push_back(std::move(nd));
    }

    std::map<std::string, double> graph_in_scales = {{inp, source.scale}};
    std::map<std::string, int8_t> graph_in_pads = {{inp, source.pad_value}};
    auto qf_plan = plan_quant_fusion(qnodes, graph_in_scales, graph_in_pads, output_set,
                                     opts.opt_quant_fusion, ACT_BANK_SIZE);

    // Guard: graph outputs must never alter their frozen output scale
    for (const auto& out_k : outputs) {
        if (qf_plan.get_emitted_scale(out_k, tensors.at(out_k)->scale) != tensors.at(out_k)->scale) {
            throw CompilerError("ANF_E_QUANT_FUSION_OUT",
                                "Quant fusion illegally modified graph output scale: " + out_k);
        }
    }

    // Apply execution-only Conv/ConvTranspose LUT overrides (keeping frozen reference tensors untouched!)
    for (const auto& kv : qf_plan.conv_overrides) {
        auto& sp = ops[static_cast<size_t>(kv.first)].conv;
        sp.use_lut = kv.second.use_lut;
        sp.lut = kv.second.lut;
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

    // Pass 2.8 (M4): Pre-plan on-chip InlineResize and InlineConv1x1 branches for Concat / FusedConcatHeads
    std::map<std::string, size_t> producer_op_idx;
    for (size_t i = 0; i < ops.size(); ++i) {
        if (ops[i].kind == "Conv") producer_op_idx[ops[i].conv.out_name] = i;
        else if (ops[i].kind == "Split") {
            for (const auto& so : ops[i].split_outs) producer_op_idx[so.key] = i;
        } else {
            producer_op_idx[ops[i].out_name] = i;
        }
    }

    // Identify 1x1 Conv ops already claimed as heads of an upstream FusedConcatHeads
    // (their upstream Concat output is never materialized in DDR).
    std::set<size_t> fused_concat_head_ops;
    if (opts.opt_concat_fuse) {
        for (size_t c_idx = 0; c_idx < ops.size(); ++c_idx) {
            const auto& cop = ops[c_idx];
            if (cop.kind != "Concat" || output_set.count(cop.out_name)) continue;
            auto cit = op_consumers.find(cop.out_name);
            if (cit == op_consumers.end() || cit->second.empty()) continue;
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
                for (size_t u : cit->second) fused_concat_head_ops.insert(u);
            }
        }
    }

    CompactPlan compact_plan;
    if (opts.compact_heads) {
        for (const auto& key:outputs)
            require_compact(op_consumers[key].empty(), "Compact outputs must be terminal");
        compact_plan=plan_compact(outputs,tensors);
        if (opts.nms_threshold) compact_plan.confidence = *opts.nms_threshold;
        if (compact_plan.capacity>isa::COMPACT_LIMIT) {
            emit_progress(on_event,"compact_dense_fallback",50,"Compact capacity exceeds 24 bits; keeping dense outputs");
            compact_plan={};
        }
    }
    const bool interleaved = !compact_plan.heads.empty() && compact_plan.heads[0].names.size()>1;
    const QuantFusionPlan qf_base = qf_plan;

    struct CandidateEval {
        std::string name;
        bool onchip_chain = false;
        LutPrefetchMode prefetch_mode = LutPrefetchMode::Off;
        std::unique_ptr<ProgramBuilder> pb;
        JsonValue sched_summary;
        JsonValue in_meta;
        JsonValue out_metas;
        uint64_t intermediate_saved_bytes = 0;
    };

    auto run_candidate = [&](const std::string& cand_name,
                             bool cand_onchip_chain,
                             LutPrefetchMode cand_pf,
                             const EventCallback& cand_cb) -> CandidateEval {
        auto pb_ptr = std::make_unique<ProgramBuilder>(
            opts.dual_bank, required_staging_slots(cand_pf), cand_pf);
        ProgramBuilder& pb = *pb_ptr;

        // Reset per-candidate tensor DDR addresses & K-aware single_chunk eligibility
        for (auto& kv : tensors) kv.second->addr = -1;
        source.addr = static_cast<int64_t>(pb.alloc_act_ddr(nbytes(inp)));

        uint64_t out_total = 0;
        for (const auto& name : outputs) out_total += nbytes(name);
        const uint64_t output_base = pb.alloc_act_ddr(std::max(out_total, compact_plan.capacity));
        uint64_t out_start = output_base;
        bool fused_output = false;
        std::map<std::string, int64_t> out_addresses;
        const auto& allocation_order = interleaved ? compact_plan.heads[0].names : outputs;
        for (const auto& name : allocation_order) {
            out_addresses[name] = static_cast<int64_t>(out_start);
            out_start += nbytes(name);
        }
        auto alloc_ddr = [&](const std::string& name) -> int64_t {
            auto it = out_addresses.find(name);
            if (it != out_addresses.end()) return it->second;
            return static_cast<int64_t>(pb.alloc_act_ddr(nbytes(name)));
        };

        int ping_usable = pb.wgt_half_usable(0);
        for (auto& op : ops) {
            if (op.kind == "Conv") {
                op.conv.single_chunk = (!op.conv.wgt_packed.empty() &&
                                        op.conv.total_wgt_bytes <= (ping_usable - 1024));
            }
        }

        qf_plan = qf_base;

    OnChipMemoryPlan onchip_plan;
    onchip_plan.enabled = cand_onchip_chain;
    std::map<size_t, ConcatChainPlan> concat_chain_plans;
    std::set<size_t> reserved_inline_ops;

    for (size_t c_idx = 0; c_idx < ops.size(); ++c_idx) {
        const auto& cop = ops[c_idx];
        if (cop.kind != "Concat") continue;

        ConcatChainPlan cplan;
        cplan.concat_op_idx = c_idx;
        cplan.concat_out_name = cop.out_name;
        cplan.sy_lcm = 1;

        // Check whether this Concat will become FusedConcatHeads and compute its head WGT budget
        int head_wgt_bytes = 0;
        bool head_wgt_ok = opts.opt_wgt_cache;
        if (opts.opt_concat_fuse && !output_set.count(cop.out_name)) {
            auto cit = op_consumers.find(cop.out_name);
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
                if (all_1x1 && head_wgt_ok) {
                    for (size_t u : cit->second) {
                        if (!ops[u].conv.single_chunk) { head_wgt_ok = false; break; }
                        head_wgt_bytes += align32(static_cast<int>(ops[u].conv.wgt_packed.size()));
                    }
                }
            }
        }
        int inline_wgt_bytes = 0;
        int c_sram_row = cop.out_tensor.sram_row();

        for (const auto& b_name : cop.inputs) {
            const DetTensor* bt = tensors.at(b_name);
            ConcatBranchPlan bp;
            bp.kind = ConcatBranchSource::DirectDdr;
            bp.branch_tensor_name = b_name;
            bp.ddr_source_name = b_name;
            bp.emitted_scale = qf_plan.get_emitted_scale(b_name, bt->scale);

            if (cand_onchip_chain && !output_set.count(b_name)) {
                auto cit = op_consumers.find(b_name);
                auto pit = producer_op_idx.find(b_name);
                if (cit != op_consumers.end() && cit->second.size() == 1 && cit->second[0] == c_idx &&
                    pit != producer_op_idx.end() && !reserved_inline_ops.count(pit->second)) {
                    size_t p_idx = pit->second;
                    const auto& pop = ops[p_idx];

                    // Pattern 2: InlineResize directly into Concat via OP_G_RESIZE_NEAREST dst_cb_off
                    if (pop.kind == "Resize" && pop.sy >= 1 && pop.sx >= 1 &&
                        (cop.out_tensor.data.h % pop.sy == 0) &&
                        (cop.out_tensor.data.w % pop.sx == 0) &&
                        (bt->data.c % 16 == 0)) {
                        const DetTensor* src_t = tensors.at(pop.in0);
                        int new_lcm = lcm_int(cplan.sy_lcm, pop.sy);
                        if (new_lcm * c_sram_row + (new_lcm / pop.sy) * src_t->sram_row() <= ACT_BANK_SIZE) {
                            bp.kind = ConcatBranchSource::InlineResize;
                            bp.ddr_source_name = pop.in0;
                            bp.producer_op_idx = p_idx;
                            bp.resize_sy = pop.sy;
                            bp.resize_sx = pop.sx;
                            auto roit = qf_plan.resize_overrides.find(static_cast<int>(p_idx));
                            if (roit != qf_plan.resize_overrides.end() && roit->second.apply_pre_lut) {
                                bp.resize_apply_pre_lut = true;
                                bp.resize_pre_lut = roit->second.lut;
                                bp.emitted_scale = roit->second.emitted_scale;
                            } else {
                                bp.emitted_scale = qf_plan.get_emitted_scale(pop.in0, src_t->scale);
                            }
                            uint64_t saved = static_cast<uint64_t>(bt->total_bytes());
                            bp.bytes_wr_saved = saved;
                            bp.bytes_rd_saved = saved;
                            cplan.sy_lcm = new_lcm;
                            cplan.inline_resize_op_idxs.push_back(p_idx);
                            cplan.bytes_wr_saved += saved;
                            cplan.bytes_rd_saved += saved;
                            reserved_inline_ops.insert(p_idx);
                            onchip_plan.record_bypass("inline_resize_concat", b_name,
                                                      static_cast<int>(p_idx), static_cast<int>(c_idx),
                                                      saved, saved);
                        }
                    } else if (pop.kind == "Conv" && !fused_concat_head_ops.count(p_idx) &&
                               pop.conv.block == 1 &&
                               pop.conv.kh == 1 && pop.conv.kw == 1 &&
                               pop.conv.sh == 1 && pop.conv.sw == 1 &&
                               pop.conv.pads == std::array<int, 4>{0, 0, 0, 0} &&
                               pop.conv.single_chunk &&
                               (pop.conv.conv_co % 16 == 0) &&
                               bp.emitted_scale == cop.out_tensor.scale) {
                        // Pattern 3: Inline single-chunk 1x1 Conv directly into cat via dst_c_blks!
                        // Ensure we don't break an existing multi-layer ConvChain (only inline when
                        // Conv's input is NOT a single-consumer Conv that would strip-fuse with it).
                        bool breaks_conv_chain = false;
                        auto in_pit = producer_op_idx.find(pop.conv.in_name);
                        auto in_cit = op_consumers.find(pop.conv.in_name);
                        if (opts.opt_strip_fuse && in_pit != producer_op_idx.end() &&
                            ops[in_pit->second].kind == "Conv" &&
                            in_cit != op_consumers.end() && in_cit->second.size() == 1 &&
                            !output_set.count(pop.conv.in_name)) {
                            breaks_conv_chain = true;
                        }
                        const DetTensor* src_t = tensors.at(pop.conv.in_name);
                        int w_sz = align32(static_cast<int>(pop.conv.wgt_packed.size()));
                        bool wgt_fits = (!opts.opt_wgt_cache) ||
                                        (head_wgt_ok && head_wgt_bytes + inline_wgt_bytes + w_sz <= pb.wgt_half_usable(0));
                        bool sram_fits = (cplan.sy_lcm * (c_sram_row + src_t->sram_row()) <= ACT_BANK_SIZE);
                        if (!breaks_conv_chain && wgt_fits && sram_fits) {
                            bp.kind = ConcatBranchSource::InlineConv1x1;
                            bp.ddr_source_name = pop.conv.in_name;
                            bp.producer_op_idx = p_idx;
                            uint64_t saved = static_cast<uint64_t>(bt->total_bytes());
                            bp.bytes_wr_saved = saved;
                            bp.bytes_rd_saved = saved;
                            inline_wgt_bytes += w_sz;
                            cplan.inline_conv_op_idxs.push_back(p_idx);
                            cplan.bytes_wr_saved += saved;
                            cplan.bytes_rd_saved += saved;
                            reserved_inline_ops.insert(p_idx);
                            onchip_plan.record_bypass("inline_conv1x1_concat", b_name,
                                                      pop.conv.idx, static_cast<int>(c_idx),
                                                      saved, saved);
                        }
                    }
                }
            }
            cplan.branches.push_back(std::move(bp));
        }
        concat_chain_plans[c_idx] = std::move(cplan);
    }

    // Pass 3: Execution groups
    struct ExecGroup {
        std::string gtype;  // FusedConcatHeads, ConvChain, Concat, MaxPool, Add, Resize, Split
        size_t op_idx = 0;
        std::vector<size_t> chain_idxs;
        std::vector<size_t> head_idxs;
        bool has_tail_add = false;
        size_t tail_add_op_idx = 0;
        std::string tail_add_skip_name;
    };
    std::vector<ExecGroup> exec_groups;
    std::set<size_t> consumed_ops = reserved_inline_ops;

    for (size_t idx = 0; idx < ops.size(); ++idx) {
        if (consumed_ops.count(idx)) continue;
        auto& op = ops[idx];
        if (opts.opt_concat_fuse && op.kind == "Concat" && !output_set.count(op.out_name)) {
            auto cit = op_consumers.find(op.out_name);
            if (cit != op_consumers.end() && !cit->second.empty()) {
                bool all_1x1 = true;
                for (size_t u : cit->second) {
                    const auto& uop = ops[u];
                    if (consumed_ops.count(u) ||
                        !(uop.kind == "Conv" && uop.conv.block == 1 &&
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
                        if (!ok_w || tot_wb > pb.wgt_half_usable(0)) break;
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
            // Pattern 1 (M4): Fuse single-consumer TailAdd onto the end of ConvChain (eliminates Conv ST + Add LD!)
            if (cand_onchip_chain && ops[last_idx].conv.block == 1 &&
                !output_set.count(ops[last_idx].conv.out_name)) {
                auto cit = op_consumers.find(ops[last_idx].conv.out_name);
                if (cit != op_consumers.end() && cit->second.size() == 1) {
                    size_t add_idx = cit->second[0];
                    if (!consumed_ops.count(add_idx) && ops[add_idx].kind == "Add") {
                        const auto& add_op = ops[add_idx];
                        bool conv_is_in0 = (add_op.in0 == ops[last_idx].conv.out_name);
                        std::string skip_name = conv_is_in0 ? add_op.in1 : add_op.in0;
                        // Ensure skip tensor is already materialized in DDR strictly before this chain starts
                        bool skip_ready = (skip_name == inp);
                        if (!skip_ready && producer_op_idx.count(skip_name)) {
                            size_t sp_idx = producer_op_idx.at(skip_name);
                            if (sp_idx < g.chain_idxs.front() && !reserved_inline_ops.count(sp_idx)) {
                                skip_ready = true;
                            }
                        }
                        if (skip_ready) {
                            std::vector<const ConvSpec*> cand;
                            for (size_t ci : g.chain_idxs) cand.push_back(&ops[ci].conv);
                            auto pa = plan_chain_strips(cand, ACT_BANK_SIZE, false, false, true);
                            auto pb_pl = opts.dual_bank ? plan_chain_strips(cand, ACT_BANK_SIZE, true, false, true) : PlanResult{};
                            if (pa.valid || pb_pl.valid) {
                                g.has_tail_add = true;
                                g.tail_add_op_idx = add_idx;
                                g.tail_add_skip_name = skip_name;
                                consumed_ops.insert(add_idx);
                                ops[add_idx].out_tensor.addr = alloc_ddr(add_op.out_name);
                                uint64_t saved = static_cast<uint64_t>(ops[last_idx].conv.out_tensor.total_bytes());
                                onchip_plan.record_bypass("tail_add", ops[last_idx].conv.out_name,
                                                          ops[last_idx].conv.idx, static_cast<int>(add_idx),
                                                          saved, saved);
                            }
                        }
                    }
                }
            }
            if (!g.has_tail_add) {
                ops[last_idx].conv.out_tensor.addr = alloc_ddr(ops[last_idx].conv.out_name);
            }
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
        std::vector<size_t> list;
        if (grp.gtype == "ConvChain") {
            list = grp.chain_idxs;
        } else if (grp.gtype == "FusedConcatHeads") {
            list = grp.head_idxs;
            auto it = concat_chain_plans.find(grp.op_idx);
            if (it != concat_chain_plans.end()) {
                for (size_t ci : it->second.inline_conv_op_idxs) list.push_back(ci);
            }
        } else if (grp.gtype == "Concat") {
            auto it = concat_chain_plans.find(grp.op_idx);
            if (it != concat_chain_plans.end()) {
                list = it->second.inline_conv_op_idxs;
            }
        }
        if (list.empty()) return items;
        int tot = 0;
        for (size_t i : list) {
            const auto& sp = ops[i].conv;
            if (!sp.single_chunk) return {};
            tot += align32(static_cast<int>(sp.wgt_packed.size()));
        }
        if (tot > pb.wgt_half_usable(0)) return {};
        for (size_t i : list) {
            const auto& sp = ops[i].conv;
            items.push_back({"L" + std::to_string(sp.idx), sp.wgt_packed, sp.wgt_only_bytes, sp.wgt_nb});
        }
        return items;
    };

    // Pass 4: Emit instructions
    emit_progress(cand_cb, "schedule", 68, "log.stage.schedule");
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

            TailAddRuntime ta_rt;
            const TailAddRuntime* ta_ptr = nullptr;
            if (grp.has_tail_add) {
                const auto& add_op = ops[grp.tail_add_op_idx];
                auto& asp = qf_plan.add_specs.at(static_cast<int>(grp.tail_add_op_idx));
                bool conv_is_in0 = (add_op.in0 == chain.back()->out_name);
                ta_rt.skip_tensor = tensors.at(grp.tail_add_skip_name);
                ta_rt.out_tensor = &add_op.out_tensor;
                ta_rt.add_spec = &asp;
                ta_rt.emitted_scale_conv = conv_is_in0 ? asp.emitted_scale_a : asp.emitted_scale_b;
                ta_rt.emitted_scale_skip = conv_is_in0 ? asp.emitted_scale_b : asp.emitted_scale_a;
                ta_rt.opt_quant_fusion = opts.opt_quant_fusion;
                ta_ptr = &ta_rt;
            }

            auto plan_a = plan_chain_strips(chain, ACT_BANK_SIZE, false, false, grp.has_tail_add);
            auto plan_b = opts.dual_bank ? plan_chain_strips(chain, ACT_BANK_SIZE, true, false, grp.has_tail_add) : PlanResult{};
            if (plan_a.valid && chain.size() > 1 && plan_a.halo_overhead > opts.max_halo_overhead && plan_b.valid) {
                plan_a.valid = false;
            }
            bool use_mode_b = false;
            if (opts.dual_bank) {
                if (!plan_a.valid && plan_b.valid) use_mode_b = true;
                else if (plan_a.valid && plan_b.valid) {
                    bool ta_lut = (ta_ptr != nullptr && ta_ptr->add_spec->use_post_lut);
                    double ca = estimate_chain_cycles(chain, plan_a.strips, true, false, grp.has_tail_add, ta_lut);
                    double cb = estimate_chain_cycles(chain, plan_b.strips, true, true, grp.has_tail_add, ta_lut);
                    use_mode_b = (cb < ca);
                }
            }

            PlanResult stem;
            if (!grp.has_tail_add && opts.dual_bank && opts.opt_wgt_cache && !w_items.empty() &&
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
                emit_chain_mode_b(pb, chain, x_in, plan_b.strips, w_ptr, need_tail, opts.opt_wgt_cache, nxt_ptr, ta_ptr);
                sched_mode = grp.has_tail_add ? "ModeB_CrossBank_TailAdd" : "ModeB_CrossBank_TDP";
                r_step = plan_b.r_step; n_strips = static_cast<int>(plan_b.strips.size()); halo_ov = plan_b.halo_overhead;
            } else {
                if (!plan_a.valid) {
                    throw CompilerError("ANF_E_ACT_OVERFLOW", "Cannot fit chain ending at " + chain.back()->out_name);
                }
                emit_chain_single_or_mode_a(pb, chain, x_in, plan_a.strips, w_ptr, need_tail,
                                            opts.dual_bank, opts.opt_wgt_cache, nxt_ptr, ta_ptr);
                if (grp.has_tail_add) {
                    sched_mode = (opts.dual_bank && plan_a.strips.size() > 1) ? "ModeA_PingPong_TailAdd" : "SingleBank_TailAdd";
                } else {
                    sched_mode = (opts.dual_bank && plan_a.strips.size() > 1) ? "ModeA_PingPong" : "SingleBank";
                }
                r_step = plan_a.r_step; n_strips = static_cast<int>(plan_a.strips.size()); halo_ov = plan_a.halo_overhead;
            }

            JsonValue entry = JsonValue::object();
            entry.set("type", grp.has_tail_add ? "ConvChain_TailAdd" : "ConvChain");
            JsonValue lay = JsonValue::array();
            for (const auto* s : chain) lay.push_back(s->idx);
            entry.set("layers", lay);
            entry.set("out", grp.has_tail_add ? ops[grp.tail_add_op_idx].out_name : chain.back()->out_name);
            entry.set("mode", sched_mode);
            entry.set("strips", n_strips);
            entry.set("r_step", r_step);
            entry.set("halo_overhead", rint_even(halo_ov * 10000.0) / 10000.0);
            sched_summary.push_back(entry);
        } else if (grp.gtype == "FusedConcatHeads") {
            const auto& op = ops[grp.op_idx];
            const auto& cplan = concat_chain_plans.at(grp.op_idx);
            std::vector<const ConvSpec*> heads;
            for (size_t hi : grp.head_idxs) heads.push_back(&ops[hi].conv);
            int pitch = -1;
            if (interleaved && std::any_of(heads.begin(),heads.end(),[&](auto* h){return output_set.count(h->out_name);})) {
                const auto& head=compact_plan.heads.front();
                require_compact(heads.size()==head.names.size(), "Expected all terminal heads in one fused group");
                std::vector<const ConvSpec*> ordered;
                for (const auto& k:head.names) {
                    auto it=std::find_if(heads.begin(),heads.end(),[&](auto* h){return h->out_name==k;});
                    require_compact(it!=heads.end(),"Missing fused branch "+k);
                    ordered.push_back(*it);
                }
                heads=ordered;
                pitch=head.blocks;
                fused_output=true;
            }
            int step = emit_fused_concat_heads(pb, ops, tensors, cplan, op.out_tensor, heads,
                                               opts.dual_bank, opts.opt_wgt_cache, opts.opt_quant_fusion, nxt_ptr, pitch);
            JsonValue entry = JsonValue::object();
            entry.set("type", "FusedConcatHeads");
            JsonValue hnames = JsonValue::array();
            for (const auto* s : heads) hnames.push_back(s->out_name);
            entry.set("out", hnames);
            entry.set("mode", step ? "TwoPhase" : (opts.dual_bank ? "DualBank" : "SingleBank"));
            entry.set("r_step", step);
            entry.set("inline_resizes", cplan.inline_resize_op_idxs.size());
            entry.set("inline_convs", cplan.inline_conv_op_idxs.size());
            sched_summary.push_back(entry);
        } else if (grp.gtype == "Concat") {
            const auto& op = ops[grp.op_idx];
            const auto& cplan = concat_chain_plans.at(grp.op_idx);
            const auto& out_t = op.out_tensor;
            int ch = out_t.data.h, cw = out_t.data.w, cc = out_t.data.c;
            bool need_tail = clean_tail[op.out_name];
            int sy_lcm = std::max(1, cplan.sy_lcm);

            auto w_items = group_wgt_items(grp);
            bool has_inline_wgt = opts.opt_wgt_cache && !w_items.empty();
            std::map<std::string, CachedWeightLoc> wgt_map;

            int rows_step = 0;
            for (int cand = (ch / sy_lcm) * sy_lcm; cand >= sy_lcm; cand -= sy_lcm) {
                int max_b = 0;
                for (const auto& b : cplan.branches) {
                    const DetTensor* src_t = tensors.at(b.ddr_source_name);
                    int sb = (b.kind == ConcatBranchSource::InlineResize)
                                 ? ((cand / b.resize_sy) * src_t->sram_row())
                                 : (cand * src_t->sram_row());
                    max_b = std::max(max_b, sb);
                }
                if (cand * out_t.sram_row() + max_b <= ACT_BANK_SIZE) {
                    rows_step = cand;
                    break;
                }
            }
            if (rows_step < 1) throw CompilerError("ANF_E_ACT_OVERFLOW", "Cannot fit Concat strip into ACT URAM");

            int c_strip = 0;
            for (int first = 0; first < ch; first += rows_step, ++c_strip) {
                pb.current_layer_idx = static_cast<int>(grp.op_idx);
                pb.current_strip_idx = c_strip;
                int rows = std::min(rows_step, ch - first);
                if (has_inline_wgt) {
                    wgt_map = pb.stage_weight_bundle(w_items).second;
                }
                int cb_off = 0;
                int out_sram_sz = rows * out_t.sram_row();
                if (need_tail) pb.clear_tail(ACT_BANK0_BASE, rows, cw, cc);
                for (const auto& b : cplan.branches) {
                    const DetTensor* src_t = tensors.at(b.ddr_source_name);
                    int out_c = tensors.at(b.branch_tensor_name)->data.c;
                    if (b.kind == ConcatBranchSource::DirectDdr) {
                        pb.load_act(src_t->addr + static_cast<int64_t>(first) * src_t->row(),
                                    ACT_BANK0_BASE + out_sram_sz, rows, cw, out_c);
                        emit_rescale(pb, b.emitted_scale, ACT_BANK0_BASE + out_sram_sz, rows, cw, out_c,
                                     out_t.scale, opts.opt_quant_fusion);
                        pb.emit_repack(isa::OP_G_CONCAT, ACT_BANK0_BASE + out_sram_sz, ACT_BANK0_BASE,
                                       rows, cw, out_c, -1, cc, 0, cb_off);
                    } else if (b.kind == ConcatBranchSource::InlineResize) {
                        int in_first = first / b.resize_sy;
                        int in_rows = rows / b.resize_sy;
                        pb.current_layer_idx = static_cast<int>(b.producer_op_idx);
                        pb.load_act(src_t->addr + static_cast<int64_t>(in_first) * src_t->row(),
                                    ACT_BANK0_BASE + out_sram_sz, in_rows, src_t->data.w, src_t->data.c);
                        if (b.resize_apply_pre_lut) {
                            LutId lid = pb.register_lut(b.resize_pre_lut);
                            pb.emit_vector(isa::OP_G_ACT_LUT, ACT_BANK0_BASE + out_sram_sz,
                                           ACT_BANK0_BASE + out_sram_sz, in_rows, src_t->data.w, src_t->data.c,
                                           -1, false, 0, false, false, lid);
                        } else if (b.emitted_scale != out_t.scale) {
                            emit_rescale(pb, b.emitted_scale, ACT_BANK0_BASE + out_sram_sz,
                                         in_rows, src_t->data.w, src_t->data.c, out_t.scale, opts.opt_quant_fusion);
                        }
                        pb.emit_repack(isa::OP_G_RESIZE_NEAREST, ACT_BANK0_BASE + out_sram_sz, ACT_BANK0_BASE,
                                       in_rows, src_t->data.w, src_t->data.c,
                                       -1, cc, 0, cb_off, b.resize_sy, b.resize_sx);
                    } else {
                        const auto& isp = ops[b.producer_op_idx].conv;
                        pb.current_layer_idx = isp.idx;
                        LutId lid = isp.use_lut ? pb.register_lut(isp.lut) : kNoLut;
                        pb.load_act(src_t->addr + static_cast<int64_t>(first) * src_t->row(),
                                    ACT_BANK0_BASE + out_sram_sz, rows, src_t->data.w, src_t->data.c);
                        if (has_inline_wgt) {
                            auto loc = wgt_map.at("L" + std::to_string(isp.idx));
                            pb.emit_conv_resident(ACT_BANK0_BASE + out_sram_sz, rows, src_t->data.w, src_t->data.c,
                                                  ACT_BANK0_BASE + 64 * cb_off, rows, isp.conv_w, isp.conv_co,
                                                  loc.w_sram, loc.b_sram, loc.nb, 1, 1, 1, 1, 0, 0,
                                                  isp.shift, isp.relu, isp.use_lut, cc / 16, lid);
                        } else {
                            pb.emit_conv_chunked(ACT_BANK0_BASE + out_sram_sz, rows, src_t->data.w, src_t->data.c,
                                                 ACT_BANK0_BASE + 64 * cb_off, rows, isp.conv_w, isp.conv_co,
                                                 isp.qw, nullptr, 1, 1, 1, 1, 0, 0, 1, isp.shift,
                                                 true, isp.relu, cc / 16, -1, &isp.bias, &isp.scales, isp.use_lut, lid);
                        }
                    }
                    cb_off += out_c / 16;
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
            int a_strip = 0;
            for (int first = 0; first < ih; first += rows_step, ++a_strip) {
                pb.current_layer_idx = grp.op_idx;
                pb.current_strip_idx = a_strip;
                int rows = std::min(rows_step, ih - first);
                int in_span = rows * t_in.sram_row();
                pb.load_act(t_in.addr + static_cast<int64_t>(first) * t_in.row(), ACT_BANK0_BASE, rows, iw, ic);
                int dst = ACT_BANK0_BASE + in_span;
                if (is_add) {
                    auto& asp = qf_plan.add_specs.at(static_cast<int>(grp.op_idx));
                    pb.load_act(t_y->addr + static_cast<int64_t>(first) * t_y->row(),
                                ACT_BANK0_BASE + in_span, rows, iw, ic);
                    emit_rescale(pb, asp.emitted_scale_a, ACT_BANK0_BASE, rows, iw, ic,
                                 asp.compute_scale, opts.opt_quant_fusion);
                    emit_rescale(pb, asp.emitted_scale_b, ACT_BANK0_BASE + in_span, rows, iw, ic,
                                 asp.compute_scale, opts.opt_quant_fusion);
                    dst = ACT_BANK0_BASE + 2 * in_span;
                    LutId post_lid = asp.use_post_lut ? pb.register_lut(asp.post_lut) : kNoLut;
                    if (asp.use_post_lut) asp.post_lut_id = post_lid;
                    pb.emit_vector(isa::OP_G_EW_ADD, ACT_BANK0_BASE, dst, rows, iw, ic,
                                   ACT_BANK0_BASE + in_span, false, 0,
                                   asp.has_relu, asp.use_post_lut, post_lid);
                } else {
                    auto rit = qf_plan.resize_overrides.find(static_cast<int>(grp.op_idx));
                    if (rit != qf_plan.resize_overrides.end() && rit->second.apply_pre_lut) {
                        LutId pre_lid = pb.register_lut(rit->second.lut);
                        pb.emit_vector(isa::OP_G_ACT_LUT, ACT_BANK0_BASE, ACT_BANK0_BASE, rows, iw, ic,
                                       -1, false, 0, false, false, pre_lid);
                    }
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

        // Populate M2 + M4 schedule_report fields after post_lut_id registration completes
        pb.rescale_words_removed = qf_plan.rescale_words_removed;
        pb.intermediate_rd_saved_bytes = onchip_plan.intermediate_rd_saved_bytes;
        pb.intermediate_wr_saved_bytes = onchip_plan.intermediate_wr_saved_bytes;
        pb.add_scales_report = qf_plan.add_scales_to_json();
        pb.quant_fusion_report = qf_plan.fusion_summary_to_json();
        pb.onchip_chain_report = onchip_plan.to_json();
        pb.ddr_bypass_report = qf_plan.ddr_bypass_to_json();
        pb.ddr_bypass_total_roundtrip_bytes = qf_plan.ddr_bypass_total_roundtrip_bytes;

        // Finalize, verify, and run full 4-queue RTL-calibrated cycle simulation in memory
        if (compact_plan.capacity) {
            require_compact(!interleaved || fused_output,"Enable fused Concat heads for separate compact branches");
            lower_compact(pb,compact_plan,tensors,output_base,interleaved);
        }
        (void)pb.finalize_in_memory(32);

        JsonValue cand_out_metas = JsonValue::array();
        for (const auto& k : outputs) {
            cand_out_metas.push_back(tensors.at(k)->meta(k));
        }

        CandidateEval ev;
        ev.name = cand_name;
        ev.onchip_chain = cand_onchip_chain;
        ev.prefetch_mode = cand_pf;
        ev.pb = std::move(pb_ptr);
        ev.sched_summary = std::move(sched_summary);
        ev.in_meta = source.meta(inp);
        ev.out_metas = std::move(cand_out_metas);
        ev.intermediate_saved_bytes = onchip_plan.intermediate_rd_saved_bytes +
                                      onchip_plan.intermediate_wr_saved_bytes;
        return ev;
    };

    // Prepare frozen golden and sample buffers once (invariant across all schedule candidates)
    std::vector<int8_t> gold;
    std::vector<NpzEntry> head_entries;
    for (const auto& k : outputs) {
        const auto& t = *tensors.at(k);
        auto phys = pad_nhwc_c16(t.data, t.pad_value);
        gold.insert(gold.end(), phys.begin(), phys.end());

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

    CandidateEval winner;
    JsonValue joint_search_j = JsonValue::object();
    JsonValue lut_auto_j = JsonValue::object();

    if (opts.opt_lut_prefetch != "auto") {
        auto mode = parse_lut_prefetch_mode(opts.opt_lut_prefetch);
        std::string cname = std::string(opts.opt_onchip_chain ? "onchip_" : "baseline_") +
                            lut_prefetch_mode_name(mode);
        winner = run_candidate(cname, opts.opt_onchip_chain, mode, on_event);
    } else {
        // M3/M4 Joint Candidate Search in memory (single ONNX parse & quantization pass):
        // Evaluates validated (onchip_chain x lut_prefetch) candidates with full 4-queue DAE
        // simulation, preserving simplicity hysteresis (>=0.2% ROI gate for extra prefetch)
        // and strict non-regression vs baseline (B2/B3a/B3b).
        auto search_t0 = std::chrono::steady_clock::now();
        const std::array<LutPrefetchMode, 3> pf_modes = {
            LutPrefetchMode::Off, LutPrefetchMode::K1Early, LutPrefetchMode::K2PingPong
        };
        std::vector<bool> chain_opts;
        chain_opts.push_back(false);
        if (opts.opt_onchip_chain) chain_opts.push_back(true);

        std::vector<CandidateEval> evals;
        evals.reserve(chain_opts.size() * pf_modes.size());
        for (size_t ci = 0; ci < chain_opts.size(); ++ci) {
            for (size_t pi = 0; pi < pf_modes.size(); ++pi) {
                std::string cname = std::string(chain_opts[ci] ? "onchip_" : "baseline_") +
                                    lut_prefetch_mode_name(pf_modes[pi]);
                evals.push_back(run_candidate(cname, chain_opts[ci], pf_modes[pi],
                                              (ci == 0 && pi == 0) ? on_event : nullptr));
            }
        }

        // Stage 1: Within each onchip_chain group, apply >=0.2% ROI gate (off -> k1 -> k2)
        auto pick_group_best = [&](size_t base_idx) -> size_t {
            size_t b = base_idx;
            for (size_t k = 1; k < 3; ++k) {
                uint64_t cur_ov = evals[base_idx + k].pb->finalized.sim.overlap_cycles;
                uint64_t best_ov = evals[b].pb->finalized.sim.overlap_cycles;
                if (cur_ov * 1000ULL < best_ov * 998ULL) {
                    b = base_idx + k;
                }
            }
            return b;
        };

        size_t best_idx = pick_group_best(0);
        if (chain_opts.size() == 2) {
            size_t best_chain = pick_group_best(3);
            const auto& f_base = evals[best_idx].pb->finalized;
            const auto& f_chain = evals[best_chain].pb->finalized;
            bool chain_wins = false;
            if (f_chain.sim.overlap_cycles < f_base.sim.overlap_cycles) {
                chain_wins = true;
            } else if (f_chain.sim.overlap_cycles == f_base.sim.overlap_cycles) {
                if (f_chain.ddr_total_bytes < f_base.ddr_total_bytes) {
                    chain_wins = true;
                } else if (f_chain.ddr_total_bytes == f_base.ddr_total_bytes &&
                           f_chain.num_instructions < f_base.num_instructions) {
                    chain_wins = true;
                }
            }
            if (chain_wins) best_idx = best_chain;
        }

        double search_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - search_t0).count();

        JsonValue cand_arr = JsonValue::array();
        JsonValue pf_arr = JsonValue::array();
        size_t win_group_base = (evals[best_idx].onchip_chain && chain_opts.size() == 2) ? 3 : 0;
        for (size_t i = 0; i < evals.size(); ++i) {
            const auto& ev = evals[i];
            const auto& fin = ev.pb->finalized;
            double ov_ms = static_cast<double>(fin.sim.overlap_cycles) / (opts.freq_mhz * 1000.0);
            JsonValue cj = JsonValue::object();
            cj.set("name", ev.name);
            cj.set("onchip_chain", ev.onchip_chain);
            cj.set("lut_prefetch", lut_prefetch_mode_name(ev.prefetch_mode));
            cj.set("overlap_cycles", fin.sim.overlap_cycles);
            cj.set("overlap_ms", ov_ms);
            cj.set("serial_cycles", fin.sim.serial_cycles);
            cj.set("dma_exposed_cycles", fin.sim.dma_exposed_cycles);
            cj.set("ddr_total_bytes", fin.ddr_total_bytes);
            cj.set("num_instructions", fin.num_instructions);
            cj.set("wgt_chunks", ev.pb->wgt_chunks_emitted);
            cj.set("lut_loads", ev.pb->last_lut_report.lut_loads);
            cj.set("lut_wait_cycles_est", fin.sim.lut_wait_cycles_est);
            cj.set("lut_wait_fallback_count", fin.sim.lut_wait_fallback_count);
            cj.set("intermediate_saved_bytes", ev.intermediate_saved_bytes);
            cand_arr.push_back(cj);
            if (i >= win_group_base && i < win_group_base + 3) {
                JsonValue pj = JsonValue::object();
                pj.set("mode", lut_prefetch_mode_name(ev.prefetch_mode));
                pj.set("overlap_cycles", fin.sim.overlap_cycles);
                pj.set("overlap_ms", ov_ms);
                pj.set("wgt_chunks", ev.pb->wgt_chunks_emitted);
                pj.set("lut_wait_cycles_est", fin.sim.lut_wait_cycles_est);
                pj.set("lut_wait_fallback_count", fin.sim.lut_wait_fallback_count);
                pf_arr.push_back(std::move(pj));
            }
        }

        joint_search_j.set("enabled", true);
        joint_search_j.set("candidates_evaluated", evals.size());
        joint_search_j.set("search_time_ms", search_ms);
        joint_search_j.set("selected", evals[best_idx].name);
        joint_search_j.set("selected_onchip_chain", evals[best_idx].onchip_chain);
        joint_search_j.set("selected_lut_prefetch", lut_prefetch_mode_name(evals[best_idx].prefetch_mode));
        joint_search_j.set("candidates", std::move(cand_arr));

        lut_auto_j.set("selected", lut_prefetch_mode_name(evals[best_idx].prefetch_mode));
        lut_auto_j.set("candidates", std::move(pf_arr));

        winner = std::move(evals[best_idx]);
        winner.pb->joint_search_report = joint_search_j;
    }

    emit_progress(on_event, "emit", 86, "log.stage.emit");
    JsonValue opts_j = JsonValue::object();
    opts_j.set("dual_bank", opts.dual_bank);
    opts_j.set("opt_clear_tail", opts.opt_clear_tail);
    opts_j.set("opt_concat_fuse", opts.opt_concat_fuse);
    opts_j.set("opt_strip_fuse", opts.opt_strip_fuse);
    opts_j.set("opt_wgt_cache", opts.opt_wgt_cache);
    opts_j.set("opt_quant_fusion", opts.opt_quant_fusion);
    opts_j.set("opt_onchip_chain", winner.onchip_chain);
    opts_j.set("opt_lut_prefetch", lut_prefetch_mode_name(winner.prefetch_mode));
    opts_j.set("max_halo_overhead", opts.max_halo_overhead);

    JsonValue extra = JsonValue::object();
    extra.set("calibration", cal_mode);
    extra.set("golden_layout", "outputs_in_manifest_order_nhwc16");
    extra.set("compile_opts", opts_j);
    extra.set("schedule", winner.sched_summary);
    if (!joint_search_j.as_object().empty()) {
        extra.set("joint_search", joint_search_j);
    }
    if (!lut_auto_j.as_object().empty()) {
        extra.set("lut_prefetch_auto", lut_auto_j);
    }

    if (compact_plan.capacity)
        compact_bundle(compact_plan,tensors,*winner.pb,winner.out_metas,extra,gold);
    if (opts.compact_heads && !compact_plan.capacity)
        extra.set("compact_fallback","capacity exceeds 24-bit limit");
    auto manifest = winner.pb->save_bundle(
        opts.out_dir, winner.in_meta, winner.out_metas,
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
    if (opts.nms_threshold) {
        require_compact(opts.compact_heads, "--nms-threshold requires --compact-heads");
        require_compact(*opts.nms_threshold > 0 && *opts.nms_threshold < 1, "Expected 0 < --nms-threshold < 1");
    }
    std::string pipe = opts.pipeline;
    if (pipe == "auto" || pipe.empty()) {
        auto m = onnx::load_onnx(opts.onnx_path);
        pipe = detect_pipeline(m);
    }
    if (pipe == "classification" || pipe == "resnet18") {
        require_compact(!opts.compact_heads,"--compact-heads requires a detection graph");
        return compile_resnet18(opts, on_event);
    }
    return compile_detection(opts, on_event);
}

}  // namespace anf
