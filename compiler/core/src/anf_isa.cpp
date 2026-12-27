#include "anf/anf_isa.hpp"
#include "anf/diagnostics.hpp"

#include <algorithm>
#include <array>
#include <sstream>

namespace anf::isa {

namespace {

using Word256 = std::array<uint64_t, 4>;

inline void or_bits(Word256& w, int offset, int bits, uint64_t value) {
    if (bits <= 0) return;
    int word_idx = offset / 64;
    int bit_off = offset % 64;
    w[word_idx] |= (value << bit_off);
    if (bit_off + bits > 64) {
        w[word_idx + 1] |= (value >> (64 - bit_off));
    }
}

inline uint64_t get_bits(const Word256& w, int offset, int bits) {
    if (bits <= 0) return 0;
    int word_idx = offset / 64;
    int bit_off = offset % 64;
    uint64_t lo = w[word_idx] >> bit_off;
    if (bit_off + bits > 64) {
        uint64_t hi = w[word_idx + 1] << (64 - bit_off);
        lo |= hi;
    }
    uint64_t mask = (bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
    return lo & mask;
}

inline Word256 to_word256(const RawWord& raw) {
    Word256 w = {0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        uint64_t v = 0;
        for (int b = 0; b < 8; ++b) {
            v |= static_cast<uint64_t>(raw[i * 8 + b]) << (b * 8);
        }
        w[i] = v;
    }
    return w;
}

inline RawWord from_word256(const Word256& w) {
    RawWord raw{};
    for (int i = 0; i < 4; ++i) {
        for (int b = 0; b < 8; ++b) {
            raw[i * 8 + b] = static_cast<uint8_t>((w[i] >> (b * 8)) & 0xFFu);
        }
    }
    return raw;
}

std::vector<FieldDef> build_layout(const char* payload_spec) {
    static const char* HEADER =
        "q_class:4 sub_op:6 op_flags:6 dep_ld:2 dep_st:2 dep_conv:2 dep_vec:2 lut_slot:3 hdr_rsvd:5";
    std::istringstream iss(std::string(HEADER) + " " + payload_spec);
    std::vector<FieldDef> defs;
    std::string tok;
    int pos = 0;
    while (iss >> tok) {
        auto colon = tok.find(':');
        if (colon == std::string::npos) throw CompilerError("ANF_E_ISA", "Malformed ISA field spec");
        std::string name = tok.substr(0, colon);
        int bits = std::stoi(tok.substr(colon + 1));
        defs.push_back({name, pos, bits});
        pos += bits;
    }
    if (pos != 256) throw CompilerError("ANF_E_ISA", "ISA field layout does not sum to 256 bits");
    return defs;
}

const std::array<std::vector<FieldDef>, 5>& all_fields() {
    static const char* DMA_SPEC =
        "ddr_offset:32 space:2 wgt_half:1 is_strided:1 sram_addr:20 sram_span:14 "
        "xfer_bytes:24 w:16 cb:8 x0:16 y0:16 cb0:8 cb_start:8 cb_end:8 count:16 ddr_stride:32 rsvd:2";
    static const char* CONV_SPEC =
        "src0_bank:1 dst_bank:1 wgt_half:1 rsvd0:1 src0_sbase:13 dst_sbase:13 "
        "wgt_wbase:14 bias_wbase:14 cin_blks:8 cout_blks:8 dst_c_blks:8 "
        "in_h:16 in_w:16 out_h:16 out_w:16 kh:6 kw:6 sh:4 sw:4 pad_top:6 pad_left:6 "
        "shift:8 scale:8 src0_span:14 dst_span:14 rsvd1:2";
    static const char* VEC_SPEC =
        "src0_bank:1 src1_bank:1 dst_bank:1 src1_valid:1 src0_sbase:13 src1_sbase:13 "
        "dst_sbase:13 lut_wbase:14 src_cb_off:8 dst_cb_off:8 c_blks:8 "
        "in_h:13 in_w:13 out_h:13 out_w:13 kh_or_grp:8 kw_or_shift:8 sh_or_sy:8 "
        "sw_or_sx:8 pt_or_sstep:8 pl_or_dstep:8 src0_span:14 src1_span:14 dst_span:14 rsvd:1";

    static const std::array<std::vector<FieldDef>, 5> table = {
        build_layout("fence_mask:4 rsvd:220"),
        build_layout(DMA_SPEC),
        build_layout(DMA_SPEC),
        build_layout(CONV_SPEC),
        build_layout(VEC_SPEC),
    };
    return table;
}

const FieldDef* find_field(uint8_t q, const std::string& name) {
    for (const auto& f : all_fields()[q]) {
        if (f.name == name) return &f;
    }
    return nullptr;
}

void isa_check(bool cond, const std::string& err = "BAD_FIELD") {
    if (!cond) throw CompilerError("ANF_E_ISA_" + err, "ANF-ISA error: " + err);
}

static const char* DEP_NAMES[4] = {"dep_ld", "dep_st", "dep_conv", "dep_vec"};

}  // namespace

const std::vector<FieldDef>& field_defs(uint8_t q_class) {
    isa_check(q_class <= VEC, "BAD_OPCODE");
    return all_fields()[q_class];
}

RawWord encode(uint8_t q_class, uint8_t sub_op, const std::map<std::string, uint64_t>& values) {
    isa_check(q_class <= VEC, "BAD_OPCODE");
    Word256 w = {0, 0, 0, 0};
    or_bits(w, 0, 4, q_class);

    auto set_field = [&](const std::string& k, uint64_t v) {
        const FieldDef* fd = find_field(q_class, k);
        isa_check(fd != nullptr, "BAD_FIELD");
        if (fd->bits < 64) {
            isa_check(v < (1ULL << fd->bits), k);
        }
        or_bits(w, fd->offset, fd->bits, v);
    };

    for (const auto& kv : values) {
        if (kv.first == "q_class" || kv.first == "sub_op") continue;
        set_field(kv.first, kv.second);
    }
    set_field("sub_op", sub_op);
    RawWord raw = from_word256(w);
    (void)decode(raw);
    return raw;
}

DecodedCmd decode(const RawWord& raw) {
    Word256 w = to_word256(raw);
    uint8_t q = static_cast<uint8_t>(w[0] & 15u);
    isa_check(q <= VEC, "BAD_OPCODE");
    DecodedCmd d;
    for (const auto& f : all_fields()[q]) {
        uint64_t v = get_bits(w, f.offset, f.bits);
        if (f.name.find("rsvd") != std::string::npos) {
            isa_check(v == 0, "BAD_FIELD");
        }
        d.fields[f.name] = v;
    }
    static constexpr uint8_t MAX_OP[5] = {2, 2, ST_COMPACT, 1, 12};
    uint8_t op = d.sub_op();
    isa_check(op <= MAX_OP[q], "BAD_OPCODE");

    if (q == CTRL) {
        isa_check(op == 1 || d.get("fence_mask") == 0);
    } else if (q == LD || q == ST) {
        uint64_t space = d.get("space");
        isa_check(space < 3 && !(q == ST && space == 1));
        isa_check(d.get("is_strided") == (op == 2 ? 1ULL : 0ULL));
        isa_check(op != 2 || d.get("count") > 0);
        if (space == 1) {
            isa_check(op != 1 && d.get("sram_span") == 0);
            isa_check(d.get("sram_addr") + dma_size(d) <= 524288ULL);
        } else {
            isa_check((d.get("sram_addr") % 64ULL) == 0);
            isa_check(d.get("sram_addr") / 64ULL + d.get("sram_span") <= 8192ULL);
            if (q == ST && op == ST_COMPACT) {
                const auto flags = d.get("op_flags"), mode = (flags >> 2) & 3;
                const auto w = d.get("w"), h = d.get("count"), cb = d.get("cb");
                const auto sc = d.get("cb_start"), pay = d.get("cb_end");
                isa_check(!(flags & 0x22) && !d.get("wgt_half") && !d.get("x0") &&
                          d.get("ddr_stride") < 256 && !(d.get("ddr_offset") & 15) &&
                          d.get("xfer_bytes") && !(d.get("xfer_bytes") & 15));
                isa_check(w && w <= 1024 && h && h + d.get("y0") <= 1024 &&
                          cb >= 2 && cb <= 16 && d.get("sram_span") == h * ((w+3)/4) * cb);
                if (flags & COMPACT_YOLO5)
                    isa_check(mode == 0 && cb == 2 && d.get("cb0") == 1 && sc == 3 && pay == 6);
                else if (mode == ANCHOR_3D_6A)
                    isa_check(cb == 6 && d.get("cb0") == 2 && sc == 18 && pay == 4);
                else {
                    isa_check(mode <= 1 && sc && sc <= 128 && pay &&
                              d.get("cb0") == (sc+15)/16 && cb == d.get("cb0") + (pay+15)/16);
                    isa_check(mode == PIXEL_MULTI_BEAT || sc + pay <= 12);
                }
            } else isa_check(dma_size(d) <= d.get("sram_span") * 64ULL);
            if (op == 1 && d.get("xfer_bytes") > 0) {
                uint64_t end = d.get("cb_end") ? d.get("cb_end") : d.get("cb");
                isa_check(d.get("w") > d.get("x0") &&
                          d.get("cb_start") <= d.get("cb0") &&
                          d.get("cb0") < end &&
                          end <= d.get("cb"));
            }
        }
    } else if (q == VEC && op == 12) {
        isa_check(d.get("src0_span") == 0 && d.get("src1_span") == 0 &&
                  d.get("dst_span") == 0 && d.get("src1_valid") == 0);
        isa_check(d.get("lut_wbase") <= 16384ULL - 8ULL);
    } else {
        uint64_t max_dim = (q == VEC) ? 4096ULL : 65535ULL;
        for (const char* k : {"in_h", "in_w", "out_h", "out_w"}) {
            uint64_t val = d.get(k);
            isa_check(val >= 1 && val <= max_dim);
        }
        for (const char* buf : {"src0", "dst"}) {
            std::string b(buf);
            uint64_t sp = d.get(b + "_span");
            uint64_t sb = d.get(b + "_sbase");
            isa_check(sp > 0 && sp <= 8192ULL - sb);
        }
        if (q == CONV) {
            for (const char* k : {"cin_blks", "cout_blks", "kh", "kw", "sh", "sw"}) {
                isa_check(d.get(k) > 0);
            }
            isa_check(d.get("dst_c_blks") >= d.get("cout_blks"));
        } else {
            bool is_bin = (op == 2 || op == 4 || op == 5 || op == 6 || op == 7);
            isa_check((d.get("src1_valid") != 0) == is_bin);
            isa_check((d.get("src1_span") != 0) == (d.get("src1_valid") != 0));
            isa_check(d.get("src1_sbase") + d.get("src1_span") <= 8192ULL);
            isa_check(d.get("c_blks") > 0);
        }
    }
    return d;
}

uint64_t dma_byte_bound(const DecodedCmd& d) {
    if (d.q_class()!=ST || d.sub_op()!=ST_COMPACT) return dma_size(d);
    const auto flags=d.get("op_flags"), mode=(flags>>2)&3;
    const auto beats=(flags&COMPACT_YOLO5) ? 3 : mode==ANCHOR_3D_6A ? 6 :
                     mode==PIXEL_MULTI_BEAT ? 1+d.get("cb") : 1;
    return std::min(d.get("xfer_bytes"), d.get("w")*d.get("count")*beats*16);
}

uint64_t dma_size(const DecodedCmd& d) {
    return d.get("xfer_bytes") * (d.get("is_strided") ? d.get("count") : 1ULL);
}

std::pair<uint64_t, uint64_t> envelope(const DecodedCmd& d) {
    uint64_t start = d.get("ddr_offset");
    uint64_t extra = d.get("is_strided") ? (d.get("count") - 1ULL) * d.get("ddr_stride") : 0ULL;
    // Use __uint128_t or overflow-safe math to match Python arbitrary precision!
    uint64_t xfer = d.get("xfer_bytes");
    if (d.get("is_strided") && d.get("count") > 1 && d.get("ddr_stride") > 0) {
        if ((UINT64_MAX - start) / d.get("ddr_stride") < d.get("count") - 1ULL) {
            return {start, UINT64_MAX};
        }
    }
    if (UINT64_MAX - start < extra || UINT64_MAX - (start + extra) < xfer) {
        return {start, UINT64_MAX};
    }
    return {start, start + extra + xfer};
}

std::vector<DecodedCmd> validate_stream(const std::vector<uint8_t>& raw,
                                        uint64_t limit, uint64_t offset) {
    isa_check(!raw.empty() && (raw.size() % 32 == 0), "MISSING_END");
    isa_check((offset % 32 == 0) && limit <= (1ULL << 32) && offset <= limit &&
                  raw.size() <= limit - offset,
              "DDR_RANGE");
    std::vector<DecodedCmd> result;
    result.reserve(raw.size() / 32);
    for (size_t i = 0; i < raw.size(); i += 32) {
        RawWord rw{};
        std::copy_n(raw.begin() + static_cast<ptrdiff_t>(i), 32, rw.begin());
        DecodedCmd d = decode(rw);
        uint8_t q = d.q_class();
        bool last = (i + 32 == raw.size());
        if (q == CTRL && d.sub_op() == 0) {
            isa_check(last, "EARLY_END");
        } else {
            isa_check(!last, "MISSING_END");
        }
        if ((q == LD || q == ST) && d.get("xfer_bytes") > 0) {
            auto [lo, hi] = envelope(d);
            isa_check(hi != UINT64_MAX && hi <= limit, "DDR_RANGE");
            isa_check(q != ST || hi <= offset || lo >= offset + raw.size(), "CMD_OVERWRITE");
        }
        result.push_back(std::move(d));
    }
    return result;
}

std::vector<Access> accesses(const DecodedCmd& d) {
    std::vector<Access> out;
    uint8_t q = d.q_class();
    uint8_t op = d.sub_op();
    if (q == LD || q == ST) {
        if (d.get("xfer_bytes") == 0) return out;
        auto [lo, hi] = envelope(d);
        out.push_back({3, lo, hi, q == ST});  // DDR
        uint64_t base = d.get("sram_addr");
        uint64_t sz = (d.get("space") == 1) ? dma_size(d) : (64ULL * d.get("sram_span"));
        out.push_back({static_cast<int>(d.get("space")), base, base + sz, q == LD});
    } else if (q == CONV || q == VEC) {
        for (const char* name : {"src0", "src1", "dst"}) {
            std::string n(name);
            uint64_t sp = d.get(n + "_span", 0);
            if (sp > 0) {
                uint64_t start = d.get(n + "_sbase") * 64ULL;
                int bank_sp = static_cast<int>(2ULL * d.get(n + "_bank"));
                out.push_back({bank_sp, start, start + 64ULL * sp, n == "dst"});
            }
        }
        if (q == CONV) {
            uint64_t base = d.get("wgt_wbase") * 32ULL;
            uint64_t wsz = 256ULL * d.get("cin_blks") * d.get("cout_blks") * d.get("kh") * d.get("kw");
            out.push_back({1, base, base + wsz, false});
            if (d.get("op_flags") & FLAG_BIAS_EN) {
                uint64_t bias = d.get("bias_wbase") * 32ULL;
                uint64_t bsz = d.get("cout_blks") * ((d.get("op_flags") & FLAG_PER_CH) ? 96ULL : 32ULL);
                out.push_back({1, bias, bias + bsz, false});
            }
        }
        if (q == VEC && op == 12) {
            uint64_t lb = d.get("lut_wbase") * 32ULL;
            out.push_back({1, lb, lb + 256ULL, false});
        }
        if ((d.get("op_flags") & FLAG_ACT_LUT) || (q == VEC && (op == 10 || op == 12))) {
            uint64_t slot = d.get("lut_slot");
            out.push_back({4, slot, slot + 1ULL, q == VEC && op == 12});
        }
    }
    return out;
}

bool conflicts(const std::vector<Access>& a, const std::vector<Access>& b) {
    for (const auto& x : a) {
        for (const auto& y : b) {
            if (x.space_kind == y.space_kind && (x.writing || y.writing) &&
                x.lo < y.hi && y.lo < x.hi) {
                return true;
            }
        }
    }
    return false;
}

std::vector<RawWord> schedule_with_preds(const std::vector<ScheduleInput>& commands) {
    struct QueueEntry {
        size_t stamp;
        std::vector<Access> acc;
        std::array<size_t, 4> clock;
    };
    std::array<std::vector<QueueEntry>, 4> queues;
    std::map<uint64_t, std::pair<int, size_t>> id_to_qpos;  // id -> (queue_idx 0..3, 1-based n)
    std::vector<RawWord> out;
    out.reserve(commands.size());

    for (size_t pc = 0; pc < commands.size(); ++pc) {
        DecodedCmd d = decode(commands[pc].raw);
        int q = static_cast<int>(d.q_class()) - 1;
        if (q >= 0) {
            auto current = accesses(d);
            std::array<size_t, 4> clock = queues[q].empty()
                                              ? std::array<size_t, 4>{0, 0, 0, 0}
                                              : queues[q].back().clock;
            struct Need {
                size_t stamp;
                int qi;
                size_t n;
            };
            std::vector<Need> needs;
            for (int i = 0; i < 4; ++i) {
                if (i == q) continue;
                const auto& qi = queues[i];
                for (size_t n = qi.size(); n > clock[i]; --n) {
                    if (conflicts(current, qi[n - 1].acc)) {
                        needs.push_back({qi[n - 1].stamp, i, n});
                        break;
                    }
                }
                uint64_t explicit_dep = d.get(DEP_NAMES[i], 0);
                if (explicit_dep > 0 && qi.size() >= explicit_dep) {
                    size_t n = qi.size() - static_cast<size_t>(explicit_dep) + 1;
                    if (n > 0) {
                        needs.push_back({qi[n - 1].stamp, i, n});
                    }
                }
            }
            for (uint64_t pred_id : commands[pc].explicit_pred_ids) {
                if (pred_id == 0) continue;
                auto it = id_to_qpos.find(pred_id);
                if (it == id_to_qpos.end()) {
                    throw CompilerError("ANF_E_SCHED_FUTURE_DEP",
                                        "Explicit predecessor id=" + std::to_string(pred_id) +
                                            " not yet scheduled at pc=" + std::to_string(pc));
                }
                int pred_q = it->second.first;
                size_t pred_n = it->second.second;
                if (pred_q != q) {
                    needs.push_back({queues[pred_q][pred_n - 1].stamp, pred_q, pred_n});
                }
            }
            // Sort descending by (stamp, qi, n) matching Python tuple reverse sort
            std::sort(needs.begin(), needs.end(), [](const Need& a, const Need& b) {
                if (a.stamp != b.stamp) return a.stamp > b.stamp;
                if (a.qi != b.qi) return a.qi > b.qi;
                return a.n > b.n;
            });
            for (const auto& nd : needs) {
                if (nd.n <= clock[nd.qi]) continue;
                size_t delta = queues[nd.qi].size() - nd.n;
                size_t code = (delta <= 2) ? (1 + delta) : 1;
                d.set(DEP_NAMES[nd.qi], code);
                const auto& pred_clk = queues[nd.qi][queues[nd.qi].size() - code].clock;
                for (int k = 0; k < 4; ++k) {
                    if (pred_clk[k] > clock[k]) clock[k] = pred_clk[k];
                }
            }
            clock[q] += 1;
            queues[q].push_back({pc, std::move(current), clock});
            if (commands[pc].id != 0) {
                id_to_qpos[commands[pc].id] = {q, queues[q].size()};
            }
        }
        out.push_back(encode(d.q_class(), d.sub_op(), d.fields));
    }
    return out;
}

std::vector<RawWord> schedule(const std::vector<RawWord>& commands) {
    std::vector<ScheduleInput> inputs;
    inputs.reserve(commands.size());
    for (const auto& c : commands) {
        inputs.push_back({c, 0, {}});
    }
    return schedule_with_preds(inputs);
}

std::string q_class_name(uint8_t q_class) {
    switch (q_class) {
        case CTRL: return "CTRL";
        case LD: return "LD";
        case ST: return "ST";
        case CONV: return "CONV";
        case VEC: return "VEC";
        default: return "UNKNOWN";
    }
}

std::string sub_op_name(uint8_t q_class, uint8_t sub_op, uint8_t op_flags) {
    if (q_class == CTRL) {
        if (sub_op == 0) return "END";
        if (sub_op == 1) return "FENCE";
        if (sub_op == 2) return "NOP";
    } else if (q_class == LD) {
        if (sub_op == 0) return "LD_LINEAR";
        if (sub_op == 1) return "LD_2D";
        if (sub_op == 2) return "LD_STRIDED";
    } else if (q_class == ST) {
        if (sub_op == 0) return "ST_LINEAR";
        if (sub_op == 1) return "ST_2D";
        if (sub_op == 2) return "ST_STRIDED";
        if (sub_op == ST_COMPACT) return "ST_COMPACT";
    } else if (q_class == CONV) {
        if (sub_op == 0) return "CONV2D";
        if (sub_op == 1) return "GEMM";
    } else if (q_class == VEC) {
        switch (sub_op) {
            case 0: return "MAXPOOL2D";
            case 1: return "AVGPOOL2D";
            case 2: return "EW_ADD";
            case 3: return "RELU";
            case 4: return "EW_SUB";
            case 5: return "EW_MUL";
            case 6: return "EW_MIN";
            case 7: return "EW_MAX";
            case 8: return "RESIZE_NEAREST";
            case 9: return (op_flags & 32) ? "SLICE" : "CONCAT";
            case 10: return "ACT_LUT";
            case 11: return "DEPTH2SPACE";
            case 12: return "LOAD_LUT";
        }
    }
    return "OP_" + std::to_string(sub_op);
}

JsonValue to_json(const DecodedCmd& d, size_t pc) {
    JsonValue obj = JsonValue::object();
    obj.set("pc", static_cast<uint64_t>(pc));
    obj.set("q_name", q_class_name(d.q_class()));
    obj.set("op_name", sub_op_name(d.q_class(), d.sub_op(), static_cast<uint8_t>(d.get("op_flags"))));
    for (const auto& kv : d.fields) {
        obj.set(kv.first, kv.second);
    }
    return obj;
}

}  // namespace anf::isa
