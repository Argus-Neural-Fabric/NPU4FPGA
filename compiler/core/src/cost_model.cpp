#include "anf/cost_model.hpp"
#include "anf/diagnostics.hpp"

#include <algorithm>
#include <deque>
#include <limits>

namespace anf {

namespace {

struct DaeClaim {
    uint8_t read_mask = 0;
    uint8_t write_mask = 0;
    bool rd0 = false;
    bool rd1 = false;
    bool wr = false;
    int bank0 = 0;
    int bank1 = 0;
    int bankw = 0;
    uint64_t lo0 = 0, hi0 = 0;
    uint64_t lo1 = 0, hi1 = 0;
    uint64_t low = 0, high = 0;
};

// Mirrors hw/rtl/frontend/npu_dae_sched.sv::claim()
DaeClaim make_claim(const isa::DecodedCmd& d) {
    DaeClaim a;
    uint8_t q = d.q_class();
    if (q == isa::LD || q == isa::ST) {
        uint64_t xfer = d.get("xfer_bytes");
        uint64_t space = d.get("space");
        a.rd0 = (q == isa::ST) && (xfer != 0);
        a.wr = (q == isa::LD) && (space != 1) && (xfer != 0);
        a.bank0 = static_cast<int>((space >> 1) & 1ULL);
        a.bankw = a.bank0;
        a.lo0 = (d.get("sram_addr") & 0x7FFFFULL) >> 6;
        a.low = a.lo0;
        a.hi0 = a.lo0 + d.get("sram_span");
        a.high = a.hi0;
    } else if (q == isa::CONV) {
        a.rd0 = true;
        a.wr = true;
        a.bank0 = static_cast<int>(d.get("src0_bank") & 1ULL);
        a.bankw = static_cast<int>(d.get("dst_bank") & 1ULL);
        a.lo0 = d.get("src0_sbase");
        a.low = d.get("dst_sbase");
        a.hi0 = a.lo0 + d.get("src0_span");
        a.high = a.low + d.get("dst_span");
        if (d.get("sw") == 2 && a.bank0 != a.bankw) {
            a.write_mask |= static_cast<uint8_t>(1u << a.bank0);
        }
    } else if (q == isa::VEC) {
        uint8_t op = d.sub_op();
        a.rd0 = (op != isa::OP_G_LOAD_LUT);
        a.rd1 = (d.get("src1_valid") != 0);
        a.wr = a.rd0;
        a.bank0 = static_cast<int>(d.get("src0_bank") & 1ULL);
        a.bank1 = static_cast<int>(d.get("src1_bank") & 1ULL);
        a.bankw = static_cast<int>(d.get("dst_bank") & 1ULL);
        a.lo0 = d.get("src0_sbase");
        a.lo1 = d.get("src1_sbase");
        a.low = d.get("dst_sbase");
        a.hi0 = a.lo0 + d.get("src0_span");
        a.hi1 = a.lo1 + d.get("src1_span");
        a.high = a.low + d.get("dst_span");
    }
    if (a.rd0) a.read_mask |= static_cast<uint8_t>(1u << a.bank0);
    if (a.rd1) a.read_mask |= static_cast<uint8_t>(1u << a.bank1);
    if (a.wr) a.write_mask |= static_cast<uint8_t>(1u << a.bankw);
    return a;
}

bool alias_rw(const DaeClaim& a, const DaeClaim& b) {
    if (!b.wr) return false;
    bool hit0 = a.rd0 && (a.bank0 == b.bankw) && (a.lo0 < b.high) && (b.low < a.hi0);
    bool hit1 = a.rd1 && (a.bank1 == b.bankw) && (a.lo1 < b.high) && (b.low < a.hi1);
    return hit0 || hit1;
}

bool claim_conflict(const DaeClaim& a, const DaeClaim& b) {
    return ((a.read_mask & b.read_mask) != 0) ||
           ((a.write_mask & b.write_mask) != 0) ||
           alias_rw(a, b) || alias_rw(b, a);
}

}  // namespace

uint64_t estimate_dma_transfer_cycles(uint64_t bytes, int axi_latency_cycles) {
    return bytes ? ((bytes + 15ULL) / 16ULL + static_cast<uint64_t>(axi_latency_cycles)) : 1ULL;
}

uint64_t estimate_conv_op_cycles(uint64_t oh, uint64_t ow, uint64_t ci_blks, uint64_t co_blks,
                                 uint64_t kh, uint64_t kw, uint64_t sw, bool cross_bank) {
    uint64_t out_grps = oh * ((ow + 3ULL) / 4ULL);
    uint64_t s2_mult = (sw == 2 && !cross_bank) ? 2ULL : 1ULL;
    return out_grps * s2_mult * ci_blks * co_blks * kh * kw + 8ULL;  // epilogue drain overhead
}

uint64_t estimate_repack_op_cycles(uint64_t dst_words) {
    return dst_words + 4ULL;
}

uint64_t estimate_vec_add_cycles(uint64_t words, bool relu_en, bool lut_en) {
    // RD_A -> RD_B -> WAIT -> WAIT2 -> CAP_A -> CAP_B -> EXEC -> [RELU] -> [LUT x3] -> WR
    uint64_t per_word = 8ULL + (relu_en ? 1ULL : 0ULL) + (lut_en ? 3ULL : 0ULL);
    return words * per_word + 4ULL;
}

uint64_t estimate_vec_lut_cycles(uint64_t words) {
    // nhwc_vec_engine.sv: RD_A -> RD_B -> WAIT -> WAIT2 -> CAP_A -> LUT_REQ -> LUT_WAIT -> LUT_CAP -> WR = 9 cyc/64B
    return words * 9ULL + 4ULL;
}

uint64_t estimate_cmd_cycles(const isa::DecodedCmd& d, int axi_latency_cycles) {
    uint8_t q = d.q_class();
    uint8_t op = d.sub_op();
    if (q == isa::LD || q == isa::ST) {
        return estimate_dma_transfer_cycles(isa::dma_byte_bound(d), axi_latency_cycles);
    }
    if (q == isa::CONV) {
        return estimate_conv_op_cycles(d.get("out_h"), d.get("out_w"),
                                       d.get("cin_blks"), d.get("cout_blks"),
                                       d.get("kh"), d.get("kw"), d.get("sw"),
                                       d.get("src0_bank") != d.get("dst_bank"));
    }
    if (q == isa::VEC) {
        if (op == isa::OP_G_LOAD_LUT) {
            // act_lut_64lane_8page.sv: 8 * (REQUEST+WAIT_RD+CAPTURE+16*WRITE) + WRITE_DRAIN + FINISH = 154 cycles
            return 154ULL;
        }
        uint64_t words = d.get("dst_span");
        uint8_t flags = static_cast<uint8_t>(d.get("op_flags", 0));
        bool relu_en = (flags & isa::FLAG_RELU) != 0;
        bool lut_en = (flags & isa::FLAG_ACT_LUT) != 0;
        if (op == isa::OP_G_MAXPOOL2D || op == isa::OP_G_AVGPOOL2D) {
            return words * d.get("kh_or_grp") * d.get("kw_or_shift") + 4ULL;
        }
        if (op == isa::OP_G_ACT_LUT) {
            return estimate_vec_lut_cycles(words);
        }
        if (op == isa::OP_G_RELU) {
            // RD_A -> RD_B -> WAIT -> WAIT2 -> CAP_A -> RELU -> [LUT x3] -> WR
            uint64_t per_word = 7ULL + (lut_en ? 3ULL : 0ULL);
            return words * per_word + 4ULL;
        }
        if (op == isa::OP_G_EW_ADD || op == isa::OP_G_EW_SUB ||
            op == isa::OP_G_EW_MIN || op == isa::OP_G_EW_MAX) {
            return estimate_vec_add_cycles(words, relu_en, lut_en);
        }
        if (op == isa::OP_G_EW_MUL) {
            // Extra MUL_ADD -> MUL_SHIFT -> MUL_SAT (+3 states)
            uint64_t per_word = 11ULL + (relu_en ? 1ULL : 0ULL) + (lut_en ? 3ULL : 0ULL);
            return words * per_word + 4ULL;
        }
        // Repack ops (RESIZE_NEAREST=8, CONCAT/SLICE=9, DEPTH2SPACE=11)
        return estimate_repack_op_cycles(words);
    }
    return 1ULL;
}

CostSimResult simulate_stream_cycles(const std::vector<isa::DecodedCmd>& stream,
                                     int axi_latency_cycles) {
    static const char* DEP_NAMES[4] = {"dep_ld", "dep_st", "dep_conv", "dep_vec"};

    CostSimResult res;
    struct QEntry {
        size_t pc = 0;
        uint64_t age = 0;
        uint64_t cmd_cycles = 1;
        std::array<size_t, 4> dep_req = {0, 0, 0, 0};  // 1-based queue retired count required
        DaeClaim claim;
        uint8_t sub_op = 0;
        uint64_t dep_ld_code = 0;
        size_t source_ld_pc = 0;
        bool has_source_ld = false;
        bool conservative_fallback = false;
    };

    // Precompute per-command static costs, MACs, and exact LD source PC for LOAD_LUT diagnostics
    std::vector<uint64_t> cmd_cyc(stream.size(), 1ULL);
    std::vector<size_t> load_lut_src_ld_pc(stream.size(), 0);
    std::vector<bool> load_lut_has_src(stream.size(), false);
    std::vector<bool> load_lut_fallback(stream.size(), false);

    struct WgtWriteRec {
        size_t pc = 0;
        size_t ld_qpos = 0;  // 1-based
        uint64_t lo = 0;
        uint64_t hi = 0;
    };
    std::vector<WgtWriteRec> wgt_writes;
    std::vector<size_t> ld_qpos_to_pc;
    size_t ld_seen = 0;

    for (size_t pc = 0; pc < stream.size(); ++pc) {
        const auto& d = stream[pc];
        uint8_t q = d.q_class();
        uint64_t c = estimate_cmd_cycles(d, axi_latency_cycles);
        cmd_cyc[pc] = c;
        res.serial_cycles += c;

        if (q == isa::LD || q == isa::ST) {
            res.total_dma_cycles += c;
            if (q == isa::LD) {
                ++ld_seen;
                ld_qpos_to_pc.push_back(pc);
                if (d.get("space") == 1 && d.get("xfer_bytes") > 0) {
                    uint64_t base = d.get("sram_addr");
                    uint64_t sz = isa::dma_size(d);
                    wgt_writes.push_back({pc, ld_seen, base, base + sz});
                }
            }
        } else if (q == isa::CONV) {
            res.total_compute_cycles += c;
            uint64_t oh = d.get("out_h"), ow = d.get("out_w");
            uint64_t ci = d.get("cin_blks"), co = d.get("cout_blks");
            uint64_t kh = d.get("kh"), kw = d.get("kw");
            uint64_t sw = d.get("sw");
            uint64_t out_grps = oh * ((ow + 3ULL) / 4ULL);
            bool cross_bank = (d.get("src0_bank") != d.get("dst_bank"));
            uint64_t s2_mult = (sw == 2 && !cross_bank) ? 2ULL : 1ULL;
            uint64_t mac_cyc = out_grps * s2_mult * ci * co * kh * kw;
            res.logical_macs += oh * ow * ci * 16ULL * co * 16ULL * kh * kw;
            res.physical_macs += mac_cyc * 1024ULL;
        } else if (q == isa::VEC) {
            res.total_compute_cycles += c;
            if (d.sub_op() == isa::OP_G_LOAD_LUT) {
                uint64_t lb = d.get("lut_wbase") * 32ULL;
                uint64_t le = lb + 256ULL;
                for (auto it = wgt_writes.rbegin(); it != wgt_writes.rend(); ++it) {
                    if (it->lo < le && lb < it->hi) {
                        load_lut_src_ld_pc[pc] = it->pc;
                        load_lut_has_src[pc] = true;
                        size_t dist = ld_seen - it->ld_qpos;  // 0 => dep=1, 1 => dep=2, 2 => dep=3, >2 => fallback
                        if (dist > 2) load_lut_fallback[pc] = true;
                        break;
                    }
                }
            }
        }
    }

    std::array<std::deque<QEntry>, 4> fifos;
    std::array<size_t, 4> issued = {0, 0, 0, 0};
    std::array<size_t, 4> retired = {0, 0, 0, 0};
    std::array<bool, 4> active = {false, false, false, false};
    std::array<uint64_t, 4> active_end = {0, 0, 0, 0};
    std::array<QEntry, 4> active_ent;
    std::array<std::vector<uint64_t>, 4> q_finish;

    size_t next_pc = 0;
    uint64_t serial_age = 0;
    uint64_t cur_time = 0;

    auto try_enqueue = [&]() {
        while (next_pc < stream.size()) {
            const auto& d = stream[next_pc];
            uint8_t q_cls = d.q_class();
            if (q_cls == isa::CTRL) {
                uint8_t op = d.sub_op();
                if (op == 0) {  // END requires all queues drained
                    bool all_empty = true;
                    for (int i = 0; i < 4; ++i) {
                        if (!fifos[i].empty() || active[i]) { all_empty = false; break; }
                    }
                    if (!all_empty) break;
                    ++next_pc;
                    continue;
                }
                if (op == 1) {  // FENCE waits on masked queues
                    uint64_t mask = d.get("fence_mask", 0);
                    bool clear = true;
                    for (int i = 0; i < 4; ++i) {
                        if (((mask >> i) & 1ULL) && (!fifos[i].empty() || active[i])) {
                            clear = false;
                            break;
                        }
                    }
                    if (!clear) break;
                    ++next_pc;
                    continue;
                }
                // NOP
                ++next_pc;
                continue;
            }
            int qi = static_cast<int>(q_cls) - 1;
            size_t occ = fifos[qi].size() + (active[qi] ? 1 : 0);
            if (occ >= 16) break;  // 16-entry hardware FIFO full -> frontend stall

            QEntry e;
            e.pc = next_pc;
            e.age = serial_age++;
            e.cmd_cycles = cmd_cyc[next_pc];
            e.claim = make_claim(d);
            e.sub_op = d.sub_op();
            e.dep_ld_code = d.get("dep_ld", 0);
            e.source_ld_pc = load_lut_src_ld_pc[next_pc];
            e.has_source_ld = load_lut_has_src[next_pc];
            e.conservative_fallback = load_lut_fallback[next_pc];

            for (int p = 0; p < 4; ++p) {
                if (p == qi) continue;
                uint64_t code = d.get(DEP_NAMES[p], 0);
                if (code > 0 && issued[p] >= static_cast<size_t>(code)) {
                    e.dep_req[p] = issued[p] - static_cast<size_t>(code) + 1;
                }
            }
            fifos[qi].push_back(e);
            ++issued[qi];
            ++next_pc;
        }
    };

    auto try_issue = [&]() {
        while (true) {
            int winner = -1;
            uint64_t best_age = std::numeric_limits<uint64_t>::max();
            for (int q = 0; q < 4; ++q) {
                if (active[q] || fifos[q].empty()) continue;
                const auto& head = fifos[q].front();
                bool deps_ok = true;
                for (int p = 0; p < 4; ++p) {
                    if (retired[p] < head.dep_req[p]) { deps_ok = false; break; }
                }
                if (!deps_ok) continue;
                bool res_ok = true;
                for (int j = 0; j < 4; ++j) {
                    if (!active[j]) continue;
                    if ((q >= 2 && j >= 2) || claim_conflict(head.claim, active_ent[j].claim)) {
                        res_ok = false;
                        break;
                    }
                }
                if (!res_ok) continue;
                if (head.age < best_age) {
                    best_age = head.age;
                    winner = q;
                }
            }
            if (winner < 0) break;
            QEntry e = fifos[winner].front();
            fifos[winner].pop_front();

            // Record LOAD_LUT wait attributable to LD dependency
            if (winner == 3 && e.sub_op == isa::OP_G_LOAD_LUT) {
                uint64_t wait_c = 0;
                if (e.dep_req[0] > 0 && e.dep_req[0] <= q_finish[0].size()) {
                    uint64_t ld_done = q_finish[0][e.dep_req[0] - 1];
                    uint64_t prev_comp = std::max(res.queue_finish_cycles[2], res.queue_finish_cycles[3]);
                    if (ld_done > prev_comp && cur_time >= prev_comp) {
                        wait_c = std::min(ld_done, cur_time) - prev_comp;
                    }
                }
                res.lut_wait_cycles_est += wait_c;
                if (e.conservative_fallback) ++res.lut_wait_fallback_count;
                size_t actual_dep_pc = (e.dep_req[0] > 0 && e.dep_req[0] <= ld_qpos_to_pc.size())
                                           ? ld_qpos_to_pc[e.dep_req[0] - 1]
                                           : 0;
                res.lut_waits.push_back({
                    e.pc,
                    e.has_source_ld ? e.source_ld_pc : 0,
                    actual_dep_pc,
                    e.dep_ld_code,
                    wait_c,
                    e.conservative_fallback,
                });
            }

            active[winner] = true;
            active_ent[winner] = e;
            active_end[winner] = cur_time + e.cmd_cycles;
        }
    };

    while (true) {
        try_enqueue();
        try_issue();

        uint64_t next_t = std::numeric_limits<uint64_t>::max();
        bool any_active = false;
        for (int q = 0; q < 4; ++q) {
            if (active[q]) {
                any_active = true;
                if (active_end[q] < next_t) next_t = active_end[q];
            }
        }
        if (!any_active) {
            if (next_pc >= stream.size()) {
                bool all_done = true;
                for (int q = 0; q < 4; ++q) {
                    if (!fifos[q].empty()) { all_done = false; break; }
                }
                if (all_done) break;
            }
            throw CompilerError("ANF_E_SIM_DEADLOCK",
                                "4-queue DAE simulator detected deadlock at pc=" + std::to_string(next_pc));
        }

        uint64_t dt = next_t - cur_time;
        if (active[2] || active[3]) {
            res.compute_busy_cycles += dt;
        } else if (active[0] || active[1]) {
            res.dma_exposed_cycles += dt;
        } else {
            res.idle_gap_cycles += dt;
        }

        cur_time = next_t;
        for (int q = 0; q < 4; ++q) {
            if (active[q] && active_end[q] == cur_time) {
                active[q] = false;
                ++retired[q];
                res.queue_finish_cycles[q] = cur_time;
                q_finish[q].push_back(cur_time);
            }
        }
    }

    res.overlap_cycles = std::max<uint64_t>(1ULL, cur_time);
    return res;
}

}  // namespace anf
