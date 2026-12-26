#include "anf/schedule_verifier.hpp"
#include "anf/diagnostics.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace anf {

namespace {

constexpr const char* kDepNames[4] = {"dep_ld", "dep_st", "dep_conv", "dep_vec"};

bool is_repack_op(const isa::DecodedCmd& d) {
    if (d.q_class() != isa::VEC) return false;
    uint8_t op = d.sub_op();
    return op == isa::OP_G_RESIZE_NEAREST || op == isa::OP_G_CONCAT || op == isa::OP_G_DEPTH2SPACE;
}

bool reads_lut_slot(const isa::DecodedCmd& d) {
    uint8_t q = d.q_class();
    if (q == isa::CONV) return (d.get("op_flags") & isa::FLAG_ACT_LUT) != 0;
    if (q == isa::VEC) {
        uint8_t op = d.sub_op();
        if (op == isa::OP_G_LOAD_LUT) return false;
        return (op == isa::OP_G_ACT_LUT) || ((d.get("op_flags") & isa::FLAG_ACT_LUT) != 0);
    }
    return false;
}

struct RangeRec {
    size_t pc = 0;
    int q = -1;
    size_t qpos = 0;  // 1-based position in queue q
    uint64_t lo = 0;
    uint64_t hi = 0;
};

bool ranges_overlap(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi) {
    return a_lo < b_hi && b_lo < a_hi;
}

}  // namespace

ScheduleVerifySummary verify_scheduled_stream(
    const std::vector<isa::DecodedCmd>& stream,
    const ScheduleVerifyOptions& opts,
    const std::vector<LutId>& expected_lut_ids) {
    if (stream.size() > opts.max_instructions) {
        throw CompilerError("ANF_E_PROG_OVERFLOW",
                            "Program has " + std::to_string(stream.size()) +
                                " instructions, exceeding limit " + std::to_string(opts.max_instructions));
    }
    if (opts.verify_lut_ids && expected_lut_ids.size() != stream.size()) {
        throw CompilerError("ANF_E_VERIFY_ARG", "expected_lut_ids size mismatch with stream length");
    }

    ScheduleVerifySummary summary;
    summary.total_instructions = stream.size();

    // Step 1: Static address, layout, policy, and flag invariants
    uint8_t lut_page_mask = 0;
    for (size_t pc = 0; pc < stream.size(); ++pc) {
        const auto& d = stream[pc];
        uint8_t q = d.q_class();
        uint8_t op = d.sub_op();

        if (is_repack_op(d) && ((d.get("op_flags") & isa::FLAG_ACT_LUT) != 0)) {
            throw CompilerError("ANF_E_REPACK_LUT",
                                "Illegal FLAG_ACT_LUT on repack op at pc=" + std::to_string(pc));
        }

        if (q == isa::LD && d.get("space") == 1 && d.get("xfer_bytes") > 0) {
            ++summary.wgt_ld_count;
            uint64_t base = d.get("sram_addr");
            uint64_t sz = isa::dma_size(d);
            // Overflow-safe physical WGT range check: [base, base + sz) <= 524288
            if (base >= static_cast<uint64_t>(kWgtTotalSize) ||
                sz > static_cast<uint64_t>(kWgtTotalSize) - base) {
                throw CompilerError("ANF_E_WGT_PHYS_RANGE",
                                    "WGT LD exceeds 512 KiB physical range at pc=" + std::to_string(pc) +
                                        " base=" + std::to_string(base) + " size=" + std::to_string(sz));
            }
            if (opts.enforce_half_policy) {
                uint64_t half_size = static_cast<uint64_t>(kWgtHalfSize);
                uint64_t start_half = (base < half_size) ? 0ULL : 1ULL;
                uint64_t half_end = (start_half == 0ULL) ? half_size : static_cast<uint64_t>(kWgtTotalSize);
                if (sz > half_end - base) {
                    throw CompilerError("ANF_E_WGT_HALF_POLICY",
                                        "WGT LD crosses 256 KiB PING/PONG half boundary at pc=" + std::to_string(pc) +
                                            " base=" + std::to_string(base) + " size=" + std::to_string(sz));
                }
                if (d.get("wgt_half") != start_half) {
                    throw CompilerError("ANF_E_WGT_HALF_POLICY",
                                        "WGT LD wgt_half mismatch at pc=" + std::to_string(pc));
                }
            }
        }

        if (q == isa::VEC && op == isa::OP_G_LOAD_LUT) {
            ++summary.load_lut_count;
            uint64_t slot = d.get("lut_slot");
            if (slot >= 8) {
                throw CompilerError("ANF_E_LUT_SLOT", "Invalid physical lut_slot at pc=" + std::to_string(pc));
            }
            lut_page_mask |= static_cast<uint8_t>(1u << slot);
            uint64_t wbase = d.get("lut_wbase");
            if (wbase > 16376ULL) {
                throw CompilerError("ANF_E_WGT_PHYS_RANGE",
                                    "LOAD_LUT lut_wbase exceeds WGT range at pc=" + std::to_string(pc));
            }
        }
    }
    for (int s = 0; s < 8; ++s) {
        if ((lut_page_mask >> s) & 1u) ++summary.distinct_lut_pages;
    }

    if (!opts.verify_dep_closure) return summary;

    // Step 2: Reconstruct exact transitive reachability vector-clocks from final encoded deps.
    // Because each of the 4 queues is totally ordered, command A (qA, qposA) transitively precedes B
    // iff reach[B][qA] >= qposA.
    std::array<std::vector<std::array<size_t, 4>>, 4> q_clocks;
    std::array<size_t, 4> q_len = {0, 0, 0, 0};
    std::array<size_t, 4> fence_barrier = {0, 0, 0, 0};

    // Track resource histories for hazard checks
    std::vector<RangeRec> wgt_writes;
    std::vector<RangeRec> wgt_reads;      // Both CONV wgt/bias reads and LOAD_LUT WGT reads
    std::vector<RangeRec> lut_wgt_reads;  // Specifically LOAD_LUT WGT reads

    struct SlotState {
        bool initialized = false;
        size_t load_pc = 0;
        size_t load_vec_qpos = 0;
        LutId loaded_lut_id = kNoLut;
        // Last reader per queue (CONV=2, VEC=3) since load_pc
        std::array<size_t, 4> last_reader_qpos = {0, 0, 0, 0};
        std::array<size_t, 4> last_reader_pc = {0, 0, 0, 0};
    };
    std::array<SlotState, 8> slots;

    auto reaches = [](const std::array<size_t, 4>& clk, int q_src, size_t qpos_src) -> bool {
        return qpos_src == 0 || clk[q_src] >= qpos_src;
    };

    for (size_t pc = 0; pc < stream.size(); ++pc) {
        const auto& d = stream[pc];
        uint8_t q_cls = d.q_class();
        uint8_t op = d.sub_op();

        if (q_cls == isa::CTRL) {
            if (op == 1) {  // FENCE
                uint64_t mask = d.get("fence_mask", 0);
                for (int i = 0; i < 4; ++i) {
                    if ((mask >> i) & 1ULL) fence_barrier[i] = std::max(fence_barrier[i], q_len[i]);
                }
            } else if (op == 0) {  // END
                for (int i = 0; i < 4; ++i) fence_barrier[i] = std::max(fence_barrier[i], q_len[i]);
            }
            continue;
        }

        int qi = static_cast<int>(q_cls) - 1;
        std::array<size_t, 4> clk = q_clocks[qi].empty()
                                        ? std::array<size_t, 4>{0, 0, 0, 0}
                                        : q_clocks[qi].back();
        for (int i = 0; i < 4; ++i) {
            if (fence_barrier[i] > clk[i]) clk[i] = fence_barrier[i];
        }

        // Apply encoded cross-queue dependencies
        for (int p = 0; p < 4; ++p) {
            uint64_t code = d.get(kDepNames[p], 0);
            if (code == 0) continue;
            if (p == qi) {
                throw CompilerError("ANF_E_DEP_INVALID",
                                    "Self-queue dependency encoded at pc=" + std::to_string(pc));
            }
            if (q_len[p] < static_cast<size_t>(code)) {
                throw CompilerError("ANF_E_DEP_FUTURE",
                                    "Dependency points before start / to missing predecessor at pc=" +
                                        std::to_string(pc));
            }
            const auto& pred_clk = q_clocks[p][q_len[p] - static_cast<size_t>(code)];
            for (int k = 0; k < 4; ++k) {
                if (pred_clk[k] > clk[k]) clk[k] = pred_clk[k];
            }
        }

        size_t my_qpos = q_len[qi] + 1;

        // Hazard verification BEFORE advancing clk[qi] to my_qpos
        if (q_cls == isa::LD && d.get("space") == 1 && d.get("xfer_bytes") > 0) {
            uint64_t lo = d.get("sram_addr");
            uint64_t hi = lo + isa::dma_size(d);
            // 1) Must follow every preceding LOAD_LUT reading overlapping staging bytes (WAR on staging)
            for (const auto& rd : lut_wgt_reads) {
                if (ranges_overlap(lo, hi, rd.lo, rd.hi) && !reaches(clk, rd.q, rd.qpos)) {
                    throw CompilerError("ANF_E_DEP_STAGING_WAR",
                                        "LD_WGT at pc=" + std::to_string(pc) +
                                            " overwrites staging before LOAD_LUT at pc=" + std::to_string(rd.pc));
                }
            }
            // 2) Must follow every preceding CONV reading overlapping weight/bias bytes (WAR on WGT)
            for (const auto& rd : wgt_reads) {
                if (ranges_overlap(lo, hi, rd.lo, rd.hi) && !reaches(clk, rd.q, rd.qpos)) {
                    throw CompilerError("ANF_E_DEP_WGT_WAR",
                                        "LD_WGT at pc=" + std::to_string(pc) +
                                            " overwrites active WGT before reader at pc=" + std::to_string(rd.pc));
                }
            }
            wgt_writes.push_back({pc, qi, my_qpos, lo, hi});
        } else if (q_cls == isa::VEC && op == isa::OP_G_LOAD_LUT) {
            uint64_t lo = d.get("lut_wbase") * 32ULL;
            uint64_t hi = lo + static_cast<uint64_t>(kLutBytes);
            uint64_t s = d.get("lut_slot");

            // 1) RAW: must follow latest overlapping LD_WGT writing [lo, hi)
            bool found_src = false;
            for (auto it = wgt_writes.rbegin(); it != wgt_writes.rend(); ++it) {
                if (ranges_overlap(lo, hi, it->lo, it->hi)) {
                    found_src = true;
                    if (!reaches(clk, it->q, it->qpos)) {
                        throw CompilerError("ANF_E_DEP_LUT_RAW",
                                            "LOAD_LUT at pc=" + std::to_string(pc) +
                                                " does not depend on LD_WGT at pc=" + std::to_string(it->pc));
                    }
                    break;
                }
            }
            if (!found_src) {
                throw CompilerError("ANF_E_DEP_LUT_UNINIT_WGT",
                                    "LOAD_LUT at pc=" + std::to_string(pc) +
                                        " reads uninitialized WGT range [" + std::to_string(lo) + "," +
                                        std::to_string(hi) + ")");
            }

            // 2) WAR on physical slot: must follow last reader in EVERY queue (CONV & VEC)
            const auto& st = slots[s];
            if (st.initialized) {
                for (int rq = 0; rq < 4; ++rq) {
                    if (st.last_reader_qpos[rq] > 0 && !reaches(clk, rq, st.last_reader_qpos[rq])) {
                        throw CompilerError("ANF_E_DEP_SLOT_WAR",
                                            "LOAD_LUT at pc=" + std::to_string(pc) + " evicts slot " +
                                                std::to_string(s) + " before reader at pc=" +
                                                std::to_string(st.last_reader_pc[rq]));
                    }
                }
            }

            lut_wgt_reads.push_back({pc, qi, my_qpos, lo, hi});
            wgt_reads.push_back({pc, qi, my_qpos, lo, hi});

            slots[s].initialized = true;
            slots[s].load_pc = pc;
            slots[s].load_vec_qpos = my_qpos;
            slots[s].loaded_lut_id = opts.verify_lut_ids ? expected_lut_ids[pc] : kNoLut;
            slots[s].last_reader_qpos = {0, 0, 0, 0};
            slots[s].last_reader_pc = {0, 0, 0, 0};
        } else if (q_cls == isa::CONV) {
            // Check WGT weight & bias RAW against latest overlapping LD_WGT
            uint64_t w_lo = d.get("wgt_wbase") * 32ULL;
            uint64_t w_hi = w_lo + 256ULL * d.get("cin_blks") * d.get("cout_blks") * d.get("kh") * d.get("kw");
            for (auto it = wgt_writes.rbegin(); it != wgt_writes.rend(); ++it) {
                if (ranges_overlap(w_lo, w_hi, it->lo, it->hi)) {
                    if (!reaches(clk, it->q, it->qpos)) {
                        throw CompilerError("ANF_E_DEP_WGT_RAW",
                                            "CONV at pc=" + std::to_string(pc) +
                                                " does not depend on LD_WGT at pc=" + std::to_string(it->pc));
                    }
                    break;
                }
            }
            wgt_reads.push_back({pc, qi, my_qpos, w_lo, w_hi});

            if ((d.get("op_flags") & isa::FLAG_BIAS_EN) != 0) {
                uint64_t b_lo = d.get("bias_wbase") * 32ULL;
                uint64_t b_sz = d.get("cout_blks") *
                                (((d.get("op_flags") & isa::FLAG_PER_CH) != 0) ? 96ULL : 32ULL);
                uint64_t b_hi = b_lo + b_sz;
                for (auto it = wgt_writes.rbegin(); it != wgt_writes.rend(); ++it) {
                    if (ranges_overlap(b_lo, b_hi, it->lo, it->hi)) {
                        if (!reaches(clk, it->q, it->qpos)) {
                            throw CompilerError("ANF_E_DEP_BIAS_RAW",
                                                "CONV bias at pc=" + std::to_string(pc) +
                                                    " does not depend on LD_WGT at pc=" + std::to_string(it->pc));
                        }
                        break;
                    }
                }
                wgt_reads.push_back({pc, qi, my_qpos, b_lo, b_hi});
            }
        }

        // LUT slot consumer check (applies to CONV with FLAG_ACT_LUT and VEC ACT_LUT / FLAG_ACT_LUT)
        if (reads_lut_slot(d)) {
            uint64_t s = d.get("lut_slot");
            if (s >= 8 || !slots[s].initialized) {
                throw CompilerError("ANF_E_LUT_UNINIT_SLOT",
                                    "Consumer at pc=" + std::to_string(pc) + " reads uninitialized lut_slot=" +
                                        std::to_string(s));
            }
            if (!reaches(clk, 3, slots[s].load_vec_qpos)) {
                throw CompilerError("ANF_E_DEP_SLOT_RAW",
                                    "Consumer at pc=" + std::to_string(pc) + " reads slot " + std::to_string(s) +
                                        " without dependency on LOAD_LUT at pc=" + std::to_string(slots[s].load_pc));
            }
            if (opts.verify_lut_ids && expected_lut_ids[pc] != kNoLut &&
                slots[s].loaded_lut_id != expected_lut_ids[pc]) {
                throw CompilerError("ANF_E_LUT_ID_MISMATCH",
                                    "Consumer at pc=" + std::to_string(pc) + " expected LutId=" +
                                        std::to_string(expected_lut_ids[pc]) + " but slot " + std::to_string(s) +
                                        " holds LutId=" + std::to_string(slots[s].loaded_lut_id));
            }
            slots[s].last_reader_qpos[qi] = my_qpos;
            slots[s].last_reader_pc[qi] = pc;
        }

        clk[qi] = my_qpos;
        q_clocks[qi].push_back(clk);
        q_len[qi] = my_qpos;
    }

    return summary;
}

}  // namespace anf
