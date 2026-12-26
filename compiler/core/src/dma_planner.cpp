#include "anf/dma_planner.hpp"
#include "anf/diagnostics.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace anf {

namespace {

bool is_repack_vec_cmd(const isa::DecodedCmd& d) {
    if (d.q_class() != isa::VEC) return false;
    uint8_t op = d.sub_op();
    return op == isa::OP_G_RESIZE_NEAREST || op == isa::OP_G_CONCAT || op == isa::OP_G_DEPTH2SPACE;
}

bool cmd_reads_lut_slot(const isa::DecodedCmd& d) {
    uint8_t q = d.q_class();
    if (q == isa::CONV) {
        return (d.get("op_flags") & isa::FLAG_ACT_LUT) != 0;
    }
    if (q == isa::VEC) {
        uint8_t op = d.sub_op();
        if (op == isa::OP_G_LOAD_LUT) return false;
        return (op == isa::OP_G_ACT_LUT) || ((d.get("op_flags") & isa::FLAG_ACT_LUT) != 0);
    }
    return false;
}

inline uint8_t raw_q_class(const isa::RawWord& raw) {
    return static_cast<uint8_t>(raw[0] & 0x0Fu);
}

}  // namespace

LutPrefetchMode parse_lut_prefetch_mode(const std::string& mode) {
    if (mode.empty() || mode == "off" || mode == "none" || mode == "ondemand" || mode == "b2") {
        return LutPrefetchMode::Off;
    }
    if (mode == "k1" || mode == "k1_early" || mode == "early" || mode == "b3a") {
        return LutPrefetchMode::K1Early;
    }
    if (mode == "k2" || mode == "k2_pingpong" || mode == "pingpong" || mode == "b3b") {
        return LutPrefetchMode::K2PingPong;
    }
    throw CompilerError("ANF_E_CLI_ARG",
                        "Invalid lut_prefetch mode '" + mode + "' (expected off, k1, k2, or auto)");
}

std::string lut_prefetch_mode_name(LutPrefetchMode mode) {
    switch (mode) {
        case LutPrefetchMode::Off: return "off";
        case LutPrefetchMode::K1Early: return "k1_early";
        case LutPrefetchMode::K2PingPong: return "k2_pingpong";
    }
    return "off";
}

int required_staging_slots(LutPrefetchMode mode) {
    return (mode == LutPrefetchMode::K2PingPong) ? 2 : 1;
}

LutLoweringOutput lower_virtual_luts_with_prefetch(
    const std::vector<VirtualCommand>& vcmds,
    const LutPool& pool,
    const WgtStagingLayout& layout,
    LutPrefetchMode mode,
    const std::function<uint64_t(const std::array<int8_t, 256>&)>& alloc_lut_ddr,
    VCmdId& next_vcmd_id,
    int max_intervening_ld) {
    if (mode == LutPrefetchMode::Off) {
        return lower_virtual_luts_belady(vcmds, pool, layout, alloc_lut_ddr, next_vcmd_id);
    }

    const int k_slots = required_staging_slots(mode);
    if (layout.k_slots < k_slots) {
        throw CompilerError("ANF_E_WGT_STAGING",
                            "WgtStagingLayout k_slots=" + std::to_string(layout.k_slots) +
                                " is smaller than required " + std::to_string(k_slots) +
                                " for mode " + lut_prefetch_mode_name(mode));
    }
    if (max_intervening_ld < 0) max_intervening_ld = 0;

    // 1. Validate virtual commands and collect LUT consumer trace
    std::vector<size_t> consumer_indices;
    std::vector<LutId> trace;
    std::vector<uint8_t> orig_q(vcmds.size(), 0);
    for (size_t i = 0; i < vcmds.size(); ++i) {
        const auto& vc = vcmds[i];
        auto dec = isa::decode(vc.raw);
        orig_q[i] = dec.q_class();
        if (is_repack_vec_cmd(dec)) {
            if ((dec.get("op_flags") & isa::FLAG_ACT_LUT) != 0 || vc.lut_id != kNoLut) {
                throw CompilerError("ANF_E_REPACK_LUT",
                                    "Repack op (Resize/Concat/Slice/Depth2Space) does not support hardware ACT_LUT");
            }
        }
        if (cmd_reads_lut_slot(dec)) {
            if (vc.lut_id < 0 || static_cast<size_t>(vc.lut_id) >= pool.size()) {
                throw CompilerError("ANF_E_LUT_UNBOUND",
                                    "LUT-consuming command missing valid logical LutId");
            }
            consumer_indices.push_back(i);
            trace.push_back(vc.lut_id);
        } else if (vc.lut_id != kNoLut && !vc.is_lut_dma && !vc.is_lut_load) {
            throw CompilerError("ANF_E_LUT_PLAN", "Non-LUT command unexpectedly carries logical LutId");
        }
    }

    // 2. Run Belady MIN offline slot allocator
    auto plan = plan_belady_min_slots(trace, 8);

    // 3. Build bound copies of original commands and record each miss with exact safety bounds
    std::vector<VirtualCommand> bound = vcmds;
    struct MissSpec {
        size_t miss_idx = 0;
        size_t cons_orig_idx = 0;
        LutId lut_id = kNoLut;
        int phys_slot = -1;
        LutId evicted_lut_id = kNoLut;
        int staging_slot = 0;
        int min_load_orig_idx = 0;  // Strictly after last reader of evicted physical slot
        int layer_idx = -1;
        int strip_idx = -1;
    };

    std::vector<MissSpec> misses;
    std::array<int, 8> last_reader_of_phys;
    last_reader_of_phys.fill(-1);

    for (size_t t = 0; t < consumer_indices.size(); ++t) {
        size_t ci = consumer_indices[t];
        const auto& step = plan.steps[t];
        if (step.miss) {
            MissSpec ms;
            ms.miss_idx = misses.size();
            ms.cons_orig_idx = ci;
            ms.lut_id = step.lut_id;
            ms.phys_slot = step.phys_slot;
            ms.evicted_lut_id = step.evicted_lut_id;
            ms.staging_slot = static_cast<int>(ms.miss_idx % static_cast<size_t>(k_slots));
            ms.min_load_orig_idx = last_reader_of_phys[static_cast<size_t>(step.phys_slot)] + 1;
            ms.layer_idx = bound[ci].layer_idx;
            ms.strip_idx = bound[ci].strip_idx;
            misses.push_back(ms);
        }
        auto dec = isa::decode(bound[ci].raw);
        dec.set("lut_slot", static_cast<uint64_t>(step.phys_slot));
        bound[ci].raw = isa::encode(dec.q_class(), dec.sub_op(), dec.fields);
        bound[ci].assigned_phys_slot = step.phys_slot;
        last_reader_of_phys[static_cast<size_t>(step.phys_slot)] = static_cast<int>(ci);
    }

    // 4. Incrementally place LD_WGT(m) and LOAD_LUT(m) into a unified stream while maintaining
    //    exact safety invariants:
    //    - LOAD_LUT(m) > last reader of phys_slot(m), LOAD_LUT(m) <= cons(m),
    //      LOAD_LUT(m) > LOAD_LUT(m-1) (monotone VEC load order),
    //      hoists past contiguous non-compute (LD/ST/CTRL) instructions immediately preceding cons(m).
    //    - LD_WGT(m) > prev LOAD_LUT using SAME staging_slot k, LD_WGT(m) <= LOAD_LUT(m),
    //      and hoists backward across up to `max_intervening_ld` LD commands (default 2 => exact dep_ld in {1,2,3})
    //      AND across preceding CONV/VEC/ST commands (to overlap 256B DMA with compute!),
    //      without ever pushing any earlier LOAD_LUT's LD distance past `max_intervening_ld`.
    //
    //    We represent the stream as a vector of StreamNode so we can inspect exact live LD counts!
    struct StreamNode {
        bool is_orig = true;
        size_t orig_idx = 0;  // valid if is_orig
        int miss_idx = -1;    // valid if !is_orig
        bool is_ld = false;
        bool is_load = false;
        VirtualCommand vc;
    };

    std::vector<StreamNode> stream;
    stream.reserve(bound.size() + misses.size() * 2);
    std::vector<size_t> orig_to_pos(bound.size(), 0);
    for (size_t i = 0; i < bound.size(); ++i) {
        orig_to_pos[i] = i;
        StreamNode nd;
        nd.is_orig = true;
        nd.orig_idx = i;
        nd.vc = bound[i];
        stream.push_back(std::move(nd));
    }

    auto find_orig_pos = [&](size_t orig_idx) -> size_t {
        // Scan forward from cached hint (insertions only shift elements right)
        size_t p = orig_to_pos[orig_idx];
        while (p < stream.size() && !(stream[p].is_orig && stream[p].orig_idx == orig_idx)) {
            ++p;
        }
        orig_to_pos[orig_idx] = p;
        return p;
    };

    std::vector<size_t> miss_ld_pos(misses.size(), 0);
    std::vector<size_t> miss_load_pos(misses.size(), 0);
    std::vector<bool> miss_placed(misses.size(), false);
    std::vector<int> prev_load_miss_of_stg(static_cast<size_t>(k_slots), -1);
    std::array<int, 8> prev_load_miss_of_phys;
    prev_load_miss_of_phys.fill(-1);
    int prev_load_miss_any = -1;

    auto shift_positions_after = [&](size_t ins_pos) {
        for (size_t k = 0; k < misses.size(); ++k) {
            if (!miss_placed[k]) continue;
            if (miss_ld_pos[k] >= ins_pos) ++miss_ld_pos[k];
            if (miss_load_pos[k] >= ins_pos) ++miss_load_pos[k];
        }
    };

    auto count_lds_between = [&](size_t ld_pos, size_t load_pos) -> int {
        int cnt = 0;
        for (size_t p = ld_pos + 1; p < load_pos; ++p) {
            if (raw_q_class(stream[p].vc.raw) == isa::LD) ++cnt;
        }
        return cnt;
    };

    size_t hoisted_ld_count = 0;
    size_t hoisted_load_count = 0;

    for (size_t m = 0; m < misses.size(); ++m) {
        const auto& ms = misses[m];
        size_t cons_pos = find_orig_pos(ms.cons_orig_idx);

        // Compute minimum legal stream index for LOAD_LUT(m)
        size_t min_load_pos = 0;
        if (ms.min_load_orig_idx > 0) {
            min_load_pos = find_orig_pos(static_cast<size_t>(ms.min_load_orig_idx - 1)) + 1;
        }
        if (prev_load_miss_any >= 0) {
            min_load_pos = std::max(min_load_pos, miss_load_pos[static_cast<size_t>(prev_load_miss_any)] + 1);
        }
        if (prev_load_miss_of_phys[static_cast<size_t>(ms.phys_slot)] >= 0) {
            min_load_pos = std::max(
                min_load_pos,
                miss_load_pos[static_cast<size_t>(prev_load_miss_of_phys[static_cast<size_t>(ms.phys_slot)])] + 1);
        }
        int prev_stg_m = prev_load_miss_of_stg[static_cast<size_t>(ms.staging_slot)];
        if (prev_stg_m >= 0) {
            min_load_pos = std::max(min_load_pos, miss_load_pos[static_cast<size_t>(prev_stg_m)] + 1);
        }
        if (min_load_pos > cons_pos) min_load_pos = cons_pos;

        auto has_compute_between = [&](size_t a_excl, size_t b_excl) -> bool {
            for (size_t p = a_excl + 1; p < b_excl; ++p) {
                uint8_t q = raw_q_class(stream[p].vc.raw);
                if (q == isa::CONV || (q == isa::VEC && !stream[p].is_load)) {
                    return true;
                }
            }
            return false;
        };

        // Hoist LOAD_LUT(m) backward past contiguous non-compute (LD/ST/CTRL) ops before cons_pos
        // so LOAD_LUT overlaps with DMA windows and never sits behind next-strip LD_2D prefetches!
        // Guard: do NOT hoist LOAD_LUT(m) ahead of an original LD if doing so would force LD_WGT(m)
        // (which has a WAR dep_vec on prev_stg_m) ahead of that independent LD before prev_stg_m retires.
        size_t load_ins = cons_pos;
        while (load_ins > min_load_pos) {
            const auto& prev_nd = stream[load_ins - 1];
            uint8_t prev_q = raw_q_class(prev_nd.vc.raw);
            if (prev_q == isa::CONV || prev_q == isa::VEC || prev_q == isa::CTRL) {
                break;
            }
            if (prev_stg_m >= 0 && prev_nd.is_orig && prev_q == isa::LD) {
                if (!has_compute_between(miss_load_pos[static_cast<size_t>(prev_stg_m)], load_ins - 1)) {
                    break;
                }
            }
            --load_ins;
        }

        // Compute minimum legal stream index for LD_WGT(m):
        // Must be strictly after the previous LOAD_LUT that read the SAME staging slot k!
        size_t min_ld_pos = 0;
        if (prev_stg_m >= 0) {
            min_ld_pos = miss_load_pos[static_cast<size_t>(prev_stg_m)] + 1;
        }
        // Keep LD_WGT(m) after previous miss's LD_WGT so LD ordering stays clean & predictable
        if (m > 0 && miss_placed[m - 1]) {
            min_ld_pos = std::max(min_ld_pos, miss_ld_pos[m - 1] + 1);
        }
        if (min_ld_pos > load_ins) min_ld_pos = load_ins;

        // Hoist LD_WGT(m) backward from load_ins toward min_ld_pos:
        //  - At most `max_intervening_ld` (2) LD commands between LD_WGT(m) and LOAD_LUT(m)
        //  - Never push any already-placed LOAD_LUT(prev)'s own LD distance past `max_intervening_ld`
        //  - Never jump a dep_vec-constrained LD_WGT(m) ahead of an independent original LD unless
        //    a compute op already separates prev_stg_m's LOAD_LUT from the target position
        //  - Allow hopping across up to 2 preceding compute ops (CONV/VEC) to hide the 48-cycle DMA
        size_t ld_ins = load_ins;
        int cur_ld_gap = 0;
        int compute_hops = 0;
        const int max_compute_hops = 2;

        while (ld_ins > min_ld_pos) {
            const auto& prev_nd = stream[ld_ins - 1];
            uint8_t prev_q = raw_q_class(prev_nd.vc.raw);
            if (prev_q == isa::CTRL) break;
            int next_ld_gap = cur_ld_gap + ((prev_q == isa::LD) ? 1 : 0);
            if (next_ld_gap > max_intervening_ld) break;
            if ((prev_q == isa::CONV || prev_q == isa::VEC) && compute_hops >= max_compute_hops) break;
            if (prev_stg_m >= 0 && prev_nd.is_orig && prev_q == isa::LD) {
                if (!has_compute_between(miss_load_pos[static_cast<size_t>(prev_stg_m)], ld_ins - 1)) {
                    break;
                }
            }

            // Check that inserting an LD at (ld_ins - 1) does not push any earlier miss's LD->LOAD gap > max_intervening_ld
            size_t cand_pos = ld_ins - 1;
            bool breaks_earlier = false;
            for (size_t prev_m = 0; prev_m < m; ++prev_m) {
                if (!miss_placed[prev_m]) continue;
                if (miss_ld_pos[prev_m] < cand_pos && cand_pos <= miss_load_pos[prev_m]) {
                    if (count_lds_between(miss_ld_pos[prev_m], miss_load_pos[prev_m]) + 1 > max_intervening_ld) {
                        breaks_earlier = true;
                        break;
                    }
                }
            }
            if (breaks_earlier) break;

            --ld_ins;
            cur_ld_gap = next_ld_gap;
            if (prev_q == isa::CONV || prev_q == isa::VEC) ++compute_hops;
        }

        // Construct LD_WGT and LOAD_LUT VirtualCommands
        const int dma_rel = layout.slot_dma_rel(ms.staging_slot);
        const int lut_wbase = layout.slot_lut_wbase(ms.staging_slot);
        const uint64_t wgt_half = (dma_rel >= kWgtHalfSize) ? 1ULL : 0ULL;
        uint64_t ddr_addr = alloc_lut_ddr(pool.get(ms.lut_id));

        VirtualCommand ld_vc;
        ld_vc.id = ++next_vcmd_id;
        ld_vc.raw = isa::encode(isa::LD, 0, {
            {"space", 1ULL},
            {"wgt_half", wgt_half},
            {"ddr_offset", ddr_addr},
            {"sram_addr", static_cast<uint64_t>(dma_rel)},
            {"xfer_bytes", static_cast<uint64_t>(kLutBytes)},
        });
        ld_vc.lut_id = ms.lut_id;
        ld_vc.layer_idx = ms.layer_idx;
        ld_vc.strip_idx = ms.strip_idx;
        ld_vc.is_lut_dma = true;
        ld_vc.staging_slot = ms.staging_slot;
        ld_vc.note = (ld_ins < load_ins) ? "lut_dma_prefetch" : "lut_dma";

        VirtualCommand load_vc;
        load_vc.id = ++next_vcmd_id;
        load_vc.raw = isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
            {"lut_slot", static_cast<uint64_t>(ms.phys_slot)},
            {"lut_wbase", static_cast<uint64_t>(lut_wbase)},
        });
        load_vc.lut_id = ms.lut_id;
        load_vc.layer_idx = ms.layer_idx;
        load_vc.strip_idx = ms.strip_idx;
        load_vc.is_lut_load = true;
        load_vc.staging_slot = ms.staging_slot;
        load_vc.assigned_phys_slot = ms.phys_slot;
        load_vc.note = (ms.evicted_lut_id == kNoLut) ? "lut_cold_load" : "lut_evict_reload";

        if (ld_ins < cons_pos) ++hoisted_ld_count;
        if (load_ins < cons_pos) ++hoisted_load_count;

        // Insert LD_WGT at ld_ins first, then LOAD_LUT at (load_ins + 1)
        StreamNode ld_nd;
        ld_nd.is_orig = false;
        ld_nd.miss_idx = static_cast<int>(m);
        ld_nd.is_ld = true;
        ld_nd.vc = std::move(ld_vc);
        stream.insert(stream.begin() + static_cast<ptrdiff_t>(ld_ins), std::move(ld_nd));
        shift_positions_after(ld_ins);

        size_t final_load_pos = load_ins + 1;
        StreamNode load_nd;
        load_nd.is_orig = false;
        load_nd.miss_idx = static_cast<int>(m);
        load_nd.is_load = true;
        load_nd.vc = std::move(load_vc);
        stream.insert(stream.begin() + static_cast<ptrdiff_t>(final_load_pos), std::move(load_nd));
        shift_positions_after(final_load_pos);

        miss_ld_pos[m] = ld_ins;
        miss_load_pos[m] = final_load_pos;
        miss_placed[m] = true;
        prev_load_miss_of_stg[static_cast<size_t>(ms.staging_slot)] = static_cast<int>(m);
        prev_load_miss_of_phys[static_cast<size_t>(ms.phys_slot)] = static_cast<int>(m);
        prev_load_miss_any = static_cast<int>(m);
    }

    // 5. Assemble final LutLoweringOutput & exact report
    LutLoweringOutput out;
    out.report.lut_unique = plan.lut_unique;
    out.report.lut_pages = plan.lut_pages;
    out.report.lut_loads = plan.lut_loads;
    out.report.lut_reloads = plan.lut_reloads;
    out.report.lut_refetches = plan.lut_refetches;
    out.report.lut_dma_commands = misses.size();
    out.report.lut_rd_bytes = static_cast<uint64_t>(misses.size()) * static_cast<uint64_t>(kLutBytes);
    out.report.prefetch_mode = lut_prefetch_mode_name(mode);
    out.report.lut_hoisted_ld_count = hoisted_ld_count;
    out.report.lut_hoisted_load_count = hoisted_load_count;

    out.lowered.reserve(stream.size());
    size_t trace_pos = 0;
    for (size_t p = 0; p < stream.size(); ++p) {
        if (stream[p].is_orig &&
            trace_pos < consumer_indices.size() &&
            consumer_indices[trace_pos] == stream[p].orig_idx) {
            const auto& step = plan.steps[trace_pos++];
            out.report.trace.push_back({
                p,
                stream[p].vc.layer_idx,
                stream[p].vc.strip_idx,
                step.lut_id,
                step.phys_slot,
                step.miss,
            });
        }
        out.lowered.push_back(std::move(stream[p].vc));
    }

    out.report.events.reserve(misses.size());
    for (size_t m = 0; m < misses.size(); ++m) {
        const auto& ms = misses[m];
        out.report.events.push_back({
            miss_ld_pos[m],
            miss_load_pos[m],
            ms.lut_id,
            ms.phys_slot,
            ms.evicted_lut_id,
            layout.slot_dma_rel(ms.staging_slot),
            ms.layer_idx,
            ms.strip_idx,
            (ms.evicted_lut_id == kNoLut) ? "cold_miss" : "capacity_evict",
        });
    }

    return out;
}

}  // namespace anf
