#include "anf/lut_planner.hpp"
#include "anf/diagnostics.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <set>

namespace anf {

namespace {

bool is_repack_vec(const isa::DecodedCmd& d) {
    if (d.q_class() != isa::VEC) return false;
    uint8_t op = d.sub_op();
    return op == isa::OP_G_RESIZE_NEAREST || op == isa::OP_G_CONCAT || op == isa::OP_G_DEPTH2SPACE;
}

bool cmd_reads_lut(const isa::DecodedCmd& d) {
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

}  // namespace

BeladyPlanResult plan_belady_min_slots(const std::vector<LutId>& access_trace, int num_slots) {
    if (num_slots < 1 || num_slots > 8) {
        throw CompilerError("ANF_E_LUT_PLAN", "Invalid physical LUT slot count: " + std::to_string(num_slots));
    }

    const size_t n = access_trace.size();
    const size_t kInf = std::numeric_limits<size_t>::max();

    // Reverse scan to compute exact next-use position for every access
    std::vector<size_t> next_use(n, kInf);
    std::map<LutId, size_t> last_seen;
    for (size_t i = n; i > 0; --i) {
        size_t idx = i - 1;
        LutId id = access_trace[idx];
        auto it = last_seen.find(id);
        if (it != last_seen.end()) next_use[idx] = it->second;
        last_seen[id] = idx;
    }

    std::vector<LutId> slot_to_lut(static_cast<size_t>(num_slots), kNoLut);
    std::vector<size_t> slot_next_use(static_cast<size_t>(num_slots), kInf);
    std::map<LutId, int> lut_to_slot;
    std::set<LutId> ever_loaded;
    std::set<LutId> unique_used;
    uint32_t phys_mask = 0;

    auto check_bijection = [&]() {
        size_t occupied = 0;
        for (int s = 0; s < num_slots; ++s) {
            LutId id = slot_to_lut[static_cast<size_t>(s)];
            if (id != kNoLut) {
                ++occupied;
                auto it = lut_to_slot.find(id);
                if (it == lut_to_slot.end() || it->second != s) {
                    throw CompilerError("ANF_E_LUT_PLAN", "Corrupted LutId <-> slot bijection");
                }
            }
        }
        if (occupied != lut_to_slot.size()) {
            throw CompilerError("ANF_E_LUT_PLAN", "Mismatched LutId <-> slot occupancy");
        }
    };

    BeladyPlanResult res;
    res.steps.reserve(n);

    for (size_t i = 0; i < n; ++i) {
        LutId id = access_trace[i];
        if (id < 0) {
            throw CompilerError("ANF_E_LUT_PLAN", "Invalid negative LutId in access trace");
        }
        unique_used.insert(id);

        BeladyStep step;
        step.lut_id = id;

        auto it = lut_to_slot.find(id);
        if (it != lut_to_slot.end()) {
            int s = it->second;
            slot_next_use[static_cast<size_t>(s)] = next_use[i];
            step.phys_slot = s;
            step.miss = false;
        } else {
            // Miss: pick lowest empty slot first, otherwise slot with farthest next-use (tie-break smallest slot)
            int chosen = -1;
            for (int s = 0; s < num_slots; ++s) {
                if (slot_to_lut[static_cast<size_t>(s)] == kNoLut) {
                    chosen = s;
                    break;
                }
            }
            if (chosen < 0) {
                chosen = 0;
                for (int s = 1; s < num_slots; ++s) {
                    if (slot_next_use[static_cast<size_t>(s)] > slot_next_use[static_cast<size_t>(chosen)]) {
                        chosen = s;
                    }
                }
            }

            LutId evicted = slot_to_lut[static_cast<size_t>(chosen)];
            if (evicted != kNoLut) {
                lut_to_slot.erase(evicted);
                ++res.lut_reloads;
            }
            bool refetch = ever_loaded.count(id) > 0;
            if (refetch) ++res.lut_refetches;
            ever_loaded.insert(id);

            slot_to_lut[static_cast<size_t>(chosen)] = id;
            slot_next_use[static_cast<size_t>(chosen)] = next_use[i];
            lut_to_slot[id] = chosen;
            phys_mask |= (1u << chosen);
            ++res.lut_loads;

            step.phys_slot = chosen;
            step.miss = true;
            step.evicted_lut_id = evicted;
            step.refetch = refetch;
        }

        check_bijection();
        res.steps.push_back(step);
    }

    res.lut_unique = unique_used.size();
    for (int s = 0; s < num_slots; ++s) {
        if ((phys_mask >> s) & 1u) ++res.lut_pages;
    }
    return res;
}

LutLoweringOutput lower_virtual_luts_belady(
    const std::vector<VirtualCommand>& vcmds,
    const LutPool& pool,
    const WgtStagingLayout& layout,
    const std::function<uint64_t(const std::array<int8_t, 256>&)>& alloc_lut_ddr,
    VCmdId& next_vcmd_id) {
    // 1. Validate virtual commands and extract LUT consumer trace
    std::vector<size_t> consumer_indices;
    std::vector<LutId> trace;
    for (size_t i = 0; i < vcmds.size(); ++i) {
        const auto& vc = vcmds[i];
        auto dec = isa::decode(vc.raw);
        if (is_repack_vec(dec)) {
            if ((dec.get("op_flags") & isa::FLAG_ACT_LUT) != 0 || vc.lut_id != kNoLut) {
                throw CompilerError("ANF_E_REPACK_LUT",
                                    "Repack op (Resize/Concat/Slice/Depth2Space) does not support hardware ACT_LUT");
            }
        }
        bool needs_lut = cmd_reads_lut(dec);
        if (needs_lut) {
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

    // 2. Run Belady MIN offline allocator over the finalized consumer trace
    auto plan = plan_belady_min_slots(trace, 8);

    // 3. Emit lowered stream with on-demand LD_WGT + LOAD_LUT (single staging slot in M1)
    LutLoweringOutput out;
    out.report.lut_unique = plan.lut_unique;
    out.report.lut_pages = plan.lut_pages;
    out.report.lut_loads = plan.lut_loads;
    out.report.lut_reloads = plan.lut_reloads;
    out.report.lut_refetches = plan.lut_refetches;
    out.lowered.reserve(vcmds.size() + plan.lut_loads * 2);

    const int staging_slot = 0;
    const int dma_rel = layout.slot_dma_rel(staging_slot);
    const int lut_wbase = layout.slot_lut_wbase(staging_slot);
    const uint64_t wgt_half = (dma_rel >= kWgtHalfSize) ? 1ULL : 0ULL;

    size_t trace_pos = 0;
    for (size_t i = 0; i < vcmds.size(); ++i) {
        VirtualCommand cur = vcmds[i];
        if (trace_pos < consumer_indices.size() && consumer_indices[trace_pos] == i) {
            const auto& step = plan.steps[trace_pos++];
            if (step.miss) {
                uint64_t ddr_addr = alloc_lut_ddr(pool.get(step.lut_id));

                // LD_WGT into staging slot
                VirtualCommand ld_vc;
                ld_vc.id = ++next_vcmd_id;
                ld_vc.raw = isa::encode(isa::LD, 0, {
                    {"space", 1ULL},
                    {"wgt_half", wgt_half},
                    {"ddr_offset", ddr_addr},
                    {"sram_addr", static_cast<uint64_t>(dma_rel)},
                    {"xfer_bytes", static_cast<uint64_t>(kLutBytes)},
                });
                ld_vc.lut_id = step.lut_id;
                ld_vc.layer_idx = cur.layer_idx;
                ld_vc.strip_idx = cur.strip_idx;
                ld_vc.is_lut_dma = true;
                ld_vc.staging_slot = staging_slot;
                ld_vc.note = "lut_dma";
                size_t ld_pc = out.lowered.size();
                out.lowered.push_back(std::move(ld_vc));

                // VEC OP_G_LOAD_LUT from staging slot into physical page
                VirtualCommand load_vc;
                load_vc.id = ++next_vcmd_id;
                load_vc.raw = isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
                    {"lut_slot", static_cast<uint64_t>(step.phys_slot)},
                    {"lut_wbase", static_cast<uint64_t>(lut_wbase)},
                });
                load_vc.lut_id = step.lut_id;
                load_vc.layer_idx = cur.layer_idx;
                load_vc.strip_idx = cur.strip_idx;
                load_vc.is_lut_load = true;
                load_vc.staging_slot = staging_slot;
                load_vc.assigned_phys_slot = step.phys_slot;
                load_vc.note = (step.evicted_lut_id == kNoLut) ? "lut_cold_load" : "lut_evict_reload";
                size_t load_pc = out.lowered.size();
                out.lowered.push_back(std::move(load_vc));

                ++out.report.lut_dma_commands;
                out.report.lut_rd_bytes += kLutBytes;
                out.report.events.push_back({
                    ld_pc,
                    load_pc,
                    step.lut_id,
                    step.phys_slot,
                    step.evicted_lut_id,
                    dma_rel,
                    cur.layer_idx,
                    cur.strip_idx,
                    (step.evicted_lut_id == kNoLut) ? "cold_miss" : "capacity_evict",
                });
            }

            // Bind chosen physical slot into the consumer command's RawWord
            auto dec = isa::decode(cur.raw);
            dec.set("lut_slot", static_cast<uint64_t>(step.phys_slot));
            cur.raw = isa::encode(dec.q_class(), dec.sub_op(), dec.fields);
            cur.assigned_phys_slot = step.phys_slot;
            out.report.trace.push_back({
                out.lowered.size(),
                cur.layer_idx,
                cur.strip_idx,
                step.lut_id,
                step.phys_slot,
                step.miss,
            });
        }
        out.lowered.push_back(std::move(cur));
    }

    return out;
}

}  // namespace anf
