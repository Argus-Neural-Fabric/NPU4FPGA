#ifndef ANF_LUT_PLANNER_HPP
#define ANF_LUT_PLANNER_HPP

#include "anf/command_ir.hpp"

#include <functional>
#include <vector>

namespace anf {

struct BeladyStep {
    LutId lut_id = kNoLut;
    int phys_slot = -1;
    bool miss = false;
    LutId evicted_lut_id = kNoLut;
    bool refetch = false;
};

struct BeladyPlanResult {
    std::vector<BeladyStep> steps;
    size_t lut_unique = 0;
    size_t lut_pages = 0;
    size_t lut_loads = 0;
    size_t lut_reloads = 0;
    size_t lut_refetches = 0;
};

// Pure offline Belady MIN slot allocator on a logical LutId access sequence.
BeladyPlanResult plan_belady_min_slots(const std::vector<LutId>& access_trace, int num_slots = 8);

// Lower VirtualCommand stream by inserting on-demand LD_WGT + LOAD_LUT and binding physical slots 0..7.
struct LutLoweringOutput {
    std::vector<VirtualCommand> lowered;
    LutPlanReport report;
};

LutLoweringOutput lower_virtual_luts_belady(
    const std::vector<VirtualCommand>& vcmds,
    const LutPool& pool,
    const WgtStagingLayout& layout,
    const std::function<uint64_t(const std::array<int8_t, 256>&)>& alloc_lut_ddr,
    VCmdId& next_vcmd_id);

}  // namespace anf

#endif  // ANF_LUT_PLANNER_HPP
