#ifndef ANF_DMA_PLANNER_HPP
#define ANF_DMA_PLANNER_HPP

#include "anf/command_ir.hpp"
#include "anf/lut_planner.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace anf {

enum class LutPrefetchMode {
    Off = 0,         // B2: K=1 on-demand LD_WGT + LOAD_LUT immediately before consumer
    K1Early = 1,     // B3a: K=1 single staging slot (0x3FF00), early hoist within dep_ld<=3
    K2PingPong = 2,  // B3b: K=2 dual staging slots (0x3FE00, 0x3FF00), ping-pong hoist
};

LutPrefetchMode parse_lut_prefetch_mode(const std::string& mode);
std::string lut_prefetch_mode_name(LutPrefetchMode mode);
int required_staging_slots(LutPrefetchMode mode);

// Lower virtual LUT accesses via Belady MIN and apply M3 LUT DMA/LOAD hoisting
// according to the selected prefetch mode and WgtStagingLayout.
LutLoweringOutput lower_virtual_luts_with_prefetch(
    const std::vector<VirtualCommand>& vcmds,
    const LutPool& pool,
    const WgtStagingLayout& layout,
    LutPrefetchMode mode,
    const std::function<uint64_t(const std::array<int8_t, 256>&)>& alloc_lut_ddr,
    VCmdId& next_vcmd_id,
    int max_intervening_ld = 2);

}  // namespace anf

#endif  // ANF_DMA_PLANNER_HPP
