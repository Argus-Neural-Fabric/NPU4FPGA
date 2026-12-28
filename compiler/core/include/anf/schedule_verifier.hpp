#ifndef ANF_SCHEDULE_VERIFIER_HPP
#define ANF_SCHEDULE_VERIFIER_HPP

#include "anf/anf_isa.hpp"
#include "anf/command_ir.hpp"

#include <cstdint>
#include <vector>

namespace anf {

struct ScheduleVerifyOptions {
    bool enforce_half_policy = true;   // Default allocator policy: LD_WGT stays within 256 KiB half & matches wgt_half
    bool verify_lut_ids = false;       // When expected_lut_ids supplied, verify slot holds exact logical LutId
    bool verify_dep_closure = true;    // Verify all WGT/LUT/slot hazards are transitively ordered by encoded deps
    uint64_t max_instructions = 65536; // 2 MiB program slot / 32 B per instruction
};

struct ScheduleVerifySummary {
    size_t total_instructions = 0;
    size_t load_lut_count = 0;
    size_t distinct_lut_pages = 0;
    size_t wgt_ld_count = 0;
};

// Independent post-schedule checker reconstructing per-queue and cross-queue dependency closure
// directly from final encoded instructions. Throws CompilerError with specific diagnostic codes on violation.
ScheduleVerifySummary verify_scheduled_stream(
    const std::vector<isa::DecodedCmd>& stream,
    const ScheduleVerifyOptions& opts = {},
    const std::vector<LutId>& expected_lut_ids = {});

}  // namespace anf

#endif  // ANF_SCHEDULE_VERIFIER_HPP
