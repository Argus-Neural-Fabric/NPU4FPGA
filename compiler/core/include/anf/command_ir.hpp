#ifndef ANF_COMMAND_IR_HPP
#define ANF_COMMAND_IR_HPP

#include "anf/anf_isa.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace anf {

using LutId = int;
using VCmdId = uint64_t;

constexpr LutId kNoLut = -1;
constexpr VCmdId kNoVCmd = 0;

constexpr int kActBank0Base  = 0x000000;
constexpr int kActBank1Base  = 0x100000;
constexpr int kActBankSize   = 524288;  // 512 KiB
constexpr int kWgtPingBase   = 0x080000;
constexpr int kWgtPongBase   = 0x0C0000;
constexpr int kWgtHalfSize   = 262144;  // 256 KiB
constexpr int kWgtTotalSize  = 524288;  // 512 KiB
constexpr int kLutBytes      = 256;

// Single source of truth deriving staging addresses and WGT half capacities for K staging slots.
struct WgtStagingLayout {
    int k_slots = 1;  // M1 default: K = 1 (PING tail 256 B @ 0x0BFF00)

    explicit WgtStagingLayout(int k = 1) : k_slots(k) {}

    int staging_bytes() const { return k_slots * kLutBytes; }
    int ping_usable() const { return kWgtHalfSize - staging_bytes(); }
    int pong_usable() const { return kWgtHalfSize; }
    int half_usable(int half) const { return (half == 0) ? ping_usable() : pong_usable(); }

    int slot_sram_abs(int slot_idx = 0) const {
        return kWgtPingBase + ping_usable() + slot_idx * kLutBytes;
    }
    int slot_dma_rel(int slot_idx = 0) const {
        return ping_usable() + slot_idx * kLutBytes;
    }
    int slot_lut_wbase(int slot_idx = 0) const {
        return slot_dma_rel(slot_idx) / 32;
    }
};

// Exact 256-byte content-deduplicated pool of logical LUT tables.
class LutPool {
public:
    LutId intern(const std::array<int8_t, 256>& table) {
        std::string key(reinterpret_cast<const char*>(table.data()), 256);
        auto it = key_to_id_.find(key);
        if (it != key_to_id_.end()) {
            return it->second;
        }
        LutId id = static_cast<LutId>(tables_.size());
        tables_.push_back(table);
        key_to_id_.emplace(std::move(key), id);
        return id;
    }

    const std::array<int8_t, 256>& get(LutId id) const { return tables_.at(static_cast<size_t>(id)); }
    size_t size() const { return tables_.size(); }
    bool empty() const { return tables_.empty(); }

private:
    std::vector<std::array<int8_t, 256>> tables_;
    std::map<std::string, LutId> key_to_id_;
};

// Virtual instruction carrying logical LUT ID and stable predecessor IDs prior to physical binding.
struct VirtualCommand {
    VCmdId id = kNoVCmd;
    isa::RawWord raw{};
    LutId lut_id = kNoLut;
    std::vector<VCmdId> explicit_preds;
    int layer_idx = -1;
    int strip_idx = -1;
    bool is_lut_dma = false;
    bool is_lut_load = false;
    int staging_slot = -1;
    int assigned_phys_slot = -1;
    std::string note;
};

struct LutLoadEvent {
    size_t ld_pc = 0;
    size_t load_pc = 0;
    LutId lut_id = kNoLut;
    int phys_slot = -1;
    LutId evicted_lut_id = kNoLut;
    int wgt_rel_addr = 0;
    int layer_idx = -1;
    int strip_idx = -1;
    std::string reason;  // "cold_miss" or "capacity_evict"
};

struct LutTraceEntry {
    size_t consumer_pc = 0;
    int layer_idx = -1;
    int strip_idx = -1;
    LutId lut_id = kNoLut;
    int phys_slot = -1;
    bool miss = false;
};

struct LutPlanReport {
    size_t lut_unique = 0;        // Distinct logical tables actually consumed
    size_t lut_pages = 0;         // Distinct physical slots (0..8) touched by LOAD_LUT
    size_t lut_loads = 0;         // Total LOAD_LUT instructions emitted
    size_t lut_reloads = 0;       // Overwrites of already-occupied physical slots
    size_t lut_refetches = 0;     // Re-loads of previously evicted logical tables
    size_t lut_dma_commands = 0;  // DMA commands carrying LUT payloads
    uint64_t lut_rd_bytes = 0;    // Exact LUT payload bytes read from DDR
    std::string prefetch_mode = "off";
    size_t lut_hoisted_ld_count = 0;
    size_t lut_hoisted_load_count = 0;
    std::vector<LutLoadEvent> events;
    std::vector<LutTraceEntry> trace;
};

}  // namespace anf

#endif  // ANF_COMMAND_IR_HPP
