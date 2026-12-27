#ifndef ANF_ISA_HPP
#define ANF_ISA_HPP

#include "anf/json.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace anf::isa {

constexpr uint8_t CTRL = 0;
constexpr uint8_t LD   = 1;
constexpr uint8_t ST   = 2;
constexpr uint8_t CONV = 3;
constexpr uint8_t VEC  = 4;

constexpr uint8_t ST_COMPACT = 3;
constexpr uint8_t PIXEL_16B = 0, PIXEL_MULTI_BEAT = 1, ANCHOR_3D_6A = 2;
constexpr uint8_t COMPACT_RESET = 1, COMPACT_YOLO5 = 16;
constexpr uint32_t COMPACT_LIMIT = 0xfffff0;

// Vector sub-ops
constexpr uint8_t OP_G_MAXPOOL2D      = 0;
constexpr uint8_t OP_G_AVGPOOL2D      = 1;
constexpr uint8_t OP_G_EW_ADD         = 2;
constexpr uint8_t OP_G_RELU           = 3;
constexpr uint8_t OP_G_EW_SUB         = 4;
constexpr uint8_t OP_G_EW_MUL         = 5;
constexpr uint8_t OP_G_EW_MIN         = 6;
constexpr uint8_t OP_G_EW_MAX         = 7;
constexpr uint8_t OP_G_RESIZE_NEAREST = 8;
constexpr uint8_t OP_G_CONCAT         = 9;
constexpr uint8_t OP_G_ACT_LUT        = 10;
constexpr uint8_t OP_G_DEPTH2SPACE    = 11;
constexpr uint8_t OP_G_LOAD_LUT       = 12;
constexpr uint8_t OP_G_SLICE          = 32 + OP_G_CONCAT;

constexpr uint8_t FLAG_BIAS_EN   = 1;
constexpr uint8_t FLAG_REQUANT   = 2;
constexpr uint8_t FLAG_RELU      = 4;
constexpr uint8_t FLAG_ACT_LUT   = 8;
constexpr uint8_t FLAG_PER_CH    = 16;
constexpr uint8_t FLAG_BROADCAST = 32;

using RawWord = std::array<uint8_t, 32>;

struct FieldDef {
    std::string name;
    int offset;
    int bits;
};

struct DecodedCmd {
    std::map<std::string, uint64_t> fields;

    uint64_t get(const std::string& k, uint64_t def = 0) const {
        auto it = fields.find(k);
        return it == fields.end() ? def : it->second;
    }
    void set(const std::string& k, uint64_t v) { fields[k] = v; }
    uint8_t q_class() const { return static_cast<uint8_t>(get("q_class")); }
    uint8_t sub_op() const { return static_cast<uint8_t>(get("sub_op")); }
};

struct Access {
    // space_kind: 0 = ACT0 (0), 1 = WGT (1), 2 = ACT1 (2), 3 = DDR, 4 = LUT
    int space_kind = 0;
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool writing = false;
};

const std::vector<FieldDef>& field_defs(uint8_t q_class);

RawWord encode(uint8_t q_class, uint8_t sub_op, const std::map<std::string, uint64_t>& values);
DecodedCmd decode(const RawWord& raw);

// Address validation reserves the whole buffer; estimates count each strip once.
uint64_t dma_size(const DecodedCmd& d);
uint64_t dma_byte_bound(const DecodedCmd& d);
std::pair<uint64_t, uint64_t> envelope(const DecodedCmd& d);

std::vector<DecodedCmd> validate_stream(const std::vector<uint8_t>& raw,
                                        uint64_t limit, uint64_t offset = 0x100000);

std::vector<Access> accesses(const DecodedCmd& d);
bool conflicts(const std::vector<Access>& a, const std::vector<Access>& b);

struct ScheduleInput {
    RawWord raw{};
    uint64_t id = 0;
    std::vector<uint64_t> explicit_pred_ids;
};

std::vector<RawWord> schedule(const std::vector<RawWord>& commands);
std::vector<RawWord> schedule_with_preds(const std::vector<ScheduleInput>& commands);

JsonValue to_json(const DecodedCmd& d, size_t pc);
std::string q_class_name(uint8_t q_class);
std::string sub_op_name(uint8_t q_class, uint8_t sub_op, uint8_t op_flags = 0);

}  // namespace anf::isa

#endif  // ANF_ISA_HPP
