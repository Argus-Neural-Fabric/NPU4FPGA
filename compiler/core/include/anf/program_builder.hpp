#ifndef ANF_PROGRAM_BUILDER_HPP
#define ANF_PROGRAM_BUILDER_HPP

#include "anf/anf_isa.hpp"
#include "anf/json.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace anf {

constexpr int ACT_BANK0_BASE  = 0x000000;
constexpr int ACT_BANK1_BASE  = 0x100000;
constexpr int ACT_BANK_SIZE   = 512 * 1024;

constexpr int WGT_PING_BASE   = 0x080000;
constexpr int WGT_PONG_BASE   = 0x0C0000;
constexpr int WGT_HALF_SIZE   = 256 * 1024;
constexpr int LUT_SLOT_SIZE   = 256;
constexpr int LUT_SLOT_SRAM   = WGT_PING_BASE + WGT_HALF_SIZE - LUT_SLOT_SIZE;  // 0x0BFF00
constexpr int WGT_PING_USABLE = WGT_HALF_SIZE - LUT_SLOT_SIZE;
constexpr int WGT_PONG_USABLE = WGT_HALF_SIZE;

constexpr uint64_t DDR_PROG_BASE = 0x00100000ULL;
constexpr uint64_t DDR_DATA_BASE = 0x00300000ULL;

struct WeightBundleItem {
    std::string key;
    std::vector<uint8_t> raw;
    int w_only_bytes = 0;
    int nb = 0;
};

struct CachedWeightLoc {
    int w_sram = 0;
    int b_sram = 0;
    int nb = 0;
};

class ProgramBuilder {
public:
    explicit ProgramBuilder(bool dual_bank = true);

    bool dual_bank = true;
    bool uses_act_bank1 = false;
    std::vector<isa::RawWord> commands;
    std::vector<isa::RawWord> prelude;
    std::map<std::string, int> pages;
    int slot = 0;
    bool drain_before_conv = false;

    std::vector<uint8_t> ddr_const;
    uint64_t ddr_cursor = DDR_DATA_BASE;
    std::map<std::vector<uint8_t>, uint64_t> constants;

    int wgt_half = 0;
    std::array<std::map<std::string, CachedWeightLoc>, 2> wgt_half_cache;
    std::array<int, 2> wgt_half_cursor = {0, 0};
    std::array<int, 2> wgt_half_last_used = {0, 0};
    int wgt_epoch = 0;

    uint64_t alloc_const(const std::vector<uint8_t>& data);
    uint64_t alloc_const_zeros(size_t nbytes);
    uint64_t alloc_act_ddr(uint64_t size_bytes);

    void note_sram_addr(int sram_addr);
    void check_act_range(int base, int span_bytes) const;

    int next_wgt_base();
    static int wgt_half_base(int half) { return half == 0 ? WGT_PING_BASE : WGT_PONG_BASE; }
    static int wgt_half_usable(int half) { return half == 0 ? WGT_PING_USABLE : WGT_PONG_USABLE; }
    void invalidate_wgt_half(int half);

    void emit_wgt_load(uint64_t ddr_addr, int sram_addr, int size_bytes, bool preload = false);
    void transfer(uint8_t queue, uint64_t ddr_addr, int sram_addr, int h, int w, int c,
                  int total_c = 0, int start = 0, bool after_vec = false);
    void load_act(uint64_t ddr_addr, int sram_addr, int h, int w, int c,
                  int total_c = 0, int start = 0, bool after_vec = false);
    void store_act(uint64_t ddr_addr, int sram_addr, int h, int w, int c,
                   int total_c = 0, int start = 0, bool after_vec = false);

    void clear_tail(int sram_addr, int h, int w, int c);
    void emit_load_lut(const std::array<int8_t, 256>& table);

    std::pair<int, std::map<std::string, CachedWeightLoc>> stage_weight_bundle(
        const std::vector<WeightBundleItem>& items,
        int target_half = -1, int avoid_half = -1);

    void emit_conv_resident(int in_sram, int h_in, int w_in, int c_in,
                            int out_sram, int h_out, int w_out, int c_out,
                            int wgt_sram, int bias_sram, int nb,
                            int kh, int kw, int sh, int sw, int pt, int pl, int shift,
                            bool do_relu = false, bool act_lut = false,
                            int dst_c_total_blks = -1);

    void conv(int src, int dst, int ih, int iw, int oh, int ow, int ci, int co, int pitch,
              int weights, int bias, int kh, int kw, int sh, int sw, int pt, int pl,
              int shift, int scale, uint8_t flags);

    void emit_conv_chunked(int in_sram, int h_in, int w_in, int c_in,
                           int out_sram, int h_out, int w_out, int c_out,
                           const std::vector<int8_t>& w_oihw,
                           const std::vector<int8_t>* b_i8,
                           int kh, int kw, int sh, int sw, int pt, int pl,
                           int scale, int shift,
                           bool do_requant = true, bool do_relu = false,
                           int dst_c_total_blks = -1,
                           int max_oc_blks_override = -1,
                           const std::vector<int32_t>* bias_i32 = nullptr,
                           const std::vector<uint8_t>* scales_u8 = nullptr,
                           bool act_lut = false);

    void pool(uint8_t op, int src, int ih, int iw, int c,
              int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt = 0, int pl = 0);
    void emit_maxpool(int src, int ih, int iw, int c,
                      int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt = 0, int pl = 0);
    void emit_avgpool(int src, int ih, int iw, int c,
                      int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt = 0, int pl = 0);

    void emit_vector(uint8_t op, int src, int dst, int h, int w, int c,
                     int rhs = -1, bool broadcast = false, int shift = 0,
                     bool relu = false, bool act_lut = false);

    void emit_repack(uint8_t op, int src, int dst, int height, int width, int channels,
                     int src_channels = -1, int dst_channels = -1,
                     int src_cb_off = 0, int dst_cb_off = 0,
                     int sy = 1, int sx = 1);

    JsonValue save_bundle(const std::string& out_dir,
                          const JsonValue& input_meta,
                          const JsonValue& output_meta,  // object or array
                          const std::vector<int8_t>& sample_input,
                          const std::vector<int64_t>& sample_shape,
                          const std::vector<int8_t>& golden,
                          const JsonValue& extra_meta = JsonValue::object());
};

}  // namespace anf

#endif  // ANF_PROGRAM_BUILDER_HPP
