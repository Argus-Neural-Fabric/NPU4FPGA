#ifndef ANF_PROGRAM_BUILDER_HPP
#define ANF_PROGRAM_BUILDER_HPP

#include "anf/anf_isa.hpp"
#include "anf/command_ir.hpp"
#include "anf/cost_model.hpp"
#include "anf/dma_planner.hpp"
#include "anf/json.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace anf {

constexpr int ACT_BANK0_BASE  = kActBank0Base;
constexpr int ACT_BANK1_BASE  = kActBank1Base;
constexpr int ACT_BANK_SIZE   = kActBankSize;

constexpr int WGT_PING_BASE   = kWgtPingBase;
constexpr int WGT_PONG_BASE   = kWgtPongBase;
constexpr int WGT_HALF_SIZE   = kWgtHalfSize;
constexpr int LUT_SLOT_SIZE   = kLutBytes;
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

struct DelayedStoreArgs {
    uint64_t ddr = 0;
    int sram = 0;
    int rows = 0;
    int ow = 0;
    int oc = 0;
};

struct FinalizedSchedule {
    bool valid = false;
    std::vector<uint8_t> program;
    std::vector<isa::DecodedCmd> decoded;
    uint64_t distinct_lut_pages = 0;
    uint64_t num_instructions = 0;
    uint64_t total_img_size = 0;
    uint64_t ddr_total_bytes = 0;
    CostSimResult sim;
};

class ProgramBuilder {
public:
    explicit ProgramBuilder(bool dual_bank = true, int lut_staging_slots = 1,
                            LutPrefetchMode prefetch_mode = LutPrefetchMode::Off);

    bool dual_bank = true;
    bool uses_act_bank1 = false;
    WgtStagingLayout wgt_layout{1};
    LutPrefetchMode lut_prefetch_mode = LutPrefetchMode::Off;
    LutPool lut_pool;
    std::vector<VirtualCommand> vcommands;
    VCmdId next_vcmd_id = 0;
    VCmdId last_vec_vcmd_id = kNoVCmd;
    VCmdId last_st_vcmd_id = kNoVCmd;
    VCmdId pending_drain_st_id = kNoVCmd;
    int current_layer_idx = -1;
    int current_strip_idx = -1;
    size_t wgt_chunks_emitted = 0;
    LutPlanReport last_lut_report;
    FinalizedSchedule finalized;
    uint64_t rescale_words_removed = 0;
    uint64_t intermediate_rd_saved_bytes = 0;
    uint64_t intermediate_wr_saved_bytes = 0;
    JsonValue add_scales_report = JsonValue::array();
    JsonValue quant_fusion_report = JsonValue::object();
    JsonValue onchip_chain_report = JsonValue::object();
    JsonValue joint_search_report = JsonValue::object();
    JsonValue ddr_bypass_report = JsonValue::array();
    uint64_t ddr_bypass_total_roundtrip_bytes = 0;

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
    int wgt_half_usable(int half) const { return wgt_layout.half_usable(half); }
    void invalidate_wgt_half(int half);

    // Virtual command helpers
    VCmdId emit_vcmd(const isa::RawWord& raw,
                     LutId lut_id = kNoLut,
                     std::vector<VCmdId> explicit_preds = {},
                     const std::string& note = "");
    void append_vcmd(VirtualCommand vc);
    std::vector<VirtualCommand> take_vcmds_since(size_t start_idx);
    void replay_delayed_heads(const std::vector<std::vector<VirtualCommand>>& heads_cmds,
                              const std::vector<DelayedStoreArgs>& prev_stores);
    void mark_drain_before_conv();

    // Register 256-byte LUT content and return stable logical LutId (no eager physical slot binding).
    LutId register_lut(const std::array<int8_t, 256>& table);

    VCmdId emit_wgt_load(uint64_t ddr_addr, int sram_addr, int size_bytes);
    VCmdId transfer(uint8_t queue, uint64_t ddr_addr, int sram_addr, int h, int w, int c,
                    int total_c = 0, int start = 0,
                    bool after_vec = false, VCmdId wait_vec_id = kNoVCmd);
    VCmdId load_act(uint64_t ddr_addr, int sram_addr, int h, int w, int c,
                    int total_c = 0, int start = 0,
                    bool after_vec = false, VCmdId wait_vec_id = kNoVCmd);
    VCmdId store_act(uint64_t ddr_addr, int sram_addr, int h, int w, int c,
                     int total_c = 0, int start = 0,
                     bool after_vec = false, VCmdId wait_vec_id = kNoVCmd);

    void clear_tail(int sram_addr, int h, int w, int c);

    std::pair<int, std::map<std::string, CachedWeightLoc>> stage_weight_bundle(
        const std::vector<WeightBundleItem>& items,
        int target_half = -1, int avoid_half = -1);

    void emit_conv_resident(int in_sram, int h_in, int w_in, int c_in,
                            int out_sram, int h_out, int w_out, int c_out,
                            int wgt_sram, int bias_sram, int nb,
                            int kh, int kw, int sh, int sw, int pt, int pl, int shift,
                            bool do_relu = false, bool act_lut = false,
                            int dst_c_total_blks = -1,
                            LutId lut_id = kNoLut);

    void conv(int src, int dst, int ih, int iw, int oh, int ow, int ci, int co, int pitch,
              int weights, int bias, int kh, int kw, int sh, int sw, int pt, int pl,
              int shift, int scale, uint8_t flags, LutId lut_id = kNoLut);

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
                           bool act_lut = false,
                           LutId lut_id = kNoLut);

    VCmdId pool(uint8_t op, int src, int ih, int iw, int c,
                int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt = 0, int pl = 0);
    VCmdId emit_maxpool(int src, int ih, int iw, int c,
                        int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt = 0, int pl = 0);
    VCmdId emit_avgpool(int src, int ih, int iw, int c,
                        int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt = 0, int pl = 0);

    VCmdId emit_vector(uint8_t op, int src, int dst, int h, int w, int c,
                       int rhs = -1, bool broadcast = false, int shift = 0,
                       bool relu = false, bool act_lut = false, LutId lut_id = kNoLut);

    VCmdId emit_repack(uint8_t op, int src, int dst, int height, int width, int channels,
                       int src_channels = -1, int dst_channels = -1,
                       int src_cb_off = 0, int dst_cb_off = 0,
                       int sy = 1, int sx = 1);

    const FinalizedSchedule& finalize_in_memory(int axi_latency_cycles = 32);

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
