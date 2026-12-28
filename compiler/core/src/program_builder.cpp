#include "anf/program_builder.hpp"
#include "anf/version.hpp"
#include "anf/cost_model.hpp"
#include "anf/diagnostics.hpp"
#include "anf/lut_planner.hpp"
#include "anf/math_quant.hpp"
#include "anf/npy_npz.hpp"
#include "anf/schedule_verifier.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace anf {

namespace {

void add_operand(std::map<std::string, uint64_t>& fields,
                 const std::string& name, int addr, int words) {
    if ((addr & 63) != 0 || (addr & ~0x17FFFF) != 0 ||
        words <= 0 || words > 8192 - (addr & 0x7FFFF) / 64) {
        throw CompilerError("ANF_E_SRAM_RANGE",
                            "Invalid operand range for " + name + " addr=" + std::to_string(addr) +
                                " words=" + std::to_string(words));
    }
    fields[name + "_bank"] = static_cast<uint64_t>(addr >> 20);
    fields[name + "_sbase"] = static_cast<uint64_t>((addr & 0x7FFFF) / 64);
    fields[name + "_span"] = static_cast<uint64_t>(words);
}

}  // namespace

ProgramBuilder::ProgramBuilder(bool dual_bank_, int lut_staging_slots, LutPrefetchMode prefetch_mode)
    : dual_bank(dual_bank_), wgt_layout(lut_staging_slots), lut_prefetch_mode(prefetch_mode) {}

uint64_t ProgramBuilder::alloc_const(const std::vector<uint8_t>& data) {
    auto it = constants.find(data);
    if (it != constants.end()) return it->second;
    uint64_t off = align64_u64(ddr_cursor);
    size_t rel = static_cast<size_t>(off - DDR_DATA_BASE);
    if (rel > ddr_const.size()) {
        ddr_const.resize(rel, 0);
    }
    ddr_const.insert(ddr_const.end(), data.begin(), data.end());
    ddr_cursor = off + data.size();
    constants[data] = off;
    return off;
}

uint64_t ProgramBuilder::alloc_const_zeros(size_t nbytes) {
    return alloc_const(std::vector<uint8_t>(nbytes, 0));
}

uint64_t ProgramBuilder::alloc_act_ddr(uint64_t size_bytes) {
    uint64_t off = align64_u64(ddr_cursor);
    ddr_cursor = off + align64_u64(size_bytes);
    return off;
}

void ProgramBuilder::note_sram_addr(int sram_addr) {
    if ((sram_addr >> 20) & 1) {
        if (!dual_bank) {
            throw CompilerError("ANF_E_SINGLE_BANK", "ACT_BANK1 used while dual_bank=false");
        }
        uses_act_bank1 = true;
    }
}

void ProgramBuilder::check_act_range(int base, int span_bytes) const {
    int bank_bit = (base >> 20) & 1;
    int is_wgt = (base >> 19) & 1;
    int off = base & 0x7FFFF;
    if (base < 0 || is_wgt || (base >> 21) != 0 || (off & 63) != 0 ||
        off + span_bytes > ACT_BANK_SIZE) {
        throw CompilerError("ANF_E_SRAM_RANGE",
                            "Invalid 4-SubBank ACT range base=" + std::to_string(base) +
                                " span=" + std::to_string(span_bytes));
    }
    if (bank_bit && !dual_bank) {
        throw CompilerError("ANF_E_SINGLE_BANK", "ACT_BANK1 used while dual_bank=false");
    }
}

int ProgramBuilder::next_wgt_base() {
    int base = (wgt_half == 0) ? WGT_PING_BASE : WGT_PONG_BASE;
    wgt_half ^= 1;
    return base;
}

void ProgramBuilder::invalidate_wgt_half(int half) {
    wgt_half_cache[half].clear();
    wgt_half_cursor[half] = 0;
}

VCmdId ProgramBuilder::emit_vcmd(const isa::RawWord& raw,
                                 LutId lut_id,
                                 std::vector<VCmdId> explicit_preds,
                                 const std::string& note) {
    VirtualCommand vc;
    vc.id = ++next_vcmd_id;
    vc.raw = raw;
    vc.lut_id = lut_id;
    vc.explicit_preds = std::move(explicit_preds);
    vc.layer_idx = current_layer_idx;
    vc.strip_idx = current_strip_idx;
    vc.note = note;
    uint8_t q = static_cast<uint8_t>(raw[0] & 0x0Fu);
    if (q == isa::VEC) last_vec_vcmd_id = vc.id;
    else if (q == isa::ST) last_st_vcmd_id = vc.id;
    vcommands.push_back(std::move(vc));
    return vcommands.back().id;
}

void ProgramBuilder::append_vcmd(VirtualCommand vc) {
    uint8_t q = static_cast<uint8_t>(vc.raw[0] & 0x0Fu);
    if (q == isa::VEC) last_vec_vcmd_id = vc.id;
    else if (q == isa::ST) last_st_vcmd_id = vc.id;
    vcommands.push_back(std::move(vc));
}

std::vector<VirtualCommand> ProgramBuilder::take_vcmds_since(size_t start_idx) {
    if (start_idx > vcommands.size()) {
        throw CompilerError("ANF_E_INTERNAL", "take_vcmds_since index out of bounds");
    }
    std::vector<VirtualCommand> taken;
    taken.reserve(vcommands.size() - start_idx);
    for (size_t i = start_idx; i < vcommands.size(); ++i) {
        taken.push_back(std::move(vcommands[i]));
    }
    vcommands.erase(vcommands.begin() + static_cast<ptrdiff_t>(start_idx), vcommands.end());
    return taken;
}

void ProgramBuilder::replay_delayed_heads(const std::vector<std::vector<VirtualCommand>>& heads_cmds,
                                          const std::vector<DelayedStoreArgs>& prev_stores) {
    if (!prev_stores.empty() && heads_cmds.size() != prev_stores.size()) {
        throw CompilerError("ANF_E_REPLAY_MISMATCH",
                            "Delayed head count (" + std::to_string(heads_cmds.size()) +
                                ") does not match previous store count (" +
                                std::to_string(prev_stores.size()) + ")");
    }
    for (size_t j = 0; j < heads_cmds.size(); ++j) {
        for (const auto& vc : heads_cmds[j]) {
            append_vcmd(vc);
        }
        if (!prev_stores.empty()) {
            const auto& st = prev_stores[j];
            store_act(st.ddr, st.sram, st.rows, st.ow, st.oc);
        }
    }
}

void ProgramBuilder::mark_drain_before_conv() {
    pending_drain_st_id = last_st_vcmd_id;
}

LutId ProgramBuilder::register_lut(const std::array<int8_t, 256>& table) {
    return lut_pool.intern(table);
}

VCmdId ProgramBuilder::emit_wgt_load(uint64_t ddr_addr, int sram_addr, int size_bytes) {
    if (!(WGT_PING_BASE <= sram_addr && sram_addr < WGT_PONG_BASE + WGT_HALF_SIZE)) {
        throw CompilerError("ANF_E_WGT_RANGE", "Invalid weight SRAM address");
    }
    int rel = sram_addr - WGT_PING_BASE;
    int start_half = (rel < WGT_HALF_SIZE) ? 0 : 1;
    int half_end = (start_half == 0) ? WGT_HALF_SIZE : (2 * WGT_HALF_SIZE);
    if (size_bytes < 0 || rel + size_bytes > half_end) {
        throw CompilerError("ANF_E_WGT_HALF_POLICY",
                            "Weight load exceeds selected 256 KiB WGT half boundary");
    }
    std::map<std::string, uint64_t> f;
    f["space"] = 1;
    f["wgt_half"] = static_cast<uint64_t>(start_half);
    f["ddr_offset"] = ddr_addr;
    f["sram_addr"] = static_cast<uint64_t>(rel);
    f["xfer_bytes"] = static_cast<uint64_t>(size_bytes);
    return emit_vcmd(isa::encode(isa::LD, 0, f), kNoLut, {}, "wgt_dma");
}

VCmdId ProgramBuilder::transfer(uint8_t queue, uint64_t ddr_addr, int sram_addr,
                                int h, int w, int c, int total_c, int start,
                                bool after_vec, VCmdId wait_vec_id) {
    int eff_c = total_c ? total_c : c;
    int cb = ceil_div(eff_c, 16);
    int n = ceil_div(c, 16);
    note_sram_addr(sram_addr);
    check_act_range(sram_addr, sram_span_bytes(h, w, cb * 16));
    std::map<std::string, uint64_t> f;
    f["space"] = static_cast<uint64_t>(sram_addr >> 19);
    f["ddr_offset"] = ddr_addr;
    f["sram_addr"] = static_cast<uint64_t>(sram_addr & 0x7FFFF);
    f["xfer_bytes"] = static_cast<uint64_t>(h) * w * n * 16;
    f["w"] = static_cast<uint64_t>(w);
    f["cb"] = static_cast<uint64_t>(cb);
    f["cb0"] = static_cast<uint64_t>(start);
    f["cb_start"] = static_cast<uint64_t>(start);
    f["cb_end"] = static_cast<uint64_t>(start + n);
    f["sram_span"] = static_cast<uint64_t>(h) * ceil_div(w, 4) * cb;

    std::vector<VCmdId> preds;
    if (wait_vec_id != kNoVCmd) {
        preds.push_back(wait_vec_id);
    } else if (after_vec && last_vec_vcmd_id != kNoVCmd) {
        preds.push_back(last_vec_vcmd_id);
    }
    return emit_vcmd(isa::encode(queue, 1, f), kNoLut, std::move(preds));
}

VCmdId ProgramBuilder::load_act(uint64_t ddr_addr, int sram_addr, int h, int w, int c,
                                int total_c, int start, bool after_vec, VCmdId wait_vec_id) {
    return transfer(isa::LD, ddr_addr, sram_addr, h, w, c, total_c, start, after_vec, wait_vec_id);
}

VCmdId ProgramBuilder::store_act(uint64_t ddr_addr, int sram_addr, int h, int w, int c,
                                 int total_c, int start, bool after_vec, VCmdId wait_vec_id) {
    return transfer(isa::ST, ddr_addr, sram_addr, h, w, c, total_c, start, after_vec, wait_vec_id);
}

void ProgramBuilder::clear_tail(int sram_addr, int h, int w, int c) {
    if (c % 16 != 0) {
        size_t sz = static_cast<size_t>(ddr_tensor_bytes(h, w, c));
        load_act(alloc_const_zeros(sz), sram_addr, h, w, c);
    }
}

std::pair<int, std::map<std::string, CachedWeightLoc>> ProgramBuilder::stage_weight_bundle(
    const std::vector<WeightBundleItem>& items, int target_half, int avoid_half) {
    for (int h = 0; h < 2; ++h) {
        bool all_hit = true;
        for (const auto& it : items) {
            if (!wgt_half_cache[h].count(it.key)) { all_hit = false; break; }
        }
        if (all_hit) {
            ++wgt_epoch;
            wgt_half_last_used[h] = wgt_epoch;
            std::map<std::string, CachedWeightLoc> out;
            for (const auto& it : items) out[it.key] = wgt_half_cache[h].at(it.key);
            return {h, out};
        }
    }

    auto calc_pack = [](int base_off, const std::vector<WeightBundleItem>& subset) {
        int cur = base_off;
        std::map<std::string, CachedWeightLoc> offs;
        std::vector<uint8_t> blob;
        for (const auto& it : subset) {
            int pad = align32(cur) - cur;
            if (pad) { blob.insert(blob.end(), pad, 0); cur += pad; }
            offs[it.key] = {cur, cur + it.w_only_bytes, it.nb};
            blob.insert(blob.end(), it.raw.begin(), it.raw.end());
            cur += static_cast<int>(it.raw.size());
        }
        int pad_end = align32(cur) - cur;
        if (pad_end) { blob.insert(blob.end(), pad_end, 0); cur += pad_end; }
        return std::make_tuple(std::move(blob), std::move(offs), cur);
    };

    if (target_half < 0) {
        std::vector<int> cand;
        for (int h = 0; h < 2; ++h) {
            if (h != avoid_half) cand.push_back(h);
        }
        int chosen = -1;
        for (int h : cand) {
            std::vector<WeightBundleItem> missing;
            for (const auto& it : items) {
                if (!wgt_half_cache[h].count(it.key)) missing.push_back(it);
            }
            auto [blob, offs, end_cur] = calc_pack(wgt_half_cursor[h], missing);
            if (end_cur <= wgt_half_usable(h)) { chosen = h; break; }
        }
        if (chosen < 0) {
            chosen = cand[0];
            for (int h : cand) {
                if (wgt_half_last_used[h] < wgt_half_last_used[chosen]) chosen = h;
            }
        }
        target_half = chosen;
    }

    std::vector<WeightBundleItem> missing;
    for (const auto& it : items) {
        if (!wgt_half_cache[target_half].count(it.key)) missing.push_back(it);
    }
    auto [blob, offs, end_cur] = calc_pack(wgt_half_cursor[target_half], missing);
    if (end_cur > wgt_half_usable(target_half)) {
        invalidate_wgt_half(target_half);
        auto p2 = calc_pack(0, items);
        blob = std::move(std::get<0>(p2));
        offs = std::move(std::get<1>(p2));
        end_cur = std::get<2>(p2);
        if (end_cur > wgt_half_usable(target_half)) {
            throw CompilerError("ANF_E_WGT_OVERFLOW", "Weight bundle exceeds WGT half capacity");
        }
    }

    if (!blob.empty()) {
        int start_off = wgt_half_cursor[target_half];
        int sram_dst = wgt_half_base(target_half) + start_off;
        uint64_t ddr_src = alloc_const(blob);
        emit_wgt_load(ddr_src, sram_dst, static_cast<int>(blob.size()));
        ++wgt_chunks_emitted;
        int base = wgt_half_base(target_half);
        for (const auto& kv : offs) {
            wgt_half_cache[target_half][kv.first] = {
                base + kv.second.w_sram, base + kv.second.b_sram, kv.second.nb
            };
        }
        wgt_half_cursor[target_half] = end_cur;
    }

    ++wgt_epoch;
    wgt_half_last_used[target_half] = wgt_epoch;
    std::map<std::string, CachedWeightLoc> out;
    for (const auto& it : items) out[it.key] = wgt_half_cache[target_half].at(it.key);
    return {target_half, out};
}

void ProgramBuilder::conv(int src, int dst, int ih, int iw, int oh, int ow, int ci, int co,
                          int pitch, int weights, int bias, int kh, int kw, int sh, int sw,
                          int pt, int pl, int shift, int scale, uint8_t flags, LutId lut_id) {
    bool act_lut = (flags & isa::FLAG_ACT_LUT) != 0;
    if (act_lut && lut_id == kNoLut) {
        throw CompilerError("ANF_E_LUT_UNBOUND", "CONV with FLAG_ACT_LUT requires explicit LutId");
    }
    std::map<std::string, uint64_t> f;
    f["op_flags"] = flags;
    f["lut_slot"] = 0ULL;  // Physical slot bound later by lut_planner
    add_operand(f, "src0", src, ih * ceil_div(iw, 4) * ci);
    add_operand(f, "dst", dst, (oh * ceil_div(ow, 4) - 1) * pitch + co);
    f["wgt_half"] = static_cast<uint64_t>((weights >> 18) & 1);
    f["wgt_wbase"] = static_cast<uint64_t>((weights - WGT_PING_BASE) / 32);
    f["bias_wbase"] = (flags & isa::FLAG_BIAS_EN)
                          ? static_cast<uint64_t>((bias - WGT_PING_BASE) / 32)
                          : 0ULL;
    f["in_h"] = static_cast<uint64_t>(ih);
    f["in_w"] = static_cast<uint64_t>(iw);
    f["out_h"] = static_cast<uint64_t>(oh);
    f["out_w"] = static_cast<uint64_t>(ow);
    f["cin_blks"] = static_cast<uint64_t>(ci);
    f["cout_blks"] = static_cast<uint64_t>(co);
    f["dst_c_blks"] = static_cast<uint64_t>(pitch);
    f["kh"] = static_cast<uint64_t>(kh);
    f["kw"] = static_cast<uint64_t>(kw);
    f["sh"] = static_cast<uint64_t>(sh);
    f["sw"] = static_cast<uint64_t>(sw);
    f["pad_top"] = static_cast<uint64_t>(pt);
    f["pad_left"] = static_cast<uint64_t>(pl);
    f["shift"] = static_cast<uint64_t>(shift);
    f["scale"] = static_cast<uint64_t>(scale);

    std::vector<VCmdId> preds;
    if (pending_drain_st_id != kNoVCmd) {
        preds.push_back(pending_drain_st_id);
        pending_drain_st_id = kNoVCmd;
    }
    emit_vcmd(isa::encode(isa::CONV, 0, f), act_lut ? lut_id : kNoLut, std::move(preds));
}

void ProgramBuilder::emit_conv_resident(int in_sram, int h_in, int w_in, int c_in,
                                        int out_sram, int h_out, int w_out, int c_out,
                                        int wgt_sram, int bias_sram, int nb,
                                        int kh, int kw, int sh, int sw, int pt, int pl, int shift,
                                        bool do_relu, bool act_lut, int dst_c_total_blks,
                                        LutId lut_id) {
    int cin_blks = ceil_div(c_in, 16);
    int cout_blks = ceil_div(c_out, 16);
    if (nb != cout_blks) throw CompilerError("ANF_E_CONV", "nb != cout_blks");
    if (dst_c_total_blks < 0) dst_c_total_blks = cout_blks;
    check_act_range(in_sram, sram_span_bytes(h_in, w_in, c_in));
    int dst_words = (h_out * ceil_div(w_out, 4) - 1) * dst_c_total_blks + cout_blks;
    check_act_range(out_sram, dst_words * 64);
    uint8_t flags = isa::FLAG_BIAS_EN | isa::FLAG_REQUANT | isa::FLAG_PER_CH |
                    (do_relu ? isa::FLAG_RELU : 0) | (act_lut ? isa::FLAG_ACT_LUT : 0);
    conv(in_sram, out_sram, h_in, w_in, h_out, w_out, cin_blks, nb, dst_c_total_blks,
         wgt_sram, bias_sram, kh, kw, sh, sw, pt, pl, shift, 1, flags, act_lut ? lut_id : kNoLut);
}

void ProgramBuilder::emit_conv_chunked(int in_sram, int h_in, int w_in, int c_in,
                                       int out_sram, int h_out, int w_out, int c_out,
                                       const std::vector<int8_t>& w_oihw,
                                       const std::vector<int8_t>* b_i8,
                                       int kh, int kw, int sh, int sw, int pt, int pl,
                                       int scale, int shift,
                                       bool do_requant, bool do_relu,
                                       int dst_c_total_blks,
                                       int max_oc_blks_override,
                                       const std::vector<int32_t>* bias_i32,
                                       const std::vector<uint8_t>* scales_u8,
                                       bool act_lut,
                                       LutId lut_id) {
    int cin_blks = ceil_div(c_in, 16);
    int cout_blks_tot = ceil_div(c_out, 16);
    if (dst_c_total_blks < 0) dst_c_total_blks = cout_blks_tot;
    if (w_out < 1 || w_out > 2048) {
        throw CompilerError("ANF_E_CONV_WIDTH", "Output width out of range: " + std::to_string(w_out));
    }
    check_act_range(in_sram, sram_span_bytes(h_in, w_in, c_in));
    int dst_words = (h_out * ceil_div(w_out, 4) - 1) * dst_c_total_blks + cout_blks_tot;
    check_act_range(out_sram, dst_words * 64);

    bool per_ch = (scales_u8 != nullptr || bias_i32 != nullptr);
    int param_bytes = per_ch ? 96 : (b_i8 != nullptr ? 32 : 0);
    int bytes_per_oc_blk = cin_blks * kh * kw * 256 + param_bytes;
    int ping_usable = wgt_half_usable(0);
    if (bytes_per_oc_blk > ping_usable) {
        throw CompilerError("ANF_E_WGT_OVERFLOW", "One OC block exceeds WGT half");
    }
    int max_oc_blks = std::max(1, (ping_usable - 1024) / bytes_per_oc_blk);
    if (max_oc_blks_override > 0) max_oc_blks = std::min(max_oc_blks, max_oc_blks_override);
    max_oc_blks = std::min(max_oc_blks, cout_blks_tot);

    struct Chunk { int oc_b; int nb; uint64_t w_ddr; int size; int w_only; };
    std::vector<Chunk> chunks;
    int oc_b = 0;
    while (oc_b < cout_blks_tot) {
        int nb = std::min(max_oc_blks, cout_blks_tot - oc_b);
        int oc_start = oc_b * 16;
        int oc_cnt = std::min(nb * 16, c_out - oc_start);
        auto packed = pack_weights(w_oihw, c_out, c_in, kh, kw, b_i8, bias_i32, scales_u8,
                                   oc_start, oc_cnt);
        uint64_t w_ddr = alloc_const(packed.bytes);
        chunks.push_back({oc_b, nb, w_ddr, static_cast<int>(packed.bytes.size()), packed.w_only_bytes});
        oc_b += nb;
    }

    uint8_t flags = (param_bytes ? isa::FLAG_BIAS_EN : 0) |
                    (do_requant ? isa::FLAG_REQUANT : 0) |
                    (do_relu ? isa::FLAG_RELU : 0) |
                    (per_ch ? isa::FLAG_PER_CH : 0) |
                    (act_lut ? isa::FLAG_ACT_LUT : 0);
    invalidate_wgt_half(0);
    invalidate_wgt_half(1);
    for (const auto& ck : chunks) {
        int addr = next_wgt_base();
        emit_wgt_load(ck.w_ddr, addr, ck.size);
        ++wgt_chunks_emitted;
        // Every output-channel chunk carries the same logical LutId
        conv(in_sram, out_sram + 64 * ck.oc_b, h_in, w_in, h_out, w_out,
             cin_blks, ck.nb, dst_c_total_blks, addr, addr + ck.w_only,
             kh, kw, sh, sw, pt, pl, shift, scale, flags, act_lut ? lut_id : kNoLut);
    }
}

VCmdId ProgramBuilder::pool(uint8_t op, int src, int ih, int iw, int c,
                            int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt, int pl) {
    std::map<std::string, uint64_t> f;
    add_operand(f, "src0", src, sb_words_count(ih, iw, c));
    add_operand(f, "dst", dst, sb_words_count(oh, ow, c));
    f["in_h"] = static_cast<uint64_t>(ih);
    f["in_w"] = static_cast<uint64_t>(iw);
    f["out_h"] = static_cast<uint64_t>(oh);
    f["out_w"] = static_cast<uint64_t>(ow);
    f["c_blks"] = static_cast<uint64_t>(ceil_div(c, 16));
    f["kh_or_grp"] = static_cast<uint64_t>(kh);
    f["kw_or_shift"] = static_cast<uint64_t>(kw);
    f["sh_or_sy"] = static_cast<uint64_t>(sh);
    f["sw_or_sx"] = static_cast<uint64_t>(sw);
    f["pt_or_sstep"] = static_cast<uint64_t>(pt);
    f["pl_or_dstep"] = static_cast<uint64_t>(pl);
    return emit_vcmd(isa::encode(isa::VEC, op, f));
}

VCmdId ProgramBuilder::emit_maxpool(int src, int ih, int iw, int c,
                                    int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt, int pl) {
    return pool(isa::OP_G_MAXPOOL2D, src, ih, iw, c, dst, oh, ow, kh, kw, sh, sw, pt, pl);
}

VCmdId ProgramBuilder::emit_avgpool(int src, int ih, int iw, int c,
                                    int dst, int oh, int ow, int kh, int kw, int sh, int sw, int pt, int pl) {
    return pool(isa::OP_G_AVGPOOL2D, src, ih, iw, c, dst, oh, ow, kh, kw, sh, sw, pt, pl);
}

VCmdId ProgramBuilder::emit_vector(uint8_t op, int src, int dst, int h, int w, int c,
                                   int rhs, bool broadcast, int shift,
                                   bool relu, bool act_lut, LutId lut_id) {
    bool binary = (op == isa::OP_G_EW_ADD || op == isa::OP_G_EW_SUB ||
                   op == isa::OP_G_EW_MUL || op == isa::OP_G_EW_MIN || op == isa::OP_G_EW_MAX);
    bool uses_lut = act_lut || (op == isa::OP_G_ACT_LUT);
    if (uses_lut && lut_id == kNoLut) {
        throw CompilerError("ANF_E_LUT_UNBOUND", "Vector LUT op requires explicit LutId");
    }
    int cb = ceil_div(c, 16);
    int span = sram_span_bytes(h, w, c);
    check_act_range(src, span);
    check_act_range(dst, span);
    if (binary) check_act_range(rhs, broadcast ? sram_span_bytes(1, 1, c) : span);

    std::map<std::string, uint64_t> f;
    add_operand(f, "src0", src, span / 64);
    add_operand(f, "dst", dst, span / 64);
    if (binary) add_operand(f, "src1", rhs, broadcast ? cb : (span / 64));
    f["src1_valid"] = binary ? 1ULL : 0ULL;
    f["in_h"] = static_cast<uint64_t>(h);
    f["in_w"] = static_cast<uint64_t>(w);
    f["out_h"] = static_cast<uint64_t>(h);
    f["out_w"] = static_cast<uint64_t>(w);
    f["c_blks"] = static_cast<uint64_t>(cb);
    f["kw_or_shift"] = static_cast<uint64_t>(shift);
    f["op_flags"] = static_cast<uint64_t>((broadcast ? 32 : 0) | (relu ? 4 : 0) | (act_lut ? 8 : 0));
    f["lut_slot"] = 0ULL;  // Physical slot bound later by lut_planner
    return emit_vcmd(isa::encode(isa::VEC, op, f), uses_lut ? lut_id : kNoLut);
}

VCmdId ProgramBuilder::emit_repack(uint8_t op, int src, int dst, int height, int width, int channels,
                                   int src_channels, int dst_channels,
                                   int src_cb_off, int dst_cb_off, int sy, int sx) {
    if (op == isa::OP_G_DEPTH2SPACE) {
        src_channels = channels * sy * sx;
    } else if (op == isa::OP_G_RESIZE_NEAREST) {
        channels = align16(channels);
    }
    int sc = (src_channels > 0) ? src_channels : channels;
    int dc = (dst_channels > 0) ? dst_channels : channels;
    int src_step = align16(sc) / 16;
    int dst_step = align16(dc) / 16;
    int groups = ceil_div(channels, 16);
    int in_span = sram_span_bytes(height, width, src_step * 16);
    int out_span = sram_span_bytes(height * sy, width * sx, dst_step * 16);
    check_act_range(src, in_span);
    check_act_range(dst, out_span);
    if ((src >> 20) == (dst >> 20) && (src < dst + out_span && dst < src + in_span)) {
        throw CompilerError("ANF_E_REPACK_OVERLAP", "Overlapping repack requires separate output buffer");
    }

    std::map<std::string, uint64_t> f;
    f["op_flags"] = static_cast<uint64_t>(op & 32);  // Repack never carries FLAG_ACT_LUT
    add_operand(f, "src0", src, in_span / 64);
    add_operand(f, "dst", dst, out_span / 64);
    f["src_cb_off"] = static_cast<uint64_t>(src_cb_off);
    f["dst_cb_off"] = static_cast<uint64_t>(dst_cb_off);
    f["c_blks"] = static_cast<uint64_t>(groups);
    f["in_h"] = static_cast<uint64_t>(height);
    f["in_w"] = static_cast<uint64_t>(width);
    f["out_h"] = static_cast<uint64_t>(height * sy);
    f["out_w"] = static_cast<uint64_t>(width * sx);
    f["kh_or_grp"] = static_cast<uint64_t>(groups);
    f["sh_or_sy"] = static_cast<uint64_t>(sy);
    f["sw_or_sx"] = static_cast<uint64_t>(sx);
    f["pt_or_sstep"] = static_cast<uint64_t>(src_step);
    f["pl_or_dstep"] = static_cast<uint64_t>(dst_step);
    return emit_vcmd(isa::encode(isa::VEC, op & 31, f));
}

const FinalizedSchedule& ProgramBuilder::finalize_in_memory(int axi_latency_cycles) {
    if (finalized.valid) return finalized;

    // 1. Offline Belady MIN LUT paging & on-demand/prefetched LD_WGT + LOAD_LUT lowering
    auto alloc_lut_ddr = [&](const std::array<int8_t, 256>& table) -> uint64_t {
        std::vector<uint8_t> bytes(256);
        std::copy(table.begin(), table.end(), reinterpret_cast<int8_t*>(bytes.data()));
        return alloc_const(bytes);
    };
    auto lut_lowered = lower_virtual_luts_with_prefetch(
        vcommands, lut_pool, wgt_layout, lut_prefetch_mode, alloc_lut_ddr, next_vcmd_id);
    last_lut_report = lut_lowered.report;

    // Append CTRL END
    VirtualCommand end_vc;
    end_vc.id = ++next_vcmd_id;
    end_vc.raw = isa::encode(isa::CTRL, 0, {});
    end_vc.note = "end";
    lut_lowered.lowered.push_back(std::move(end_vc));

    // Check 2 MiB program capacity (65,536 x 32 B including END)
    uint64_t prog_bytes = static_cast<uint64_t>(lut_lowered.lowered.size()) * 32ULL;
    if (DDR_PROG_BASE + prog_bytes > DDR_DATA_BASE) {
        throw CompilerError("ANF_E_PROG_OVERFLOW", "Program exceeds 2 MiB slot");
    }

    // 2. Schedule with stable VirtualCommand predecessor mapping
    std::vector<isa::ScheduleInput> sched_inputs;
    sched_inputs.reserve(lut_lowered.lowered.size());
    std::vector<LutId> expected_lut_ids;
    expected_lut_ids.reserve(lut_lowered.lowered.size());
    for (const auto& vc : lut_lowered.lowered) {
        sched_inputs.push_back({vc.raw, vc.id, vc.explicit_preds});
        expected_lut_ids.push_back(vc.lut_id);
    }

    auto sched = isa::schedule_with_preds(sched_inputs);
    std::vector<uint8_t> program(sched.size() * 32);
    for (size_t i = 0; i < sched.size(); ++i) {
        std::copy(sched[i].begin(), sched[i].end(), program.begin() + i * 32);
    }

    uint64_t total_img_size = align64_u64(ddr_cursor);

    // 3. Structural stream validation + independent schedule & dependency closure verifier
    auto decoded = isa::validate_stream(program, total_img_size, DDR_PROG_BASE);
    ScheduleVerifyOptions vopts;
    vopts.enforce_half_policy = true;
    vopts.verify_lut_ids = true;
    vopts.verify_dep_closure = true;
    vopts.max_instructions = (DDR_DATA_BASE - DDR_PROG_BASE) / 32ULL;
    auto vsummary = verify_scheduled_stream(decoded, vopts, expected_lut_ids);

    uint64_t ddr_total = 0;
    for (const auto& d : decoded) {
        uint8_t q = d.q_class();
        if (q == isa::LD || q == isa::ST) {
            ddr_total += isa::dma_byte_bound(d);
        }
    }

    finalized.sim = simulate_stream_cycles(decoded, axi_latency_cycles);
    finalized.program = std::move(program);
    finalized.decoded = std::move(decoded);
    finalized.distinct_lut_pages = vsummary.distinct_lut_pages;
    finalized.num_instructions = sched.size();
    finalized.total_img_size = total_img_size;
    finalized.ddr_total_bytes = ddr_total;
    finalized.valid = true;
    return finalized;
}

JsonValue ProgramBuilder::save_bundle(const std::string& out_dir,
                                      const JsonValue& input_meta,
                                      const JsonValue& output_meta,
                                      const std::vector<int8_t>& sample_input,
                                      const std::vector<int64_t>& sample_shape,
                                      const std::vector<int8_t>& golden,
                                      const JsonValue& extra_meta) {
    namespace fs = std::filesystem;
    fs::create_directories(out_dir);

    const auto& fin = finalize_in_memory(32);
    const auto& program = fin.program;
    const auto& sim = fin.sim;
    uint64_t total_img_size = fin.total_img_size;
    uint64_t in_off = static_cast<uint64_t>(input_meta.at("ddr_offset").as_int());
    uint64_t in_sz = static_cast<uint64_t>(input_meta.at("size_bytes").as_int());
    uint64_t file_end = align64_u64(std::max<uint64_t>(DDR_DATA_BASE + ddr_const.size(), in_off + in_sz));

    // Build DDR image after all constants (including LUTs) have been allocated
    std::vector<uint8_t> ddr_img(static_cast<size_t>(file_end), 0);
    if (!ddr_const.empty()) {
        std::copy(ddr_const.begin(), ddr_const.end(), ddr_img.begin() + DDR_DATA_BASE);
    }
    if (!sample_input.empty()) {
        const auto* p = reinterpret_cast<const uint8_t*>(sample_input.data());
        std::copy(p, p + sample_input.size(), ddr_img.begin() + in_off);
    }
    std::copy(program.begin(), program.end(), ddr_img.begin() + DDR_PROG_BASE);

    auto write_bin = [](const std::string& p, const void* ptr, size_t len) {
        std::ofstream ofs(p, std::ios::binary);
        if (!ofs) throw CompilerError("ANF_E_IO_WRITE", "Failed to write file: " + p);
        ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(len));
    };

    write_bin((fs::path(out_dir) / "program.bin").string(), program.data(), program.size());
    write_bin((fs::path(out_dir) / "ddr_image.bin").string(), ddr_img.data(), ddr_img.size());
    write_bin((fs::path(out_dir) / "golden.bin").string(), golden.data(), golden.size());

    write_npy((fs::path(out_dir) / "golden.npy").string(), "|i1",
              {static_cast<int64_t>(golden.size())}, golden.data(), golden.size());
    write_npy((fs::path(out_dir) / "sample_input.npy").string(), "|i1",
              sample_shape, sample_input.data(), sample_input.size());

    // 4. Emit schedule_report.json with exact observability counters
    JsonValue sr = JsonValue::object();
    sr.set("lut_unique", last_lut_report.lut_unique);
    sr.set("lut_pages", fin.distinct_lut_pages);
    sr.set("lut_loads", last_lut_report.lut_loads);
    sr.set("lut_reloads", last_lut_report.lut_reloads);
    sr.set("lut_refetches", last_lut_report.lut_refetches);
    sr.set("lut_dma_commands", last_lut_report.lut_dma_commands);
    sr.set("lut_rd_bytes", last_lut_report.lut_rd_bytes);
    sr.set("rescale_words_removed", rescale_words_removed);
    sr.set("add_scales", add_scales_report);
    sr.set("intermediate_rd_saved_bytes", intermediate_rd_saved_bytes);
    sr.set("intermediate_wr_saved_bytes", intermediate_wr_saved_bytes);
    if (quant_fusion_report.is_object() && !quant_fusion_report.as_object().empty()) {
        sr.set("quant_fusion", quant_fusion_report);
    }
    if (onchip_chain_report.is_object() && !onchip_chain_report.as_object().empty()) {
        sr.set("onchip_chain", onchip_chain_report);
    }
    if (joint_search_report.is_object() && !joint_search_report.as_object().empty()) {
        sr.set("joint_search", joint_search_report);
    }
    sr.set("ddr_bypass_candidates", ddr_bypass_report);
    sr.set("ddr_bypass_total_roundtrip_bytes", ddr_bypass_total_roundtrip_bytes);
    sr.set("wgt_chunks", wgt_chunks_emitted);
    sr.set("program_bytes", program.size());
    sr.set("lut_staging_slots", wgt_layout.k_slots);
    sr.set("lut_prefetch_mode", last_lut_report.prefetch_mode);
    sr.set("lut_hoisted_ld_count", last_lut_report.lut_hoisted_ld_count);
    sr.set("lut_hoisted_load_count", last_lut_report.lut_hoisted_load_count);
    sr.set("lut_wait_cycles_est", sim.lut_wait_cycles_est);
    sr.set("lut_wait_fallback_count", sim.lut_wait_fallback_count);

    JsonValue ev_arr = JsonValue::array();
    for (const auto& ev : last_lut_report.events) {
        JsonValue ej = JsonValue::object();
        ej.set("ld_pc", ev.ld_pc);
        ej.set("load_pc", ev.load_pc);
        ej.set("lut_id", ev.lut_id);
        ej.set("phys_slot", ev.phys_slot);
        ej.set("evicted_lut_id", ev.evicted_lut_id);
        ej.set("wgt_rel_addr", ev.wgt_rel_addr);
        ej.set("layer_idx", ev.layer_idx);
        ej.set("strip_idx", ev.strip_idx);
        ej.set("reason", ev.reason);
        ev_arr.push_back(std::move(ej));
    }
    sr.set("lut_events", std::move(ev_arr));

    JsonValue tr_arr = JsonValue::array();
    for (const auto& tr : last_lut_report.trace) {
        JsonValue tj = JsonValue::object();
        tj.set("consumer_pc", tr.consumer_pc);
        tj.set("layer_idx", tr.layer_idx);
        tj.set("strip_idx", tr.strip_idx);
        tj.set("lut_id", tr.lut_id);
        tj.set("phys_slot", tr.phys_slot);
        tj.set("miss", tr.miss);
        tr_arr.push_back(std::move(tj));
    }
    sr.set("lut_trace", std::move(tr_arr));

    JsonValue wait_arr = JsonValue::array();
    for (const auto& w : sim.lut_waits) {
        JsonValue wj = JsonValue::object();
        wj.set("load_lut_pc", w.load_lut_pc);
        wj.set("source_ld_pc", w.source_ld_pc);
        wj.set("actual_dep_ld_pc", w.actual_dep_ld_pc);
        wj.set("dep_ld", w.dep_ld_code);
        wj.set("wait_cycles", w.wait_cycles);
        wj.set("conservative_fallback", w.conservative_fallback);
        wait_arr.push_back(std::move(wj));
    }
    sr.set("lut_waits", std::move(wait_arr));

    std::string sr_text = sr.dump(2) + "\n";
    write_bin((fs::path(out_dir) / "schedule_report.json").string(), sr_text.data(), sr_text.size());

    // 5. Manifest (lut_pages strictly physical 0..8 matching analyzer/UI; lut_unique & lut_loads added)
    JsonValue manifest = JsonValue::object();
    manifest.set("target", "kv260-pp4x16x16-wp486-nhwc16");
    manifest.set("bundle_schema", version::kBundleSchemaVersion);
    manifest.set("compiler_version", version::kCoreVersion);
    manifest.set("min_hw_version", "1.0");
    manifest.set("max_hw_version", version::kHwAbiMax);
    manifest.set("layout", "nhwc16");
    manifest.set("uses_act_bank1", uses_act_bank1);
    manifest.set("isa", version::kIsaName);
    manifest.set("isa_major", version::kIsaMajor);
    manifest.set("isa_minor", version::kIsaMinor);
    JsonValue req_caps = JsonValue::array();
    if (uses_act_bank1) req_caps.push_back("DUAL_ACT_BANK");
    manifest.set("required_capabilities", std::move(req_caps));
    manifest.set("cmd_stream_off", DDR_PROG_BASE);
    manifest.set("num_instructions", fin.num_instructions);
    manifest.set("lut_pages", fin.distinct_lut_pages);
    manifest.set("lut_unique", last_lut_report.lut_unique);
    manifest.set("lut_loads", last_lut_report.lut_loads);
    manifest.set("ddr_image_size", total_img_size);
    manifest.set("ddr_file_size", ddr_img.size());
    manifest.set("golden_size", golden.size());

    JsonValue ins = JsonValue::array();
    ins.push_back(input_meta);
    manifest.set("inputs", ins);

    if (output_meta.is_array()) {
        manifest.set("outputs", output_meta);
    } else {
        JsonValue outs = JsonValue::array();
        outs.push_back(output_meta);
        manifest.set("outputs", outs);
    }

    if (extra_meta.is_object()) {
        for (const auto& kv : extra_meta.as_object()) {
            manifest.set(kv.first, kv.second);
        }
    }

    std::string mtext = manifest.dump(2) + "\n";
    write_bin((fs::path(out_dir) / "manifest.json").string(), mtext.data(), mtext.size());
    return manifest;
}

}  // namespace anf
