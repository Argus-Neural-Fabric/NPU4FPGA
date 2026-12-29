// Generates self-contained ANF-ISA v1 micro-verification bundles and computes
// bit-exact golden DDR images using the repository's C++17 AnfVm interpreter
// (without modifying compiler/core).
#include "anf/anf_isa.hpp"
#include "anf/diagnostics.hpp"
#include "anf/json.hpp"

// Include vm_interpreter.cpp directly in this translation unit so we invoke
// the exact repository AnfVm without duplicating ISA execution semantics.
#include "../../compiler/core/src/vm_interpreter.cpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace anf;

namespace {

constexpr uint64_t DDR_SIZE = 0x40000;  // 256 KiB per micro bundle
constexpr uint64_t CMD_OFF  = 0x38000;  // 32-byte aligned command stream offset

uint64_t act_span(uint64_t h, uint64_t w, uint64_t cb) {
    return h * ((w + 3ULL) / 4ULL) * cb;
}

void write_bin(const fs::path& p, const void* data, size_t len) {
    std::ofstream ofs(p, std::ios::binary);
    if (!ofs) throw std::runtime_error("Failed to write: " + p.string());
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
}

void fill_rand_i8(std::vector<int8_t>& buf, size_t off, size_t len, uint32_t seed, int lo = -64, int hi = 64) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    for (size_t i = 0; i < len; ++i) {
        buf[off + i] = static_cast<int8_t>(dist(rng));
    }
}

void emit_bundle(const fs::path& out_dir,
                 const std::string& name,
                 std::vector<int8_t>& ddr_init,
                 const std::vector<isa::RawWord>& raw_cmds,
                 uint64_t out_off,
                 uint64_t out_len, bool expect_overflow = false) {
    fs::path dir = out_dir / name;
    fs::create_directories(dir);

    auto scheduled = isa::schedule(raw_cmds);
    scheduled.push_back(isa::encode(isa::CTRL, 0, {}));  // END

    std::vector<uint8_t> prog;
    prog.reserve(scheduled.size() * 32ULL);
    for (const auto& w : scheduled) {
        prog.insert(prog.end(), w.begin(), w.end());
    }
    if (CMD_OFF + prog.size() > ddr_init.size()) {
        throw std::runtime_error("Program overflows DDR image in " + name);
    }
    std::memcpy(ddr_init.data() + CMD_OFF, prog.data(), prog.size());

    // Validate stream & execute exact C++17 AnfVm to produce golden DDR image
    auto decoded = isa::validate_stream(prog, ddr_init.size(), CMD_OFF);
    std::vector<int8_t> ddr_golden = ddr_init;
    AnfVm vm(ddr_golden);
    vm.execute(decoded);
    if (vm.compact_overflow != expect_overflow)
        throw std::runtime_error("Unexpected compact overflow state in " + name);

    write_bin(dir / "ddr_init.bin", ddr_init.data(), ddr_init.size());
    write_bin(dir / "ddr_golden.bin", ddr_golden.data(), ddr_golden.size());
    write_bin(dir / "program.bin", prog.data(), prog.size());

    // Write shell-friendly metadata file for XSim runner
    std::ofstream meta(dir / "meta.env", std::ios::binary);
    meta << "DDR_SIZE=" << ddr_init.size() << "\n"
         << "CMD_OFF=" << CMD_OFF << "\n"
         << "NUM_INS=" << scheduled.size() << "\n"
         << "OUT_OFF=" << out_off << "\n"
         << "OUT_LEN=" << out_len << "\n"
         << "COMPACT_STATUS=" << ((vm.compact_overflow ? 0x80000000ULL : 0) | vm.compact_bytes/16) << "\n";
    std::cout << "[GEN] " << name << ": num_ins=" << scheduled.size()
              << " out_off=0x" << std::hex << out_off
              << " out_len=" << std::dec << out_len << "\n";
}

isa::RawWord ld_2d(uint64_t ddr_off, uint64_t space, uint64_t sbase,
                   uint64_t h, uint64_t w, uint64_t cb) {
    return isa::encode(isa::LD, 1, {
        {"ddr_offset", ddr_off},
        {"space", space},
        {"is_strided", 0},
        {"sram_addr", sbase * 64ULL},
        {"sram_span", act_span(h, w, cb)},
        {"xfer_bytes", h * w * cb * 16ULL},
        {"w", w}, {"cb", cb},
        {"x0", 0}, {"y0", 0}, {"cb0", 0},
        {"cb_start", 0}, {"cb_end", cb},
    });
}

isa::RawWord st_2d(uint64_t ddr_off, uint64_t space, uint64_t sbase,
                   uint64_t h, uint64_t w, uint64_t cb) {
    return isa::encode(isa::ST, 1, {
        {"ddr_offset", ddr_off},
        {"space", space},
        {"is_strided", 0},
        {"sram_addr", sbase * 64ULL},
        {"sram_span", act_span(h, w, cb)},
        {"xfer_bytes", h * w * cb * 16ULL},
        {"w", w}, {"cb", cb},
        {"x0", 0}, {"y0", 0}, {"cb0", 0},
        {"cb_start", 0}, {"cb_end", cb},
    });
}

isa::RawWord ld_wgt(uint64_t ddr_off, uint64_t wgt_byte_addr, uint64_t bytes) {
    return isa::encode(isa::LD, 0, {
        {"ddr_offset", ddr_off},
        {"space", 1},
        {"is_strided", 0},
        {"sram_addr", wgt_byte_addr},
        {"sram_span", 0},
        {"xfer_bytes", bytes},
    });
}

// 1. 3x3 Conv stride=1, pad=1, per-channel bias + requant + ReLU (cross-bank)
void gen_micro_conv_s1(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    const uint64_t H = 6, W = 7, CI = 2, CO = 2;
    const uint64_t in_bytes   = H * W * CI * 16;          // 2688
    const uint64_t wgt_bytes  = CO * 3 * 3 * CI * 256;    // 9216
    const uint64_t bias_bytes = CO * 96;                  // 192
    const uint64_t out_bytes  = H * W * CO * 16;          // 2688

    fill_rand_i8(ddr, 0x0000, in_bytes, 101, -40, 40);
    fill_rand_i8(ddr, 0x4000, wgt_bytes, 102, -32, 32); // valid WP486 range (no -128)
    // Per-ch bias (int32 x 16) + scale (u8 x 16) per output block
    std::mt19937 rng(103);
    for (uint64_t ob = 0; ob < CO; ++ob) {
        size_t base = 0x8000 + ob * 96;
        for (int c = 0; c < 16; ++c) {
            int32_t b = static_cast<int32_t>((rng() % 512) - 256);
            std::memcpy(ddr.data() + base + c * 4, &b, 4);
            ddr[base + 64 + c] = static_cast<int8_t>(static_cast<uint8_t>(20 + (c * 5) % 80));
        }
    }

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_2d(0x0000, 0, 0, H, W, CI));
    cmds.push_back(ld_wgt(0x4000, 0x0000, wgt_bytes));
    cmds.push_back(ld_wgt(0x8000, 0x4000, bias_bytes));
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_BIAS_EN | isa::FLAG_REQUANT | isa::FLAG_RELU | isa::FLAG_PER_CH},
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"wgt_wbase", 0}, {"bias_wbase", 0x4000 / 32},
        {"cin_blks", CI}, {"cout_blks", CO}, {"dst_c_blks", CO},
        {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"kh", 3}, {"kw", 3}, {"sh", 1}, {"sw", 1},
        {"pad_top", 1}, {"pad_left", 1},
        {"shift", 12}, {"scale", 64},
        {"src0_span", act_span(H, W, CI)},
        {"dst_span", act_span(H, W, CO)},
    }));
    cmds.push_back(st_2d(0x10000, 2, 0, H, W, CO));

    emit_bundle(out_dir, "micro_conv_s1", ddr, cmds, 0x10000, out_bytes);
}

// 2. Conv stride=2 TDP cross-bank + same-bank fallback + LOAD_LUT + fused ACT_LUT
void gen_micro_conv_s2_tdp_lut(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    const uint64_t H0 = 8, W0 = 9, C0 = 1;
    const uint64_t H1 = 4, W1 = 5, C1 = 1;
    const uint64_t H2 = 2, W2 = 3, C2 = 1;

    fill_rand_i8(ddr, 0x0000, H0 * W0 * C0 * 16, 201, -50, 50);
    fill_rand_i8(ddr, 0x4000, C1 * 3 * 3 * C0 * 256, 202, -25, 25);
    fill_rand_i8(ddr, 0x6000, C2 * 3 * 3 * C1 * 256, 203, -25, 25);
    // 256-byte LUT page (piecewise SiLU-like non-linear mapping)
    for (int i = 0; i < 256; ++i) {
        int8_t x = static_cast<int8_t>(i);
        int8_t y = (x < 0) ? static_cast<int8_t>(x / 4) : static_cast<int8_t>(std::min(127, int(x) + 3));
        ddr[0x9000 + i] = y;
    }

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_2d(0x0000, 0, 0, H0, W0, C0));
    cmds.push_back(ld_wgt(0x4000, 0x0000, C1 * 3 * 3 * C0 * 256));
    cmds.push_back(ld_wgt(0x6000, 0x2000, C2 * 3 * 3 * C1 * 256));
    cmds.push_back(ld_wgt(0x9000, 0x7FF00, 256));
    // Load LUT page 3
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
        {"lut_slot", 3},
        {"lut_wbase", 0x7FF00 / 32},
    }));
    // Conv1: stride=2 cross-bank (ACT0 -> ACT1, triggers TDP dual-port read!) + ACT_LUT
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_REQUANT | isa::FLAG_ACT_LUT},
        {"lut_slot", 3},
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"wgt_wbase", 0}, {"bias_wbase", 0},
        {"cin_blks", C0}, {"cout_blks", C1}, {"dst_c_blks", C1},
        {"in_h", H0}, {"in_w", W0}, {"out_h", H1}, {"out_w", W1},
        {"kh", 3}, {"kw", 3}, {"sh", 2}, {"sw", 2},
        {"pad_top", 1}, {"pad_left", 1},
        {"shift", 11}, {"scale", 48},
        {"src0_span", act_span(H0, W0, C0)},
        {"dst_span", act_span(H1, W1, C1)},
    }));
    // Conv2: stride=2 SAME-bank (ACT1[0..] -> ACT1[200..], triggers 2-cycle Port-A fallback!)
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_REQUANT | isa::FLAG_RELU},
        {"src0_bank", 1}, {"dst_bank", 1},
        {"src0_sbase", 0}, {"dst_sbase", 200},
        {"wgt_wbase", 0x2000 / 32}, {"bias_wbase", 0},
        {"cin_blks", C1}, {"cout_blks", C2}, {"dst_c_blks", C2},
        {"in_h", H1}, {"in_w", W1}, {"out_h", H2}, {"out_w", W2},
        {"kh", 3}, {"kw", 3}, {"sh", 2}, {"sw", 2},
        {"pad_top", 1}, {"pad_left", 1},
        {"shift", 11}, {"scale", 52},
        {"src0_span", act_span(H1, W1, C1)},
        {"dst_span", act_span(H2, W2, C2)},
    }));
    cmds.push_back(st_2d(0x10000, 2, 200, H2, W2, C2));

    emit_bundle(out_dir, "micro_conv_s2_tdp_lut", ddr, cmds, 0x10000, H2 * W2 * C2 * 16);
}

// 3. Vector Engine: EW_ADD, EW_SUB, EW_MUL, EW_MIN, EW_MAX, Broadcast, MAXPOOL, AVGPOOL, ACT_LUT
void gen_micro_vec_all(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    const uint64_t H = 4, W = 5, CB = 2;
    const uint64_t sp = act_span(H, W, CB);
    const uint64_t bytes = H * W * CB * 16;

    fill_rand_i8(ddr, 0x0000, bytes, 301, -60, 60);  // A
    fill_rand_i8(ddr, 0x2000, bytes, 302, -60, 60);  // B
    fill_rand_i8(ddr, 0x4000, CB * 16, 303, -20, 20); // Broadcast bias (1x1xCB)
    for (int i = 0; i < 256; ++i) {
        int8_t x = static_cast<int8_t>(i);
        ddr[0x5000 + i] = static_cast<int8_t>(-x / 2);
    }

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_2d(0x0000, 0, 0, H, W, CB));         // ACT0[0]: A
    cmds.push_back(ld_2d(0x2000, 0, 100, H, W, CB));       // ACT0[100]: B
    cmds.push_back(ld_2d(0x4000, 0, 200, 1, 1, CB));       // ACT0[200]: bcast
    cmds.push_back(ld_wgt(0x5000, 0x7FE00, 256));
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
        {"lut_slot", 5}, {"lut_wbase", 0x7FE00 / 32},
    }));

    // EW_ADD: ACT0[0] + ACT0[100] -> ACT1[0]
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_EW_ADD, {
        {"src0_bank", 0}, {"src1_bank", 0}, {"dst_bank", 1}, {"src1_valid", 1},
        {"src0_sbase", 0}, {"src1_sbase", 100}, {"dst_sbase", 0},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"src0_span", sp}, {"src1_span", sp}, {"dst_span", sp},
    }));
    // EW_SUB: ACT1[0] - ACT0[100] -> ACT1[100]
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_EW_SUB, {
        {"src0_bank", 1}, {"src1_bank", 0}, {"dst_bank", 1}, {"src1_valid", 1},
        {"src0_sbase", 0}, {"src1_sbase", 100}, {"dst_sbase", 100},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"src0_span", sp}, {"src1_span", sp}, {"dst_span", sp},
    }));
    // EW_MUL (shift=6): ACT1[0] * ACT1[100] -> ACT0[300]
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_EW_MUL, {
        {"src0_bank", 1}, {"src1_bank", 1}, {"dst_bank", 0}, {"src1_valid", 1},
        {"src0_sbase", 0}, {"src1_sbase", 100}, {"dst_sbase", 300},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"kw_or_shift", 6},
        {"src0_span", sp}, {"src1_span", sp}, {"dst_span", sp},
    }));
    // Broadcast EW_MUL (shift=5): ACT0[300] * ACT0[200] -> ACT1[200]
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_EW_MUL, {
        {"op_flags", isa::FLAG_BROADCAST},
        {"src0_bank", 0}, {"src1_bank", 0}, {"dst_bank", 1}, {"src1_valid", 1},
        {"src0_sbase", 300}, {"src1_sbase", 200}, {"dst_sbase", 200},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"kw_or_shift", 5},
        {"src0_span", sp}, {"src1_span", CB}, {"dst_span", sp},
    }));
    // EW_MAX + EW_MIN
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_EW_MAX, {
        {"src0_bank", 1}, {"src1_bank", 0}, {"dst_bank", 0}, {"src1_valid", 1},
        {"src0_sbase", 200}, {"src1_sbase", 0}, {"dst_sbase", 400},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"src0_span", sp}, {"src1_span", sp}, {"dst_span", sp},
    }));
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_EW_MIN, {
        {"src0_bank", 0}, {"src1_bank", 0}, {"dst_bank", 1}, {"src1_valid", 1},
        {"src0_sbase", 400}, {"src1_sbase", 100}, {"dst_sbase", 300},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"src0_span", sp}, {"src1_span", sp}, {"dst_span", sp},
    }));
    // Standalone ACT_LUT (slot 5)
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_ACT_LUT, {
        {"lut_slot", 5},
        {"src0_bank", 1}, {"dst_bank", 0},
        {"src0_sbase", 300}, {"dst_sbase", 500},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"src0_span", sp}, {"dst_span", sp},
    }));
    // MAXPOOL 2x2 s=2 -> 2x2
    uint64_t p_sp = act_span(2, 2, CB);
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_MAXPOOL2D, {
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 500}, {"dst_sbase", 400},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", 2}, {"out_w", 2},
        {"kh_or_grp", 2}, {"kw_or_shift", 2}, {"sh_or_sy", 2}, {"sw_or_sx", 2},
        {"pt_or_sstep", 0}, {"pl_or_dstep", 0},
        {"src0_span", sp}, {"dst_span", p_sp},
    }));
    // AVGPOOL 2x2 s=2 -> 2x2
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_AVGPOOL2D, {
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 500}, {"dst_sbase", 450},
        {"c_blks", CB}, {"in_h", H}, {"in_w", W}, {"out_h", 2}, {"out_w", 2},
        {"kh_or_grp", 2}, {"kw_or_shift", 2}, {"sh_or_sy", 2}, {"sw_or_sx", 2},
        {"pt_or_sstep", 0}, {"pl_or_dstep", 0},
        {"src0_span", sp}, {"dst_span", p_sp},
    }));
    // Store both pooled results contiguously
    const uint64_t p_bytes = 2 * 2 * CB * 16;
    cmds.push_back(st_2d(0x10000, 2, 400, 2, 2, CB));
    cmds.push_back(st_2d(0x10000 + p_bytes, 2, 450, 2, 2, CB));

    emit_bundle(out_dir, "micro_vec_all", ddr, cmds, 0x10000, p_bytes * 2);
}

// 4. Repack Engine (RESIZE_NEAREST, CONCAT, DEPTH2SPACE) + Strided DMA
void gen_micro_repack_strided(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    // Input 2x3x4cb (64 ch) -> DepthToSpace(2x2) -> 4x6x1cb (16 ch) -> Resize(2x2) -> 8x12x1cb
    // Also Concat 2 inputs (8x12x1cb each) -> 8x12x2cb -> Store
    fill_rand_i8(ddr, 0x0000, 2 * 3 * 4 * 16, 401, -100, 100);
    fill_rand_i8(ddr, 0x2000, 8 * 12 * 1 * 16, 402, -100, 100);
    // Strided payload: 4 rows x 64 bytes with stride 128 bytes -> copy to 0x14000
    fill_rand_i8(ddr, 0x4000, 4 * 128, 403, -90, 90);

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_2d(0x0000, 0, 0, 2, 3, 4));    // ACT0[0]: 2x3x4cb
    cmds.push_back(ld_2d(0x2000, 0, 200, 8, 12, 1)); // ACT0[200]: 8x12x1cb
    // DepthToSpace 2x2: 2x3x4cb -> 4x6x1cb in ACT1[0]
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_DEPTH2SPACE, {
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"c_blks", 1}, {"in_h", 2}, {"in_w", 3}, {"out_h", 4}, {"out_w", 6},
        {"kh_or_grp", 1}, {"sh_or_sy", 2}, {"sw_or_sx", 2},
        {"pt_or_sstep", 4}, {"pl_or_dstep", 1},
        {"src0_span", act_span(2, 3, 4)}, {"dst_span", act_span(4, 6, 1)},
    }));
    // Resize Nearest 2x2: 4x6x1cb -> 8x12x1cb in ACT0[400]
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_RESIZE_NEAREST, {
        {"src0_bank", 1}, {"dst_bank", 0},
        {"src0_sbase", 0}, {"dst_sbase", 400},
        {"c_blks", 1}, {"in_h", 4}, {"in_w", 6}, {"out_h", 8}, {"out_w", 12},
        {"kh_or_grp", 1}, {"sh_or_sy", 2}, {"sw_or_sx", 2},
        {"pt_or_sstep", 1}, {"pl_or_dstep", 1},
        {"src0_span", act_span(4, 6, 1)}, {"dst_span", act_span(8, 12, 1)},
    }));
    // Concat part 0 (ACT0[400]) -> ACT1[100] dst_cb_off=0, dst_step=2
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_CONCAT, {
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 400}, {"dst_sbase", 100},
        {"src_cb_off", 0}, {"dst_cb_off", 0},
        {"c_blks", 1}, {"in_h", 8}, {"in_w", 12}, {"out_h", 8}, {"out_w", 12},
        {"kh_or_grp", 1}, {"pt_or_sstep", 1}, {"pl_or_dstep", 2},
        {"src0_span", act_span(8, 12, 1)}, {"dst_span", act_span(8, 12, 2)},
    }));
    // Concat part 1 (ACT0[200]) -> ACT1[100] dst_cb_off=1, dst_step=2
    cmds.push_back(isa::encode(isa::VEC, isa::OP_G_CONCAT, {
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 200}, {"dst_sbase", 100},
        {"src_cb_off", 0}, {"dst_cb_off", 1},
        {"c_blks", 1}, {"in_h", 8}, {"in_w", 12}, {"out_h", 8}, {"out_w", 12},
        {"kh_or_grp", 1}, {"pt_or_sstep", 1}, {"pl_or_dstep", 2},
        {"src0_span", act_span(8, 12, 1)}, {"dst_span", act_span(8, 12, 2)},
    }));
    cmds.push_back(st_2d(0x10000, 2, 100, 8, 12, 2));

    // Strided LD -> Strided ST test in ACT0[1000]
    cmds.push_back(isa::encode(isa::LD, 2, {
        {"ddr_offset", 0x4000}, {"space", 0}, {"is_strided", 1},
        {"sram_addr", 1000 * 64ULL}, {"sram_span", 4}, {"xfer_bytes", 64},
        {"count", 4}, {"ddr_stride", 128},
    }));
    cmds.push_back(isa::encode(isa::ST, 2, {
        {"ddr_offset", 0x10000 + 8 * 12 * 2 * 16}, {"space", 0}, {"is_strided", 1},
        {"sram_addr", 1000 * 64ULL}, {"sram_span", 4}, {"xfer_bytes", 64},
        {"count", 4}, {"ddr_stride", 128},
    }));

    const uint64_t total_out = 8 * 12 * 2 * 16 + 4 * 128;
    emit_bundle(out_dir, "micro_repack_strided", ddr, cmds, 0x10000, total_out);
}

// 5. Overlap Ping-Pong Chain: concurrent LD/CONV/VEC/ST + FENCE across both banks
void gen_micro_overlap_chain(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    const uint64_t H = 4, W = 8, C = 1;
    const uint64_t bytes = H * W * C * 16; // 512 bytes per tile
    const uint64_t w_bytes = C * 1 * 1 * C * 256; // 256 bytes (1x1 conv)

    for (int t = 0; t < 4; ++t) {
        fill_rand_i8(ddr, t * 0x1000, bytes, 500 + t, -50, 50);
    }
    fill_rand_i8(ddr, 0x8000, w_bytes, 510, -20, 20);
    fill_rand_i8(ddr, 0x8400, w_bytes, 511, -20, 20);

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_wgt(0x8000, 0x0000, w_bytes));
    cmds.push_back(ld_wgt(0x8400, 0x40000, w_bytes)); // WGT_PONG half
    cmds.push_back(isa::encode(isa::CTRL, 1, {{"fence_mask", 0x1}})); // FENCE LD

    // 4 tiles alternating banks for LD/CONV/VEC/ST overlap
    for (int t = 0; t < 4; ++t) {
        uint64_t src_b = t & 1;
        uint64_t dst_b = src_b ^ 1;
        uint64_t src_sp = (src_b == 0) ? 0 : 2;
        uint64_t dst_sp = (dst_b == 0) ? 0 : 2;
        uint64_t s_off = (t / 2) * 32;
        uint64_t w_half = t & 1;
        uint64_t wbase = w_half ? (0x40000 / 32) : 0;

        cmds.push_back(ld_2d(t * 0x1000, src_sp, s_off, H, W, C));
        cmds.push_back(isa::encode(isa::CONV, 0, {
            {"op_flags", isa::FLAG_REQUANT | isa::FLAG_RELU},
            {"src0_bank", src_b}, {"dst_bank", dst_b}, {"wgt_half", w_half},
            {"src0_sbase", s_off}, {"dst_sbase", 200 + s_off},
            {"wgt_wbase", wbase}, {"bias_wbase", 0},
            {"cin_blks", C}, {"cout_blks", C}, {"dst_c_blks", C},
            {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
            {"kh", 1}, {"kw", 1}, {"sh", 1}, {"sw", 1},
            {"pad_top", 0}, {"pad_left", 0},
            {"shift", 9}, {"scale", 64},
            {"src0_span", act_span(H, W, C)},
            {"dst_span", act_span(H, W, C)},
        }));
        cmds.push_back(isa::encode(isa::VEC, isa::OP_G_EW_ADD, {
            {"src0_bank", dst_b}, {"src1_bank", src_b}, {"dst_bank", dst_b}, {"src1_valid", 1},
            {"src0_sbase", 200 + s_off}, {"src1_sbase", s_off}, {"dst_sbase", 400 + s_off},
            {"c_blks", C}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
            {"src0_span", act_span(H, W, C)},
            {"src1_span", act_span(H, W, C)},
            {"dst_span", act_span(H, W, C)},
        }));
        cmds.push_back(st_2d(0x10000 + t * bytes, dst_sp, 400 + s_off, H, W, C));
    }

    emit_bundle(out_dir, "micro_overlap_chain", ddr, cmds, 0x10000, 4 * bytes);
}

// 6. Dynamic LUT Reload (>8 distinct LUTs across 8 physical slots: CONV + VEC ACT_LUT + evict + refetch)
void gen_micro_lut_reload(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    const uint64_t H = 2, W = 4, C = 1;
    const uint64_t bytes = H * W * C * 16;          // 128 bytes per tile
    const uint64_t w_bytes = C * 1 * 1 * C * 256;   // 256 bytes (identity-like 1x1 conv)

    fill_rand_i8(ddr, 0x0000, bytes, 601, -60, 60);
    fill_rand_i8(ddr, 0x4000, w_bytes, 602, -24, 24);

    // 12 distinct 256-byte LUTs stored at 0x6000 + k*256
    const int kNumLuts = 12;
    for (int k = 0; k < kNumLuts; ++k) {
        size_t base = 0x6000 + static_cast<size_t>(k) * 256;
        for (int i = 0; i < 256; ++i) {
            int v = ((i * 13 + k * 29 + 5) % 241) - 120;
            ddr[base + static_cast<size_t>(i)] = static_cast<int8_t>(v);
        }
    }

    // Sequence touches all 12 LUTs (forcing evictions on 8 physical pages) then revisits LUT 0 & 1
    const int seq[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1};
    const uint64_t kStagingRel = 0x3FF00ULL;  // PING tail 256 B
    const uint64_t kStagingWbase = kStagingRel / 32ULL;

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_2d(0x0000, 0, 0, H, W, C));
    cmds.push_back(ld_wgt(0x4000, 0x0000, w_bytes));

    int slot_table[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int next_evict = 0;
    int cur_bank = 0;
    for (size_t step = 0; step < sizeof(seq) / sizeof(seq[0]); ++step) {
        int lut_id = seq[step];
        int slot = -1;
        for (int s = 0; s < 8; ++s) {
            if (slot_table[s] == lut_id) { slot = s; break; }
        }
        if (slot < 0) {
            for (int s = 0; s < 8; ++s) {
                if (slot_table[s] < 0) { slot = s; break; }
            }
            if (slot < 0) {
                slot = next_evict;
                next_evict = (next_evict + 1) & 7;
            }
            cmds.push_back(ld_wgt(0x6000ULL + static_cast<uint64_t>(lut_id) * 256ULL, kStagingRel, 256ULL));
            cmds.push_back(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
                {"lut_slot", static_cast<uint64_t>(slot)},
                {"lut_wbase", kStagingWbase},
            }));
            slot_table[slot] = lut_id;
        }
        // Alternate CONV(FLAG_ACT_LUT) and VEC(OP_G_ACT_LUT) to stress cross-queue slot WAR/RAW!
        if ((step % 3) == 0) {
            int nxt_bank = cur_bank ^ 1;
            cmds.push_back(isa::encode(isa::CONV, 0, {
                {"op_flags", isa::FLAG_REQUANT | isa::FLAG_ACT_LUT},
                {"lut_slot", static_cast<uint64_t>(slot)},
                {"src0_bank", static_cast<uint64_t>(cur_bank)},
                {"dst_bank", static_cast<uint64_t>(nxt_bank)},
                {"wgt_half", 0ULL},
                {"src0_sbase", 0ULL}, {"dst_sbase", 0ULL},
                {"wgt_wbase", 0ULL}, {"bias_wbase", 0ULL},
                {"cin_blks", C}, {"cout_blks", C}, {"dst_c_blks", C},
                {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
                {"kh", 1}, {"kw", 1}, {"sh", 1}, {"sw", 1},
                {"pad_top", 0}, {"pad_left", 0},
                {"shift", 9}, {"scale", 64},
                {"src0_span", act_span(H, W, C)},
                {"dst_span", act_span(H, W, C)},
            }));
            cur_bank = nxt_bank;
        } else {
            cmds.push_back(isa::encode(isa::VEC, isa::OP_G_ACT_LUT, {
                {"lut_slot", static_cast<uint64_t>(slot)},
                {"src0_bank", static_cast<uint64_t>(cur_bank)},
                {"dst_bank", static_cast<uint64_t>(cur_bank)},
                {"src0_sbase", 0ULL}, {"dst_sbase", 0ULL},
                {"c_blks", C}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
                {"src0_span", act_span(H, W, C)},
                {"dst_span", act_span(H, W, C)},
            }));
        }
    }

    uint64_t out_sp = (cur_bank == 0) ? 0ULL : 2ULL;
    cmds.push_back(st_2d(0x10000, out_sp, 0, H, W, C));
    emit_bundle(out_dir, "micro_lut_reload", ddr, cmds, 0x10000, bytes);
}

// -----------------------------------------------------------------------------
// 7. micro_add_post_lut: M2 dual-scale OP_G_EW_ADD + FLAG_ACT_LUT verification
//    Exercises saturation (100+100->127->64, NOT broken 100), negative saturation
//    (-100-100->-128->-64), and half-integer tie-to-even (1->0, 3->2, -1->0, -3->-2),
//    cross-checked against an independent mathematical reference before emitting!
// -----------------------------------------------------------------------------
void gen_micro_add_post_lut(const fs::path& out_dir) {
    const uint64_t H = 2, W = 4, C = 1;
    const uint64_t bytes = H * W * C * 16;  // 128 B
    std::vector<int8_t> ddr(DDR_SIZE, 0);

    // Build deterministic edge-case + random A/B tensors at compute_scale=1.0, output_scale=2.0
    fill_rand_i8(ddr, 0x0000, bytes, 2001, -128, 127);
    fill_rand_i8(ddr, 0x1000, bytes, 2002, -128, 127);

    // Directed edge-case vectors in lanes 0..15 of pixel 0
    const int8_t edge_a[16] = { 100, -100,   1,   3,  -1,  -3,   5,  -5, 127, -128, 127, -128,  64, -64,  0,  42};
    const int8_t edge_b[16] = { 100, -100,   0,   0,   0,   0,   0,   0,   1,   -1, -128,  127,  64, -64,  0,  43};
    for (size_t i = 0; i < 16; ++i) {
        ddr[0x0000 + i] = edge_a[i];
        ddr[0x1000 + i] = edge_b[i];
    }

    // Populate post_lut at DDR 0x2000: R(q, compute=1.0, output=2.0) = sat_i8(rint_even(q / 2.0))
    auto rint_even_local = [](double x) -> int64_t {
        double f = std::floor(x);
        double frac = x - f;
        if (frac > 0.5) return static_cast<int64_t>(f + 1.0);
        if (frac < 0.5) return static_cast<int64_t>(f);
        int64_t fi = static_cast<int64_t>(f);
        return (fi & 1LL) ? (fi + 1LL) : fi;
    };
    for (int u = 0; u < 256; ++u) {
        int8_t qi = static_cast<int8_t>(static_cast<uint8_t>(u));
        int64_t r = rint_even_local(static_cast<double>(qi) / 2.0);
        if (r > 127) r = 127;
        if (r < -128) r = -128;
        ddr[0x2000 + static_cast<size_t>(u)] = static_cast<int8_t>(r);
    }

    // Independent mathematical reference (never shares LUT execution path!)
    std::vector<int8_t> indep_ref(bytes, 0);
    for (size_t i = 0; i < bytes; ++i) {
        int32_t s = static_cast<int32_t>(ddr[0x0000 + i]) + static_cast<int32_t>(ddr[0x1000 + i]);
        if (s > 127) s = 127;
        if (s < -128) s = -128;
        int64_t r = rint_even_local(static_cast<double>(s) / 2.0);
        if (r > 127) r = 127;
        if (r < -128) r = -128;
        indep_ref[i] = static_cast<int8_t>(r);
    }
    // Sanity check directed counterexample & tie-to-even outputs on independent reference
    if (indep_ref[0] != 64 || indep_ref[1] != -64 || indep_ref[2] != 0 ||
        indep_ref[3] != 2 || indep_ref[4] != 0 || indep_ref[5] != -2) {
        throw std::runtime_error("micro_add_post_lut independent reference self-check failed");
    }

    const uint64_t kStagingRel = 0x3FF00ULL;
    const uint64_t kStagingWbase = kStagingRel / 32ULL;
    std::vector<isa::RawWord> cmds = {
        ld_2d(0x0000, 0, 0x0000, H, W, C),  // A -> ACT_BANK0 @ sbase=0
        ld_2d(0x1000, 2, 0x0000, H, W, C),  // B -> ACT_BANK1 @ sbase=0
        ld_wgt(0x2000, kStagingRel, 256ULL),
        isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
            {"lut_slot", 3ULL},
            {"lut_wbase", kStagingWbase},
        }),
        isa::encode(isa::VEC, isa::OP_G_EW_ADD, {
            {"op_flags", isa::FLAG_ACT_LUT},
            {"lut_slot", 3ULL},
            {"src0_bank", 0ULL}, {"src1_bank", 1ULL}, {"dst_bank", 0ULL},
            {"src1_valid", 1ULL},
            {"src0_sbase", 0ULL}, {"src1_sbase", 0ULL}, {"dst_sbase", 16ULL},
            {"c_blks", C}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
            {"src0_span", act_span(H, W, C)},
            {"src1_span", act_span(H, W, C)},
            {"dst_span", act_span(H, W, C)},
        }),
        st_2d(0x10000, 0, 16ULL, H, W, C),
    };

    emit_bundle(out_dir, "micro_add_post_lut", ddr, cmds, 0x10000, bytes);

    // Cross-check emitted VM golden against independent mathematical reference!
    std::ifstream gfs(out_dir / "micro_add_post_lut" / "ddr_golden.bin", std::ios::binary);
    std::vector<int8_t> gddr(DDR_SIZE);
    gfs.read(reinterpret_cast<char*>(gddr.data()), static_cast<std::streamsize>(DDR_SIZE));
    for (size_t i = 0; i < bytes; ++i) {
        if (gddr[0x10000 + i] != indep_ref[i]) {
            throw std::runtime_error("micro_add_post_lut VM golden diverged from independent ref at byte " +
                                     std::to_string(i));
        }
    }
}

// -----------------------------------------------------------------------------
// 8. micro_lut_prefetch: M3 K=2 ping-pong LUT prefetch (0x3FE00 & 0x3FF00) with
//    intervening LD_2D transfers (testing dep_ld=2/3), >8 distinct LUTs (10 tables
//    across 8 physical pages with eviction + revisit), and independent ref check!
// -----------------------------------------------------------------------------
void gen_micro_lut_prefetch(const fs::path& out_dir) {
    const uint64_t H = 2, W = 4, C = 1;
    const uint64_t bytes = H * W * C * 16;  // 128 B
    std::vector<int8_t> ddr(DDR_SIZE, 0);

    fill_rand_i8(ddr, 0x0000, bytes, 3001, -96, 96);
    fill_rand_i8(ddr, 0x0800, bytes, 3002, -32, 32);  // background bank-1 dummy activation

    // 10 distinct non-linear 256-byte LUTs at DDR 0x4000 + k*256
    std::array<std::array<int8_t, 256>, 10> luts{};
    for (int k = 0; k < 10; ++k) {
        uint64_t base = 0x4000ULL + static_cast<uint64_t>(k) * 256ULL;
        for (int u = 0; u < 256; ++u) {
            int x = static_cast<int>(static_cast<int8_t>(static_cast<uint8_t>(u)));
            int y = ((x * (k + 3)) / 5) ^ (k * 9 + 5);
            if (y > 127) y = 127;
            if (y < -128) y = -128;
            luts[static_cast<size_t>(k)][static_cast<size_t>(u)] = static_cast<int8_t>(y);
            ddr[base + static_cast<size_t>(u)] = static_cast<int8_t>(y);
        }
    }

    // Sequence touches all 10 LUTs (forcing physical slot eviction on 8 pages) then revisits 0 & 1
    const int seq[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1};

    // Independent mathematical reference
    std::vector<int8_t> indep_ref(ddr.begin(), ddr.begin() + static_cast<ptrdiff_t>(bytes));
    for (int k : seq) {
        for (size_t i = 0; i < bytes; ++i) {
            indep_ref[i] = luts[static_cast<size_t>(k)][static_cast<uint8_t>(indep_ref[i])];
        }
    }

    // K=2 ping-pong staging slots: slot 0 @ 0x3FE00 (wbase=8176), slot 1 @ 0x3FF00 (wbase=8184)
    const uint64_t stg_rel[2] = {0x3FE00ULL, 0x3FF00ULL};
    const uint64_t stg_wbase[2] = {0x3FE00ULL / 32ULL, 0x3FF00ULL / 32ULL};

    std::vector<isa::RawWord> cmds;
    // Load initial activation into ACT_BANK0, and prefetch LUT 0 (slot 0) + LUT 1 (slot 1) back-to-back!
    cmds.push_back(ld_2d(0x0000, 0, 0, H, W, C));
    cmds.push_back(ld_wgt(0x4000ULL + 0ULL * 256ULL, stg_rel[0], 256ULL));  // LUT 0 -> stg 0
    cmds.push_back(ld_wgt(0x4000ULL + 1ULL * 256ULL, stg_rel[1], 256ULL));  // LUT 1 -> stg 1 (ping-pong!)
    cmds.push_back(ld_2d(0x0800, 2, 0, H, W, C));  // Intervening LD_2D on bank 1 -> LOAD_LUT(0) gets dep_ld=3!

    int phys_slots[12] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3};  // evicts 0,1 then revisits 0,1 into 2,3
    for (int step = 0; step < 12; ++step) {
        int stg = step & 1;
        int phys = phys_slots[step];
        cmds.push_back(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
            {"lut_slot", static_cast<uint64_t>(phys)},
            {"lut_wbase", stg_wbase[stg]},
        }));
        // Prefetch step+2 into the SAME staging slot after LOAD_LUT(step) starts (or step+1 already prefetched in other slot!)
        if (step + 2 < 12) {
            int nxt_lut = seq[step + 2];
            cmds.push_back(ld_wgt(0x4000ULL + static_cast<uint64_t>(nxt_lut) * 256ULL, stg_rel[stg], 256ULL));
        }
        cmds.push_back(isa::encode(isa::VEC, isa::OP_G_ACT_LUT, {
            {"lut_slot", static_cast<uint64_t>(phys)},
            {"src0_bank", 0ULL}, {"dst_bank", 0ULL},
            {"src0_sbase", 0ULL}, {"dst_sbase", 0ULL},
            {"c_blks", C}, {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
            {"src0_span", act_span(H, W, C)},
            {"dst_span", act_span(H, W, C)},
        }));
    }
    cmds.push_back(st_2d(0x10000, 0, 0, H, W, C));

    emit_bundle(out_dir, "micro_lut_prefetch", ddr, cmds, 0x10000, bytes);

    // Independent mathematical reference verification
    std::ifstream gfs(out_dir / "micro_lut_prefetch" / "ddr_golden.bin", std::ios::binary);
    std::vector<int8_t> gddr(DDR_SIZE);
    gfs.read(reinterpret_cast<char*>(gddr.data()), static_cast<std::streamsize>(DDR_SIZE));
    for (size_t i = 0; i < bytes; ++i) {
        if (gddr[0x10000 + i] != indep_ref[i]) {
            throw std::runtime_error("micro_lut_prefetch VM golden diverged from independent ref at byte " +
                                     std::to_string(i));
        }
    }
}

// Mixed-mode append and guard bytes exercise both DMA backpressure and record boundaries.
void gen_compact(const fs::path& dir) {
    for (unsigned test=0;test<3;test++) {
        std::vector<int8_t> image(DDR_SIZE,0);
        std::vector<isa::RawWord> cmds;
        const unsigned out=0x10000;
        const unsigned limit=test==1 ? 144 : 32768;
        std::fill_n(image.begin()+out,limit+64,int8_t(0x55));
        unsigned offset=0;
        auto strip=[&](unsigned mode,unsigned cb,unsigned n,unsigned pay,unsigned flags) {
            constexpr unsigned w=7,h=3;
            const unsigned size=w*h*cb*16;
            fill_rand_i8(image,offset,size,51+offset);
            if (test==2) {
                for (unsigned i=0;i<w*h;i++) {
                    std::fill_n(image.begin()+offset+i*cb*16,n,int8_t(-100));
                    std::fill_n(image.begin()+offset+i*cb*16+n,16-n,int8_t(0));
                }
            }
            cmds.push_back(ld_2d(offset,2,64,h,w,cb));
            std::map<std::string, uint64_t> store{
                {"ddr_offset",out},{"space",2},{"sram_addr",64*64},{"sram_span",act_span(h,w,cb)},
                {"xfer_bytes",limit},{"w",w},{"count",h},{"cb",cb},{"y0",offset?3u:0u},
                {"cb0",(n+15)/16},{"cb_start",n},{"cb_end",pay},{"ddr_stride",uint8_t(-10)},
                {"op_flags",(mode<<2)|flags|(offset?0u:isa::COMPACT_RESET)},{"lut_slot",cmds.size()/2}};
            if (test == 2) {
                // Force every pixel through a one-record buffer, then reset
                // and replay the same pixels with the normal no-hit cutoff.
                auto overflow = store;
                overflow["ddr_stride"] = uint8_t(-128);
                overflow["xfer_bytes"] = 16;
                cmds.push_back(isa::encode(isa::ST,isa::ST_COMPACT,overflow));
            }
            cmds.push_back(isa::encode(isa::ST,isa::ST_COMPACT,store));
            offset+=size;
        };
        if (test!=1) strip(0,2,3,8,0);
        if (test==0) {
            strip(0,2,3,6,isa::COMPACT_YOLO5);
        }
        if (test!=2) strip(1,9,80,64,0);
        emit_bundle(dir,test==0?"micro_compact":test==1?"micro_compact_overflow":"micro_compact_empty",
                    image,cmds,out,limit+64,test==1);
    }
}

// 9. 2x Verification: OC=48 (odd+even), OC=64 (2x paired, non-per-ch bias), OC=16 (single), W%4!=0
void gen_micro_conv_2x_oc_odd_even(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    const uint64_t H = 6, W = 13; // out_wq = 4, W%4 = 1 (tail pixel mask!)
    const uint64_t C0 = 2, C1 = 3, C2 = 4, C3 = 1;
    const uint64_t in_bytes = H * W * C0 * 16;
    const uint64_t w1_bytes = C1 * 3 * 3 * C0 * 256; // 13824
    const uint64_t b1_bytes = C1 * 96;               // 288
    const uint64_t w2_bytes = C2 * 1 * 1 * C1 * 256; // 3072
    const uint64_t b2_bytes = C2 * 32;               // 128 (INT8 non-per-ch bias: 1 word/OC16)
    const uint64_t w3_bytes = C3 * 1 * 1 * C2 * 256; // 1024
    const uint64_t out_bytes = H * W * C3 * 16;

    fill_rand_i8(ddr, 0x0000, in_bytes, 901, -128, 127);
    fill_rand_i8(ddr, 0x4000, w1_bytes, 902, -127, 127);
    fill_rand_i8(ddr, 0x8000, w2_bytes, 903, -127, 127);
    fill_rand_i8(ddr, 0x9000, w3_bytes, 904, -127, 127);

    std::mt19937 rng(905);
    for (uint64_t ob = 0; ob < C1; ++ob) {
        size_t base = 0xA000 + ob * 96;
        for (int c = 0; c < 16; ++c) {
            int32_t b = static_cast<int32_t>((rng() % 2048) - 1024);
            std::memcpy(ddr.data() + base + c * 4, &b, 4);
            ddr[base + 64 + c] = static_cast<int8_t>(static_cast<uint8_t>(16 + (ob * 17 + c * 7) % 100));
        }
    }
    for (uint64_t ob = 0; ob < C2; ++ob) {
        size_t base = 0xA400 + ob * 32;
        for (int c = 0; c < 16; ++c)
            ddr[base + c] = static_cast<int8_t>((int(rng() % 61)) - 30);
    }

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_2d(0x0000, 0, 0, H, W, C0));
    cmds.push_back(ld_wgt(0x4000, 0x0000, w1_bytes));
    cmds.push_back(ld_wgt(0x8000, 0x4000, w2_bytes));
    cmds.push_back(ld_wgt(0x9000, 0x5000, w3_bytes));
    cmds.push_back(ld_wgt(0xA000, 0x6000, b1_bytes));
    cmds.push_back(ld_wgt(0xA400, 0x6400, b2_bytes));
    // Layer 1: 3x3 CO=3 (OC=48: paired OC32 + single OC16), per-ch bias+scale+ReLU
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_BIAS_EN | isa::FLAG_REQUANT | isa::FLAG_RELU | isa::FLAG_PER_CH},
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"wgt_wbase", 0x0000 / 32}, {"bias_wbase", 0x6000 / 32},
        {"cin_blks", C0}, {"cout_blks", C1}, {"dst_c_blks", C1},
        {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"kh", 3}, {"kw", 3}, {"sh", 1}, {"sw", 1},
        {"pad_top", 1}, {"pad_left", 1},
        {"shift", 14}, {"scale", 64},
        {"src0_span", act_span(H, W, C0)}, {"dst_span", act_span(H, W, C1)},
    }));
    // Layer 2: 1x1 CO=4 (OC=64: 2x paired OC32), non-per-ch INT8 bias + requant (no ReLU)
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_BIAS_EN | isa::FLAG_REQUANT},
        {"src0_bank", 1}, {"dst_bank", 0},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"wgt_wbase", 0x4000 / 32}, {"bias_wbase", 0x6400 / 32},
        {"cin_blks", C1}, {"cout_blks", C2}, {"dst_c_blks", C2},
        {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"kh", 1}, {"kw", 1}, {"sh", 1}, {"sw", 1},
        {"pad_top", 0}, {"pad_left", 0},
        {"shift", 12}, {"scale", 45},
        {"src0_span", act_span(H, W, C1)}, {"dst_span", act_span(H, W, C2)},
    }));
    // Layer 3: 1x1 CO=1 (OC=16 single odd block), no bias + ReLU
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_REQUANT | isa::FLAG_RELU},
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"wgt_wbase", 0x5000 / 32}, {"bias_wbase", 0},
        {"cin_blks", C2}, {"cout_blks", C3}, {"dst_c_blks", C3},
        {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"kh", 1}, {"kw", 1}, {"sh", 1}, {"sw", 1},
        {"pad_top", 0}, {"pad_left", 0},
        {"shift", 12}, {"scale", 50},
        {"src0_span", act_span(H, W, C2)}, {"dst_span", act_span(H, W, C3)},
    }));
    cmds.push_back(st_2d(0x10000, 2, 0, H, W, C3));
    emit_bundle(out_dir, "micro_conv_2x_oc_odd_even", ddr, cmds, 0x10000, out_bytes);
}

// 10. 2x Verification: Short tiles (M<16), K=1 paired, stride=2 cross-bank TDP & same-bank fallback
void gen_micro_conv_2x_short_tile_s2(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    const uint64_t H0 = 6, W0 = 7, C0 = 1;
    const uint64_t H1 = 3, W1 = 4, C1 = 2; // m_tile_grp = 3 (<16!), paired OC32
    const uint64_t H2 = 2, W2 = 2, C2 = 3; // m_tile_grp = 2 (<16!), same-bank s2 fallback, OC=48

    fill_rand_i8(ddr, 0x0000, H0 * W0 * C0 * 16, 1001, -128, 127);
    fill_rand_i8(ddr, 0x2000, C1 * 3 * 3 * C0 * 256, 1002, -127, 127); // Conv1 s2 TDP
    fill_rand_i8(ddr, 0x4000, C1 * 1 * 1 * C1 * 256, 1003, -127, 127); // Conv2 1x1 K=2 paired
    fill_rand_i8(ddr, 0x5000, C2 * 3 * 3 * C1 * 256, 1004, -127, 127); // Conv3 s2 fallback CO=3

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_2d(0x0000, 0, 0, H0, W0, C0));
    cmds.push_back(ld_wgt(0x2000, 0x0000, C1 * 3 * 3 * C0 * 256));
    cmds.push_back(ld_wgt(0x4000, 0x2000, C1 * 1 * 1 * C1 * 256));
    cmds.push_back(ld_wgt(0x5000, 0x3000, C2 * 3 * 3 * C1 * 256));
    // Conv1: stride=2 cross-bank TDP, CO=2 paired, M=3
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_REQUANT},
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"wgt_wbase", 0x0000 / 32}, {"bias_wbase", 0},
        {"cin_blks", C0}, {"cout_blks", C1}, {"dst_c_blks", C1},
        {"in_h", H0}, {"in_w", W0}, {"out_h", H1}, {"out_w", W1},
        {"kh", 3}, {"kw", 3}, {"sh", 2}, {"sw", 2},
        {"pad_top", 1}, {"pad_left", 1},
        {"shift", 13}, {"scale", 48},
        {"src0_span", act_span(H0, W0, C0)}, {"dst_span", act_span(H1, W1, C1)},
    }));
    // Conv2: 1x1 K=2, CO=2 paired, M=3 (short tile!)
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_REQUANT | isa::FLAG_RELU},
        {"src0_bank", 1}, {"dst_bank", 0},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"wgt_wbase", 0x2000 / 32}, {"bias_wbase", 0},
        {"cin_blks", C1}, {"cout_blks", C1}, {"dst_c_blks", C1},
        {"in_h", H1}, {"in_w", W1}, {"out_h", H1}, {"out_w", W1},
        {"kh", 1}, {"kw", 1}, {"sh", 1}, {"sw", 1},
        {"pad_top", 0}, {"pad_left", 0},
        {"shift", 11}, {"scale", 52},
        {"src0_span", act_span(H1, W1, C1)}, {"dst_span", act_span(H1, W1, C1)},
    }));
    // Conv3: stride=2 SAME-BANK fallback (bank 0 -> bank 0@200), CO=3 (OC=48), M=2
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_REQUANT},
        {"src0_bank", 0}, {"dst_bank", 0},
        {"src0_sbase", 0}, {"dst_sbase", 200},
        {"wgt_wbase", 0x3000 / 32}, {"bias_wbase", 0},
        {"cin_blks", C1}, {"cout_blks", C2}, {"dst_c_blks", C2},
        {"in_h", H1}, {"in_w", W1}, {"out_h", H2}, {"out_w", W2},
        {"kh", 3}, {"kw", 3}, {"sh", 2}, {"sw", 2},
        {"pad_top", 1}, {"pad_left", 1},
        {"shift", 13}, {"scale", 55},
        {"src0_span", act_span(H1, W1, C1)}, {"dst_span", act_span(H2, W2, C2)},
    }));
    cmds.push_back(st_2d(0x10000, 0, 200, H2, W2, C2));
    emit_bundle(out_dir, "micro_conv_2x_short_tile_s2", ddr, cmds, 0x10000, H2 * W2 * C2 * 16);
}

// 11. 2x Verification: Multi-tile strip (h_tile=30 -> m_tile_grp=510, wb_target=1020 + last tile h=2)
void gen_micro_conv_2x_multitile(const fs::path& out_dir) {
    std::vector<int8_t> ddr(DDR_SIZE, 0);
    // W=68 -> out_wq=17 -> r_tile_max_h=30 (bucket <=20 gives 512/20=25 -> tile0=25*17=425, tile1=7*17=119)
    // Use W=64 -> out_wq=16 -> r_tile_max_h=32 -> tile0=32*16=512 (EXACT MAX_M_TILE_GRP! wb_target=1024!), tile1=2*16=32!
    const uint64_t H = 34, W = 64, CI = 1, CO = 2;
    const uint64_t in_bytes  = H * W * CI * 16;          // 34816
    const uint64_t wgt_bytes = CO * 3 * 3 * CI * 256;    // 4608
    const uint64_t b_bytes   = CO * 96;                  // 192
    const uint64_t out_bytes = H * W * CO * 16;          // 69632

    fill_rand_i8(ddr, 0x0000, in_bytes, 1101, -90, 90);
    fill_rand_i8(ddr, 0xA000, wgt_bytes, 1102, -60, 60);
    std::mt19937 rng(1103);
    for (uint64_t ob = 0; ob < CO; ++ob) {
        size_t base = 0xC000 + ob * 96;
        for (int c = 0; c < 16; ++c) {
            int32_t b = static_cast<int32_t>((rng() % 1024) - 512);
            std::memcpy(ddr.data() + base + c * 4, &b, 4);
            ddr[base + 64 + c] = static_cast<int8_t>(static_cast<uint8_t>(30 + c * 3 + ob * 11));
        }
    }

    std::vector<isa::RawWord> cmds;
    cmds.push_back(ld_2d(0x0000, 0, 0, H, W, CI));
    cmds.push_back(ld_wgt(0xA000, 0x0000, wgt_bytes));
    cmds.push_back(ld_wgt(0xC000, 0x2000, b_bytes));
    cmds.push_back(isa::encode(isa::CONV, 0, {
        {"op_flags", isa::FLAG_BIAS_EN | isa::FLAG_REQUANT | isa::FLAG_RELU | isa::FLAG_PER_CH},
        {"src0_bank", 0}, {"dst_bank", 1},
        {"src0_sbase", 0}, {"dst_sbase", 0},
        {"wgt_wbase", 0}, {"bias_wbase", 0x2000 / 32},
        {"cin_blks", CI}, {"cout_blks", CO}, {"dst_c_blks", CO},
        {"in_h", H}, {"in_w", W}, {"out_h", H}, {"out_w", W},
        {"kh", 3}, {"kw", 3}, {"sh", 1}, {"sw", 1},
        {"pad_top", 1}, {"pad_left", 1},
        {"shift", 13}, {"scale", 64},
        {"src0_span", act_span(H, W, CI)}, {"dst_span", act_span(H, W, CO)},
    }));
    cmds.push_back(st_2d(0x10000, 2, 0, H, W, CO));
    emit_bundle(out_dir, "micro_conv_2x_multitile", ddr, cmds, 0x10000, out_bytes);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: anf_micro_gen <output_dir>\n";
        return 1;
    }
    fs::path out_dir(argv[1]);
    fs::create_directories(out_dir);
    try {
        gen_micro_conv_s1(out_dir);
        gen_micro_conv_s2_tdp_lut(out_dir);
        gen_micro_vec_all(out_dir);
        gen_micro_repack_strided(out_dir);
        gen_micro_overlap_chain(out_dir);
        gen_micro_lut_reload(out_dir);
        gen_micro_add_post_lut(out_dir);
        gen_micro_lut_prefetch(out_dir);
        gen_compact(out_dir);
        gen_micro_conv_2x_oc_odd_even(out_dir);
        gen_micro_conv_2x_short_tile_s2(out_dir);
        gen_micro_conv_2x_multitile(out_dir);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    std::cout << "All micro-ISA VM golden bundles generated successfully.\n";
    return 0;
}
