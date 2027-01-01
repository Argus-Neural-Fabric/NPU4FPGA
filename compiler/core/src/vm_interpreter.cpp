#include "anf/vm_interpreter.hpp"
#include "anf/anf_isa.hpp"
#include "anf/compact.hpp"
#include "anf/diagnostics.hpp"
#include "anf/npy_npz.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

namespace anf {

namespace {

std::vector<uint8_t> read_bin(const std::string& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to read: " + p);
    auto end_pos = ifs.tellg();
    if (end_pos < 0) throw CompilerError("ANF_E_IO_READ", "Failed to determine file size: " + p);
    auto sz = static_cast<size_t>(end_pos);
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        if (!ifs || static_cast<size_t>(ifs.gcount()) != sz) {
            throw CompilerError("ANF_E_IO_READ", "Short read on file: " + p);
        }
    }
    return buf;
}

inline int8_t sat_i8(int64_t x) {
    if (x < -128) return -128;
    if (x > 127) return 127;
    return static_cast<int8_t>(x);
}

inline int64_t rshift_round(int64_t x, int n) {
    return (n > 0) ? ((x + (1LL << (n - 1))) >> n) : x;
}

class AnfVm {
public:
    explicit AnfVm(std::vector<int8_t>& ddr_ref)
        : ddr(ddr_ref),
          act(2ULL * 8192ULL * 4ULL * 16ULL, static_cast<int8_t>(-91)),
          wgt(524288ULL, 0) {}

    uint64_t compact_bytes = 0;
    bool compact_overflow = false;

    void execute(const std::vector<isa::DecodedCmd>& cmds) {
        for (size_t pc = 0; pc < cmds.size(); ++pc) {
            const auto& d = cmds[pc];
            uint8_t q = d.q_class();
            if (q == isa::LD || q == isa::ST) exec_dma(d);
            else if (q == isa::CONV) exec_conv(d);
            else if (q == isa::VEC) exec_vec(d);
        }
    }

private:
    std::vector<int8_t>& ddr;
    std::vector<int8_t> act;  // [2][8192][4][16]
    std::vector<int8_t> wgt;  // [524288]
    std::map<uint64_t, std::array<int8_t, 256>> pages;

    int8_t& act_at(uint64_t bank, uint64_t word, uint64_t sub, uint64_t ch) {
        return act[(((bank * 8192ULL) + word) * 4ULL + sub) * 16ULL + ch];
    }

    void exec_dma(const isa::DecodedCmd& d) {
        if (d.q_class() == isa::ST && d.sub_op() == isa::ST_COMPACT) {
            if (d.get("op_flags") & isa::COMPACT_RESET) {
                compact_bytes = 0;
                compact_overflow = false;
            }
            const auto cb = d.get("cb"), w = d.get("w");
            int8_t pixel[256];
            for (unsigned y=0; y<d.get("count"); ++y) {
                for (unsigned x=0; x<w; ++x) {
                    const auto word = d.get("sram_addr")/64 + (y*((w+3)/4) + x/4)*cb;
                    for (unsigned b=0; b<cb; ++b)
                        std::copy_n(&act_at(d.get("space")/2, word+b, x%4, 0), 16, pixel+16*b);
                    compact::pack(d, y+d.get("y0"), x, pixel, [&](const int8_t* record, unsigned bytes) {
                        if (compact_bytes+bytes > d.get("xfer_bytes")) {
                            compact_overflow = true;
                            return;
                        }
                        std::copy_n(record, bytes, ddr.data()+d.get("ddr_offset")+compact_bytes);
                        compact_bytes += bytes;
                    });
                }
            }
            return;
        }
        uint64_t size = d.get("xfer_bytes");
        if (size == 0) return;
        uint64_t local = d.get("sram_addr");
        uint64_t count = d.get("is_strided") ? d.get("count") : 1ULL;
        uint64_t space = d.get("space");
        bool is_ld = (d.q_class() == isa::LD);

        for (uint64_t i = 0; i < count; ++i) {
            uint64_t start = d.get("ddr_offset") + i * d.get("ddr_stride");
            if (space == 1) {
                std::memcpy(wgt.data() + local, ddr.data() + start, static_cast<size_t>(size));
            } else {
                uint64_t bank = space / 2ULL;
                if (d.sub_op() == 1) {
                    uint64_t cb = d.get("cb");
                    uint64_t w = d.get("w");
                    uint64_t first = d.get("cb_start");
                    uint64_t end = d.get("cb_end") ? d.get("cb_end") : cb;
                    uint64_t n = end - first;
                    uint64_t cb0 = d.get("cb0");
                    uint64_t x0 = d.get("x0");
                    uint64_t y0 = d.get("y0");
                    uint64_t span = d.get("sram_span");
                    uint64_t w_grps = (w + 3ULL) / 4ULL;
                    uint64_t n_vec = size / 16ULL;
                    for (uint64_t t = 0; t < n_vec; ++t) {
                        uint64_t pix = (t + cb0 - first) / n;
                        uint64_t ch = (t + cb0 - first) % n;
                        uint64_t y = (pix + x0) / w;
                        uint64_t x = (pix + x0) % w;
                        uint64_t idx = ((y + y0) * w_grps + x / 4ULL) * cb + ch + first;
                        if (idx >= span) throw CompilerError("ANF_E_VM_SPAN", "ACT_2D_SPAN exceeded");
                        int8_t* sram_p = &act_at(bank, local / 64ULL + idx, x % 4ULL, 0);
                        int8_t* ddr_p = ddr.data() + start + t * 16ULL;
                        if (is_ld) std::memcpy(sram_p, ddr_p, 16);
                        else std::memcpy(ddr_p, sram_p, 16);
                    }
                } else {
                    int8_t* sram_p = act.data() + bank * (8192ULL * 64ULL) + local;
                    int8_t* ddr_p = ddr.data() + start;
                    if (is_ld) std::memcpy(sram_p, ddr_p, static_cast<size_t>(size));
                    else std::memcpy(ddr_p, sram_p, static_cast<size_t>(size));
                }
            }
            local += size;
        }
    }

    std::vector<int8_t> read_tensor(const isa::DecodedCmd& d, const std::string& name,
                                    int h, int w, int cb, int pitch = 0, int ch_off = 0) {
        if (pitch == 0) pitch = cb;
        uint64_t base = d.get(name + "_sbase");
        uint64_t span = d.get(name + "_span");
        uint64_t bank = d.get(name + "_bank");
        int groups = (w + 3) / 4;
        if (static_cast<uint64_t>(h * groups - 1) * pitch + ch_off + cb > span) {
            throw CompilerError("ANF_E_VM_SPAN", name + "_span exceeded");
        }
        std::vector<int8_t> out(static_cast<size_t>(h) * w * cb * 16, 0);
        for (int y = 0; y < h; ++y) {
            for (int g = 0; g < groups; ++g) {
                int row_g = y * groups + g;
                for (int c = 0; c < cb; ++c) {
                    uint64_t word = base + ch_off + static_cast<uint64_t>(row_g) * pitch + c;
                    for (int sub = 0; sub < 4; ++sub) {
                        int x = g * 4 + sub;
                        if (x >= w) continue;
                        std::memcpy(out.data() + ((static_cast<size_t>(y) * w + x) * cb + c) * 16,
                                    &act_at(bank, word, sub, 0), 16);
                    }
                }
            }
        }
        return out;
    }

    void write_tensor(const isa::DecodedCmd& d, const std::string& name,
                      int h, int w, int cb, int pitch, int ch_off, const std::vector<int8_t>& val) {
        if (pitch == 0) pitch = cb;
        uint64_t base = d.get(name + "_sbase");
        uint64_t span = d.get(name + "_span");
        uint64_t bank = d.get(name + "_bank");
        int groups = (w + 3) / 4;
        if (static_cast<uint64_t>(h * groups - 1) * pitch + ch_off + cb > span) {
            throw CompilerError("ANF_E_VM_SPAN", name + "_span exceeded");
        }
        for (int y = 0; y < h; ++y) {
            for (int g = 0; g < groups; ++g) {
                int row_g = y * groups + g;
                for (int c = 0; c < cb; ++c) {
                    uint64_t word = base + ch_off + static_cast<uint64_t>(row_g) * pitch + c;
                    for (int sub = 0; sub < 4; ++sub) {
                        int x = g * 4 + sub;
                        if (x < w) {
                            std::memcpy(&act_at(bank, word, sub, 0),
                                        val.data() + ((static_cast<size_t>(y) * w + x) * cb + c) * 16, 16);
                        } else {
                            std::memset(&act_at(bank, word, sub, 0), 0, 16);
                        }
                    }
                }
            }
        }
    }

    int8_t activate_scalar(const isa::DecodedCmd& d, int8_t y) const {
        if ((d.get("op_flags") & isa::FLAG_RELU) && y < 0) y = 0;
        if ((d.get("op_flags") & isa::FLAG_ACT_LUT) ||
            (d.q_class() == isa::VEC && d.sub_op() == isa::OP_G_ACT_LUT)) {
            y = pages.at(d.get("lut_slot"))[static_cast<uint8_t>(y)];
        }
        return y;
    }

    void exec_conv(const isa::DecodedCmd& d) {
        int ci = static_cast<int>(d.get("cin_blks"));
        int co = static_cast<int>(d.get("cout_blks"));
        int ih = static_cast<int>(d.get("in_h")), iw = static_cast<int>(d.get("in_w"));
        int oh = static_cast<int>(d.get("out_h")), ow = static_cast<int>(d.get("out_w"));
        int kh = static_cast<int>(d.get("kh")), kw = static_cast<int>(d.get("kw"));
        int sh = static_cast<int>(d.get("sh")), sw = static_cast<int>(d.get("sw"));
        int pt = static_cast<int>(d.get("pad_top")), pl = static_cast<int>(d.get("pad_left"));
        int flags = static_cast<int>(d.get("op_flags"));
        int shift = static_cast<int>(d.get("shift"));
        uint64_t wbase = d.get("wgt_wbase") * 32ULL;
        uint64_t bbase = d.get("bias_wbase") * 32ULL;

        auto x = read_tensor(d, "src0", ih, iw, ci);
        bool per_ch = (flags & isa::FLAG_PER_CH) != 0;
        bool has_bias = (flags & isa::FLAG_BIAS_EN) != 0;
        bool do_req = (flags & isa::FLAG_REQUANT) != 0;
        int def_scale = static_cast<int>(d.get("scale"));
        int c_in = ci * 16;
        int c_out = co * 16;

        std::vector<int32_t> b32(c_out, 0);
        std::vector<uint8_t> su8(c_out, static_cast<uint8_t>(def_scale));
        std::vector<int8_t> b8(c_out, 0);
        if (per_ch) {
            for (int ob = 0; ob < co; ++ob) {
                const int8_t* p = wgt.data() + bbase + ob * 96;
                if (has_bias) std::memcpy(&b32[ob * 16], p, 64);
                std::memcpy(&su8[ob * 16], p + 64, 16);
            }
        } else if (has_bias) {
            for (int ob = 0; ob < co; ++ob) {
                std::memcpy(&b8[ob * 16], wgt.data() + bbase + ob * 32, 16);
            }
        }

        std::vector<int8_t> out(static_cast<size_t>(oh) * ow * c_out, 0);
        for (int oy = 0; oy < oh; ++oy) {
            for (int ox = 0; ox < ow; ++ox) {
                for (int ob = 0; ob < co; ++ob) {
                    for (int oc_l = 0; oc_l < 16; ++oc_l) {
                        int oc = ob * 16 + oc_l;
                        int64_t acc = 0;
                        for (int ky = 0; ky < kh; ++ky) {
                            int iy = oy * sh + ky - pt;
                            if (iy < 0 || iy >= ih) continue;
                            for (int kx = 0; kx < kw; ++kx) {
                                int ix = ox * sw + kx - pl;
                                if (ix < 0 || ix >= iw) continue;
                                const int8_t* xp = x.data() + (static_cast<size_t>(iy) * iw + ix) * c_in;
                                for (int ib = 0; ib < ci; ++ib) {
                                    size_t woff = wbase + (((static_cast<size_t>(ob) * kh + ky) * kw + kx) * ci + ib) * 256;
                                    for (int pair = 0; pair < 8; ++pair) {
                                        int8_t w_lo = wgt[woff + (pair * 2 + 0) * 16 + oc_l];
                                        int8_t w_hi = wgt[woff + (pair * 2 + 1) * 16 + oc_l];
                                        acc += static_cast<int64_t>(xp[ib * 16 + pair]) * w_lo +
                                               static_cast<int64_t>(xp[ib * 16 + 8 + pair]) * w_hi;
                                    }
                                }
                            }
                        }
                        if (per_ch && has_bias) acc += b32[oc];
                        if (do_req) acc = rshift_round(acc * static_cast<int64_t>(su8[oc]), shift);
                        int8_t y = sat_i8(acc);
                        if (has_bias && !per_ch) y = sat_i8(static_cast<int64_t>(y) + b8[oc]);
                        out[(static_cast<size_t>(oy) * ow + ox) * c_out + oc] = activate_scalar(d, y);
                    }
                }
            }
        }
        write_tensor(d, "dst", oh, ow, co, static_cast<int>(d.get("dst_c_blks")), 0, out);
    }

    void exec_vec(const isa::DecodedCmd& d) {
        uint8_t op = d.sub_op();
        if (op == isa::OP_G_LOAD_LUT) {
            std::array<int8_t, 256> tbl{};
            std::memcpy(tbl.data(), wgt.data() + d.get("lut_wbase") * 32ULL, 256);
            pages[d.get("lut_slot")] = tbl;
            return;
        }
        int ih = static_cast<int>(d.get("in_h")), iw = static_cast<int>(d.get("in_w"));
        int oh = static_cast<int>(d.get("out_h")), ow = static_cast<int>(d.get("out_w"));
        int cb = static_cast<int>(d.get("c_blks"));
        int c_eff = cb * 16;
        bool repack = (op == 8 || op == 9 || op == 11);
        int sstep = static_cast<int>(d.get("pt_or_sstep"));
        int dstep = static_cast<int>(d.get("pl_or_dstep"));
        int src_cb = (op == 11) ? sstep : cb;
        auto x = read_tensor(d, "src0", ih, iw, src_cb, repack ? sstep : cb, static_cast<int>(d.get("src_cb_off")));

        std::vector<int8_t> out(static_cast<size_t>(oh) * ow * c_eff, 0);
        if (op == 0 || op == 1) {
            int kh = static_cast<int>(d.get("kh_or_grp")), kw = static_cast<int>(d.get("kw_or_shift"));
            int sy = static_cast<int>(d.get("sh_or_sy")), sx = static_cast<int>(d.get("sw_or_sx"));
            int pt = static_cast<int>(d.get("pt_or_sstep")), pl = static_cast<int>(d.get("pl_or_dstep"));
            int div = kh * kw;
            for (int oy = 0; oy < oh; ++oy) {
                for (int ox = 0; ox < ow; ++ox) {
                    for (int ch = 0; ch < c_eff; ++ch) {
                        if (op == 0) {
                            int8_t mx = -128;
                            for (int ky = 0; ky < kh; ++ky) {
                                int iy = oy * sy + ky - pt;
                                for (int kx = 0; kx < kw; ++kx) {
                                    int ix = ox * sx + kx - pl;
                                    int8_t v = (iy >= 0 && iy < ih && ix >= 0 && ix < iw)
                                                   ? x[(static_cast<size_t>(iy) * iw + ix) * c_eff + ch]
                                                   : int8_t(-128);
                                    if (v > mx) mx = v;
                                }
                            }
                            out[(static_cast<size_t>(oy) * ow + ox) * c_eff + ch] = activate_scalar(d, mx);
                        } else {
                            int64_t sum = 0;
                            for (int ky = 0; ky < kh; ++ky) {
                                int iy = oy * sy + ky - pt;
                                if (iy < 0 || iy >= ih) continue;
                                for (int kx = 0; kx < kw; ++kx) {
                                    int ix = ox * sx + kx - pl;
                                    if (ix < 0 || ix >= iw) continue;
                                    sum += x[(static_cast<size_t>(iy) * iw + ix) * c_eff + ch];
                                }
                            }
                            int64_t sg = (sum < 0) ? -1 : 1;
                            int64_t q = (std::llabs(sum) + div / 2) / div;
                            out[(static_cast<size_t>(oy) * ow + ox) * c_eff + ch] = activate_scalar(d, sat_i8(sg * q));
                        }
                    }
                }
            }
        } else if (d.get("src1_valid")) {
            bool bcast = (d.get("op_flags") & isa::FLAG_BROADCAST) != 0;
            auto rhs = read_tensor(d, "src1", bcast ? 1 : ih, bcast ? 1 : iw, cb);
            int sh = static_cast<int>(d.get("kw_or_shift"));
            for (int y = 0; y < ih; ++y) {
                for (int xw = 0; xw < iw; ++xw) {
                    for (int ch = 0; ch < c_eff; ++ch) {
                        size_t i = (static_cast<size_t>(y) * iw + xw) * c_eff + ch;
                        size_t j = bcast ? ch : i;
                        int64_t a = x[i], b = rhs[j], r = 0;
                        if (op == 2) r = a + b;
                        else if (op == 4) r = a - b;
                        else if (op == 5) r = rshift_round(a * b, sh);
                        else if (op == 6) r = std::min(a, b);
                        else if (op == 7) r = std::max(a, b);
                        out[i] = activate_scalar(d, sat_i8(r));
                    }
                }
            }
        } else if (op == 8) {
            int sy = static_cast<int>(d.get("sh_or_sy")), sx = static_cast<int>(d.get("sw_or_sx"));
            for (int y = 0; y < oh; ++y) {
                for (int xw = 0; xw < ow; ++xw) {
                    for (int ch = 0; ch < c_eff; ++ch) {
                        int8_t v = x[(static_cast<size_t>(y / sy) * iw + (xw / sx)) * c_eff + ch];
                        out[(static_cast<size_t>(y) * ow + xw) * c_eff + ch] = activate_scalar(d, v);
                    }
                }
            }
        } else if (op == 11) {
            int bh = oh / ih, bw = ow / iw;
            int src_c = src_cb * 16;
            for (int y = 0; y < ih; ++y) {
                for (int xw = 0; xw < iw; ++xw) {
                    for (int dy = 0; dy < bh; ++dy) {
                        for (int dx = 0; dx < bw; ++dx) {
                            for (int ch = 0; ch < c_eff; ++ch) {
                                int sc = (dy * bw + dx) * c_eff + ch;
                                int8_t v = x[(static_cast<size_t>(y) * iw + xw) * src_c + sc];
                                out[(static_cast<size_t>(y * bh + dy) * ow + (xw * bw + dx)) * c_eff + ch] =
                                    activate_scalar(d, v);
                            }
                        }
                    }
                }
            }
        } else if (op == 3) {
            for (size_t i = 0; i < x.size(); ++i) out[i] = activate_scalar(d, std::max<int8_t>(x[i], 0));
        } else {
            for (size_t i = 0; i < x.size(); ++i) out[i] = activate_scalar(d, x[i]);
        }

        write_tensor(d, "dst", oh, ow, cb, repack ? dstep : cb, static_cast<int>(d.get("dst_cb_off")), out);
    }
};

}  // namespace

JsonValue verify_bundle_vm(const std::string& bundle_dir) {
    namespace fs = std::filesystem;
    auto m_bytes = read_bin((fs::path(bundle_dir) / "manifest.json").string());
    auto manifest = JsonValue::parse(std::string(m_bytes.begin(), m_bytes.end()));

    uint64_t img_size = static_cast<uint64_t>(manifest.at("ddr_image_size").as_int());
    uint64_t cmd_off = static_cast<uint64_t>(manifest.at("cmd_stream_off").as_int());
    uint64_t num_ins = static_cast<uint64_t>(manifest.at("num_instructions").as_int());

    std::vector<int8_t> ddr(static_cast<size_t>(img_size), 0);
    auto ddr_file = read_bin((fs::path(bundle_dir) / "ddr_image.bin").string());
    std::memcpy(ddr.data(), ddr_file.data(), ddr_file.size());

    auto prog = read_bin((fs::path(bundle_dir) / "program.bin").string());
    if (prog.size() != num_ins * 32ULL) {
        throw CompilerError("ANF_E_VERIFY_PROG", "program.bin size mismatch with manifest");
    }
    if (std::memcmp(ddr.data() + cmd_off, prog.data(), prog.size()) != 0) {
        throw CompilerError("ANF_E_VERIFY_PROG", "program.bin does not match embedded stream in ddr_image.bin");
    }

    auto stream = isa::validate_stream(prog, img_size, cmd_off);
    AnfVm vm(ddr);
    vm.execute(stream);

    std::vector<int8_t> expected;
    auto p16_path = fs::path(bundle_dir) / "golden_p16.npy";
    if (!manifest.contains("compact") && fs::exists(p16_path)) {
        auto arr = read_npy(p16_path.string());
        expected.resize(arr.data.size());
        std::memcpy(expected.data(), arr.data.data(), arr.data.size());
    } else {
        auto g_bytes = read_bin((fs::path(bundle_dir) / "golden.bin").string());
        expected.resize(g_bytes.size());
        std::memcpy(expected.data(), g_bytes.data(), g_bytes.size());
    }

    size_t base = 0;
    size_t mismatches = 0;
    JsonValue out_checks = JsonValue::array();
    for (const auto& o : manifest.at("outputs").as_array()) {
        uint64_t start = static_cast<uint64_t>(o.at("ddr_offset").as_int());
        size_t sz = 1;
        for (const auto& dim : o.at("storage_shape").as_array()) sz *= static_cast<size_t>(dim.as_int());
        if (manifest.contains("compact")) {
            if (vm.compact_overflow || vm.compact_bytes > sz || vm.compact_bytes != expected.size())
                throw CompilerError("ANF_E_VERIFY_SIZE", "Compact output overflow or incorrect length");
            sz = vm.compact_bytes;
        }
        if (start > ddr.size() || sz > ddr.size()-start || base+sz > expected.size())
            throw CompilerError("ANF_E_VERIFY_SIZE", "Invalid output or golden range");
        size_t bad = 0;
        for (size_t i = 0; i < sz; ++i) {
            if (ddr[start + i] != expected[base + i]) ++bad;
        }
        mismatches += bad;
        JsonValue oc = JsonValue::object();
        oc.set("name", o.at("name"));
        oc.set("bytes_checked", sz);
        oc.set("mismatches", bad);
        out_checks.push_back(oc);
        base += sz;
    }
    if (base != expected.size()) {
        throw CompilerError("ANF_E_VERIFY_SIZE", "Golden byte span mismatch");
    }

    JsonValue res = JsonValue::object();
    res.set("passed", mismatches == 0);
    res.set("num_instructions", stream.size());
    res.set("physical_bytes_checked", base);
    res.set("total_mismatches", mismatches);
    res.set("outputs", out_checks);
    return res;
}

}  // namespace anf
