#include "anf/math_quant.hpp"
#include "anf/diagnostics.hpp"

#include <cstring>
#include <limits>

namespace anf {

std::pair<std::vector<int8_t>, double> quantize_symmetric_int8(
    const double* arr, size_t count, bool is_weight) {
    double amax = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double v = std::fabs(arr[i]);
        if (v > amax) amax = v;
    }
    double scale = (amax > 1e-12) ? (amax / 127.0) : 1.0;
    std::vector<int8_t> q(count);
    for (size_t i = 0; i < count; ++i) {
        double rq = rint_even(arr[i] / scale);
        if (rq > 127.0) rq = 127.0;
        if (rq < -127.0) rq = -127.0;
        int8_t qi = static_cast<int8_t>(rq);
        if (is_weight && qi < -127) {
            throw CompilerError("ANF_E_WP486_TRAP", "WP486 violation: -128 weight generated");
        }
        q[i] = qi;
    }
    return {std::move(q), scale};
}

std::pair<std::vector<int8_t>, double> quantize_symmetric_int8_f32(
    const float* arr, size_t count, bool is_weight) {
    std::vector<double> d(count);
    for (size_t i = 0; i < count; ++i) d[i] = static_cast<double>(arr[i]);
    return quantize_symmetric_int8(d.data(), count, is_weight);
}

std::pair<int, int> choose_requant_shift_scale(int64_t acc_max) {
    if (acc_max <= 0) return {1, 0};
    for (int shift = 0; shift < 32; ++shift) {
        double raw = 120.0 * static_cast<double>(1LL << shift) / static_cast<double>(acc_max);
        int64_t sc = static_cast<int64_t>(rint_even(raw));
        if (sc >= 1 && sc <= 255) {
            return {static_cast<int>(sc), shift};
        }
    }
    return {1, 16};
}

int8_t hw_sat_add_i8_scalar(int8_t a, int8_t b) {
    int s = static_cast<int>(a) + static_cast<int>(b);
    if (s > 127) s = 127;
    if (s < -128) s = -128;
    return static_cast<int8_t>(s);
}

std::vector<int8_t> hw_sat_add_i8(const std::vector<int8_t>& a, const std::vector<int8_t>& b) {
    std::vector<int8_t> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) out[i] = hw_sat_add_i8_scalar(a[i], b[i]);
    return out;
}

static inline int8_t clamp_i8(int64_t v, bool relu = false) {
    int64_t lo = relu ? 0 : -128;
    if (v < lo) return static_cast<int8_t>(lo);
    if (v > 127) return 127;
    return static_cast<int8_t>(v);
}

TensorI8 hw_conv2d_nhwc(const TensorI8& x_nhwc,
                           const std::vector<int8_t>& w_oihw,
                           int co, int ci, int kh, int kw,
                           const std::vector<int8_t>* b_i8,
                           int h_out, int w_out,
                           int sh, int sw, int pt, int pl,
                           int scale, int shift,
                           bool do_requant, bool do_relu) {
    TensorI8 out;
    out.h = h_out;
    out.w = w_out;
    out.c = co;
    out.data.resize(static_cast<size_t>(h_out) * w_out * co);

    const int h_in = x_nhwc.h;
    const int w_in = x_nhwc.w;

    for (int oy = 0; oy < h_out; ++oy) {
        for (int ox = 0; ox < w_out; ++ox) {
            for (int oc = 0; oc < co; ++oc) {
                int64_t acc = 0;
                const int8_t* w_oc = w_oihw.data() + static_cast<size_t>(oc) * ci * kh * kw;
                for (int ky = 0; ky < kh; ++ky) {
                    int iy = oy * sh + ky - pt;
                    if (iy < 0 || iy >= h_in) continue;
                    for (int kx = 0; kx < kw; ++kx) {
                        int ix = ox * sw + kx - pl;
                        if (ix < 0 || ix >= w_in) continue;
                        const int8_t* x_px = x_nhwc.data.data() +
                                             (static_cast<size_t>(iy) * w_in + ix) * ci;
                        for (int ic = 0; ic < ci; ++ic) {
                            acc += static_cast<int64_t>(x_px[ic]) *
                                   static_cast<int64_t>(w_oc[(ic * kh + ky) * kw + kx]);
                        }
                    }
                }
                int8_t q;
                if (do_requant) {
                    int64_t prod = acc * static_cast<int64_t>(scale);
                    if (shift > 0) {
                        prod = (prod + (1LL << (shift - 1))) >> shift;
                    }
                    q = clamp_i8(prod);
                } else {
                    q = clamp_i8(acc);
                }
                if (b_i8 != nullptr) {
                    q = hw_sat_add_i8_scalar(q, (*b_i8)[oc]);
                }
                if (do_relu && q < 0) q = 0;
                out.data[(static_cast<size_t>(oy) * w_out + ox) * co + oc] = q;
            }
        }
    }
    return out;
}

TensorI8 hw_maxpool_nhwc(const TensorI8& x_nhwc,
                         int h_out, int w_out,
                         int kh, int kw, int sh, int sw, int pt, int pl) {
    TensorI8 out;
    out.h = h_out;
    out.w = w_out;
    out.c = x_nhwc.c;
    out.data.assign(static_cast<size_t>(h_out) * w_out * x_nhwc.c, -128);

    const int h_in = x_nhwc.h;
    const int w_in = x_nhwc.w;
    const int c = x_nhwc.c;

    for (int oy = 0; oy < h_out; ++oy) {
        for (int ox = 0; ox < w_out; ++ox) {
            int8_t* dst = out.data.data() + (static_cast<size_t>(oy) * w_out + ox) * c;
            for (int ky = 0; ky < kh; ++ky) {
                int iy = oy * sh + ky - pt;
                if (iy < 0 || iy >= h_in) continue;
                for (int kx = 0; kx < kw; ++kx) {
                    int ix = ox * sw + kx - pl;
                    if (ix < 0 || ix >= w_in) continue;
                    const int8_t* src = x_nhwc.data.data() +
                                        (static_cast<size_t>(iy) * w_in + ix) * c;
                    for (int ch = 0; ch < c; ++ch) {
                        if (src[ch] > dst[ch]) dst[ch] = src[ch];
                    }
                }
            }
        }
    }
    return out;
}

TensorI8 hw_avgpool_nhwc(const TensorI8& x_nhwc,
                            int h_out, int w_out,
                            int kh, int kw, int sh, int sw, int pt, int pl) {
    TensorI8 out;
    out.h = h_out;
    out.w = w_out;
    out.c = x_nhwc.c;
    out.data.resize(static_cast<size_t>(h_out) * w_out * x_nhwc.c);

    const int h_in = x_nhwc.h;
    const int w_in = x_nhwc.w;
    const int c = x_nhwc.c;
    const int64_t div = static_cast<int64_t>(kh) * kw;

    for (int oy = 0; oy < h_out; ++oy) {
        for (int ox = 0; ox < w_out; ++ox) {
            std::vector<int64_t> acc(c, 0);
            for (int ky = 0; ky < kh; ++ky) {
                int iy = oy * sh + ky - pt;
                if (iy < 0 || iy >= h_in) continue;
                for (int kx = 0; kx < kw; ++kx) {
                    int ix = ox * sw + kx - pl;
                    if (ix < 0 || ix >= w_in) continue;
                    const int8_t* src = x_nhwc.data.data() +
                                        (static_cast<size_t>(iy) * w_in + ix) * c;
                    for (int ch = 0; ch < c; ++ch) acc[ch] += src[ch];
                }
            }
            int8_t* dst = out.data.data() + (static_cast<size_t>(oy) * w_out + ox) * c;
            for (int ch = 0; ch < c; ++ch) {
                int64_t a = acc[ch];
                int64_t sign = (a < 0) ? -1 : 1;
                int64_t q = (std::llabs(a) + (div / 2)) / div;
                dst[ch] = clamp_i8(sign * q);
            }
        }
    }
    return out;
}

std::vector<int8_t> pad_nhwc_c16(const TensorI8& x, int8_t pad_val) {
    int c_pad = align16(x.c);
    std::vector<int8_t> out(static_cast<size_t>(x.h) * x.w * c_pad, pad_val);
    if (c_pad == x.c) {
        return x.data;
    }
    for (int y = 0; y < x.h; ++y) {
        for (int xx = 0; xx < x.w; ++xx) {
            size_t src_off = (static_cast<size_t>(y) * x.w + xx) * x.c;
            size_t dst_off = (static_cast<size_t>(y) * x.w + xx) * c_pad;
            std::memcpy(out.data() + dst_off, x.data.data() + src_off, static_cast<size_t>(x.c));
        }
    }
    return out;
}

PackedWeights pack_weights(const std::vector<int8_t>& w_oihw,
                              int co_tot, int ci, int kh, int kw,
                              const std::vector<int8_t>* b_i8,
                              const std::vector<int32_t>* bias_i32,
                              const std::vector<uint8_t>* scales_u8,
                              int oc_start, int oc_count) {
    if (oc_count < 0) oc_count = co_tot - oc_start;
    for (int oc = 0; oc < oc_count; ++oc) {
        const int8_t* w_oc = w_oihw.data() + static_cast<size_t>(oc_start + oc) * ci * kh * kw;
        for (int i = 0; i < ci * kh * kw; ++i) {
            if (w_oc[i] < -127) {
                throw CompilerError("ANF_E_WP486_TRAP",
                                    "WP486 forbids -128 weights! Found " + std::to_string(w_oc[i]));
            }
        }
    }

    int oc_blks = ceil_div(oc_count, 16);
    int ic_blks = ceil_div(ci, 16);
    int oc_pad = oc_blks * 16;

    // Target order: [oc_blks, kh, kw, ic_blks, 8(pair), 2(hi_lo), 16(oc)]
    int w_only = oc_blks * kh * kw * ic_blks * 256;
    PackedWeights res;
    res.w_only_bytes = w_only;
    res.oc_blks = oc_blks;
    res.bytes.assign(static_cast<size_t>(w_only), 0);

    for (int ob = 0; ob < oc_blks; ++ob) {
        for (int oc_l = 0; oc_l < 16; ++oc_l) {
            int oc_rel = ob * 16 + oc_l;
            if (oc_rel >= oc_count) break;
            int oc_abs = oc_start + oc_rel;
            for (int ky = 0; ky < kh; ++ky) {
                for (int kx = 0; kx < kw; ++kx) {
                    for (int ib = 0; ib < ic_blks; ++ib) {
                        for (int hl = 0; hl < 2; ++hl) {
                            for (int pair = 0; pair < 8; ++pair) {
                                int ic = ib * 16 + hl * 8 + pair;
                                if (ic >= ci) continue;
                                int8_t val = w_oihw[((static_cast<size_t>(oc_abs) * ci + ic) * kh + ky) * kw + kx];
                                size_t dst = ((((((static_cast<size_t>(ob) * kh + ky) * kw + kx) * ic_blks + ib) * 8 + pair) * 2 + hl) * 16) + oc_l;
                                res.bytes[dst] = static_cast<uint8_t>(val);
                            }
                        }
                    }
                }
            }
        }
    }

    if (bias_i32 != nullptr || scales_u8 != nullptr) {
        std::vector<int32_t> b32(oc_pad, 0);
        std::vector<uint8_t> s8(oc_pad, 0);
        if (bias_i32 != nullptr) {
            for (int i = 0; i < oc_count; ++i) b32[i] = (*bias_i32)[oc_start + i];
        }
        if (scales_u8 != nullptr) {
            for (int i = 0; i < oc_count; ++i) s8[i] = (*scales_u8)[oc_start + i];
        }
        res.bytes.reserve(res.bytes.size() + static_cast<size_t>(oc_blks) * 96);
        for (int ob = 0; ob < oc_blks; ++ob) {
            for (int i = 0; i < 16; ++i) {
                uint32_t v = static_cast<uint32_t>(b32[ob * 16 + i]);
                for (int b = 0; b < 4; ++b) res.bytes.push_back(static_cast<uint8_t>((v >> (b * 8)) & 0xFFu));
            }
            for (int i = 0; i < 16; ++i) res.bytes.push_back(s8[ob * 16 + i]);
            res.bytes.insert(res.bytes.end(), 16, 0);
        }
    } else if (b_i8 != nullptr) {
        std::vector<int8_t> b8(oc_pad, 0);
        for (int i = 0; i < oc_count; ++i) b8[i] = (*b_i8)[oc_start + i];
        res.bytes.reserve(res.bytes.size() + static_cast<size_t>(oc_blks) * 32);
        for (int ob = 0; ob < oc_blks; ++ob) {
            for (int i = 0; i < 16; ++i) res.bytes.push_back(static_cast<uint8_t>(b8[ob * 16 + i]));
            res.bytes.insert(res.bytes.end(), 16, 0);
        }
    }

    return res;
}

std::array<int8_t, 256> activation_table(const std::string& kind,
                                         double in_scale, double out_scale,
                                         double alpha) {
    if (!std::isfinite(in_scale) || !std::isfinite(out_scale) || in_scale <= 0.0 || out_scale <= 0.0) {
        throw CompilerError("ANF_E_QUANT", "Invalid quantization scale for LUT");
    }
    std::array<int8_t, 256> table{};
    for (int u = 0; u < 256; ++u) {
        int8_t qi = static_cast<int8_t>(static_cast<uint8_t>(u));
        double x = static_cast<double>(qi) * in_scale;
        double y = 0.0;
        if (kind == "Sigmoid" || kind == "SiLU") {
            double xc = std::max(-700.0, std::min(700.0, x));
            y = 1.0 / (1.0 + std::exp(-xc));
            if (kind == "SiLU") y *= x;
        } else if (kind == "LeakyRelu") {
            y = (x < 0.0) ? (alpha * x) : x;
        } else if (kind == "HardSwish") {
            double t = std::max(0.0, std::min(6.0, x + 3.0));
            y = x * t / 6.0;
        } else if (kind == "Relu6") {
            y = std::max(0.0, std::min(6.0, x));
        } else {
            throw CompilerError("ANF_E_UNSUPPORTED_ACT", "Unsupported activation LUT kind: " + kind);
        }
        double q = rint_even(y / out_scale);
        if (q > 127.0) q = 127.0;
        if (q < -128.0) q = -128.0;
        table[u] = static_cast<int8_t>(q);
    }
    return table;
}

std::array<int8_t, 256> rescale_table(double src_scale, double dst_scale) {
    std::array<int8_t, 256> table{};
    for (int u = 0; u < 256; ++u) {
        int8_t qi = static_cast<int8_t>(static_cast<uint8_t>(u));
        double q = rint_even(static_cast<double>(qi) * src_scale / dst_scale);
        if (q > 127.0) q = 127.0;
        if (q < -128.0) q = -128.0;
        table[u] = static_cast<int8_t>(q);
    }
    return table;
}

TensorI8 fold_conv1_s2d_input(const int8_t* x_nchw, int c, int h2, int w2) {
    int h = h2 / 2;
    int w = w2 / 2;
    TensorI8 out;
    out.h = h;
    out.w = w;
    out.c = 12;
    out.data.resize(static_cast<size_t>(h) * w * 12);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int sy = 0; sy < 2; ++sy) {
                for (int sx = 0; sx < 2; ++sx) {
                    for (int ic = 0; ic < c; ++ic) {
                        int c_new = (sy * 2 + sx) * 3 + ic;
                        size_t src = (static_cast<size_t>(ic) * h2 + (y * 2 + sy)) * w2 + (x * 2 + sx);
                        out.at(y, x, c_new) = x_nchw[src];
                    }
                }
            }
        }
    }
    return out;
}

std::vector<int8_t> fold_conv1_s2d_weight(const std::vector<int8_t>& w_oihw,
                                          int co, int ci, int kh, int kw) {
    if (ci != 3 || kh != 7 || kw != 7) {
        throw CompilerError("ANF_E_S2D", "S2D folding requires [co, 3, 7, 7]");
    }
    std::vector<int8_t> w_s2d(static_cast<size_t>(co) * 12 * 4 * 4, 0);
    // Match Python floor division for negative numbers: (-3) // 2 == -2, (-3) % 2 == 1
    auto py_floordiv2 = [](int a) -> std::pair<int, int> {
        int q = (a >= 0) ? (a / 2) : ((a - 1) / 2);
        int r = a - q * 2;
        return {q, r};
    };
    for (int ky = 0; ky < 7; ++ky) {
        auto [dy, sy] = py_floordiv2(ky - 3);
        int fy = dy + 2;
        for (int kx = 0; kx < 7; ++kx) {
            auto [dx, sx] = py_floordiv2(kx - 3);
            int fx = dx + 2;
            for (int ic = 0; ic < 3; ++ic) {
                int c_new = (sy * 2 + sx) * 3 + ic;
                for (int oc = 0; oc < co; ++oc) {
                    size_t src = ((static_cast<size_t>(oc) * 3 + ic) * 7 + ky) * 7 + kx;
                    size_t dst = ((static_cast<size_t>(oc) * 12 + c_new) * 4 + fy) * 4 + fx;
                    w_s2d[dst] = w_oihw[src];
                }
            }
        }
    }
    return w_s2d;
}

QuantConvResult quant_conv_per_ch(const TensorI8& x, double x_scale,
                                  const std::vector<double>& w_oihw,
                                  int co, int ci, int kh, int kw,
                                  const std::vector<double>& b,
                                  int sh, int sw,
                                  int pt, int pl, int pb, int pr,
                                  bool relu) {
    if (ci != x.c || static_cast<int64_t>(ci) * kh * kw * 128 * 127 > 2147483647LL) {
        throw CompilerError("ANF_E_QUANT_CONV", "Incompatible channels or unsafe INT32 accumulator");
    }

    std::vector<double> ws(co, 1e-12);
    std::vector<int8_t> qw(static_cast<size_t>(co) * ci * kh * kw, 0);
    std::vector<int32_t> bias(co, 0);

    double ws_max = 0.0;
    for (int oc = 0; oc < co; ++oc) {
        const double* w_oc = w_oihw.data() + static_cast<size_t>(oc) * ci * kh * kw;
        double w_amax = 0.0;
        for (int i = 0; i < ci * kh * kw; ++i) {
            double v = std::fabs(w_oc[i]);
            if (v > w_amax) w_amax = v;
        }
        double s = w_amax / 127.0;
        double b_floor = std::fabs(b[oc]) / (x_scale * 2147483647.0);
        if (b_floor > s) s = b_floor;
        if (1e-12 > s) s = 1e-12;
        ws[oc] = s;
        if (s > ws_max) ws_max = s;

        int8_t* qw_oc = qw.data() + static_cast<size_t>(oc) * ci * kh * kw;
        for (int i = 0; i < ci * kh * kw; ++i) {
            double q = rint_even(w_oc[i] / s);
            if (q > 127.0) q = 127.0;
            if (q < -127.0) q = -127.0;
            qw_oc[i] = static_cast<int8_t>(q);
        }
        double bq = rint_even(b[oc] / (x_scale * s));
        if (bq > 2147483647.0) bq = 2147483647.0;
        if (bq < -2147483648.0) bq = -2147483648.0;
        bias[oc] = static_cast<int32_t>(bq);
    }

    int h_pad = x.h + pt + pb;
    int w_pad = x.w + pl + pr;
    int h_out = (h_pad - kh) / sh + 1;
    int w_out = (w_pad - kw) / sw + 1;

    std::vector<int64_t> acc(static_cast<size_t>(h_out) * w_out * co, 0);
    std::vector<int64_t> max_acc(co, std::numeric_limits<int64_t>::min());
    std::vector<int64_t> min_acc(co, std::numeric_limits<int64_t>::max());

    for (int oy = 0; oy < h_out; ++oy) {
        for (int ox = 0; ox < w_out; ++ox) {
            int64_t* a_px = acc.data() + (static_cast<size_t>(oy) * w_out + ox) * co;
            for (int oc = 0; oc < co; ++oc) {
                int64_t sum = 0;
                const int8_t* qw_oc = qw.data() + static_cast<size_t>(oc) * ci * kh * kw;
                for (int ky = 0; ky < kh; ++ky) {
                    int iy = oy * sh + ky - pt;
                    if (iy < 0 || iy >= x.h) continue;
                    for (int kx = 0; kx < kw; ++kx) {
                        int ix = ox * sw + kx - pl;
                        if (ix < 0 || ix >= x.w) continue;
                        const int8_t* x_px = x.data.data() + (static_cast<size_t>(iy) * x.w + ix) * ci;
                        for (int ic = 0; ic < ci; ++ic) {
                            sum += static_cast<int64_t>(x_px[ic]) *
                                   static_cast<int64_t>(qw_oc[(ic * kh + ky) * kw + kx]);
                        }
                    }
                }
                sum += static_cast<int64_t>(bias[oc]);
                a_px[oc] = sum;
                if (sum > max_acc[oc]) max_acc[oc] = sum;
                if (sum < min_acc[oc]) min_acc[oc] = sum;
            }
        }
    }

    double peak_max = 0.0;
    for (int oc = 0; oc < co; ++oc) {
        int64_t peak = max_acc[oc];
        if (!relu && -min_acc[oc] > peak) peak = -min_acc[oc];
        double v = static_cast<double>(peak) * ws[oc] * x_scale;
        if (oc == 0 || v > peak_max) peak_max = v;
    }

    double out_scale = std::max({peak_max / 127.0, 1e-10, (ws_max * x_scale) / 255.0});
    double gain_max = 0.0;
    std::vector<double> gain(co);
    for (int oc = 0; oc < co; ++oc) {
        gain[oc] = ws[oc] * x_scale / out_scale;
        if (oc == 0 || gain[oc] > gain_max) gain_max = gain[oc];
    }

    int shift = static_cast<int>(std::floor(std::log2(255.0 / gain_max)));
    if (shift < 0) shift = 0;
    if (shift > 40) shift = 40;

    std::vector<uint8_t> scales(co);
    double mult = static_cast<double>(1ULL << shift);
    for (int oc = 0; oc < co; ++oc) {
        double sv = rint_even(gain[oc] * mult);
        if (sv < 1.0) sv = 1.0;
        if (sv > 255.0) sv = 255.0;
        scales[oc] = static_cast<uint8_t>(sv);
    }

    QuantConvResult res;
    res.out.h = h_out;
    res.out.w = w_out;
    res.out.c = co;
    res.out.data.resize(acc.size());
    for (size_t px = 0; px < static_cast<size_t>(h_out) * w_out; ++px) {
        for (int oc = 0; oc < co; ++oc) {
            int64_t val = acc[px * co + oc] * static_cast<int64_t>(scales[oc]);
            if (shift > 0) {
                val = (val + (1LL << (shift - 1))) >> shift;
            }
            res.out.data[px * co + oc] = clamp_i8(val, relu);
        }
    }
    res.out_scale = out_scale;
    res.qw = std::move(qw);
    res.bias = std::move(bias);
    res.scales = std::move(scales);
    res.shift = shift;
    return res;
}

}  // namespace anf
