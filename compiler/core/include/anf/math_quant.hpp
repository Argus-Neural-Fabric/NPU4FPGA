#ifndef ANF_MATH_QUANT_HPP
#define ANF_MATH_QUANT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace anf {

// IEEE-754 Round-Half-To-Even matching Python np.rint() and Python 3 round().
inline double rint_even(double x) {
    if (!std::isfinite(x)) return x;
    double fl = std::floor(x);
    double diff = x - fl;
    if (diff < 0.5) return fl;
    if (diff > 0.5) return fl + 1.0;
    // Tie: pick even integer
    return (std::fmod(fl, 2.0) == 0.0) ? fl : (fl + 1.0);
}

inline int align16(int x) { return (x + 15) & ~15; }
inline int align32(int x) { return (x + 31) & ~31; }
inline int align64(int x) { return (x + 63) & ~63; }
inline int64_t align64_i64(int64_t x) { return (x + 63) & ~63LL; }
inline uint64_t align64_u64(uint64_t x) { return (x + 63ULL) & ~63ULL; }
inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

inline int sb_words_count(int h, int w, int c) {
    return h * ceil_div(w, 4) * ceil_div(c, 16);
}
inline int sram_span_bytes(int h, int w, int c) {
    return sb_words_count(h, w, c) * 64;
}
inline int ddr_row_bytes(int w, int c) {
    return w * align16(c);
}
inline int ddr_tensor_bytes(int h, int w, int c) {
    return h * w * align16(c);
}

struct TensorI8 {
    int h = 0;
    int w = 0;
    int c = 0;
    std::vector<int8_t> data;  // NHWC contiguous

    size_t idx(int y, int x, int ch) const {
        return (static_cast<size_t>(y) * w + x) * c + ch;
    }
    int8_t at(int y, int x, int ch) const { return data[idx(y, x, ch)]; }
    int8_t& at(int y, int x, int ch) { return data[idx(y, x, ch)]; }
};

std::pair<std::vector<int8_t>, double> quantize_symmetric_int8(
    const double* arr, size_t count, bool is_weight = false);

std::pair<std::vector<int8_t>, double> quantize_symmetric_int8_f32(
    const float* arr, size_t count, bool is_weight = false);

std::pair<int, int> choose_requant_shift_scale(int64_t acc_max);

int8_t hw_sat_add_i8_scalar(int8_t a, int8_t b);
std::vector<int8_t> hw_sat_add_i8(const std::vector<int8_t>& a, const std::vector<int8_t>& b);

TensorI8 hw_conv2d_nhwc(const TensorI8& x_nhwc,
                           const std::vector<int8_t>& w_oihw,
                           int co, int ci, int kh, int kw,
                           const std::vector<int8_t>* b_i8,
                           int h_out, int w_out,
                           int sh, int sw, int pt, int pl,
                           int scale, int shift,
                           bool do_requant = true, bool do_relu = false);

TensorI8 hw_maxpool_nhwc(const TensorI8& x_nhwc,
                         int h_out, int w_out,
                         int kh, int kw, int sh, int sw, int pt, int pl);

TensorI8 hw_avgpool_nhwc(const TensorI8& x_nhwc,
                            int h_out, int w_out,
                            int kh, int kw, int sh, int sw, int pt = 0, int pl = 0);

std::vector<int8_t> pad_nhwc_c16(const TensorI8& x, int8_t pad_val = 0);

struct PackedWeights {
    std::vector<uint8_t> bytes;
    int w_only_bytes = 0;
    int oc_blks = 0;
};

PackedWeights pack_weights(const std::vector<int8_t>& w_oihw,
                              int co_tot, int ci, int kh, int kw,
                              const std::vector<int8_t>* b_i8 = nullptr,
                              const std::vector<int32_t>* bias_i32 = nullptr,
                              const std::vector<uint8_t>* scales_u8 = nullptr,
                              int oc_start = 0, int oc_count = -1);

std::array<int8_t, 256> activation_table(const std::string& kind,
                                         double in_scale, double out_scale,
                                         double alpha = 0.01);

std::array<int8_t, 256> rescale_table(double src_scale, double dst_scale);

TensorI8 fold_conv1_s2d_input(const int8_t* x_nchw, int c, int h2, int w2);
std::vector<int8_t> fold_conv1_s2d_weight(const std::vector<int8_t>& w_oihw,
                                          int co, int ci, int kh, int kw);

struct QuantConvResult {
    TensorI8 out;
    double out_scale = 1.0;
    std::vector<int8_t> qw;  // [co, ci, kh, kw]
    std::vector<int32_t> bias;
    std::vector<uint8_t> scales;
    int shift = 0;
};

QuantConvResult quant_conv_per_ch(const TensorI8& x, double x_scale,
                                  const std::vector<double>& w_oihw,
                                  int co, int ci, int kh, int kw,
                                  const std::vector<double>& b,
                                  int sh, int sw,
                                  int pt, int pl, int pb, int pr,
                                  bool relu);

// Conv/ConvTranspose + optional BatchNorm folding into fused weights and bias
struct FoldedConvWeights {
    std::vector<double> w;  // [co_eff, ci, kh_eff, kw_eff]
    int co_eff = 0;
    int ci = 0;
    int kh = 0;
    int kw = 0;
    std::vector<double> b;
    int block = 1;
    int sh = 1;
    int sw = 1;
    std::array<int, 4> pads = {0, 0, 0, 0};  // pt, pl, pb, pr
};

}  // namespace anf

#endif  // ANF_MATH_QUANT_HPP
