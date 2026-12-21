// AArch64: gcc -O3 -fPIC -shared -fopenmp layout_neon.c -o layout_neon.so
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { TILE = 256, MAX_STRIDE = 64 };

static inline int8_t quant_scalar(float v, double scale) {
    double q = rint((double)v / scale);
    if (q > 127.0) return 127;
    if (q < -127.0) return -127;
    return (int8_t)q;
}

void pack_f32(const float *src, int8_t *dst, int pixels, int channels,
              int stride, double scale) {
    const float64x2_t divisor = vdupq_n_f64(scale);
    const int8x8_t lo_clamp = vdup_n_s8(-127);
    #pragma omp parallel for num_threads(3) schedule(static) if(pixels >= 4096)
    for (int base = 0; base < pixels; base += TILE) {
        int8_t tile[TILE * MAX_STRIDE];
        int count = pixels - base < TILE ? pixels - base : TILE;
        int vec_end = count & ~3;
        int8_t *buf = tile;
        memset(buf, 0, count * stride);
        for (int c = 0; c < channels; ++c) {
            const float *row = src + c * pixels + base;
            for (int i = 0; i < vec_end; i += 4) {
                float32x4_t v = vld1q_f32(row + i);
                float64x2_t lo = vdivq_f64(vcvt_f64_f32(vget_low_f32(v)), divisor);
                float64x2_t hi = vdivq_f64(vcvt_f64_f32(vget_high_f32(v)), divisor);
                int32x2_t qlo = vqmovn_s64(vcvtnq_s64_f64(lo));
                int32x2_t qhi = vqmovn_s64(vcvtnq_s64_f64(hi));
                int16x4_t half = vqmovn_s32(vcombine_s32(qlo, qhi));
                int8x8_t bytes = vmax_s8(vqmovn_s16(vcombine_s16(half, half)), lo_clamp);
                int8_t *p = buf + i * stride + c;
                p[0] = vget_lane_s8(bytes, 0);
                p[stride] = vget_lane_s8(bytes, 1);
                p[2 * stride] = vget_lane_s8(bytes, 2);
                p[3 * stride] = vget_lane_s8(bytes, 3);
            }
            for (int i = vec_end; i < count; ++i) {
                buf[i * stride + c] = quant_scalar(row[i], scale);
            }
        }
        memcpy(dst + base * stride, buf, count * stride);
    }
}

void pack_i8(const int8_t *src, int8_t *dst, int pixels, int channels, int stride) {
    #pragma omp parallel for num_threads(3) schedule(static) if(pixels >= 4096)
    for (int base = 0; base < pixels; base += TILE) {
        int8_t tile[TILE * MAX_STRIDE];
        int count = pixels - base < TILE ? pixels - base : TILE;
        memset(tile, 0, count * stride);
        for (int c = 0; c < channels; ++c) {
            const int8_t *row = src + c * pixels + base;
            for (int i = 0; i < count; ++i)
                tile[i * stride + c] = row[i];
        }
        memcpy(dst + base * stride, tile, count * stride);
    }
}

void copy_bytes(const void *src, void *dst, size_t nbytes) {
    const uint8_t *s = (const uint8_t *)src;
    uint8_t *d = (uint8_t *)dst;
    const size_t chunk = 65536;
    size_t nchunks = (nbytes + chunk - 1) / chunk;
    #pragma omp parallel for num_threads(3) schedule(static) if(nbytes >= 262144)
    for (size_t k = 0; k < nchunks; ++k) {
        size_t off = k * chunk;
        size_t len = (nbytes - off) < chunk ? (nbytes - off) : chunk;
        memcpy(d + off, s + off, len);
    }
}

void unpack_i8(const int8_t *src, int8_t *dst, int pixels, int channels, int stride) {
    #pragma omp parallel for num_threads(3) schedule(static) if(pixels >= 4096)
    for (int base = 0; base < pixels; base += TILE) {
        int8_t tile[TILE * MAX_STRIDE];
        int count = pixels - base < TILE ? pixels - base : TILE;
        memcpy(tile, src + base * stride, count * stride);
        for (int c = 0; c < channels; ++c) {
            int8_t *row = dst + c * pixels + base;
            for (int i = 0; i < count; ++i)
                row[i] = tile[i * stride + c];
        }
    }
}
