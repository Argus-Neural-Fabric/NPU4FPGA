#include "anf/quant_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace anf {

namespace {

constexpr char kFp32Magic[8] = {'A', 'N', 'F', 'Q', 'F', 'P', '3', '2'};
constexpr char kCkptMagic[8] = {'A', 'N', 'F', 'Q', 'C', 'K', 'P', 'T'};
constexpr char kCkptEndMagic[8] = {'A', 'N', 'F', 'Q', 'E', 'N', 'D', '!'};

constexpr uint32_t kShaK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

std::string make_temp_sibling(const std::string& dst_path) {
    static std::atomic<uint64_t> seq{0};
    uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    uint64_t ticks = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#ifdef _WIN32
    uint64_t pid = static_cast<uint64_t>(_getpid());
#else
    uint64_t pid = static_cast<uint64_t>(getpid());
#endif
    return dst_path + ".tmp." + std::to_string(pid) + "." + std::to_string(id) + "." + std::to_string(ticks);
}

std::string short_fp(const std::string& fp) {
    return fp.size() >= 16 ? fp.substr(0, 16) : fp;
}

template <typename T>
bool write_pod(std::ostream& os, const T& v) {
    os.write(reinterpret_cast<const char*>(&v), static_cast<std::streamsize>(sizeof(T)));
    return static_cast<bool>(os);
}

template <typename T>
bool read_pod(std::istream& is, T& v) {
    is.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(T)));
    return static_cast<bool>(is);
}

bool write_hashed_pod(std::ostream& os, Sha256& h, const void* ptr, size_t n) {
    os.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n));
    h.update(ptr, n);
    return static_cast<bool>(os);
}

bool read_hashed_pod(std::istream& is, Sha256& h, void* ptr, size_t n) {
    is.read(reinterpret_cast<char*>(ptr), static_cast<std::streamsize>(n));
    if (!is) return false;
    h.update(ptr, n);
    return true;
}

bool write_str_bin(std::ostream& os, const std::string& s) {
    uint32_t len = static_cast<uint32_t>(s.size());
    if (!write_pod(os, len)) return false;
    if (len > 0) {
        os.write(s.data(), static_cast<std::streamsize>(len));
    }
    return static_cast<bool>(os);
}

bool read_str_bin(std::istream& is, std::string& s, uint32_t max_len = 65536u) {
    uint32_t len = 0;
    if (!read_pod(is, len) || len > max_len) return false;
    s.resize(len);
    if (len > 0) {
        is.read(&s[0], static_cast<std::streamsize>(len));
    }
    return static_cast<bool>(is);
}

bool write_stats_record(std::ostream& os, Sha256& h, const TensorStats& st, uint32_t hbins) {
    if (!write_hashed_pod(os, h, &st.min_v, sizeof(double))) return false;
    if (!write_hashed_pod(os, h, &st.max_v, sizeof(double))) return false;
    if (!write_hashed_pod(os, h, &st.absmax, sizeof(double))) return false;
    uint32_t count = static_cast<uint32_t>(st.abs_hist.size());
    if (count != hbins) return false;
    if (count > 0) {
        if (!write_hashed_pod(os, h, st.abs_hist.data(), static_cast<size_t>(count) * sizeof(uint64_t))) return false;
    }
    return true;
}

bool read_stats_record(std::istream& is, Sha256& h, TensorStats& st, uint32_t hbins) {
    if (!read_hashed_pod(is, h, &st.min_v, sizeof(double))) return false;
    if (!read_hashed_pod(is, h, &st.max_v, sizeof(double))) return false;
    if (!read_hashed_pod(is, h, &st.absmax, sizeof(double))) return false;
    st.abs_hist.resize(hbins);
    if (hbins > 0) {
        if (!read_hashed_pod(is, h, st.abs_hist.data(), static_cast<size_t>(hbins) * sizeof(uint64_t))) return false;
    }
    return true;
}

}  // namespace

// =============================================================================
// SHA-256 (RFC 6234)
// =============================================================================

Sha256::Sha256() {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + kShaK[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const void* data, size_t len) {
    if (len == 0 || finalized_) return;
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    bit_len_ += static_cast<uint64_t>(len) * 8ULL;

    if (buf_len_ > 0) {
        size_t take = std::min(len, size_t{64} - buf_len_);
        std::memcpy(buf_ + buf_len_, p, take);
        buf_len_ += take;
        p += take;
        len -= take;
        if (buf_len_ == 64) {
            transform(buf_);
            buf_len_ = 0;
        }
    }
    while (len >= 64) {
        transform(p);
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        std::memcpy(buf_, p, len);
        buf_len_ = len;
    }
}

void Sha256::update_str(const std::string& s) {
    uint64_t n = static_cast<uint64_t>(s.size());
    update_u64(n);
    if (!s.empty()) update(s.data(), s.size());
}

void Sha256::update_u64(uint64_t v) {
    update(&v, sizeof(v));
}

void Sha256::update_i64(int64_t v) {
    update(&v, sizeof(v));
}

void Sha256::update_f64(double v) {
    if (v == 0.0) v = 0.0;  // normalize -0.0
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    update_u64(bits);
}

std::string Sha256::final_hex() {
    if (!finalized_) {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0;
            transform(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0;
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((bit_len_ >> (56 - i * 8)) & 0xffu);
        }
        transform(buf_);
        finalized_ = true;
    }
    static const char* kHex = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 4; ++j) {
            uint8_t byte = static_cast<uint8_t>((state_[i] >> (24 - j * 8)) & 0xffu);
            out[static_cast<size_t>(i * 8 + j * 2)] = kHex[(byte >> 4) & 0xf];
            out[static_cast<size_t>(i * 8 + j * 2 + 1)] = kHex[byte & 0xf];
        }
    }
    return out;
}

std::string sha256_hex(const void* data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.final_hex();
}

std::string sha256_str(const std::string& s) {
    return sha256_hex(s.data(), s.size());
}

// =============================================================================
// Atomic File Helper
// =============================================================================

bool atomic_replace_file(const std::string& tmp_path, const std::string& dst_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path tmp(tmp_path);
    fs::path dst(dst_path);
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }
#ifdef _WIN32
    std::wstring wtmp = tmp.wstring();
    std::wstring wdst = dst.wstring();
    if (MoveFileExW(wtmp.c_str(), wdst.c_str(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return true;
    }
    std::error_code rm_ec;
    fs::remove(tmp, rm_ec);
    return false;
#else
    if (std::rename(tmp_path.c_str(), dst_path.c_str()) == 0) {
        return true;
    }
    std::error_code rm_ec;
    fs::remove(tmp, rm_ec);
    return false;
#endif
}

// =============================================================================
// Fingerprinting
// =============================================================================

std::string compute_fp32_fingerprint(const QuantGraph& qg,
                                     const CalibrationDataset& ds,
                                     const std::string& effective_pipe,
                                     bool use_cle,
                                     int hist_bins) {
    Sha256 h;
    h.update_u64(kQuantCacheVersion);
    h.update_str(version::kCoreVersion);
    h.update_str(effective_pipe);
    h.update_u64(use_cle ? 1ULL : 0ULL);
    h.update_u64(static_cast<uint64_t>(hist_bins));
    h.update_str(qg.input_name);
    h.update_u64(static_cast<uint64_t>(qg.input_shape.size()));
    for (int64_t d : qg.input_shape) h.update_i64(d);
    h.update_u64(static_cast<uint64_t>(qg.output_names.size()));
    for (const auto& o : qg.output_names) h.update_str(o);

    h.update_u64(static_cast<uint64_t>(qg.ops.size()));
    for (const auto& op : qg.ops) {
        h.update_i64(op.idx);
        h.update_str(op.kind);
        h.update_str(op.name);
        h.update_str(op.out_name);
        h.update_u64(static_cast<uint64_t>(op.inputs.size()));
        for (const auto& inp : op.inputs) h.update_str(inp);
        h.update_u64(op.has_act ? 1ULL : 0ULL);
        h.update_u64(op.relu ? 1ULL : 0ULL);
        h.update_str(op.act_kind);
        h.update_f64(op.act_alpha);
        h.update_i64(op.kh);
        h.update_i64(op.kw);
        h.update_i64(op.sh);
        h.update_i64(op.sw);
        h.update_i64(op.pt);
        h.update_i64(op.pl);
        h.update_i64(op.pb);
        h.update_i64(op.pr);
        h.update_i64(op.sy);
        h.update_i64(op.sx);
        h.update_i64(op.out_h);
        h.update_i64(op.out_w);
        h.update_i64(op.out_c);
        h.update_u64(static_cast<uint64_t>(op.split_outs.size()));
        for (const auto& so : op.split_outs) {
            h.update_str(so.name);
            h.update_i64(so.offset);
            h.update_i64(so.count);
        }
        const auto& fw = op.folded;
        h.update_i64(fw.co_eff);
        h.update_i64(fw.ci);
        h.update_i64(fw.kh);
        h.update_i64(fw.kw);
        h.update_i64(fw.sh);
        h.update_i64(fw.sw);
        h.update_i64(fw.block);
        for (int p : fw.pads) h.update_i64(p);
        h.update_u64(static_cast<uint64_t>(fw.w.size()));
        if (!fw.w.empty()) h.update(fw.w.data(), fw.w.size() * sizeof(double));
        h.update_u64(static_cast<uint64_t>(fw.b.size()));
        if (!fw.b.empty()) h.update(fw.b.data(), fw.b.size() * sizeof(double));
    }

    h.update_u64(static_cast<uint64_t>(qg.qdq_act_scales.size()));
    for (const auto& kv : qg.qdq_act_scales) {
        h.update_str(kv.first);
        h.update_f64(kv.second);
    }
    h.update_u64(static_cast<uint64_t>(qg.qdq_weight_scales.size()));
    for (const auto& kv : qg.qdq_weight_scales) {
        h.update_i64(kv.first);
        h.update_u64(static_cast<uint64_t>(kv.second.size()));
        for (double s : kv.second) h.update_f64(s);
    }

    h.update_str(ds.mode);
    h.update_u64(static_cast<uint64_t>(ds.samples.size()));
    for (const auto& s : ds.samples) {
        h.update_u64(static_cast<uint64_t>(s.nchw.size()));
        if (!s.nchw.empty()) h.update(s.nchw.data(), s.nchw.size() * sizeof(float));
    }
    return h.final_hex();
}

std::vector<std::string> compute_layer_prefix_hashes(const QuantGraph& qg,
                                                     const std::vector<EffectiveLayerPolicy>& policies,
                                                     const std::string& fp32_fp,
                                                     double input_scale,
                                                     bool exact_v11_single_minmax) {
    std::vector<std::string> out(qg.ops.size());
    std::string prev = fp32_fp;
    for (size_t oi = 0; oi < qg.ops.size(); ++oi) {
        Sha256 h;
        h.update_str(prev);
        h.update_u64(static_cast<uint64_t>(oi));
        if (oi == 0) {
            h.update_f64(input_scale);
            h.update_u64(exact_v11_single_minmax ? 1ULL : 0ULL);
        }
        const auto& p = policies[oi];
        h.update_str(act_calib_method_name(p.act_method));
        h.update_f64(p.percentile);
        h.update_str(weight_quant_method_name(p.weight_method));
        h.update_u64(p.fixed_out_scale.has_value() ? 1ULL : 0ULL);
        if (p.fixed_out_scale.has_value()) h.update_f64(*p.fixed_out_scale);
        h.update_u64(p.bias_correction ? 1ULL : 0ULL);
        h.update_u64(p.overridden ? 1ULL : 0ULL);
        prev = h.final_hex();
        out[oi] = prev;
    }
    return out;
}

// =============================================================================
// Level 1: FP32 Range + Histogram Cache
// =============================================================================

static std::string fp32_stats_path(const std::string& cache_dir, const std::string& fp32_fp) {
    return (std::filesystem::path(cache_dir) / ("fp32_stats_" + short_fp(fp32_fp) + ".bin")).string();
}

bool save_fp32_stats_cache(const std::string& cache_dir,
                           const std::string& fp32_fp,
                           int hist_bins,
                           const TensorStats& input_stats,
                           const std::vector<TensorStats>& pre_stats,
                           const std::vector<TensorStats>& post_stats) {
    if (cache_dir.empty() || fp32_fp.size() != 64 || pre_stats.size() != post_stats.size()) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(cache_dir, ec);
    if (ec) return false;

    std::string dst = fp32_stats_path(cache_dir, fp32_fp);
    std::string tmp = make_temp_sibling(dst);
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(kFp32Magic, 8);
        uint32_t ver = kQuantCacheVersion;
        uint32_t num_ops = static_cast<uint32_t>(pre_stats.size());
        uint32_t hbins = static_cast<uint32_t>(std::max(0, hist_bins));
        if (!write_pod(ofs, ver) || !write_pod(ofs, num_ops) || !write_pod(ofs, hbins)) {
            ofs.close();
            fs::remove(tmp, ec);
            return false;
        }
        ofs.write(fp32_fp.data(), 64);

        Sha256 payload_h;
        bool ok = write_stats_record(ofs, payload_h, input_stats, hbins);
        for (size_t i = 0; ok && i < pre_stats.size(); ++i) {
            ok = write_stats_record(ofs, payload_h, pre_stats[i], hbins) &&
                 write_stats_record(ofs, payload_h, post_stats[i], hbins);
        }
        std::string digest = payload_h.final_hex();
        ofs.write(digest.data(), 64);
        ok = ok && static_cast<bool>(ofs);
        ofs.flush();
        if (!ok) {
            ofs.close();
            fs::remove(tmp, ec);
            return false;
        }
    }
    return atomic_replace_file(tmp, dst);
}

bool load_fp32_stats_cache(const std::string& cache_dir,
                           const std::string& fp32_fp,
                           size_t expected_ops,
                           int expected_hist_bins,
                           TensorStats& input_stats,
                           std::vector<TensorStats>& pre_stats,
                           std::vector<TensorStats>& post_stats) {
    if (cache_dir.empty() || fp32_fp.size() != 64) return false;
    std::string path = fp32_stats_path(cache_dir, fp32_fp);
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    char magic[8]{};
    uint32_t ver = 0, num_ops = 0, hbins = 0;
    ifs.read(magic, 8);
    if (!ifs || std::memcmp(magic, kFp32Magic, 8) != 0) return false;
    if (!read_pod(ifs, ver) || !read_pod(ifs, num_ops) || !read_pod(ifs, hbins)) return false;
    if (ver != kQuantCacheVersion || num_ops != expected_ops ||
        static_cast<int>(hbins) != expected_hist_bins) {
        return false;
    }
    std::string stored_fp(64, '\0');
    ifs.read(&stored_fp[0], 64);
    if (!ifs || stored_fp != fp32_fp) return false;

    TensorStats in_tmp;
    std::vector<TensorStats> pre_tmp(expected_ops), post_tmp(expected_ops);
    Sha256 payload_h;
    if (!read_stats_record(ifs, payload_h, in_tmp, hbins)) return false;
    for (size_t i = 0; i < expected_ops; ++i) {
        if (!read_stats_record(ifs, payload_h, pre_tmp[i], hbins) ||
            !read_stats_record(ifs, payload_h, post_tmp[i], hbins)) {
            return false;
        }
    }
    std::string stored_digest(64, '\0');
    ifs.read(&stored_digest[0], 64);
    if (!ifs || stored_digest != payload_h.final_hex()) return false;

    input_stats = std::move(in_tmp);
    pre_stats = std::move(pre_tmp);
    post_stats = std::move(post_tmp);
    return true;
}

// =============================================================================
// Level 2: Prefix Metadata JSON
// =============================================================================

std::string prefix_meta_path(const std::string& cache_dir, const std::string& fp32_fp) {
    return (std::filesystem::path(cache_dir) / ("prefix_meta_" + short_fp(fp32_fp) + ".json")).string();
}

std::string checkpoint_file_path(const std::string& cache_dir, const std::string& fp32_fp, int cut_op_idx) {
    return (std::filesystem::path(cache_dir) /
            ("ckpt_" + short_fp(fp32_fp) + "_op" + std::to_string(cut_op_idx) + ".bin")).string();
}

bool save_prefix_meta(const std::string& cache_dir, const PrefixCacheMeta& meta) {
    if (cache_dir.empty() || meta.fp32_fingerprint.size() != 64) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(cache_dir, ec);
    if (ec) return false;

    JsonValue j = JsonValue::object();
    j.set("cache_version", static_cast<int64_t>(meta.cache_version));
    j.set("fp32_fingerprint", meta.fp32_fingerprint);
    j.set("input_scale", meta.input_scale);

    JsonValue ph = JsonValue::array();
    for (const auto& s : meta.prefix_hashes) ph.push_back(s);
    j.set("prefix_hashes", std::move(ph));

    JsonValue wc = JsonValue::array();
    for (int c : meta.layer_wp486_counts) wc.push_back(c);
    j.set("layer_wp486_counts", std::move(wc));

    JsonValue pv = JsonValue::object();
    for (const auto& kv : meta.tensor_pad_values) pv.set(kv.first, static_cast<int>(kv.second));
    j.set("tensor_pad_values", std::move(pv));

    j.set("profile", meta.profile.to_json());

    JsonValue lm = JsonValue::array();
    for (const auto& m : meta.layer_metrics) lm.push_back(m.to_json());
    j.set("layer_metrics", std::move(lm));

    JsonValue co = JsonValue::array();
    for (int idx : meta.checkpoint_ops) co.push_back(idx);
    j.set("checkpoint_ops", std::move(co));

    std::string dst = prefix_meta_path(cache_dir, meta.fp32_fingerprint);
    std::string tmp = make_temp_sibling(dst);
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return false;
        ofs << j.dump(0) << '\n';
        ofs.flush();
        if (!ofs) {
            ofs.close();
            fs::remove(tmp, ec);
            return false;
        }
    }
    return atomic_replace_file(tmp, dst);
}

bool load_prefix_meta(const std::string& cache_dir, const std::string& fp32_fp, PrefixCacheMeta& meta) {
    if (cache_dir.empty() || fp32_fp.size() != 64) return false;
    try {
        std::string path = prefix_meta_path(cache_dir, fp32_fp);
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        JsonValue j = JsonValue::parse(ss.str());
        if (!j.is_object()) return false;
        if (static_cast<uint32_t>(j.at("cache_version").as_int(0)) != kQuantCacheVersion) return false;
        std::string stored_fp = j.at("fp32_fingerprint").as_string_or("");
        if (stored_fp != fp32_fp) return false;

        PrefixCacheMeta out;
        out.cache_version = kQuantCacheVersion;
        out.fp32_fingerprint = stored_fp;
        out.input_scale = j.at("input_scale").as_double(1.0);
        if (j.contains("prefix_hashes") && j.at("prefix_hashes").is_array()) {
            for (const auto& x : j.at("prefix_hashes").as_array()) out.prefix_hashes.push_back(x.as_string());
        }
        if (j.contains("layer_wp486_counts") && j.at("layer_wp486_counts").is_array()) {
            for (const auto& x : j.at("layer_wp486_counts").as_array()) {
                out.layer_wp486_counts.push_back(static_cast<int>(x.as_int()));
            }
        }
        if (j.contains("tensor_pad_values") && j.at("tensor_pad_values").is_object()) {
            for (const auto& kv : j.at("tensor_pad_values").as_object()) {
                out.tensor_pad_values[kv.first] = static_cast<int8_t>(kv.second.as_int());
            }
        }
        out.profile = QuantProfile::from_json(j.at("profile"));
        if (j.contains("layer_metrics") && j.at("layer_metrics").is_array()) {
            for (const auto& x : j.at("layer_metrics").as_array()) {
                out.layer_metrics.push_back(LayerQuantMetrics::from_json(x));
            }
        }
        if (j.contains("checkpoint_ops") && j.at("checkpoint_ops").is_array()) {
            for (const auto& x : j.at("checkpoint_ops").as_array()) {
                out.checkpoint_ops.push_back(static_cast<int>(x.as_int()));
            }
        }
        meta = std::move(out);
        return true;
    } catch (...) {
        return false;
    }
}

// =============================================================================
// Level 2: Streaming Boundary Checkpoints
// =============================================================================

BoundaryCheckpointWriter::~BoundaryCheckpointWriter() {
    if (open_) abort();
}

bool BoundaryCheckpointWriter::open(const std::string& dst_path,
                                    int cut_op_idx,
                                    uint64_t n_samples,
                                    const std::string& fp32_fp,
                                    const std::string& prefix_hash_before_cut) {
    if (open_) abort();
    if (dst_path.empty() || fp32_fp.size() != 64 || prefix_hash_before_cut.size() != 64) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(dst_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);

    dst_path_ = dst_path;
    tmp_path_ = make_temp_sibling(dst_path);
    cut_op_idx_ = cut_op_idx;
    expected_samples_ = n_samples;
    written_samples_ = 0;
    failed_ = false;

    ofs_.open(tmp_path_, std::ios::binary | std::ios::trunc);
    if (!ofs_) return false;

    uint32_t ver = kQuantCacheVersion;
    int32_t cut_i32 = static_cast<int32_t>(cut_op_idx);
    ofs_.write(kCkptMagic, 8);
    if (!write_pod(ofs_, ver) || !write_pod(ofs_, cut_i32) || !write_pod(ofs_, n_samples)) {
        abort();
        return false;
    }
    ofs_.write(fp32_fp.data(), 64);
    ofs_.write(prefix_hash_before_cut.data(), 64);
    if (!ofs_) {
        abort();
        return false;
    }
    open_ = true;
    return true;
}

bool BoundaryCheckpointWriter::write_sample(const std::map<std::string, TensorF32>& fp_live,
                                            const std::map<std::string, TensorI8>& q_live) {
    if (!open_ || failed_) return false;
    uint32_t n_fp = static_cast<uint32_t>(fp_live.size());
    if (!write_pod(ofs_, n_fp)) {
        failed_ = true;
        return false;
    }
    for (const auto& kv : fp_live) {
        const auto& t = kv.second;
        int32_t h = t.h, w = t.w, c = t.c;
        uint64_t ne = static_cast<uint64_t>(t.data.size());
        if (!write_str_bin(ofs_, kv.first) || !write_pod(ofs_, h) || !write_pod(ofs_, w) ||
            !write_pod(ofs_, c) || !write_pod(ofs_, ne)) {
            failed_ = true;
            return false;
        }
        if (ne > 0) {
            ofs_.write(reinterpret_cast<const char*>(t.data.data()),
                       static_cast<std::streamsize>(ne * sizeof(float)));
        }
        if (!ofs_) {
            failed_ = true;
            return false;
        }
    }

    uint32_t n_q = static_cast<uint32_t>(q_live.size());
    if (!write_pod(ofs_, n_q)) {
        failed_ = true;
        return false;
    }
    for (const auto& kv : q_live) {
        const auto& t = kv.second;
        int32_t h = t.h, w = t.w, c = t.c;
        uint64_t ne = static_cast<uint64_t>(t.data.size());
        if (!write_str_bin(ofs_, kv.first) || !write_pod(ofs_, h) || !write_pod(ofs_, w) ||
            !write_pod(ofs_, c) || !write_pod(ofs_, ne)) {
            failed_ = true;
            return false;
        }
        if (ne > 0) {
            ofs_.write(reinterpret_cast<const char*>(t.data.data()),
                       static_cast<std::streamsize>(ne));
        }
        if (!ofs_) {
            failed_ = true;
            return false;
        }
    }
    written_samples_++;
    return true;
}

bool BoundaryCheckpointWriter::commit() {
    if (!open_) return false;
    if (failed_ || written_samples_ != expected_samples_) {
        abort();
        return false;
    }
    ofs_.write(kCkptEndMagic, 8);
    if (!write_pod(ofs_, written_samples_)) {
        abort();
        return false;
    }
    ofs_.flush();
    bool ok = static_cast<bool>(ofs_);
    ofs_.close();
    open_ = false;
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp_path_, ec);
        return false;
    }
    return atomic_replace_file(tmp_path_, dst_path_);
}

void BoundaryCheckpointWriter::abort() {
    if (ofs_.is_open()) ofs_.close();
    if (!tmp_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(tmp_path_, ec);
    }
    open_ = false;
    failed_ = true;
}

bool BoundaryCheckpointReader::open(const std::string& path,
                                    int expected_cut_op_idx,
                                    uint64_t expected_samples,
                                    const std::string& expected_fp32_fp,
                                    const std::string& expected_prefix_hash) {
    close();
    if (path.empty() || expected_fp32_fp.size() != 64 || expected_prefix_hash.size() != 64) return false;
    ifs_.open(path, std::ios::binary | std::ios::ate);
    if (!ifs_) return false;
    auto file_size = ifs_.tellg();
    constexpr std::streamoff kHeaderSize = 8 + 4 + 4 + 8 + 64 + 64;
    constexpr std::streamoff kFooterSize = 8 + 8;
    if (file_size < kHeaderSize + kFooterSize) {
        close();
        return false;
    }

    // Verify footer integrity marker before reading samples.
    ifs_.seekg(file_size - kFooterSize, std::ios::beg);
    char end_magic[8]{};
    uint64_t end_samples = 0;
    ifs_.read(end_magic, 8);
    if (!ifs_ || std::memcmp(end_magic, kCkptEndMagic, 8) != 0 || !read_pod(ifs_, end_samples) ||
        end_samples != expected_samples) {
        close();
        return false;
    }

    // Verify header.
    ifs_.seekg(0, std::ios::beg);
    char magic[8]{};
    uint32_t ver = 0;
    int32_t cut_i32 = -1;
    uint64_t n_samples = 0;
    ifs_.read(magic, 8);
    if (!ifs_ || std::memcmp(magic, kCkptMagic, 8) != 0) {
        close();
        return false;
    }
    if (!read_pod(ifs_, ver) || !read_pod(ifs_, cut_i32) || !read_pod(ifs_, n_samples)) {
        close();
        return false;
    }
    if (ver != kQuantCacheVersion || cut_i32 != expected_cut_op_idx || n_samples != expected_samples) {
        close();
        return false;
    }
    std::string stored_fp(64, '\0');
    std::string stored_ph(64, '\0');
    ifs_.read(&stored_fp[0], 64);
    ifs_.read(&stored_ph[0], 64);
    if (!ifs_ || stored_fp != expected_fp32_fp || stored_ph != expected_prefix_hash) {
        close();
        return false;
    }
    payload_end_ = file_size - kFooterSize;
    expected_samples_ = expected_samples;
    read_samples_ = 0;
    open_ = true;
    return true;
}

bool BoundaryCheckpointReader::read_next_sample(std::map<std::string, TensorF32>& fp_live,
                                                std::map<std::string, TensorI8>& q_live) {
    if (!open_ || read_samples_ >= expected_samples_) return false;
    fp_live.clear();
    q_live.clear();

    auto safe_elems = [](int32_t h, int32_t w, int32_t c, uint64_t& out) -> bool {
        if (h < 0 || w < 0 || c < 0) return false;
        uint64_t uh = static_cast<uint64_t>(h);
        uint64_t uw = static_cast<uint64_t>(w);
        uint64_t uc = static_cast<uint64_t>(c);
        if (uh == 0 || uw == 0 || uc == 0) {
            out = 0;
            return true;
        }
        if (uh > std::numeric_limits<uint64_t>::max() / uw) return false;
        uint64_t hw = uh * uw;
        if (hw > std::numeric_limits<uint64_t>::max() / uc) return false;
        out = hw * uc;
        return true;
    };

    auto remaining_payload = [&]() -> uint64_t {
        std::streamoff pos = ifs_.tellg();
        if (pos < 0 || pos > payload_end_) return 0;
        return static_cast<uint64_t>(payload_end_ - pos);
    };

    uint64_t total_alloc_bytes = 0;
    uint32_t n_fp = 0;
    if (!read_pod(ifs_, n_fp) || n_fp > 4096u) {
        close();
        return false;
    }
    for (uint32_t i = 0; i < n_fp; ++i) {
        std::string name;
        int32_t h = 0, w = 0, c = 0;
        uint64_t ne = 0, calc = 0;
        if (!read_str_bin(ifs_, name) || !read_pod(ifs_, h) || !read_pod(ifs_, w) ||
            !read_pod(ifs_, c) || !read_pod(ifs_, ne)) {
            close();
            return false;
        }
        if (!safe_elems(h, w, c, calc) || calc != ne) {
            close();
            return false;
        }
        if (ne > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
            close();
            return false;
        }
        uint64_t nbytes = ne * sizeof(float);
        if (nbytes > remaining_payload() ||
            nbytes > kMaxCheckpointBytesPerCut ||
            total_alloc_bytes > kMaxCheckpointBytesPerCut - nbytes) {
            close();
            return false;
        }
        total_alloc_bytes += nbytes;
        TensorF32 t;
        t.h = h; t.w = w; t.c = c;
        t.data.resize(static_cast<size_t>(ne));
        if (ne > 0) {
            ifs_.read(reinterpret_cast<char*>(t.data.data()),
                      static_cast<std::streamsize>(nbytes));
            if (static_cast<uint64_t>(ifs_.gcount()) != nbytes) {
                close();
                return false;
            }
        }
        if (!ifs_) {
            close();
            return false;
        }
        fp_live[std::move(name)] = std::move(t);
    }

    uint32_t n_q = 0;
    if (!read_pod(ifs_, n_q) || n_q > 4096u) {
        close();
        return false;
    }
    for (uint32_t i = 0; i < n_q; ++i) {
        std::string name;
        int32_t h = 0, w = 0, c = 0;
        uint64_t ne = 0, calc = 0;
        if (!read_str_bin(ifs_, name) || !read_pod(ifs_, h) || !read_pod(ifs_, w) ||
            !read_pod(ifs_, c) || !read_pod(ifs_, ne)) {
            close();
            return false;
        }
        if (!safe_elems(h, w, c, calc) || calc != ne) {
            close();
            return false;
        }
        if (ne > remaining_payload() ||
            ne > kMaxCheckpointBytesPerCut ||
            total_alloc_bytes > kMaxCheckpointBytesPerCut - ne) {
            close();
            return false;
        }
        total_alloc_bytes += ne;
        TensorI8 t;
        t.h = h; t.w = w; t.c = c;
        t.data.resize(static_cast<size_t>(ne));
        if (ne > 0) {
            ifs_.read(reinterpret_cast<char*>(t.data.data()),
                      static_cast<std::streamsize>(ne));
            if (static_cast<uint64_t>(ifs_.gcount()) != ne) {
                close();
                return false;
            }
        }
        if (!ifs_) {
            close();
            return false;
        }
        q_live[std::move(name)] = std::move(t);
    }
    read_samples_++;
    return true;
}

void BoundaryCheckpointReader::close() {
    if (ifs_.is_open()) ifs_.close();
    open_ = false;
    read_samples_ = 0;
    expected_samples_ = 0;
}

}  // namespace anf
