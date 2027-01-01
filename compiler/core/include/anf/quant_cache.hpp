#ifndef ANF_QUANT_CACHE_HPP
#define ANF_QUANT_CACHE_HPP

#include "anf/quant_engine.hpp"

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace anf {

constexpr uint32_t kQuantCacheVersion = 1u;
constexpr uint64_t kMaxCheckpointBytesPerCut = 96ULL * 1024ULL * 1024ULL;

// Pure C++17 RFC 6234 SHA-256 (zero external dependencies).
class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t len);
    void update_str(const std::string& s);
    void update_u64(uint64_t v);
    void update_i64(int64_t v);
    void update_f64(double v);
    std::string final_hex();

private:
    void transform(const uint8_t block[64]);

    uint32_t state_[8];
    uint64_t bit_len_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    bool finalized_ = false;
};

std::string sha256_hex(const void* data, size_t len);
std::string sha256_str(const std::string& s);

// Atomically move tmp_path onto dst_path (handles Windows overwrite safely).
bool atomic_replace_file(const std::string& tmp_path, const std::string& dst_path);

// Fingerprint all inputs affecting FP32 forward passes & histograms (Level 1).
std::string compute_fp32_fingerprint(const QuantGraph& qg,
                                     const CalibrationDataset& ds,
                                     const std::string& effective_pipe,
                                     bool use_cle,
                                     int hist_bins);

// Cumulative per-layer SHA-256 hashes incorporating upstream layers & quantization policy (Level 2).
std::vector<std::string> compute_layer_prefix_hashes(const QuantGraph& qg,
                                                     const std::vector<EffectiveLayerPolicy>& policies,
                                                     const std::string& fp32_fp,
                                                     double input_scale,
                                                     bool exact_v11_single_minmax);

// Level 1: FP32 range + histogram cache binary file.
bool save_fp32_stats_cache(const std::string& cache_dir,
                           const std::string& fp32_fp,
                           int hist_bins,
                           const TensorStats& input_stats,
                           const std::vector<TensorStats>& pre_stats,
                           const std::vector<TensorStats>& post_stats);

bool load_fp32_stats_cache(const std::string& cache_dir,
                           const std::string& fp32_fp,
                           size_t expected_ops,
                           int expected_hist_bins,
                           TensorStats& input_stats,
                           std::vector<TensorStats>& pre_stats,
                           std::vector<TensorStats>& post_stats);

// Level 2: Prefix metadata JSON referencing valid streaming boundary checkpoints.
struct PrefixCacheMeta {
    uint32_t cache_version = kQuantCacheVersion;
    std::string fp32_fingerprint;
    double input_scale = 1.0;
    std::vector<std::string> prefix_hashes;
    std::vector<int> layer_wp486_counts;
    std::map<std::string, int8_t> tensor_pad_values;
    QuantProfile profile;
    std::vector<LayerQuantMetrics> layer_metrics;
    std::vector<int> checkpoint_ops;
};

std::string prefix_meta_path(const std::string& cache_dir, const std::string& fp32_fp);
std::string checkpoint_file_path(const std::string& cache_dir, const std::string& fp32_fp, int cut_op_idx);

bool save_prefix_meta(const std::string& cache_dir, const PrefixCacheMeta& meta);
bool load_prefix_meta(const std::string& cache_dir, const std::string& fp32_fp, PrefixCacheMeta& meta);

// Level 2: Streaming sample-by-sample boundary checkpoint writer/reader.
class BoundaryCheckpointWriter {
public:
    BoundaryCheckpointWriter() = default;
    ~BoundaryCheckpointWriter();

    BoundaryCheckpointWriter(const BoundaryCheckpointWriter&) = delete;
    BoundaryCheckpointWriter& operator=(const BoundaryCheckpointWriter&) = delete;

    bool open(const std::string& dst_path,
              int cut_op_idx,
              uint64_t n_samples,
              const std::string& fp32_fp,
              const std::string& prefix_hash_before_cut);

    bool write_sample(const std::map<std::string, TensorF32>& fp_live,
                      const std::map<std::string, TensorI8>& q_live);

    bool commit();
    void abort();
    int cut_op_idx() const { return cut_op_idx_; }
    bool is_open() const { return open_; }

private:
    std::ofstream ofs_;
    std::string tmp_path_;
    std::string dst_path_;
    int cut_op_idx_ = -1;
    uint64_t expected_samples_ = 0;
    uint64_t written_samples_ = 0;
    bool open_ = false;
    bool failed_ = false;
};

class BoundaryCheckpointReader {
public:
    BoundaryCheckpointReader() = default;

    bool open(const std::string& path,
              int expected_cut_op_idx,
              uint64_t expected_samples,
              const std::string& expected_fp32_fp,
              const std::string& expected_prefix_hash);

    bool read_next_sample(std::map<std::string, TensorF32>& fp_live,
                          std::map<std::string, TensorI8>& q_live);

    void close();
    bool is_open() const { return open_; }

private:
    std::ifstream ifs_;
    std::streamoff payload_end_ = 0;
    uint64_t expected_samples_ = 0;
    uint64_t read_samples_ = 0;
    bool open_ = false;
};

}  // namespace anf

#endif  // ANF_QUANT_CACHE_HPP
