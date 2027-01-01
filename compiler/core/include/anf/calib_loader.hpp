#ifndef ANF_CALIB_LOADER_HPP
#define ANF_CALIB_LOADER_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace anf {

struct CalibrationSample {
    std::string name;
    std::vector<float> nchw;  // [1, C, H, W] contiguous float32
};

struct CalibrationDataset {
    std::string mode;         // synthetic_seed*, single_sample, npy_batch, npz_archive, npy_directory, manifest_list, manifest_json
    std::string source_path;
    std::vector<int64_t> shape;  // [1, C, H, W]
    std::vector<CalibrationSample> samples;
};

// Loads 1..N float32 NCHW calibration samples deterministically from:
//   - empty path: 1 deterministic normal sample (fallback_seed, fallback_std)
//   - single .npy file ([1,C,H,W], [C,H,W], or batched [N,C,H,W])
//   - .npz archive (ZIP_STORED, entries sorted lexicographically)
//   - directory of .npy files (sorted lexicographically)
//   - manifest file (.txt/.list/.manifest or .json array / {"samples": [...]})
CalibrationDataset load_calibration_dataset(
    const std::string& path,
    const std::vector<int64_t>& expected_shape,
    int max_samples = 0,
    uint32_t fallback_seed = 42,
    double fallback_std = 0.5);

}  // namespace anf

#endif  // ANF_CALIB_LOADER_HPP
