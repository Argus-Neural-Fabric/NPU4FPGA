#include "anf/calib_loader.hpp"
#include "anf/diagnostics.hpp"
#include "anf/json.hpp"
#include "anf/npy_npz.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

namespace anf {

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::vector<float> convert_npy_slice_to_f32(const NpyArray& arr,
                                            size_t elem_offset,
                                            size_t elem_count,
                                            const std::string& label) {
    std::vector<float> out(elem_count);
    if (arr.descr == "<f4") {
        std::memcpy(out.data(), arr.data.data() + elem_offset * sizeof(float),
                    elem_count * sizeof(float));
    } else if (arr.descr == "<f8") {
        for (size_t i = 0; i < elem_count; ++i) {
            double v = 0.0;
            std::memcpy(&v, arr.data.data() + (elem_offset + i) * sizeof(double), sizeof(double));
            out[i] = static_cast<float>(v);
        }
    } else {
        throw CompilerError("ANF_E_SAMPLE",
                            "Calibration sample dtype must be float32 (<f4) or float64 (<f8), got " + arr.descr);
    }
    for (size_t i = 0; i < elem_count; ++i) {
        if (!std::isfinite(out[i])) {
            throw CompilerError("ANF_E_QUANT_NONFINITE",
                                "Calibration sample '" + label + "' contains NaN or Inf at index " + std::to_string(i));
        }
    }
    return out;
}

void append_npy_samples(const NpyArray& arr,
                        const std::string& base_name,
                        const std::vector<int64_t>& expected_shape,
                        int max_samples,
                        std::vector<CalibrationSample>& dst) {
    if (expected_shape.size() != 4 || expected_shape[0] != 1 ||
        expected_shape[1] <= 0 || expected_shape[2] <= 0 || expected_shape[3] <= 0) {
        throw CompilerError("ANF_E_SHAPE", "Expected positive 4D [1,C,H,W] calibration target shape");
    }
    int64_t ec = expected_shape[1], eh = expected_shape[2], ew = expected_shape[3];
    size_t sample_elems = static_cast<size_t>(ec) * static_cast<size_t>(eh) * static_cast<size_t>(ew);

    if (arr.shape.size() == 3 && arr.shape[0] == ec && arr.shape[1] == eh && arr.shape[2] == ew) {
        if (max_samples > 0 && static_cast<int>(dst.size()) >= max_samples) return;
        dst.push_back({base_name, convert_npy_slice_to_f32(arr, 0, sample_elems, base_name)});
        return;
    }
    if (arr.shape.size() == 4 && arr.shape[1] == ec && arr.shape[2] == eh && arr.shape[3] == ew && arr.shape[0] >= 1) {
        int64_t batch = arr.shape[0];
        if (batch == 1) {
            if (max_samples > 0 && static_cast<int>(dst.size()) >= max_samples) return;
            dst.push_back({base_name, convert_npy_slice_to_f32(arr, 0, sample_elems, base_name)});
            return;
        }
        for (int64_t bi = 0; bi < batch; ++bi) {
            if (max_samples > 0 && static_cast<int>(dst.size()) >= max_samples) break;
            std::string label = base_name + "[" + std::to_string(bi) + "]";
            auto slice = convert_npy_slice_to_f32(
                arr, static_cast<size_t>(bi) * sample_elems, sample_elems, label);
            dst.push_back({std::move(label), std::move(slice)});
        }
        return;
    }

    std::ostringstream oss;
    oss << "Calibration sample '" << base_name << "' shape mismatch: expected [1,"
        << ec << "," << eh << "," << ew << "] (or [N," << ec << "," << eh << "," << ew << "])";
    throw CompilerError("ANF_E_SAMPLE", oss.str());
}

void load_single_file_into(const std::filesystem::path& fpath,
                           const std::vector<int64_t>& expected_shape,
                           int max_samples,
                           std::vector<CalibrationSample>& dst,
                           std::string& inferred_mode) {
    std::string ext = to_lower_ascii(fpath.extension().string());
    if (ext == ".npz") {
        auto entries = read_npz(fpath.string());
        for (const auto& e : entries) {
            if (max_samples > 0 && static_cast<int>(dst.size()) >= max_samples) break;
            append_npy_samples(e.array, e.name, expected_shape, max_samples, dst);
        }
        if (inferred_mode.empty()) inferred_mode = "npz_archive";
        return;
    }
    if (ext == ".npy") {
        auto arr = read_npy(fpath.string());
        size_t before = dst.size();
        append_npy_samples(arr, fpath.filename().string(), expected_shape, max_samples, dst);
        if (inferred_mode.empty()) {
            inferred_mode = (dst.size() - before > 1) ? "npy_batch" : "single_sample";
        }
        return;
    }
    throw CompilerError("ANF_E_SAMPLE",
                        "Unsupported calibration file format '" + fpath.string() +
                            "' (expected .npy, .npz, directory, or .txt/.list/.json manifest)");
}

}  // namespace

CalibrationDataset load_calibration_dataset(
    const std::string& path,
    const std::vector<int64_t>& expected_shape,
    int max_samples,
    uint32_t fallback_seed,
    double fallback_std) {
    if (expected_shape.size() != 4 || expected_shape[0] != 1 ||
        expected_shape[1] <= 0 || expected_shape[2] <= 0 || expected_shape[3] <= 0) {
        throw CompilerError("ANF_E_SHAPE", "Expected positive static batch-one 4D NCHW input shape");
    }

    CalibrationDataset ds;
    ds.source_path = path;
    ds.shape = expected_shape;

    if (path.empty()) {
        size_t n = 1;
        for (auto d : expected_shape) n *= static_cast<size_t>(d);
        std::mt19937 rng(fallback_seed);
        std::normal_distribution<double> dist(0.0, fallback_std);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) buf[i] = static_cast<float>(dist(rng));
        ds.mode = "synthetic_seed" + std::to_string(fallback_seed);
        ds.samples.push_back({ds.mode, std::move(buf)});
        return ds;
    }

    namespace fs = std::filesystem;
    fs::path p(path);
    if (!fs::exists(p)) {
        throw CompilerError("ANF_E_SAMPLE", "Calibration path does not exist: " + path);
    }

    if (fs::is_directory(p)) {
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(p)) {
            if (!entry.is_regular_file()) continue;
            std::string ext = to_lower_ascii(entry.path().extension().string());
            if (ext == ".npy" || ext == ".npz") {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
            return a.filename().generic_string() < b.filename().generic_string();
        });
        if (files.empty()) {
            throw CompilerError("ANF_E_SAMPLE", "No .npy or .npz calibration files found in directory: " + path);
        }
        std::string dummy_mode;
        for (const auto& f : files) {
            if (max_samples > 0 && static_cast<int>(ds.samples.size()) >= max_samples) break;
            load_single_file_into(f, expected_shape, max_samples, ds.samples, dummy_mode);
        }
        ds.mode = "npy_directory";
    } else {
        std::string ext = to_lower_ascii(p.extension().string());
        if (ext == ".npy" || ext == ".npz") {
            load_single_file_into(p, expected_shape, max_samples, ds.samples, ds.mode);
        } else if (ext == ".json") {
            std::ifstream ifs(p);
            if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to open calibration manifest: " + path);
            std::ostringstream ss;
            ss << ifs.rdbuf();
            JsonValue j = JsonValue::parse(ss.str());
            const JsonValue* arr_ptr = nullptr;
            if (j.is_array()) arr_ptr = &j;
            else if (j.is_object() && j.contains("samples") && j.at("samples").is_array()) arr_ptr = &j.at("samples");
            else throw CompilerError("ANF_E_SAMPLE", "JSON calibration manifest must be an array or {\"samples\": [...]}");
            std::string dummy_mode;
            fs::path base_dir = p.parent_path();
            for (const auto& item : arr_ptr->as_array()) {
                if (max_samples > 0 && static_cast<int>(ds.samples.size()) >= max_samples) break;
                fs::path item_p(item.as_string());
                if (item_p.is_relative() && !base_dir.empty()) item_p = base_dir / item_p;
                load_single_file_into(item_p, expected_shape, max_samples, ds.samples, dummy_mode);
            }
            ds.mode = "manifest_json";
        } else if (ext == ".txt" || ext == ".list" || ext == ".manifest") {
            std::ifstream ifs(p);
            if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to open calibration list: " + path);
            fs::path base_dir = p.parent_path();
            std::string line;
            std::string dummy_mode;
            while (std::getline(ifs, line)) {
                if (max_samples > 0 && static_cast<int>(ds.samples.size()) >= max_samples) break;
                std::string t = trim_ws(line);
                if (t.empty() || t[0] == '#') continue;
                fs::path item_p(t);
                if (item_p.is_relative() && !base_dir.empty()) item_p = base_dir / item_p;
                load_single_file_into(item_p, expected_shape, max_samples, ds.samples, dummy_mode);
            }
            ds.mode = "manifest_list";
        } else {
            throw CompilerError("ANF_E_SAMPLE",
                                "Unsupported calibration source '" + path +
                                    "' (expected .npy, .npz, directory, .txt/.list/.manifest, or .json)");
        }
    }

    if (ds.samples.empty()) {
        throw CompilerError("ANF_E_SAMPLE", "Calibration dataset contains zero samples: " + path);
    }
    return ds;
}

}  // namespace anf
