#ifndef ANF_COMPILER_HPP
#define ANF_COMPILER_HPP

#include "anf/json.hpp"
#include "anf/onnx_ir.hpp"

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace anf {

struct CompileOptions {
    std::string onnx_path;
    std::string out_dir;
    std::string target = "kv260";
    std::string pipeline = "auto";  // "auto", "classification", "detection"
    std::string sample_path;        // .npy, .npz, dir, or manifest list
    std::string quant_profile_path; // optional frozen quant_profile.json
    std::string quant_method = "minmax";
    double quant_percentile = 99.99;
    std::string quant_weight_method = "per_channel_minmax";
    int calib_max_samples = 0;
    bool quant_bias_correction = false;
    bool quant_cle = false;
    bool ooc_parallel = true;
    int ooc_mem_mb = 0;
    std::vector<std::string> layer_overrides;
    bool compact_heads = false;
    std::optional<double> nms_threshold;  // Shared confidence before NMS, not IoU
    bool dual_bank = true;
    bool opt_clear_tail = true;
    bool opt_concat_fuse = true;
    bool opt_strip_fuse = true;
    bool opt_wgt_cache = true;
    bool opt_quant_fusion = true;
    bool opt_onchip_chain = true;
    std::string opt_lut_prefetch = "off";  // "off" (B2), "k1" (B3a), "k2" (B3b), "auto"
    double max_halo_overhead = 0.18;
    double freq_mhz = 250.0;
    bool verify_after_compile = false;
    bool json_events = false;
    bool ignore_compat = false;
    std::map<std::string, std::string> extra_params;  // generic key=value params for future TargetBackends
};

using EventCallback = std::function<void(const std::string& event_type, const JsonValue& payload)>;

std::string detect_pipeline(const onnx::Model& model);

JsonValue check_compatibility(const onnx::Model& model, const std::string& pipeline = "auto");
void validate_compatibility_or_throw(const onnx::Model& model, const std::string& pipeline);

JsonValue compile_resnet18(const CompileOptions& opts, const EventCallback& on_event = nullptr);
JsonValue compile_detection(const CompileOptions& opts, const EventCallback& on_event = nullptr);
JsonValue compile_kv260(const CompileOptions& opts, const EventCallback& on_event = nullptr);

JsonValue inspect_onnx_json(const std::string& onnx_path);

}  // namespace anf

#endif  // ANF_COMPILER_HPP
