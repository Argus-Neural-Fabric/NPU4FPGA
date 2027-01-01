#ifndef ANF_QUANT_ENGINE_HPP
#define ANF_QUANT_ENGINE_HPP

#include "anf/calib_loader.hpp"
#include "anf/compiler.hpp"
#include "anf/json.hpp"
#include "anf/math_quant.hpp"
#include "anf/onnx_ir.hpp"
#include "anf/version.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace anf {

enum class ActCalibMethod {
    MinMax,
    Percentile,
    EntropyKL,
    MSE,
};

enum class WeightQuantMethod {
    PerChannelMinMax,
    PerChannelMSE,
};

std::string act_calib_method_name(ActCalibMethod m);
ActCalibMethod parse_act_calib_method(const std::string& s);

std::string weight_quant_method_name(WeightQuantMethod m);
WeightQuantMethod parse_weight_quant_method(const std::string& s);

struct LayerQuantOverride {
    std::string pattern;  // layer name, output tensor name, wildcard (*), or "op:Conv"
    std::optional<ActCalibMethod> act_method;
    std::optional<double> percentile;
    std::optional<WeightQuantMethod> weight_method;
    std::optional<double> fixed_out_scale;
    std::optional<bool> bias_correction;

    JsonValue to_json() const;
    static LayerQuantOverride from_json(const JsonValue& j);
};

// Parse CLI override syntax: "pattern:key=val,key2=val2"
// Example: "conv1:method=percentile,percentile=99.9" or "*head*:method=minmax"
LayerQuantOverride parse_layer_override_spec(const std::string& spec);

bool matches_layer_pattern(const std::string& pattern,
                           const std::string& layer_name,
                           const std::string& out_name,
                           const std::string& op_type);

struct QuantConfig {
    std::string pipeline = "auto";  // "auto", "classification", "detection"
    std::string calib_path;         // .npy, .npz, dir, manifest, or empty for synthetic fallback
    ActCalibMethod act_method = ActCalibMethod::MinMax;
    double percentile = 99.99;
    WeightQuantMethod weight_method = WeightQuantMethod::PerChannelMinMax;
    int histogram_bins = 2048;
    int max_samples = 0;            // 0 = use all available samples
    bool bias_correction = false;   // M3
    bool cle = false;               // M3
    bool sensitivity_scan = false;  // M3
    int sensitivity_top_k = 10;     // M3
    std::string dump_outputs_path;  // optional .npz for dequantized & fp32 reference outputs
    std::string cache_dir;          // optional persistent incremental cache directory
    bool no_cache = false;          // force full recompute (bypass cache reads)
    bool ooc_parallel = true;       // runtime out-of-context multi-core parallelism (not persisted in profile/cache)
    int ooc_mem_mb = 0;             // runtime OOC memory cap in MB (0 = default 512 / ANF_OOC_MEM_MB, 64..8192)
    std::vector<LayerQuantOverride> overrides;

    JsonValue to_json() const;
    static QuantConfig from_json(const JsonValue& j);
};

struct TensorStats {
    double min_v = 1e300;
    double max_v = -1e300;
    double absmax = 0.0;
    std::vector<uint64_t> abs_hist;

    void observe_range(const float* data, size_t n);
    void init_hist(int bins);
    void observe_hist(const float* data, size_t n);
};

struct EffectiveLayerPolicy {
    ActCalibMethod act_method = ActCalibMethod::MinMax;
    double percentile = 99.99;
    WeightQuantMethod weight_method = WeightQuantMethod::PerChannelMinMax;
    std::optional<double> fixed_out_scale;
    bool bias_correction = false;
    bool overridden = false;
};

struct TensorF32 {
    int h = 0;
    int w = 0;
    int c = 0;
    std::vector<float> data;  // NHWC contiguous

    size_t idx(int y, int x, int ch) const {
        return (static_cast<size_t>(y) * w + x) * c + ch;
    }
    float at(int y, int x, int ch) const { return data[idx(y, x, ch)]; }
    float& at(int y, int x, int ch) { return data[idx(y, x, ch)]; }
};

// Unified quantization graph op (supports both classification and detection pipelines).
struct QuantGraphOp {
    int idx = 0;
    std::string kind;      // Conv, ConvTranspose, Gemm, Add, Concat, MaxPool, AvgPool, GAP, Resize, Split, Alias
    std::string name;      // original ONNX node name (or synthesized fallback)
    std::string out_name;  // fused output tensor name
    std::vector<std::string> inputs;

    // Conv / ConvTranspose / Gemm folded parameters
    FoldedConvWeights folded;
    bool has_act = false;
    bool relu = false;
    std::string act_kind;   // Relu, Sigmoid, SiLU, LeakyRelu, HardSwish, Relu6
    double act_alpha = 0.01;
    bool has_bn = false;

    // Pool / Resize parameters
    int kh = 0, kw = 0, sh = 1, sw = 1;
    int pt = 0, pl = 0, pb = 0, pr = 0;
    int sy = 1, sx = 1;

    // Split multi-outputs
    struct SplitOut {
        std::string name;
        int offset = 0;
        int count = 0;
    };
    std::vector<SplitOut> split_outs;

    // Inferred output H, W, C (for single-output ops)
    int out_h = 0, out_w = 0, out_c = 0;
};

struct QuantGraph {
    std::string pipeline;
    std::string input_name;
    std::vector<int64_t> input_shape;  // [1, C, H, W]
    std::vector<std::string> output_names;
    std::vector<QuantGraphOp> ops;
    bool has_qdq = false;
    std::map<std::string, double> qdq_act_scales;
    std::map<int, std::vector<double>> qdq_weight_scales;  // keyed by op_idx
};

// Build unified QuantGraph from an ONNX model (fusing BN + activations).
QuantGraph build_quant_graph(const onnx::Model& model,
                             const std::map<std::string, std::vector<int64_t>>& shapes,
                             const std::string& pipeline = "auto");

// Shared Conv/ConvTranspose + optional BatchNorm weight folding helper.
FoldedConvWeights fold_conv_bn_weights(const onnx::Node& node,
                                       const onnx::Node* bn,
                                       const std::map<std::string, onnx::TensorData>& const_map);

struct QuantLayerProfile {
    int op_idx = 0;
    std::string name;
    std::string op_type;
    std::string out_name;
    std::vector<std::string> inputs;

    std::string act_method = "minmax";
    std::string weight_method = "per_channel_minmax";
    double percentile = 99.99;
    bool overridden = false;
    bool bias_corrected = false;

    double in_scale = 1.0;
    double pre_act_scale = 1.0;
    double out_scale = 1.0;
    int8_t pad_value = 0;

    bool has_conv_params = false;
    bool relu = false;
    bool use_lut = false;
    std::string act_kind;
    double act_alpha = 0.01;
    int shift = 0;
    std::vector<uint8_t> scales_u8;
    std::vector<int32_t> bias_i32;
    std::vector<double> weight_scales;
    std::array<int8_t, 256> lut{};

    JsonValue to_json() const;
    static QuantLayerProfile from_json(const JsonValue& j);
};

struct QuantProfile {
    int schema_version = version::kQuantProfileSchemaVersion;
    std::string core_version = version::kCoreVersion;
    std::string model_path;
    std::string pipeline;
    std::string calib_mode;
    int calib_samples = 0;
    std::string input_name;
    std::vector<int64_t> input_shape;
    double input_scale = 1.0;
    std::vector<std::string> output_names;
    QuantConfig config;
    std::vector<QuantLayerProfile> layers;
    std::map<std::string, double> tensor_scales;

    const QuantLayerProfile* find_layer_by_output(const std::string& out_name) const;
    const QuantLayerProfile* find_layer_by_index(int op_idx) const;

    JsonValue to_json() const;
    static QuantProfile from_json(const JsonValue& j);
    static QuantProfile load_file(const std::string& path);
    void save_file(const std::string& path) const;
};

struct LayerQuantMetrics {
    int op_idx = 0;
    std::string name;
    std::string op_type;
    std::string out_name;
    std::vector<int> out_shape;  // [H, W, C]
    std::string method_used;
    bool overridden = false;
    double out_scale = 1.0;
    int shift = 0;

    double fp32_min = 0.0;
    double fp32_max = 0.0;
    double fp32_absmax = 0.0;

    double sqnr_db = 99.9;
    double cosine_sim = 1.0;
    double mse = 0.0;
    double mae = 0.0;
    double max_abs_err = 0.0;
    double clip_rate = 0.0;
    double saturation_rate = 0.0;
    double dynamic_range_util = 0.0;

    int wp486_clamped_count = 0;
    bool uses_lut = false;
    std::string risk_level = "PASS";  // PASS, WARN, HIGH_RISK

    double hist_lo = -1.0;
    double hist_hi = 1.0;
    std::array<double, 32> fp32_hist{};
    std::array<double, 32> int8_hist{};

    // Populated when sensitivity_scan=true (M3)
    bool has_sensitivity = false;
    double sensitivity_sqnr_db = 99.9;
    double sensitivity_cosine = 1.0;
    std::string suggestion;

    JsonValue to_json() const;
    static LayerQuantMetrics from_json(const JsonValue& j);
};

struct QuantReport {
    int schema_version = version::kQuantReportSchemaVersion;
    std::string core_version = version::kCoreVersion;
    std::string model_path;
    std::string pipeline;
    std::string calib_mode;
    int calib_samples = 0;
    std::string act_method;
    std::string weight_method;
    double percentile = 99.99;
    bool bias_correction = false;
    bool cle = false;
    bool sensitivity_scanned = false;
    int sensitivity_top_k = 10;

    double mean_sqnr_db = 0.0;
    double min_sqnr_db = 0.0;
    std::string worst_sqnr_layer;
    double mean_cosine_sim = 1.0;
    double min_cosine_sim = 1.0;
    double output_sqnr_db = 0.0;
    double output_cosine_sim = 1.0;
    int pass_count = 0;
    int warn_count = 0;
    int high_risk_count = 0;
    int wp486_clamped_total = 0;
    int lut_layers_count = 0;
    double elapsed_s = 0.0;
    std::string cache_status = "disabled";  // disabled, miss, fp32_hit, partial_hit, full_hit
    bool cache_fp32_hit = false;
    int cache_reused_layers = 0;

    std::vector<LayerQuantMetrics> layers;

    JsonValue to_json() const;
    JsonValue summary_json() const;
    std::string to_markdown() const;
    void save_json(const std::string& path) const;
    void save_markdown(const std::string& path) const;
};

struct QuantConvSolved {
    std::vector<int8_t> qw;
    std::vector<int32_t> bias_i32;
    std::vector<uint8_t> scales_u8;
    std::vector<double> weight_scales;
    int shift = 0;
    double pre_act_scale = 1.0;
    double out_scale = 1.0;
    bool use_lut = false;
    std::array<int8_t, 256> lut{};
    int wp486_clamped = 0;
};

struct QuantExecutionResult {
    QuantGraph graph;
    QuantProfile profile;
    QuantReport report;
    std::vector<float> sample0_fp32_nchw;
    std::map<std::string, TensorI8> sample0_int8_tensors;
    std::map<std::string, int8_t> tensor_pad_values;
    std::map<int, QuantConvSolved> solved_convs;  // keyed by op_idx
};

// Solve activation scale from an abs-value histogram according to chosen PTQ method.
double solve_activation_scale_from_hist(const std::vector<uint64_t>& hist,
                                        double absmax,
                                        ActCalibMethod method,
                                        double percentile = 99.99);

// Run unified quantization (calibration + optional frozen profile replay + FP32 vs INT8 error report).
QuantExecutionResult run_quantization(
    const onnx::Model& model,
    const std::map<std::string, std::vector<int64_t>>& shapes,
    const QuantConfig& cfg,
    const std::string& model_path = "",
    const QuantProfile* frozen_profile = nullptr,
    const EventCallback& on_event = nullptr,
    bool need_sample0_tensors = false);

// Convenience high-level entrypoint for `anf-cc quantize`.
JsonValue quantize_onnx_model(
    const std::string& onnx_path,
    const std::string& out_dir,
    const QuantConfig& cfg,
    const std::string& input_profile_path = "",
    const EventCallback& on_event = nullptr);

}  // namespace anf

#endif  // ANF_QUANT_ENGINE_HPP
