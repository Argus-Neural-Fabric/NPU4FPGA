#include "anf/target_registry.hpp"
#include "anf/diagnostics.hpp"
#include "anf/version.hpp"

namespace anf {

JsonValue TargetBackend::to_schema_json() const {
    JsonValue t = JsonValue::object();
    t.set("id", id());
    t.set("display_name", display_name());
    t.set("isa", isa_name());
    t.set("min_hw_version", min_hw_version());
    t.set("arch_version", arch_version());
    t.set("default_freq_mhz", default_freq_mhz());
    t.set("lut_page_limit", lut_page_limit());
    t.set("uram_total", uram_total());

    JsonValue banks = JsonValue::array();
    for (const auto& b : memory_banks()) {
        JsonValue bj = JsonValue::object();
        bj.set("id", b.id);
        bj.set("label_key", b.label_key);
        bj.set("default_label", b.default_label);
        bj.set("capacity_bytes", b.capacity_bytes);
        bj.set("color_hint", b.color_hint);
        banks.push_back(bj);
    }
    t.set("memory_banks", banks);

    JsonValue ops = JsonValue::array();
    for (const auto& op : supported_ops()) ops.push_back(op);
    t.set("supported_ops", ops);

    JsonValue params = JsonValue::array();
    for (const auto& p : param_schemas()) {
        JsonValue pj = JsonValue::object();
        pj.set("id", p.id);
        pj.set("type", p.type);
        pj.set("group_key", p.group_key);
        pj.set("label_key", p.label_key);
        pj.set("desc_key", p.desc_key);
        pj.set("default_label", p.default_label);
        pj.set("default_desc", p.default_desc);
        pj.set("default", p.default_value);
        if (!p.min_value.is_null()) pj.set("min", p.min_value);
        if (!p.max_value.is_null()) pj.set("max", p.max_value);
        if (!p.step_value.is_null()) pj.set("step", p.step_value);
        if (!p.choices.empty()) {
            JsonValue ch = JsonValue::array();
            for (const auto& c : p.choices) {
                JsonValue cj = JsonValue::object();
                cj.set("value", c.first);
                cj.set("label_key", c.second);
                ch.push_back(cj);
            }
            pj.set("choices", ch);
        }
        pj.set("advanced", p.advanced);
        params.push_back(pj);
    }
    t.set("params", params);
    return t;
}

TargetRegistry& TargetRegistry::instance() {
    static TargetRegistry reg;
    return reg;
}

void TargetRegistry::register_backend(std::shared_ptr<TargetBackend> backend) {
    backends_.push_back(std::move(backend));
}

const TargetBackend* TargetRegistry::find(const std::string& id) const {
    for (const auto& b : backends_) {
        if (b->id() == id) return b.get();
        if (b->id() == "kv260" &&
            (id == "k26" || id == "k26_som" || id == "xck26" || id == "kr260")) {
            return b.get();
        }
    }
    return nullptr;
}

std::vector<std::shared_ptr<TargetBackend>> TargetRegistry::list() const {
    return backends_;
}

JsonValue TargetRegistry::schema_document() const {
    JsonValue doc = JsonValue::object();
    doc.set("schema_version", version::kCoreSchemaVersion);
    doc.set("bundle_schema_version", version::kBundleSchemaVersion);
    doc.set("quant_profile_schema_version", version::kQuantProfileSchemaVersion);
    doc.set("quant_report_schema_version", version::kQuantReportSchemaVersion);
    doc.set("core_version", version::kCoreVersion);
    doc.set("isa", version::kIsaName);
    doc.set("isa_major", version::kIsaMajor);
    doc.set("isa_minor", version::kIsaMinor);
    doc.set("min_hw_abi", version::kHwAbiMin);
    doc.set("max_hw_abi", version::kHwAbiMax);
    JsonValue arr = JsonValue::array();
    for (const auto& b : backends_) arr.push_back(b->to_schema_json());
    doc.set("targets", arr);
    return doc;
}

namespace {

class Kv260Backend : public TargetBackend {
public:
    std::string id() const override { return "kv260"; }
    std::string display_name() const override { return "AMD Kria K26 SOM (XCK26 · KV260/KR260, ANF-ISA v1)"; }
    std::string isa_name() const override { return version::kIsaName; }
    std::string min_hw_version() const override { return version::kHwAbiMin; }
    std::string arch_version() const override { return "1.1"; }
    double default_freq_mhz() const override { return 250.0; }
    int lut_page_limit() const override { return 8; }
    int uram_total() const override { return 48; }

    std::vector<MemoryBankSpec> memory_banks() const override {
        return {
            {"act_bank0", "mem.act_bank0", "ACT_BANK0 (4-SubBank TDP)", 524288ULL, "#3b82f6"},
            {"act_bank1", "mem.act_bank1", "ACT_BANK1 (4-SubBank TDP)", 524288ULL, "#10b981"},
            {"wgt_ping",  "mem.wgt_ping",  "WGT_PING (LUT @ 0x0BFF00)", 262144ULL, "#f59e0b"},
            {"wgt_pong",  "mem.wgt_pong",  "WGT_PONG",                  262144ULL, "#a855f7"},
        };
    }

    std::vector<std::string> supported_ops() const override {
        return {
            "Conv", "ConvTranspose", "BatchNormalization", "Relu", "Sigmoid",
            "HardSwish", "LeakyRelu", "SiLU", "Add", "MaxPool", "AveragePool",
            "GlobalAveragePool", "Flatten", "Reshape", "Gemm", "Resize", "Split",
            "Concat", "Constant", "QuantizeLinear", "DequantizeLinear"
        };
    }

    std::vector<ParamSchema> param_schemas() const override {
        return {
            {"pipeline", "enum", "group.general", "param.pipeline.label", "param.pipeline.desc",
             "Compilation Pipeline", "Auto-detect or select classification / detection lowering path",
             JsonValue("auto"), nullptr, nullptr, nullptr,
             {{"auto", "choice.pipeline.auto"},
              {"classification", "choice.pipeline.classification"},
              {"detection", "choice.pipeline.detection"}}, false},
            {"sample", "path", "group.general", "param.sample.label", "param.sample.desc",
             "Calibration Dataset (.npy/.npz/dir)", "Optional calibration tensor(s), directory, or manifest list",
             JsonValue(""), nullptr, nullptr, nullptr, {}, false},
            {"quant_profile", "path", "group.quant", "param.quant_profile.label", "param.quant_profile.desc",
             "Quant Profile (.json)", "Optional frozen quant_profile.json generated by `anf quantize`",
             JsonValue(""), nullptr, nullptr, nullptr, {}, false},
            {"quant_method", "enum", "group.quant", "param.quant_method.label", "param.quant_method.desc",
             "Activation Calibration Method", "PTQ activation range calibration algorithm",
             JsonValue("minmax"), nullptr, nullptr, nullptr,
             {{"minmax", "choice.quant_method.minmax"},
              {"percentile", "choice.quant_method.percentile"},
              {"entropy", "choice.quant_method.entropy"},
              {"mse", "choice.quant_method.mse"}}, false},
            {"quant_percentile", "number", "group.quant", "param.quant_percentile.label", "param.quant_percentile.desc",
             "Calibration Percentile (%)", "Percentile clipping threshold used when quant_method=percentile",
             JsonValue(99.99), JsonValue(50.1), JsonValue(100.0), JsonValue(0.01), {}, true},
            {"quant_weight_method", "enum", "group.quant", "param.quant_weight_method.label", "param.quant_weight_method.desc",
             "Weight Quantization Method", "Per-channel symmetric INT8 weight quantization solver (WP486)",
             JsonValue("per_channel_minmax"), nullptr, nullptr, nullptr,
             {{"per_channel_minmax", "choice.quant_weight.minmax"},
              {"per_channel_mse", "choice.quant_weight.mse"}}, true},
            {"calib_max_samples", "number", "group.quant", "param.calib_max_samples.label", "param.calib_max_samples.desc",
             "Max Calibration Samples", "Maximum calibration samples to load (0 = all)",
             JsonValue(0), JsonValue(0), JsonValue(10000), JsonValue(1), {}, true},
            {"quant_bias_correction", "bool", "group.quant", "param.quant_bias_correction.label", "param.quant_bias_correction.desc",
             "Bias Correction", "Compensate per-channel FP32 vs INT8 mean drift into INT32 bias",
             JsonValue(false), nullptr, nullptr, nullptr, {}, true},
            {"quant_cle", "bool", "group.quant", "param.quant_cle.label", "param.quant_cle.desc",
             "Cross-Layer Equalization (CLE)", "Equalize channel weight ranges across consecutive convolutions",
             JsonValue(false), nullptr, nullptr, nullptr, {}, true},
            {"freq_mhz", "number", "group.hardware", "param.freq_mhz.label", "param.freq_mhz.desc",
             "PL Clock (MHz)", "Target FPGA clock frequency used for latency estimation",
             JsonValue(250.0), JsonValue(50.0), JsonValue(400.0), JsonValue(5.0), {}, false},
            {"dual_bank", "bool", "group.hardware", "param.dual_bank.label", "param.dual_bank.desc",
             "Dual ACT Bank (48 URAM)", "Enable ACT_BANK1 for 3-way concurrency and 1-cyc stride=2 TDP",
             JsonValue(true), nullptr, nullptr, nullptr, {}, false},
            {"compact_heads", "bool", "group.detection", "param.compact.label", "param.compact.desc",
             "Compact detection heads", "Emit ST_COMPACT for supported INT8 detection heads",
             JsonValue(false), nullptr, nullptr, nullptr, {}, true},
            {"nms_threshold", "number", "group.detection", "param.nms_threshold.label", "param.nms_threshold.desc",
             "Pre-NMS confidence", "Shared confidence for all classes before NMS (0 < p < 1)",
             JsonValue(0.10), JsonValue(0.0), JsonValue(1.0), JsonValue(0.01), {}, false},
            {"opt_strip_fuse", "bool", "group.detection", "param.strip_fuse.label", "param.strip_fuse.desc",
             "Strip Fusion", "Chain consecutive Conv/ConvTranspose layers on-chip",
             JsonValue(true), nullptr, nullptr, nullptr, {}, false},
            {"opt_concat_fuse", "bool", "group.detection", "param.concat_fuse.label", "param.concat_fuse.desc",
             "Concat+Head Fusion", "Fuse detection-head Concat and 1x1 Convs per strip",
             JsonValue(true), nullptr, nullptr, nullptr, {}, false},
            {"opt_wgt_cache", "bool", "group.detection", "param.wgt_cache.label", "param.wgt_cache.desc",
             "Weight Ping/Pong Cache", "Pack resident weights with cross-layer prefetching",
             JsonValue(true), nullptr, nullptr, nullptr, {}, false},
            {"opt_quant_fusion", "bool", "group.detection", "param.quant_fusion.label", "param.quant_fusion.desc",
             "Equivalent Rescale Fusion (M2)", "Fuse bit-exact rescale LUTs into Conv, ConvTranspose, Add post-LUT, and pre-Resize",
             JsonValue(true), nullptr, nullptr, nullptr, {}, false},
            {"opt_onchip_chain", "bool", "group.detection", "param.onchip_chain.label", "param.onchip_chain.desc",
             "On-Chip Add/Resize/Concat Chaining (M4)", "Keep single-consumer Add, Resize, and 1x1 Conv branches on-chip to bypass intermediate DDR round-trips",
             JsonValue(true), nullptr, nullptr, nullptr, {}, false},
            {"opt_lut_prefetch", "enum", "group.detection", "param.lut_prefetch.label", "param.lut_prefetch.desc",
             "LUT Prefetch Mode (M3)", "Compare K=1 on-demand (off), K=1 early hoist (k1), K=2 ping-pong (k2), or auto",
             JsonValue("off"), nullptr, nullptr, nullptr,
             {{"off", "choice.lut_prefetch.off"},
              {"k1", "choice.lut_prefetch.k1"},
              {"k2", "choice.lut_prefetch.k2"},
              {"auto", "choice.lut_prefetch.auto"}}, true},
            {"opt_clear_tail", "bool", "group.detection", "param.clear_tail.label", "param.clear_tail.desc",
             "Prune clear_tail", "Skip redundant tail-zero DMA transfers via backward analysis",
             JsonValue(true), nullptr, nullptr, nullptr, {}, true},
            {"max_halo_overhead", "number", "group.detection", "param.max_halo.label", "param.max_halo.desc",
             "Max Halo Overhead", "Maximum allowed MAC recomputation ratio for strip chaining",
             JsonValue(0.18), JsonValue(0.0), JsonValue(1.0), JsonValue(0.01), {}, true},
            {"verify", "bool", "group.verify", "param.verify.label", "param.verify.desc",
             "Verify with ANF VM", "Execute compiled stream on built-in VM after compile",
             JsonValue(true), nullptr, nullptr, nullptr, {}, false},
        };
    }

    JsonValue compile(const CompileOptions& opts,
                      const std::function<void(const std::string&, const JsonValue&)>& on_event) const override {
        return compile_kv260(opts, on_event);
    }
};

}  // namespace

void register_builtin_targets() {
    auto& reg = TargetRegistry::instance();
    if (reg.find("kv260") == nullptr) {
        reg.register_backend(std::make_shared<Kv260Backend>());
    }
}

}  // namespace anf
