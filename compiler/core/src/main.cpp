#include "anf/analyzer.hpp"
#include "anf/anf_isa.hpp"
#include "anf/diagnostics.hpp"
#include "anf/json.hpp"
#include "anf/quant_engine.hpp"
#include "anf/target_registry.hpp"
#include "anf/compiler.hpp"
#include "anf/version.hpp"
#include "anf/vm_interpreter.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace anf;

namespace {

std::string require_val(int argc, char** argv, int& i) {
    if (i + 1 >= argc) {
        throw CompilerError("ANF_E_CLI_ARG", std::string("Missing value for flag ") + argv[i]);
    }
    return argv[++i];
}

void print_error_json(const std::string& code, const std::string& msg, bool ndjson,
                      const std::vector<IssueDetail>& issues = {}) {
    JsonValue err = JsonValue::object();
    err.set("ok", false);
    err.set("code", code);
    err.set("message", msg);
    if (!issues.empty()) {
        JsonValue arr = JsonValue::array();
        for (const auto& d : issues) {
            JsonValue j = JsonValue::object();
            j.set("node_index", d.node_index);
            j.set("node_name", d.node_name);
            j.set("op_type", d.op_type);
            j.set("output", d.output);
            j.set("severity", d.severity);
            j.set("reason_key", d.reason_key);
            j.set("hint_key", d.hint_key);
            j.set("detail", d.detail);
            arr.push_back(std::move(j));
        }
        err.set("issues", std::move(arr));
    }
    if (ndjson) {
        emit_ndjson_event("error", err, std::cout);
    } else {
        std::cout << err.dump(2) << '\n';
    }
}

void print_usage() {
    std::cout <<
        "anf-cc - ANF Native C++17 Compiler Core (Zero External Dependencies)\n"
        "Usage:\n"
        "  anf-cc version [--json]\n"
        "  anf-cc targets [--json]\n"
        "  anf-cc inspect --onnx <model.onnx> [--json]\n"
        "  anf-cc quantize --onnx <model.onnx> --out <quant_dir> [options]\n"
        "      --pipeline auto|classification|detection\n"
        "      --calib <path>              Calibration .npy, .npz, dir, or manifest list\n"
        "      --method minmax|percentile|entropy|mse  Default: minmax\n"
        "      --percentile <float>        Percentile threshold in (50, 100], default 99.99\n"
        "      --weight-method per_channel_minmax|per_channel_mse\n"
        "      --max-samples <int>         Cap calibration samples (0 = all)\n"
        "      --hist-bins <int>           Histogram bins for PTQ solvers (default 2048)\n"
        "      --layer-override <spec>     Per-layer override pattern:k=v,... (repeatable)\n"
        "      --profile <profile.json>    Replay/evaluate an existing quant_profile.json\n"
        "      --bias-correction           Apply channel bias correction\n"
        "      --cle                       Apply cross-layer equalization\n"
        "      --sensitivity               Run per-layer isolation sensitivity scan\n"
        "      --sensitivity-top-k <int>   Top-K sensitive layers shown in report (default 10)\n"
        "      --dump-outputs <out.npz>    Export dequantized & FP32 reference outputs\n"
        "      --cache-dir <dir>           Persistent incremental quantization cache dir\n"
        "      --no-cache                  Bypass cache reads and force full recompute\n"
        "      --ooc | --no-ooc            Enable/disable OOC multi-core parallelism (default: on)\n"
        "      --ooc-mem-mb <int>          OOC memory budget in MB (0=default 512, 64..8192)\n"
        "      --json-events               Stream NDJSON progress/result events\n"
        "  anf-cc compile --onnx <model.onnx> --out <bundle_dir> [options]\n"
        "      --target <id>               Default: kv260\n"
        "      --pipeline auto|classification|detection\n"
        "      --sample <path>             Optional calibration .npy/.npz/dir/manifest\n"
        "      --quant-profile <file>      Optional frozen quant_profile.json\n"
        "      --quant-method <m>          minmax|percentile|entropy|mse\n"
        "      --quant-percentile <p>      Default: 99.99\n"
        "      --quant-weight-method <wm>  per_channel_minmax|per_channel_mse\n"
        "      --calib-max-samples <n>     Cap calibration samples (0 = all)\n"
        "      --bias-correction           Apply channel bias correction\n"
        "      --cle                       Apply cross-layer equalization\n"
        "      --ooc | --no-ooc            Enable/disable OOC multi-core parallelism (default: on)\n"
        "      --ooc-mem-mb <int>          OOC memory budget in MB (0=default 512, 64..8192)\n"
        "      --layer-override <spec>     Per-layer override pattern:k=v,... (repeatable)\n"
        "      --dual-bank | --single-bank Default: --dual-bank\n"
        "      --no-clear-tail | --no-concat-fuse | --no-strip-fuse | --no-wgt-cache\n"
        "      --no-quant-fusion | --no-onchip-chain | --compact-heads\n"
        "      --lut-prefetch off|k1|k2|auto Default: off\n"
        "      --nms-threshold <float>    Shared confidence for --compact-heads (0 < p < 1, default 0.10)\n"
        "      --max-halo-overhead <float> Default: 0.18\n"
        "      --freq <mhz>                Default: 250.0\n"
        "      --param <key>=<value>       Generic schema-driven parameter (repeatable)\n"
        "      --ignore-compat             Allow unknown --param keys with warning\n"
        "      --verify                    Run built-in ANF-ISA VM verification\n"
        "      --json-events               Stream NDJSON progress/result events\n"
        "  anf-cc analyze --bundle <dir> [--freq <mhz>] [--axi-latency <cyc>] [--json]\n"
        "  anf-cc verify --bundle <dir> [--json]\n"
        "  anf-cc disassemble --program <program.bin> [--json]\n";
}

bool parse_bool_str(const std::string& val) {
    return val == "1" || val == "true" || val == "TRUE" || val == "True" || val == "yes" || val == "on";
}

int parse_strict_int(const std::string& val, const std::string& flag, int lo, int hi) {
    char* end = nullptr;
    errno = 0;
    long v = std::strtol(val.c_str(), &end, 10);
    if (errno == ERANGE || end == val.c_str() || *end != '\0' || v < lo || v > hi) {
        throw CompilerError("ANF_E_CLI_ARG",
                            "Invalid value for " + flag + ": '" + val +
                                "' (expected integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "])");
    }
    return static_cast<int>(v);
}

double parse_strict_double(const std::string& val, const std::string& flag) {
    char* end = nullptr;
    errno = 0;
    double v = std::strtod(val.c_str(), &end);
    if (errno == ERANGE || end == val.c_str() || *end != '\0' || !std::isfinite(v)) {
        throw CompilerError("ANF_E_CLI_ARG", "Invalid floating-point value for " + flag + ": '" + val + "'");
    }
    return v;
}

double parse_percentile_arg(const std::string& val, const std::string& flag) {
    double p = parse_strict_double(val, flag);
    if (!(p > 50.0 && p <= 100.0)) {
        throw CompilerError("ANF_E_CLI_ARG", "Expected 50 < " + flag + " <= 100, got: " + val);
    }
    return p;
}

double parse_nms_threshold(const std::string& val) {
    double p = parse_strict_double(val, "--nms-threshold");
    if (p > 0 && p < 1) return p;
    throw CompilerError("ANF_E_CLI_ARG", "Expected 0 < --nms-threshold < 1");
}

void apply_generic_param(CompileOptions& opts, const std::string& kv) {
    auto eq = kv.find('=');
    if (eq == std::string::npos || eq == 0) {
        throw CompilerError("ANF_E_CLI_ARG", "Expected --param key=value, got: " + kv);
    }
    std::string key = kv.substr(0, eq);
    std::string val = kv.substr(eq + 1);
    if (key == "pipeline") opts.pipeline = val;
    else if (key == "sample") opts.sample_path = val;
    else if (key == "quant_profile") opts.quant_profile_path = val;
    else if (key == "quant_method") opts.quant_method = val;
    else if (key == "quant_percentile") opts.quant_percentile = parse_percentile_arg(val, "quant_percentile");
    else if (key == "quant_weight_method") opts.quant_weight_method = val;
    else if (key == "calib_max_samples") opts.calib_max_samples = parse_strict_int(val, "calib_max_samples", 0, 1000000);
    else if (key == "quant_bias_correction") opts.quant_bias_correction = parse_bool_str(val);
    else if (key == "quant_cle") opts.quant_cle = parse_bool_str(val);
    else if (key == "layer_override") opts.layer_overrides.push_back(val);
    else if (key == "nms_threshold") opts.nms_threshold = parse_nms_threshold(val);
    else if (key == "compact_heads") opts.compact_heads = parse_bool_str(val);
    else if (key == "dual_bank") opts.dual_bank = parse_bool_str(val);
    else if (key == "opt_clear_tail") opts.opt_clear_tail = parse_bool_str(val);
    else if (key == "opt_concat_fuse") opts.opt_concat_fuse = parse_bool_str(val);
    else if (key == "opt_strip_fuse") opts.opt_strip_fuse = parse_bool_str(val);
    else if (key == "opt_wgt_cache") opts.opt_wgt_cache = parse_bool_str(val);
    else if (key == "opt_quant_fusion") opts.opt_quant_fusion = parse_bool_str(val);
    else if (key == "opt_onchip_chain") opts.opt_onchip_chain = parse_bool_str(val);
    else if (key == "opt_lut_prefetch" || key == "lut_prefetch") opts.opt_lut_prefetch = val;
    else if (key == "max_halo_overhead") opts.max_halo_overhead = std::stod(val);
    else if (key == "freq_mhz") opts.freq_mhz = std::stod(val);
    else if (key == "verify") opts.verify_after_compile = parse_bool_str(val);
    else opts.extra_params[key] = val;
}

}  // namespace

int main(int argc, char** argv) {
    register_builtin_targets();
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    bool json_events = false;

    try {
        if (cmd == "--help" || cmd == "-h" || cmd == "help") {
            print_usage();
            return 0;
        }
        if (cmd == "version" || cmd == "--version" || cmd == "-v") {
            bool as_json = false;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--json") as_json = true;
            }
            if (as_json) {
                JsonValue v = JsonValue::object();
                v.set("core_version", version::kCoreVersion);
                v.set("schema_version", version::kCoreSchemaVersion);
                v.set("bundle_schema_version", version::kBundleSchemaVersion);
                v.set("quant_profile_schema_version", version::kQuantProfileSchemaVersion);
                v.set("quant_report_schema_version", version::kQuantReportSchemaVersion);
                v.set("isa", version::kIsaName);
                v.set("isa_major", version::kIsaMajor);
                v.set("isa_minor", version::kIsaMinor);
                v.set("min_hw_abi", version::kHwAbiMin);
                v.set("max_hw_abi", version::kHwAbiMax);
                std::cout << v.dump(2) << '\n';
            } else {
                std::cout << "anf-cc v" << version::kCoreVersion
                          << " (schema=v" << version::kCoreSchemaVersion
                          << ", bundle=v" << version::kBundleSchemaVersion
                          << ", isa=" << version::kIsaName
                          << ", hw_abi=" << version::kHwAbiMin << ".." << version::kHwAbiMax << ")\n";
            }
            return 0;
        }
        if (cmd == "targets") {
            std::cout << TargetRegistry::instance().schema_document().dump(2) << '\n';
            return 0;
        }
        if (cmd == "inspect") {
            std::string onnx_path;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--onnx") onnx_path = require_val(argc, argv, i);
                else if (a == "--json") {}
                else throw CompilerError("ANF_E_CLI_ARG", "Unknown arg: " + a);
            }
            if (onnx_path.empty()) throw CompilerError("ANF_E_CLI_ARG", "--onnx is required");
            std::cout << inspect_onnx_json(onnx_path).dump(2) << '\n';
            return 0;
        }
        if (cmd == "quantize") {
            std::string onnx_path;
            std::string out_dir;
            std::string input_profile;
            QuantConfig qcfg;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--onnx") onnx_path = require_val(argc, argv, i);
                else if (a == "--out") out_dir = require_val(argc, argv, i);
                else if (a == "--pipeline") qcfg.pipeline = require_val(argc, argv, i);
                else if (a == "--calib" || a == "--sample") qcfg.calib_path = require_val(argc, argv, i);
                else if (a == "--method") qcfg.act_method = parse_act_calib_method(require_val(argc, argv, i));
                else if (a == "--percentile") qcfg.percentile = parse_percentile_arg(require_val(argc, argv, i), "--percentile");
                else if (a == "--weight-method") qcfg.weight_method = parse_weight_quant_method(require_val(argc, argv, i));
                else if (a == "--max-samples") qcfg.max_samples = parse_strict_int(require_val(argc, argv, i), "--max-samples", 0, 1000000);
                else if (a == "--hist-bins") qcfg.histogram_bins = parse_strict_int(require_val(argc, argv, i), "--hist-bins", 256, 65536);
                else if (a == "--layer-override") qcfg.overrides.push_back(parse_layer_override_spec(require_val(argc, argv, i)));
                else if (a == "--profile") input_profile = require_val(argc, argv, i);
                else if (a == "--bias-correction") qcfg.bias_correction = true;
                else if (a == "--cle") qcfg.cle = true;
                else if (a == "--sensitivity") qcfg.sensitivity_scan = true;
                else if (a == "--sensitivity-top-k") qcfg.sensitivity_top_k = parse_strict_int(require_val(argc, argv, i), "--sensitivity-top-k", 1, 10000);
                else if (a == "--dump-outputs") qcfg.dump_outputs_path = require_val(argc, argv, i);
                else if (a == "--cache-dir") qcfg.cache_dir = require_val(argc, argv, i);
                else if (a == "--no-cache") qcfg.no_cache = true;
                else if (a == "--ooc") qcfg.ooc_parallel = true;
                else if (a == "--no-ooc") qcfg.ooc_parallel = false;
                else if (a == "--ooc-mem-mb") {
                    int mb = parse_strict_int(require_val(argc, argv, i), "--ooc-mem-mb", 0, 8192);
                    if (mb != 0 && mb < 64) {
                        throw CompilerError("ANF_E_CLI_ARG", "--ooc-mem-mb must be 0 or in [64, 8192]");
                    }
                    qcfg.ooc_mem_mb = mb;
                }
                else if (a == "--json-events") json_events = true;
                else if (a == "--json") {}
                else throw CompilerError("ANF_E_CLI_ARG", "Unknown arg: " + a);
            }
            if (onnx_path.empty() || out_dir.empty()) {
                throw CompilerError("ANF_E_CLI_ARG", "--onnx and --out are required for quantize");
            }
            EventCallback cb = nullptr;
            if (json_events) {
                cb = [](const std::string& type, const JsonValue& payload) {
                    emit_ndjson_event(type, payload, std::cout);
                };
            }
            auto res = quantize_onnx_model(onnx_path, out_dir, qcfg, input_profile, cb);
            if (json_events) {
                emit_ndjson_event("result", res, std::cout);
            } else {
                std::cout << res.dump(2) << '\n';
            }
            return 0;
        }
        if (cmd == "compile") {
            CompileOptions opts;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--onnx") opts.onnx_path = require_val(argc, argv, i);
                else if (a == "--out") opts.out_dir = require_val(argc, argv, i);
                else if (a == "--target") opts.target = require_val(argc, argv, i);
                else if (a == "--pipeline") opts.pipeline = require_val(argc, argv, i);
                else if (a == "--sample" || a == "--calib") opts.sample_path = require_val(argc, argv, i);
                else if (a == "--quant-profile") opts.quant_profile_path = require_val(argc, argv, i);
                else if (a == "--quant-method") opts.quant_method = require_val(argc, argv, i);
                else if (a == "--quant-percentile") opts.quant_percentile = parse_percentile_arg(require_val(argc, argv, i), "--quant-percentile");
                else if (a == "--quant-weight-method") opts.quant_weight_method = require_val(argc, argv, i);
                else if (a == "--calib-max-samples") opts.calib_max_samples = parse_strict_int(require_val(argc, argv, i), "--calib-max-samples", 0, 1000000);
                else if (a == "--bias-correction") opts.quant_bias_correction = true;
                else if (a == "--cle") opts.quant_cle = true;
                else if (a == "--ooc") opts.ooc_parallel = true;
                else if (a == "--no-ooc") opts.ooc_parallel = false;
                else if (a == "--ooc-mem-mb") {
                    int mb = parse_strict_int(require_val(argc, argv, i), "--ooc-mem-mb", 0, 8192);
                    if (mb != 0 && mb < 64) {
                        throw CompilerError("ANF_E_CLI_ARG", "--ooc-mem-mb must be 0 or in [64, 8192]");
                    }
                    opts.ooc_mem_mb = mb;
                }
                else if (a == "--layer-override") opts.layer_overrides.push_back(require_val(argc, argv, i));
                else if (a == "--dual-bank") opts.dual_bank = true;
                else if (a == "--single-bank") opts.dual_bank = false;
                else if (a == "--no-clear-tail") opts.opt_clear_tail = false;
                else if (a == "--no-concat-fuse") opts.opt_concat_fuse = false;
                else if (a == "--no-strip-fuse") opts.opt_strip_fuse = false;
                else if (a == "--no-wgt-cache") opts.opt_wgt_cache = false;
                else if (a == "--no-quant-fusion") opts.opt_quant_fusion = false;
                else if (a == "--nms-threshold") opts.nms_threshold = parse_nms_threshold(require_val(argc, argv, i));
                else if (a == "--compact-heads") opts.compact_heads = true;
                else if (a == "--no-onchip-chain") opts.opt_onchip_chain = false;
                else if (a == "--lut-prefetch") opts.opt_lut_prefetch = require_val(argc, argv, i);
                else if (a == "--max-halo-overhead") opts.max_halo_overhead = std::stod(require_val(argc, argv, i));
                else if (a == "--freq") opts.freq_mhz = std::stod(require_val(argc, argv, i));
                else if (a == "--param") apply_generic_param(opts, require_val(argc, argv, i));
                else if (a == "--ignore-compat") opts.ignore_compat = true;
                else if (a == "--verify") opts.verify_after_compile = true;
                else if (a == "--json-events") { opts.json_events = true; json_events = true; }
                else if (a == "--json") {}
                else throw CompilerError("ANF_E_CLI_ARG", "Unknown arg: " + a);
            }
            if (!opts.extra_params.empty()) {
                for (const auto& kv : opts.extra_params) {
                    if (!opts.ignore_compat) {
                        throw CompilerError("ANF_E_CLI_ARG",
                                            "Unknown --param key '" + kv.first +
                                                "' (pass --ignore-compat to ignore unknown parameters)");
                    }
                    std::cerr << "[COMPAT WARNING --ignore-compat] Ignoring unknown --param '"
                              << kv.first << "=" << kv.second << "'\n";
                }
            }
            if (opts.onnx_path.empty() || opts.out_dir.empty()) {
                throw CompilerError("ANF_E_CLI_ARG", "--onnx and --out are required");
            }
            const auto* backend = TargetRegistry::instance().find(opts.target);
            if (!backend) {
                throw CompilerError("ANF_E_UNKNOWN_TARGET", "Unknown target backend: " + opts.target);
            }
            EventCallback cb = nullptr;
            if (opts.json_events) {
                cb = [](const std::string& type, const JsonValue& payload) {
                    emit_ndjson_event(type, payload, std::cout);
                };
            }
            auto manifest = backend->compile(opts, cb);
            auto analysis = analyze_bundle(opts.out_dir, opts.freq_mhz, 32);

            JsonValue out = JsonValue::object();
            out.set("ok", true);
            out.set("bundle_dir", opts.out_dir);
            out.set("manifest", manifest);
            out.set("analysis", analysis);

            if (opts.verify_after_compile) {
                if (cb) {
                    JsonValue p = JsonValue::object();
                    p.set("stage", "verify");
                    p.set("percent", 95);
                    p.set("i18n_key", "log.stage.verify");
                    cb("progress", p);
                }
                auto vres = verify_bundle_vm(opts.out_dir);
                out.set("verify", vres);
                if (!vres.at("passed").as_bool()) {
                    throw CompilerError("ANF_E_VERIFY_FAIL", "VM verification reported mismatches");
                }
            }

            if (opts.json_events) {
                emit_ndjson_event("result", out, std::cout);
            } else {
                std::cout << out.dump(2) << '\n';
            }
            return 0;
        }
        if (cmd == "analyze") {
            std::string bundle_dir;
            double freq = 250.0;
            int lat = 32;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--bundle") bundle_dir = require_val(argc, argv, i);
                else if (a == "--freq") freq = std::stod(require_val(argc, argv, i));
                else if (a == "--axi-latency") lat = std::stoi(require_val(argc, argv, i));
                else if (a == "--json") {}
                else throw CompilerError("ANF_E_CLI_ARG", "Unknown arg: " + a);
            }
            if (bundle_dir.empty()) throw CompilerError("ANF_E_CLI_ARG", "--bundle is required");
            std::cout << analyze_bundle(bundle_dir, freq, lat).dump(2) << '\n';
            return 0;
        }
        if (cmd == "verify") {
            std::string bundle_dir;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--bundle") bundle_dir = require_val(argc, argv, i);
                else if (a == "--json") {}
                else throw CompilerError("ANF_E_CLI_ARG", "Unknown arg: " + a);
            }
            if (bundle_dir.empty()) throw CompilerError("ANF_E_CLI_ARG", "--bundle is required");
            auto res = verify_bundle_vm(bundle_dir);
            std::cout << res.dump(2) << '\n';
            return res.at("passed").as_bool() ? 0 : 2;
        }
        if (cmd == "disassemble") {
            std::string prog_path;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--program") prog_path = require_val(argc, argv, i);
                else if (a == "--json") {}
                else throw CompilerError("ANF_E_CLI_ARG", "Unknown arg: " + a);
            }
            if (prog_path.empty()) throw CompilerError("ANF_E_CLI_ARG", "--program is required");
            std::ifstream ifs(prog_path, std::ios::binary | std::ios::ate);
            if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to open program: " + prog_path);
            auto end_pos = ifs.tellg();
            if (end_pos < 0) throw CompilerError("ANF_E_IO_READ", "Failed to determine program size: " + prog_path);
            auto sz = static_cast<size_t>(end_pos);
            ifs.seekg(0);
            std::vector<uint8_t> buf(sz);
            if (sz > 0) {
                ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
                if (!ifs || static_cast<size_t>(ifs.gcount()) != sz) {
                    throw CompilerError("ANF_E_IO_READ", "Short read on program: " + prog_path);
                }
            }
            if (buf.empty() || buf.size() % 32 != 0) {
                throw CompilerError("ANF_E_ISA", "Invalid program binary length");
            }
            JsonValue arr = JsonValue::array();
            for (size_t i = 0; i < buf.size(); i += 32) {
                isa::RawWord rw{};
                std::copy_n(buf.begin() + static_cast<ptrdiff_t>(i), 32, rw.begin());
                arr.push_back(isa::to_json(isa::decode(rw), i / 32));
            }
            std::cout << arr.dump(2) << '\n';
            return 0;
        }
        throw CompilerError("ANF_E_CLI_CMD", "Unknown command: " + cmd);
    } catch (const CompilerError& e) {
        print_error_json(e.diagnostic().code, e.what(), json_events, e.diagnostic().issues);
        return 1;
    } catch (const std::exception& e) {
        print_error_json("ANF_E_INTERNAL", e.what(), json_events);
        return 1;
    }
}
