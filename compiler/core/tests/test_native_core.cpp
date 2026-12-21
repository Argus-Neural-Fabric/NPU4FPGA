#include "anf/anf_isa.hpp"
#include "anf/diagnostics.hpp"
#include "anf/json.hpp"
#include "anf/math_quant.hpp"
#include "anf/npy_npz.hpp"
#include "anf/target_registry.hpp"
#include "anf/compiler.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <vector>

using namespace anf;

static isa::RawWord example_cmd(uint8_t q, uint8_t op, std::map<std::string, uint64_t> extra = {}) {
    std::map<std::string, uint64_t> d;
    if (q == 1 || q == 2) {
        d["is_strided"] = (op == 2) ? 1 : 0;
        d["count"] = 1;
        d["w"] = 4;
        d["cb"] = 1;
        d["sram_span"] = 1;
        d["xfer_bytes"] = 64;
    }
    if ((q == 3 || q == 4) && op != 12) {
        d["in_h"] = 1; d["in_w"] = 4; d["out_h"] = 1; d["out_w"] = 4;
        d["src0_span"] = 1; d["dst_span"] = 1;
        if (q == 3) {
            d["cin_blks"] = 1; d["cout_blks"] = 1; d["dst_c_blks"] = 1;
            d["kh"] = 1; d["kw"] = 1; d["sh"] = 1; d["sw"] = 1;
        } else {
            bool bin = (op == 2 || op == 4 || op == 5 || op == 6 || op == 7);
            d["c_blks"] = 1; d["src1_span"] = bin ? 1 : 0; d["src1_valid"] = bin ? 1 : 0;
        }
    }
    for (const auto& kv : extra) d[kv.first] = kv.second;
    return isa::encode(q, op, d);
}

static void test_rint_even() {
    assert(rint_even(-3.5) == -4.0);
    assert(rint_even(-2.5) == -2.0);
    assert(rint_even(-1.5) == -2.0);
    assert(rint_even(-0.5) == 0.0);
    assert(rint_even(0.5) == 0.0);
    assert(rint_even(1.5) == 2.0);
    assert(rint_even(2.5) == 2.0);
    assert(rint_even(3.5) == 4.0);
    assert(rint_even(2.500001) == 3.0);
    assert(rint_even(2.499999) == 2.0);
    std::cout << "[PASS] test_rint_even\n";
}

static void test_isa_roundtrip_and_deps() {
    uint8_t counts[5] = {3, 3, 3, 2, 13};
    for (uint8_t q = 0; q < 5; ++q) {
        for (uint8_t op = 0; op < counts[q]; ++op) {
            auto w = example_cmd(q, op);
            auto d = isa::decode(w);
            auto w2 = isa::encode(d.q_class(), d.sub_op(), d.fields);
            assert(w == w2);
        }
        bool threw = false;
        try { (void)example_cmd(q, counts[q]); } catch (const CompilerError&) { threw = true; }
        assert(threw);
    }

    // Dependency lookback test for queue ordering
    uint64_t expected_dep[4] = {1, 2, 3, 1};
    for (size_t skip = 0; skip < 4; ++skip) {
        std::vector<isa::RawWord> cmds;
        for (size_t i = 0; i <= skip; ++i) {
            cmds.push_back(example_cmd(1, 1, {{"sram_addr", 64 * i}}));
        }
        cmds.push_back(example_cmd(3, 0, {{"dst_bank", 1}}));
        auto sched = isa::schedule(cmds);
        auto dec = isa::decode(sched.back());
        assert(dec.get("dep_ld") == expected_dep[skip]);
    }
    std::cout << "[PASS] test_isa_roundtrip_and_deps\n";
}

static void test_wp486_reject() {
    std::vector<int8_t> w(16, -128);
    bool threw = false;
    try {
        (void)pack_weights(w, 1, 16, 1, 1);
    } catch (const CompilerError&) {
        threw = true;
    }
    assert(threw);
    std::cout << "[PASS] test_wp486_reject\n";
}

static void test_npy_roundtrip() {
    auto tmp = std::filesystem::temp_directory_path() / "anf_test_rt.npy";
    std::vector<float> vals = {1.5f, -2.25f, 3.0f, 4.75f, 5.0f, 6.0f};
    write_npy(tmp.string(), "<f4", {1, 1, 2, 3}, vals.data(), vals.size() * sizeof(float));
    auto arr = read_npy(tmp.string());
    assert(arr.descr == "<f4");
    assert((arr.shape == std::vector<int64_t>{1, 1, 2, 3}));
    assert(arr.data.size() == vals.size() * sizeof(float));
    std::vector<float> got(vals.size());
    std::memcpy(got.data(), arr.data.data(), arr.data.size());
    assert(got == vals);
    std::filesystem::remove(tmp);
    std::cout << "[PASS] test_npy_roundtrip\n";
}

static void test_json_and_targets() {
    register_builtin_targets();
    auto doc = TargetRegistry::instance().schema_document();
    auto text = doc.dump(2);
    auto reparsed = JsonValue::parse(text);
    assert(reparsed.at("schema_version").as_int() == 1);
    const auto& targets = reparsed.at("targets").as_array();
    assert(!targets.empty());
    assert(TargetRegistry::instance().find("kv260")->min_hw_version() == "1.0");
    std::cout << "[PASS] test_json_and_targets\n";
}

static void test_compatibility_preflight() {
    // 1. Incompatible graph: Conv(group=2), Gelu, Softmax
    onnx::Model bad;
    {
        onnx::Node n0;
        n0.name = "dw_conv";
        n0.op_type = "Conv";
        n0.inputs = {"x", "w"};
        n0.outputs = {"t0"};
        onnx::Attribute g;
        g.name = "group";
        g.type = onnx::Attribute::Type::INT;
        g.i = 2;
        n0.attributes.push_back(g);
        bad.graph.nodes.push_back(n0);

        onnx::Node n1;
        n1.name = "gelu_0";
        n1.op_type = "Gelu";
        n1.inputs = {"t0"};
        n1.outputs = {"t1"};
        bad.graph.nodes.push_back(n1);

        onnx::Node n2;
        n2.name = "head_softmax";
        n2.op_type = "Softmax";
        n2.inputs = {"t1"};
        n2.outputs = {"y"};
        bad.graph.nodes.push_back(n2);
    }
    auto rep = check_compatibility(bad, "detection");
    assert(!rep.at("compatible").as_bool());
    assert(rep.at("unsupported_count").as_int() == 3);
    const auto& issues = rep.at("issues").as_array();
    assert(issues.size() == 3);
    assert(issues[0].at("reason_key").as_string() == "compat.reason.conv_groups");
    assert(issues[0].at("hint_key").as_string() == "compat.hint.conv_groups");
    assert(issues[1].at("hint_key").as_string() == "compat.hint.activation");
    assert(issues[2].at("hint_key").as_string() == "compat.hint.softmax");

    bool threw = false;
    try {
        validate_compatibility_or_throw(bad, "detection");
    } catch (const CompilerError& e) {
        threw = true;
        assert(e.diagnostic().code == "ANF_E_UNSUPPORTED_OP");
        assert(e.diagnostic().issues.size() == 3);
    }
    assert(threw);

    // 2. Valid graph with fused SiLU (Sigmoid(x) * x)
    onnx::Model good;
    {
        onnx::Node conv;
        conv.name = "conv0"; conv.op_type = "Conv"; conv.inputs = {"x", "w"}; conv.outputs = {"c0"};
        good.graph.nodes.push_back(conv);
        onnx::Node sig;
        sig.name = "sig0"; sig.op_type = "Sigmoid"; sig.inputs = {"c0"}; sig.outputs = {"s0"};
        good.graph.nodes.push_back(sig);
        onnx::Node mul;
        mul.name = "silu_mul"; mul.op_type = "Mul"; mul.inputs = {"c0", "s0"}; mul.outputs = {"m0"};
        good.graph.nodes.push_back(mul);
        onnx::Node relu;
        relu.name = "relu0"; relu.op_type = "Relu"; relu.inputs = {"m0"}; relu.outputs = {"y"};
        good.graph.nodes.push_back(relu);
    }
    auto rep_ok = check_compatibility(good, "detection");
    assert(rep_ok.at("compatible").as_bool());
    assert(rep_ok.at("unsupported_count").as_int() == 0);
    std::cout << "[PASS] test_compatibility_preflight\n";
}

int main() {
    test_rint_even();
    test_isa_roundtrip_and_deps();
    test_wp486_reject();
    test_npy_roundtrip();
    test_json_and_targets();
    test_compatibility_preflight();
    std::cout << "ALL NATIVE CORE UNIT TESTS PASSED!\n";
    return 0;
}
