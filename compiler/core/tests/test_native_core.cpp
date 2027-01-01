#include "anf/analyzer.hpp"
#include "anf/anf_isa.hpp"
#include "anf/calib_loader.hpp"
#include "anf/command_ir.hpp"
#include "anf/compiler.hpp"
#include "anf/compact.hpp"
#include "anf/cost_model.hpp"
#include "anf/diagnostics.hpp"
#include "anf/dma_planner.hpp"
#include "anf/json.hpp"
#include "anf/lut_planner.hpp"
#include "anf/math_quant.hpp"
#include "anf/npy_npz.hpp"
#include "anf/program_builder.hpp"
#include "anf/quant_engine.hpp"
#include "anf/quant_fusion.hpp"
#include "anf/schedule_verifier.hpp"
#include "anf/target_registry.hpp"
#include "anf/vm_interpreter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace anf;

// Always-active check macros (never compiled away by -DNDEBUG in Release builds)
#define ANF_CHECK(cond)                                                                           \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::cerr << "[FAIL] Check failed at " << __FILE__ << ":" << __LINE__                 \
                      << ": " << #cond << "\n";                                                   \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define ANF_CHECK_EQ(a, b)                                                                        \
    do {                                                                                          \
        auto _va = (a);                                                                           \
        auto _vb = (b);                                                                           \
        if (!(_va == _vb)) {                                                                      \
            std::cerr << "[FAIL] Equality failed at " << __FILE__ << ":" << __LINE__              \
                      << ": " << #a << " (" << _va << ") != " << #b << " (" << _vb << ")\n";      \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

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

static std::array<int8_t, 256> make_distinct_lut(int seed) {
    std::array<int8_t, 256> t{};
    for (int i = 0; i < 256; ++i) {
        int v = ((i * 17 + seed * 31 + 7) % 251) - 125;
        t[static_cast<size_t>(i)] = static_cast<int8_t>(v);
    }
    return t;
}

static void test_rint_even() {
    ANF_CHECK(rint_even(-3.5) == -4.0);
    ANF_CHECK(rint_even(-2.5) == -2.0);
    ANF_CHECK(rint_even(-1.5) == -2.0);
    ANF_CHECK(rint_even(-0.5) == 0.0);
    ANF_CHECK(rint_even(0.5) == 0.0);
    ANF_CHECK(rint_even(1.5) == 2.0);
    ANF_CHECK(rint_even(2.5) == 2.0);
    ANF_CHECK(rint_even(3.5) == 4.0);
    ANF_CHECK(rint_even(2.500001) == 3.0);
    ANF_CHECK(rint_even(2.499999) == 2.0);
    std::cout << "[PASS] test_rint_even\n";
}

static void test_isa_roundtrip_and_deps() {
    uint8_t counts[5] = {3, 3, 3, 2, 13};
    for (uint8_t q = 0; q < 5; ++q) {
        for (uint8_t op = 0; op < counts[q]; ++op) {
            auto w = example_cmd(q, op);
            auto d = isa::decode(w);
            auto w2 = isa::encode(d.q_class(), d.sub_op(), d.fields);
            ANF_CHECK(w == w2);
        }
        bool threw = false;
        try { (void)example_cmd(q, counts[q]); } catch (const CompilerError&) { threw = true; }
        ANF_CHECK(threw);
    }

    uint64_t expected_dep[4] = {1, 2, 3, 1};
    for (size_t skip = 0; skip < 4; ++skip) {
        std::vector<isa::RawWord> cmds;
        for (size_t i = 0; i <= skip; ++i) {
            cmds.push_back(example_cmd(1, 1, {{"sram_addr", 64 * i}}));
        }
        cmds.push_back(example_cmd(3, 0, {{"dst_bank", 1}}));
        auto sched = isa::schedule(cmds);
        auto dec = isa::decode(sched.back());
        ANF_CHECK_EQ(dec.get("dep_ld"), expected_dep[skip]);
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
    ANF_CHECK(threw);
    std::cout << "[PASS] test_wp486_reject\n";
}

static void test_npy_roundtrip() {
    auto tmp = std::filesystem::temp_directory_path() / "anf_test_rt.npy";
    std::vector<float> vals = {1.5f, -2.25f, 3.0f, 4.75f, 5.0f, 6.0f};
    write_npy(tmp.string(), "<f4", {1, 1, 2, 3}, vals.data(), vals.size() * sizeof(float));
    auto arr = read_npy(tmp.string());
    ANF_CHECK(arr.descr == "<f4");
    ANF_CHECK((arr.shape == std::vector<int64_t>{1, 1, 2, 3}));
    ANF_CHECK_EQ(arr.data.size(), vals.size() * sizeof(float));
    std::vector<float> got(vals.size());
    std::memcpy(got.data(), arr.data.data(), arr.data.size());
    ANF_CHECK(got == vals);
    std::filesystem::remove(tmp);
    std::cout << "[PASS] test_npy_roundtrip\n";
}

static void test_json_and_targets() {
    register_builtin_targets();
    auto doc = TargetRegistry::instance().schema_document();
    auto text = doc.dump(2);
    auto reparsed = JsonValue::parse(text);
    ANF_CHECK_EQ(reparsed.at("schema_version").as_int(), 1);
    ANF_CHECK_EQ(reparsed.at("bundle_schema_version").as_int(), 1);
    ANF_CHECK(reparsed.at("core_version").as_string() == "1.1.0");
    ANF_CHECK(reparsed.at("min_hw_abi").as_string() == "1.0.0");
    ANF_CHECK(reparsed.at("max_hw_abi").as_string() == "1.1.999");
    ANF_CHECK_EQ(reparsed.at("isa_major").as_int(), 1);
    const auto& targets = reparsed.at("targets").as_array();
    ANF_CHECK(!targets.empty());
    ANF_CHECK(TargetRegistry::instance().find("kv260")->min_hw_version() == "1.0.0");
    std::cout << "[PASS] test_json_and_targets\n";
}

static void test_compatibility_preflight() {
    onnx::Model bad;
    {
        onnx::Node n0;
        n0.name = "dw_conv"; n0.op_type = "Conv"; n0.inputs = {"x", "w"}; n0.outputs = {"t0"};
        onnx::Attribute g; g.name = "group"; g.type = onnx::Attribute::Type::INT; g.i = 2;
        n0.attributes.push_back(g);
        bad.graph.nodes.push_back(n0);

        onnx::Node n1;
        n1.name = "gelu_0"; n1.op_type = "Gelu"; n1.inputs = {"t0"}; n1.outputs = {"t1"};
        bad.graph.nodes.push_back(n1);

        onnx::Node n2;
        n2.name = "head_softmax"; n2.op_type = "Softmax"; n2.inputs = {"t1"}; n2.outputs = {"y"};
        bad.graph.nodes.push_back(n2);
    }
    auto rep = check_compatibility(bad, "detection");
    ANF_CHECK(!rep.at("compatible").as_bool());
    ANF_CHECK_EQ(rep.at("unsupported_count").as_int(), 3);
    const auto& issues = rep.at("issues").as_array();
    ANF_CHECK_EQ(issues.size(), 3u);
    ANF_CHECK(issues[0].at("reason_key").as_string() == "compat.reason.conv_groups");
    ANF_CHECK(issues[0].at("hint_key").as_string() == "compat.hint.conv_groups");
    ANF_CHECK(issues[1].at("hint_key").as_string() == "compat.hint.activation");
    ANF_CHECK(issues[2].at("hint_key").as_string() == "compat.hint.softmax");

    bool threw = false;
    try {
        validate_compatibility_or_throw(bad, "detection");
    } catch (const CompilerError& e) {
        threw = true;
        ANF_CHECK(e.diagnostic().code == "ANF_E_UNSUPPORTED_OP");
        ANF_CHECK_EQ(e.diagnostic().issues.size(), 3u);
    }
    ANF_CHECK(threw);

    onnx::Model good;
    {
        onnx::Node conv; conv.name = "conv0"; conv.op_type = "Conv"; conv.inputs = {"x", "w"}; conv.outputs = {"c0"};
        good.graph.nodes.push_back(conv);
        onnx::Node sig; sig.name = "sig0"; sig.op_type = "Sigmoid"; sig.inputs = {"c0"}; sig.outputs = {"s0"};
        good.graph.nodes.push_back(sig);
        onnx::Node mul; mul.name = "silu_mul"; mul.op_type = "Mul"; mul.inputs = {"c0", "s0"}; mul.outputs = {"m0"};
        good.graph.nodes.push_back(mul);
        onnx::Node relu; relu.name = "relu0"; relu.op_type = "Relu"; relu.inputs = {"m0"}; relu.outputs = {"y"};
        good.graph.nodes.push_back(relu);
    }
    auto rep_ok = check_compatibility(good, "detection");
    ANF_CHECK(rep_ok.at("compatible").as_bool());
    ANF_CHECK_EQ(rep_ok.at("unsupported_count").as_int(), 0);
    std::cout << "[PASS] test_compatibility_preflight\n";
}

// =============================================================================
// M0 + M1 Tests
// =============================================================================

static void test_cost_model_rtl_calibration() {
    // 1. LOAD_LUT = 154 cycles
    auto load_lut = isa::decode(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {{"lut_slot", 0}, {"lut_wbase", 8184}}));
    ANF_CHECK_EQ(estimate_cmd_cycles(load_lut), 154ULL);

    // 2. Standalone ACT_LUT = 9 * words + 4
    auto act_lut = isa::decode(example_cmd(isa::VEC, isa::OP_G_ACT_LUT, {
        {"in_h", 10}, {"in_w", 16}, {"out_h", 10}, {"out_w", 16},
        {"c_blks", 2}, {"src0_span", 80}, {"dst_span", 80},
    }));
    ANF_CHECK_EQ(estimate_cmd_cycles(act_lut), 80ULL * 9ULL + 4ULL);

    // 3. EW_ADD vs EW_ADD + FLAG_ACT_LUT (+3 cycles per 64B word)
    auto add_plain = isa::decode(example_cmd(isa::VEC, isa::OP_G_EW_ADD, {
        {"in_h", 10}, {"in_w", 16}, {"out_h", 10}, {"out_w", 16},
        {"c_blks", 2}, {"src0_span", 80}, {"src1_span", 80}, {"dst_span", 80}, {"src1_valid", 1},
    }));
    auto add_lut = isa::decode(example_cmd(isa::VEC, isa::OP_G_EW_ADD, {
        {"op_flags", isa::FLAG_ACT_LUT},
        {"in_h", 10}, {"in_w", 16}, {"out_h", 10}, {"out_w", 16},
        {"c_blks", 2}, {"src0_span", 80}, {"src1_span", 80}, {"dst_span", 80}, {"src1_valid", 1},
    }));
    ANF_CHECK_EQ(estimate_cmd_cycles(add_lut) - estimate_cmd_cycles(add_plain), 80ULL * 3ULL);

    // 4. Simulator enforces CONV/VEC mutual exclusion even with zero data dependency
    std::vector<isa::DecodedCmd> mutex_stream = {
        isa::decode(example_cmd(isa::CONV, 0, {{"src0_bank", 0}, {"dst_bank", 0}, {"out_h", 8}, {"out_w", 16},
                                               {"in_h", 8}, {"in_w", 16}, {"src0_span", 32}, {"dst_span", 32}})),
        isa::decode(example_cmd(isa::VEC, isa::OP_G_ACT_LUT, {{"src0_bank", 1}, {"dst_bank", 1},
                                                              {"out_h", 4}, {"out_w", 8}, {"in_h", 4}, {"in_w", 8},
                                                              {"src0_span", 8}, {"dst_span", 8}})),
        isa::decode(isa::encode(isa::CTRL, 0, {})),
    };
    auto sim = simulate_stream_cycles(mutex_stream, 32);
    uint64_t c0 = estimate_cmd_cycles(mutex_stream[0], 32);
    uint64_t c1 = estimate_cmd_cycles(mutex_stream[1], 32);
    ANF_CHECK_EQ(sim.overlap_cycles, c0 + c1);  // Must NOT overlap CONV and VEC
    std::cout << "[PASS] test_cost_model_rtl_calibration\n";
}

static void test_lut_pool_and_slot_boundaries() {
    LutPool pool;
    std::array<int8_t, 256> z{};
    z.fill(0);
    LutId id_z0 = pool.intern(z);
    LutId id_z1 = pool.intern(z);
    ANF_CHECK_EQ(id_z0, id_z1);

    // Differ only at first byte (index 0) and last byte (index 255)
    auto z_first = z; z_first[0] = 1;
    auto z_last = z; z_last[255] = -1;
    LutId id_f = pool.intern(z_first);
    LutId id_l = pool.intern(z_last);
    ANF_CHECK(id_f != id_z0);
    ANF_CHECK(id_l != id_z0);
    ANF_CHECK(id_f != id_l);

    // Boundary counts: 0, 1, 8, 9, 100 distinct tables
    for (int count : {0, 1, 8, 9, 100}) {
        std::vector<LutId> trace;
        for (int i = 0; i < count; ++i) trace.push_back(i);
        auto res = plan_belady_min_slots(trace, 8);
        ANF_CHECK_EQ(res.lut_unique, static_cast<size_t>(count));
        ANF_CHECK_EQ(res.lut_loads, static_cast<size_t>(count));
        ANF_CHECK(res.lut_pages <= 8u);
        ANF_CHECK_EQ(res.lut_pages, static_cast<size_t>(std::min(count, 8)));
        ANF_CHECK_EQ(res.lut_reloads, static_cast<size_t>(std::max(0, count - 8)));
        ANF_CHECK_EQ(res.lut_refetches, 0u);
    }
    std::cout << "[PASS] test_lut_pool_and_slot_boundaries\n";
}

// Exhaustive optimal solver for small K-slot paging traces to verify Belady MIN optimality
static size_t exhaustive_min_loads(const std::vector<LutId>& trace, int num_slots) {
    struct State {
        size_t pos;
        std::vector<LutId> slots;  // sorted canonical set of resident IDs
        bool operator<(const State& o) const {
            if (pos != o.pos) return pos < o.pos;
            return slots < o.slots;
        }
    };
    std::map<State, size_t> memo;
    std::function<size_t(size_t, std::vector<LutId>)> dfs = [&](size_t pos, std::vector<LutId> slots) -> size_t {
        if (pos == trace.size()) return 0;
        std::sort(slots.begin(), slots.end());
        State key{pos, slots};
        auto it = memo.find(key);
        if (it != memo.end()) return it->second;

        LutId id = trace[pos];
        if (std::find(slots.begin(), slots.end(), id) != slots.end()) {
            size_t ans = dfs(pos + 1, slots);
            memo[key] = ans;
            return ans;
        }
        size_t best = std::numeric_limits<size_t>::max();
        if (static_cast<int>(slots.size()) < num_slots) {
            auto nxt = slots;
            nxt.push_back(id);
            best = 1 + dfs(pos + 1, std::move(nxt));
        } else {
            for (size_t e = 0; e < slots.size(); ++e) {
                auto nxt = slots;
                nxt[e] = id;
                best = std::min(best, 1 + dfs(pos + 1, std::move(nxt)));
            }
        }
        memo[key] = best;
        return best;
    };
    return dfs(0, {});
}

static void test_belady_min_vs_exhaustive_and_cyclic() {
    // 1. Exact Section 3.2 cyclic benchmark: 0..N-1 repeated 100 times with 8 slots
    struct Case { int n; size_t expected_min; };
    Case cases[] = {{8, 8}, {9, 120}, {10, 230}, {12, 444}};
    for (const auto& c : cases) {
        std::vector<LutId> trace;
        trace.reserve(static_cast<size_t>(c.n) * 100);
        for (int r = 0; r < 100; ++r) {
            for (int i = 0; i < c.n; ++i) trace.push_back(i);
        }
        auto res = plan_belady_min_slots(trace, 8);
        ANF_CHECK_EQ(res.lut_loads, c.expected_min);
        ANF_CHECK(res.lut_pages <= 8u);
        if (c.n > 8) {
            ANF_CHECK(res.lut_reloads > 0u);
            ANF_CHECK(res.lut_refetches > 0u);
        }
    }

    // 2. Compare Belady MIN against exhaustive optimal solver on small traces (3 slots, 5 tables)
    std::vector<std::vector<LutId>> small_traces = {
        {0, 1, 2, 3, 0, 1, 4, 0, 1, 2, 3, 4},
        {0, 1, 2, 0, 3, 1, 4, 2, 0, 3, 4, 1, 2, 0},
        {4, 3, 2, 1, 0, 4, 3, 2, 1, 0, 2, 3, 4},
    };
    for (const auto& tr : small_traces) {
        auto min_res = plan_belady_min_slots(tr, 3);
        size_t opt = exhaustive_min_loads(tr, 3);
        ANF_CHECK_EQ(min_res.lut_loads, opt);
    }
    std::cout << "[PASS] test_belady_min_vs_exhaustive_and_cyclic\n";
}

static void test_wgt_address_and_half_policy_diagnostics() {
    auto run_wgt_case = [](uint64_t base, uint64_t xfer, uint64_t count, uint64_t wgt_half,
                           bool enforce_half) {
        std::map<std::string, uint64_t> f = {
            {"space", 1ULL},
            {"wgt_half", wgt_half},
            {"is_strided", count > 1 ? 1ULL : 0ULL},
            {"ddr_offset", 0x300000ULL},
            {"sram_addr", base},
            {"sram_span", 0ULL},
            {"xfer_bytes", xfer},
            {"count", count},
            {"ddr_stride", count > 1 ? xfer : 0ULL},
        };
        std::vector<isa::DecodedCmd> stream = {
            isa::decode(isa::encode(isa::LD, count > 1 ? 2 : 0, f)),
            isa::decode(isa::encode(isa::CTRL, 0, {})),
        };
        ScheduleVerifyOptions opts;
        opts.enforce_half_policy = enforce_half;
        opts.verify_dep_closure = true;
        return verify_scheduled_stream(stream, opts);
    };

    // Case 1: 0x3FF00 + 256 B -> exact PING end, PASS
    auto s1 = run_wgt_case(0x3FF00ULL, 256ULL, 1ULL, 0ULL, true);
    ANF_CHECK_EQ(s1.wgt_ld_count, 1u);

    // Case 2: 0x3FF00 + 512 B -> violates default half policy only, NOT physical range
    {
        bool got_half = false;
        try {
            (void)run_wgt_case(0x3FF00ULL, 512ULL, 1ULL, 0ULL, true);
        } catch (const CompilerError& e) {
            got_half = (e.diagnostic().code == "ANF_E_WGT_HALF_POLICY");
        }
        ANF_CHECK(got_half);
        // When default half policy is disabled, 0x3FF00 + 512 <= 524288 is physically valid
        auto s2_phys = run_wgt_case(0x3FF00ULL, 512ULL, 1ULL, 0ULL, false);
        ANF_CHECK_EQ(s2_phys.wgt_ld_count, 1u);
    }

    // Case 3: 0x7FF00 + strided 256 B x 2 -> exceeds 512 KiB physical WGT capacity
    // Construct raw decoded cmd directly because isa::decode itself also catches physical overflow;
    // verify BOTH isa::encode/decode and verify_scheduled_stream catch physical overflow cleanly.
    {
        bool caught_phys = false;
        try {
            isa::DecodedCmd bad_ld;
            bad_ld.set("q_class", isa::LD);
            bad_ld.set("sub_op", 2);
            bad_ld.set("space", 1);
            bad_ld.set("wgt_half", 1);
            bad_ld.set("is_strided", 1);
            bad_ld.set("sram_addr", 0x7FF00ULL);
            bad_ld.set("xfer_bytes", 256ULL);
            bad_ld.set("count", 2ULL);
            isa::DecodedCmd end_c = isa::decode(isa::encode(isa::CTRL, 0, {}));
            ScheduleVerifyOptions opts;
            opts.enforce_half_policy = false;
            (void)verify_scheduled_stream({bad_ld, end_c}, opts);
        } catch (const CompilerError& e) {
            caught_phys = (e.diagnostic().code == "ANF_E_WGT_PHYS_RANGE");
        }
        ANF_CHECK(caught_phys);
    }
    std::cout << "[PASS] test_wgt_address_and_half_policy_diagnostics\n";
}

static void test_repack_lut_flag_rejected() {
    uint8_t repack_ops[3] = {isa::OP_G_RESIZE_NEAREST, isa::OP_G_CONCAT, isa::OP_G_DEPTH2SPACE};
    for (uint8_t op : repack_ops) {
        isa::RawWord bad_w = example_cmd(isa::VEC, op, {{"op_flags", isa::FLAG_ACT_LUT}});
        // 1. Verifier must reject
        bool caught_v = false;
        try {
            (void)verify_scheduled_stream({isa::decode(bad_w), isa::decode(isa::encode(isa::CTRL, 0, {}))});
        } catch (const CompilerError& e) {
            caught_v = (e.diagnostic().code == "ANF_E_REPACK_LUT");
        }
        ANF_CHECK(caught_v);

        // 2. LUT planner lowering must also reject
        LutPool pool;
        LutId lid = pool.intern(make_distinct_lut(1));
        VirtualCommand vc;
        vc.id = 1;
        vc.raw = bad_w;
        vc.lut_id = lid;
        VCmdId next_id = 1;
        WgtStagingLayout layout(1);
        bool caught_p = false;
        try {
            (void)lower_virtual_luts_belady({vc}, pool, layout,
                                            [](const std::array<int8_t, 256>&) { return 0x300000ULL; },
                                            next_id);
        } catch (const CompilerError& e) {
            caught_p = (e.diagnostic().code == "ANF_E_REPACK_LUT");
        }
        ANF_CHECK(caught_p);
    }
    std::cout << "[PASS] test_repack_lut_flag_rejected\n";
}

static void test_schedule_verifier_deps_and_negative_faults() {
    // Build a 12-LUT chain (exceeding 8 physical pages!) using ProgramBuilder, run VM + verifier,
    // then run negative fault injections (zeroed deps, wrong slot, dependency distances, future pred).
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_12lut_bundle";
    std::filesystem::remove_all(tmp_dir);

    const int H = 2, W = 4, C = 16;
    const size_t nbytes = static_cast<size_t>(H) * W * C;
    std::vector<int8_t> inp(nbytes);
    for (size_t i = 0; i < nbytes; ++i) inp[i] = static_cast<int8_t>(static_cast<int>(i) - 64);

    // Independent mathematical reference applying 12 distinct LUTs in sequence (plus revisit #0 & #1)
    std::vector<std::array<int8_t, 256>> luts;
    for (int k = 0; k < 12; ++k) luts.push_back(make_distinct_lut(k + 1));
    std::vector<int> seq = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1};

    std::vector<int8_t> ref = inp;
    for (int idx : seq) {
        for (auto& v : ref) v = luts[static_cast<size_t>(idx)][static_cast<uint8_t>(v)];
    }

    ProgramBuilder pb(true, 1);
    uint64_t in_ddr = pb.alloc_act_ddr(nbytes);
    uint64_t out_ddr = pb.alloc_act_ddr(nbytes);
    pb.load_act(in_ddr, ACT_BANK0_BASE, H, W, C);
    for (int idx : seq) {
        LutId lid = pb.register_lut(luts[static_cast<size_t>(idx)]);
        pb.emit_vector(isa::OP_G_ACT_LUT, ACT_BANK0_BASE, ACT_BANK0_BASE, H, W, C,
                       -1, false, 0, false, false, lid);
    }
    pb.store_act(out_ddr, ACT_BANK0_BASE, H, W, C);

    auto make_meta = [&](const std::string& nm, uint64_t off) {
        JsonValue m = JsonValue::object();
        m.set("name", nm);
        JsonValue sh = JsonValue::array(); sh.push_back(1); sh.push_back(C); sh.push_back(H); sh.push_back(W);
        m.set("shape", sh);
        JsonValue ssh = JsonValue::array(); ssh.push_back(1); ssh.push_back(H); ssh.push_back(W); ssh.push_back(C);
        m.set("storage_shape", ssh);
        m.set("layout", "nhwc16");
        m.set("dtype", "int8");
        m.set("scale", 1.0);
        m.set("ddr_offset", off);
        m.set("size_bytes", nbytes);
        return m;
    };

    auto manifest = pb.save_bundle(tmp_dir.string(), make_meta("x", in_ddr), make_meta("y", out_ddr),
                                   inp, {1, H, W, C}, ref);
    ANF_CHECK_EQ(manifest.at("lut_pages").as_int(), 8);
    ANF_CHECK_EQ(manifest.at("lut_unique").as_int(), 12);
    ANF_CHECK(manifest.at("lut_loads").as_int() >= 12);

    auto vm_res = verify_bundle_vm(tmp_dir.string());
    ANF_CHECK(vm_res.at("passed").as_bool());
    ANF_CHECK_EQ(vm_res.at("total_mismatches").as_int(), 0);

    auto ana = analyze_bundle(tmp_dir.string(), 250.0, 32);
    ANF_CHECK_EQ(ana.at("memory").at("lut_pages_used").as_int(), manifest.at("lut_pages").as_int());
    ANF_CHECK(ana.at("ddr").at("lut_rd_bytes_known").as_bool());
    ANF_CHECK_EQ(ana.at("ddr").at("lut_rd_bytes").as_int(), manifest.at("lut_loads").as_int() * 256);

    // Load final program.bin and perform negative fault injections (Section 6)
    std::vector<uint8_t> prog;
    {
        std::ifstream pifs((tmp_dir / "program.bin").string(), std::ios::binary | std::ios::ate);
        auto psz = static_cast<size_t>(pifs.tellg());
        pifs.seekg(0);
        prog.resize(psz);
        pifs.read(reinterpret_cast<char*>(prog.data()), static_cast<std::streamsize>(psz));
    }
    auto decoded = isa::validate_stream(prog, static_cast<uint64_t>(manifest.at("ddr_image_size").as_int()), DDR_PROG_BASE);

    // Negative 1: zero out ALL dep_* bits -> validate_stream still passes, but verify_scheduled_stream MUST fail!
    {
        auto zero_dep = decoded;
        for (auto& d : zero_dep) {
            if (d.q_class() >= isa::LD && d.q_class() <= isa::VEC) {
                d.set("dep_ld", 0);
                d.set("dep_st", 0);
                d.set("dep_conv", 0);
                d.set("dep_vec", 0);
            }
        }
        bool caught = false;
        try {
            (void)verify_scheduled_stream(zero_dep);
        } catch (const CompilerError& e) {
            caught = (e.diagnostic().code.find("ANF_E_DEP_") == 0);
        }
        ANF_CHECK(caught);
    }

    // Negative 2: corrupt last ACT_LUT consumer's physical slot -> VM detects mismatch!
    {
        auto bad_slot = decoded;
        for (size_t i = bad_slot.size(); i > 0; --i) {
            if (bad_slot[i - 1].q_class() == isa::VEC && bad_slot[i - 1].sub_op() == isa::OP_G_ACT_LUT) {
                uint64_t old_s = bad_slot[i - 1].get("lut_slot");
                bad_slot[i - 1].set("lut_slot", (old_s + 1ULL) & 7ULL);
                break;
            }
        }
        std::vector<uint8_t> bad_prog;
        for (const auto& d : bad_slot) {
            auto w = isa::encode(d.q_class(), d.sub_op(), d.fields);
            bad_prog.insert(bad_prog.end(), w.begin(), w.end());
        }
        std::ofstream pofs((tmp_dir / "program.bin").string(), std::ios::binary);
        pofs.write(reinterpret_cast<const char*>(bad_prog.data()), static_cast<std::streamsize>(bad_prog.size()));
        pofs.close();
        // Also patch embedded stream copy inside ddr_image.bin at DDR_PROG_BASE
        {
            std::fstream ddr_fs((tmp_dir / "ddr_image.bin").string(),
                                std::ios::binary | std::ios::in | std::ios::out);
            ddr_fs.seekp(static_cast<std::streamoff>(DDR_PROG_BASE));
            ddr_fs.write(reinterpret_cast<const char*>(bad_prog.data()), static_cast<std::streamsize>(bad_prog.size()));
        }
        auto bad_vm = verify_bundle_vm(tmp_dir.string());
        ANF_CHECK(!bad_vm.at("passed").as_bool());
        ANF_CHECK(bad_vm.at("total_mismatches").as_int() > 0);
    }

    // Dependency distance test: 0, 1, 2, 3, 4, 16 intervening LD_ACT commands between LD_WGT and LOAD_LUT
    // Also verify over-distance cost model: (a) latest LD already finished vs (b) latest LD still busy.
    for (int gap : {0, 1, 2, 3, 4, 16}) {
        std::vector<isa::RawWord> raw;
        raw.push_back(isa::encode(isa::LD, 0, {
            {"space", 1ULL}, {"wgt_half", 0ULL}, {"ddr_offset", 0x300000ULL},
            {"sram_addr", 0x3FF00ULL}, {"xfer_bytes", 256ULL},
        }));
        for (int g = 0; g < gap; ++g) {
            raw.push_back(example_cmd(isa::LD, 1, {{"sram_addr", static_cast<uint64_t>(g * 64)}}));
        }
        raw.push_back(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {{"lut_slot", 0ULL}, {"lut_wbase", 8184ULL}}));
        raw.push_back(isa::encode(isa::CTRL, 0, {}));
        auto sched = isa::schedule(raw);
        std::vector<isa::DecodedCmd> decs;
        for (const auto& w : sched) decs.push_back(isa::decode(w));
        uint64_t expected_dep_ld = (gap <= 2) ? static_cast<uint64_t>(gap + 1) : 1ULL;
        ANF_CHECK_EQ(decs[decs.size() - 2].get("dep_ld"), expected_dep_ld);
        (void)verify_scheduled_stream(decs);
    }

    // Over-distance (gap=4) cost simulation: compare latest LD already completed vs still in flight
    {
        auto build_overdist = [&](uint64_t last_ld_bytes, uint64_t compute_in_h) {
            std::vector<isa::RawWord> raw;
            // pc=0: source LD_WGT (256 B into 0x3FF00)
            raw.push_back(isa::encode(isa::LD, 0, {
                {"space", 1ULL}, {"wgt_half", 0ULL}, {"ddr_offset", 0x300000ULL},
                {"sram_addr", 0x3FF00ULL}, {"xfer_bytes", 256ULL},
            }));
            // pc=1..3: 3 tiny LD_ACT into bank 0
            for (int g = 0; g < 3; ++g) {
                raw.push_back(example_cmd(isa::LD, 1, {{"space", 0ULL}, {"sram_addr", static_cast<uint64_t>(g * 64)}}));
            }
            // pc=4: 4th LD (forces conservative fallback dep_ld=1) into bank 0 (no bank conflict with bank 1 VEC)
            raw.push_back(isa::encode(isa::LD, 0, {
                {"space", 0ULL}, {"ddr_offset", 0x310000ULL},
                {"sram_addr", 4096ULL}, {"sram_span", last_ld_bytes / 64ULL}, {"xfer_bytes", last_ld_bytes},
            }));
            // pc=5: compute on bank 1 before LOAD_LUT (overlaps with bank 0 LDs!)
            raw.push_back(example_cmd(isa::VEC, isa::OP_G_RELU, {
                {"src0_bank", 1ULL}, {"dst_bank", 1ULL},
                {"src0_sbase", 100ULL}, {"dst_sbase", 100ULL},
                {"src0_span", compute_in_h}, {"dst_span", compute_in_h},
                {"in_h", compute_in_h}, {"in_w", 4ULL}, {"out_h", compute_in_h}, {"out_w", 4ULL},
                {"c_blks", 1ULL},
            }));
            // pc=6: LOAD_LUT reading 0x3FF00 -> dist=4 -> fallback dep_ld=1 (points to pc=4, not pc=0)
            raw.push_back(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {{"lut_slot", 0ULL}, {"lut_wbase", 8184ULL}}));
            raw.push_back(isa::encode(isa::CTRL, 0, {}));
            auto sched = isa::schedule(raw);
            std::vector<isa::DecodedCmd> decs;
            for (const auto& w : sched) decs.push_back(isa::decode(w));
            (void)verify_scheduled_stream(decs);
            return simulate_stream_cycles(decs, 32);
        };
        // Case A: latest LD is tiny (64 B) while compute runs 1000 rows -> latest LD finished long before LOAD_LUT
        auto sim_done = build_overdist(64ULL, 1000ULL);
        ANF_CHECK_EQ(sim_done.lut_wait_fallback_count, 1u);
        ANF_CHECK_EQ(sim_done.lut_waits.size(), 1u);
        ANF_CHECK_EQ(sim_done.lut_waits[0].source_ld_pc, 0u);
        ANF_CHECK_EQ(sim_done.lut_waits[0].actual_dep_ld_pc, 4u);
        ANF_CHECK_EQ(sim_done.lut_waits[0].wait_cycles, 0u);

        // Case B: latest LD is huge (65536 B -> ~4128 cyc) while compute runs 1 row -> LOAD_LUT waits!
        auto sim_busy = build_overdist(65536ULL, 1ULL);
        ANF_CHECK_EQ(sim_busy.lut_wait_fallback_count, 1u);
        ANF_CHECK_EQ(sim_busy.lut_waits.size(), 1u);
        ANF_CHECK_EQ(sim_busy.lut_waits[0].source_ld_pc, 0u);
        ANF_CHECK_EQ(sim_busy.lut_waits[0].actual_dep_ld_pc, 4u);
        ANF_CHECK(sim_busy.lut_waits[0].wait_cycles > 1000u);
    }

    // Future predecessor rejection in schedule_with_preds
    {
        bool caught_future = false;
        try {
            isa::ScheduleInput a{example_cmd(isa::LD, 1, {}), 1, {2}};  // references id=2 not yet issued!
            isa::ScheduleInput b{example_cmd(isa::CONV, 0, {{"dst_bank", 1}}), 2, {}};
            (void)isa::schedule_with_preds({a, b});
        } catch (const CompilerError& e) {
            caught_future = (e.diagnostic().code == "ANF_E_SCHED_FUTURE_DEP");
        }
        ANF_CHECK(caught_future);
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_schedule_verifier_deps_and_negative_faults\n";
}

static void test_program_capacity_boundary() {
    auto nop = isa::decode(isa::encode(isa::CTRL, 2, {}));
    auto end_c = isa::decode(isa::encode(isa::CTRL, 0, {}));

    // Exactly 65,536 instructions (including END) -> PASS
    std::vector<isa::DecodedCmd> ok_stream(65535, nop);
    ok_stream.push_back(end_c);
    auto s = verify_scheduled_stream(ok_stream);
    ANF_CHECK_EQ(s.total_instructions, 65536u);

    // 65,537 instructions -> ANF_E_PROG_OVERFLOW
    std::vector<isa::DecodedCmd> over_stream(65536, nop);
    over_stream.push_back(end_c);
    bool caught = false;
    try {
        (void)verify_scheduled_stream(over_stream);
    } catch (const CompilerError& e) {
        caught = (e.diagnostic().code == "ANF_E_PROG_OVERFLOW");
    }
    ANF_CHECK(caught);
    std::cout << "[PASS] test_program_capacity_boundary\n";
}

// Helper: minimal ONNX protobuf serializer to synthesize a valid >8-LUT SiLU detection model for E2E M1 test
namespace pb_emit {

void write_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80ULL) {
        out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

void write_tag(std::vector<uint8_t>& out, uint32_t field, uint32_t wt) {
    write_varint(out, (static_cast<uint64_t>(field) << 3) | wt);
}

void write_bytes(std::vector<uint8_t>& out, uint32_t field, const void* ptr, size_t n) {
    write_tag(out, field, 2);
    write_varint(out, n);
    const auto* b = reinterpret_cast<const uint8_t*>(ptr);
    out.insert(out.end(), b, b + n);
}

void write_str(std::vector<uint8_t>& out, uint32_t field, const std::string& s) {
    write_bytes(out, field, s.data(), s.size());
}

void write_int(std::vector<uint8_t>& out, uint32_t field, int64_t v) {
    write_tag(out, field, 0);
    write_varint(out, static_cast<uint64_t>(v));
}

std::vector<uint8_t> make_value_info(const std::string& name, const std::vector<int64_t>& dims) {
    std::vector<uint8_t> shape;
    for (int64_t d : dims) {
        std::vector<uint8_t> dim;
        write_int(dim, 1, d);
        write_bytes(shape, 1, dim.data(), dim.size());
    }
    std::vector<uint8_t> ttype;
    write_int(ttype, 1, 1);  // FLOAT
    write_bytes(ttype, 2, shape.data(), shape.size());
    std::vector<uint8_t> tp;
    write_bytes(tp, 1, ttype.data(), ttype.size());
    std::vector<uint8_t> vi;
    write_str(vi, 1, name);
    write_bytes(vi, 2, tp.data(), tp.size());
    return vi;
}

std::vector<uint8_t> make_float_tensor(const std::string& name, const std::vector<int64_t>& dims,
                                       const std::vector<float>& vals) {
    std::vector<uint8_t> t;
    for (int64_t d : dims) write_int(t, 1, d);
    write_int(t, 2, 1);  // FLOAT
    write_str(t, 8, name);
    write_bytes(t, 9, vals.data(), vals.size() * sizeof(float));
    return t;
}

std::vector<uint8_t> make_attr_ints(const std::string& name, const std::vector<int64_t>& vs) {
    std::vector<uint8_t> a;
    write_str(a, 1, name);
    for (int64_t v : vs) write_int(a, 8, v);
    write_int(a, 20, 7);  // INTS
    return a;
}

std::vector<uint8_t> make_node(const std::string& op, const std::string& name,
                               const std::vector<std::string>& ins,
                               const std::vector<std::string>& outs,
                               const std::vector<std::vector<uint8_t>>& attrs = {}) {
    std::vector<uint8_t> n;
    for (const auto& s : ins) write_str(n, 1, s);
    for (const auto& s : outs) write_str(n, 2, s);
    write_str(n, 3, name);
    write_str(n, 4, op);
    for (const auto& a : attrs) write_bytes(n, 5, a.data(), a.size());
    return n;
}

}  // namespace pb_emit

static void test_e2e_detection_12_silu_layers() {
    // Synthesize a 12-layer Conv+SiLU (Sigmoid*x) + Concat + 2x 1x1 detection heads ONNX (>12 distinct LUTs!)
    // Exercises: Belady MIN >8 pages, FusedConcatHeads TwoPhase replay with mid-stream LUT reload,
    // schedule_verifier, VM bit-exactness, and analyzer consistency.
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_e2e_12silu";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "synth_12silu_det.onnx";
    auto bundle_dir = tmp_dir / "bundle";

    std::vector<uint8_t> graph;
    pb_emit::write_str(graph, 2, "synth_12silu_det");

    const int H = 8, W = 8, C = 16;
    auto vi_in = pb_emit::make_value_info("images", {1, C, H, W});
    pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

    std::string cur = "images";
    std::string branch_mid;
    for (int l = 0; l < 12; ++l) {
        std::string wn = "w_" + std::to_string(l);
        std::string bn = "b_" + std::to_string(l);
        std::vector<float> wv(static_cast<size_t>(C) * C, 0.0f);
        // Different weight magnitude per layer guarantees 12 distinct quantization scales -> 12 distinct SiLU LUTs!
        float amp = 0.08f + 0.04f * static_cast<float>(l);
        for (int o = 0; o < C; ++o) {
            for (int i = 0; i < C; ++i) {
                float s = ((o * 7 + i * 13 + l * 5) % 11 - 5) * 0.03f;
                wv[static_cast<size_t>(o) * C + i] = (o == i ? amp : 0.0f) + s;
            }
        }
        std::vector<float> bv(C, 0.05f * static_cast<float>(l - 5));
        auto wt = pb_emit::make_float_tensor(wn, {C, C, 1, 1}, wv);
        auto bt = pb_emit::make_float_tensor(bn, {C}, bv);
        pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
        pb_emit::write_bytes(graph, 5, bt.data(), bt.size());

        std::string c_out = "c_" + std::to_string(l);
        std::string s_out = "s_" + std::to_string(l);
        std::string m_out = "m_" + std::to_string(l);
        auto cn = pb_emit::make_node("Conv", "conv_" + std::to_string(l), {cur, wn, bn}, {c_out}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        });
        auto sn = pb_emit::make_node("Sigmoid", "sig_" + std::to_string(l), {c_out}, {s_out});
        auto mn = pb_emit::make_node("Mul", "silu_" + std::to_string(l), {c_out, s_out}, {m_out});
        pb_emit::write_bytes(graph, 1, cn.data(), cn.size());
        pb_emit::write_bytes(graph, 1, sn.data(), sn.size());
        pb_emit::write_bytes(graph, 1, mn.data(), mn.size());
        cur = m_out;
        if (l == 5) branch_mid = cur;
    }

    // Concat(branch_mid, cur) -> [1, 32, 8, 8] -> 2x 1x1 SiLU detection heads (triggers FusedConcatHeads TwoPhase!)
    auto cat_attr = [&]() {
        std::vector<uint8_t> a;
        pb_emit::write_str(a, 1, "axis");
        pb_emit::write_int(a, 3, 1);
        pb_emit::write_int(a, 20, 2);  // INT
        return a;
    }();
    auto cat_n = pb_emit::make_node("Concat", "cat_heads", {branch_mid, cur}, {"cat_out"}, {cat_attr});
    pb_emit::write_bytes(graph, 1, cat_n.data(), cat_n.size());

    for (int h = 0; h < 2; ++h) {
        std::string wn = "hw_" + std::to_string(h);
        std::string bn = "hb_" + std::to_string(h);
        std::vector<float> wv(static_cast<size_t>(C) * (2 * C));
        for (size_t k = 0; k < wv.size(); ++k) {
            wv[k] = static_cast<float>((static_cast<int>(k * 19 + h * 7) % 17) - 8) * 0.04f;
        }
        std::vector<float> bv(C, h == 0 ? 0.1f : -0.1f);
        auto wt = pb_emit::make_float_tensor(wn, {C, 2 * C, 1, 1}, wv);
        auto bt = pb_emit::make_float_tensor(bn, {C}, bv);
        pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
        pb_emit::write_bytes(graph, 5, bt.data(), bt.size());

        std::string hc = "hc_" + std::to_string(h);
        std::string hs = "hs_" + std::to_string(h);
        std::string ho = "head_" + std::to_string(h);
        auto cn = pb_emit::make_node("Conv", "head_conv_" + std::to_string(h), {"cat_out", wn, bn}, {hc}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        });
        auto sn = pb_emit::make_node("Sigmoid", "head_sig_" + std::to_string(h), {hc}, {hs});
        auto mn = pb_emit::make_node("Mul", "head_silu_" + std::to_string(h), {hc, hs}, {ho});
        pb_emit::write_bytes(graph, 1, cn.data(), cn.size());
        pb_emit::write_bytes(graph, 1, sn.data(), sn.size());
        pb_emit::write_bytes(graph, 1, mn.data(), mn.size());
        auto vio = pb_emit::make_value_info(ho, {1, C, H, W});
        pb_emit::write_bytes(graph, 12, vio.data(), vio.size());
    }

    std::vector<uint8_t> model_pb;
    pb_emit::write_int(model_pb, 1, 7);  // ir_version
    pb_emit::write_bytes(model_pb, 7, graph.data(), graph.size());
    std::vector<uint8_t> opset;
    pb_emit::write_int(opset, 2, 12);
    pb_emit::write_bytes(model_pb, 8, opset.data(), opset.size());

    {
        std::ofstream ofs(onnx_path.string(), std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(model_pb.data()), static_cast<std::streamsize>(model_pb.size()));
    }

    CompileOptions opts;
    opts.onnx_path = onnx_path.string();
    opts.out_dir = bundle_dir.string();
    opts.pipeline = "detection";
    opts.dual_bank = true;
    auto manifest = compile_detection(opts);

    ANF_CHECK(manifest.at("lut_unique").as_int() >= 12);
    ANF_CHECK_EQ(manifest.at("lut_pages").as_int(), 8);
    ANF_CHECK(manifest.at("lut_loads").as_int() >= 12);

    auto vm_res = verify_bundle_vm(bundle_dir.string());
    ANF_CHECK(vm_res.at("passed").as_bool());
    ANF_CHECK_EQ(vm_res.at("total_mismatches").as_int(), 0);

    auto ana = analyze_bundle(bundle_dir.string(), 250.0, 32);
    ANF_CHECK_EQ(ana.at("memory").at("lut_pages_used").as_int(), 8);
    ANF_CHECK_EQ(ana.at("memory").at("lut_unique").as_int(), manifest.at("lut_unique").as_int());

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_e2e_detection_12_silu_layers (lut_unique="
              << manifest.at("lut_unique").as_int()
              << ", lut_loads=" << manifest.at("lut_loads").as_int() << ")\n";
}

static void test_chunked_wgt_and_staging_hazards() {
    // 1. Verify WgtStagingLayout K=1 vs K=2 derivations
    WgtStagingLayout k1(1), k2(2);
    ANF_CHECK_EQ(k1.ping_usable(), 262144 - 256);
    ANF_CHECK_EQ(k1.slot_sram_abs(0), 0x0BFF00);
    ANF_CHECK_EQ(k1.slot_dma_rel(0), 0x03FF00);
    ANF_CHECK_EQ(k1.slot_lut_wbase(0), 8184);
    ANF_CHECK_EQ(k2.ping_usable(), 262144 - 512);
    ANF_CHECK_EQ(k2.slot_sram_abs(0), 0x0BFE00);
    ANF_CHECK_EQ(k2.slot_sram_abs(1), 0x0BFF00);
    ANF_CHECK_EQ(k2.slot_lut_wbase(0), 8176);
    ANF_CHECK_EQ(k2.slot_lut_wbase(1), 8184);

    // 2. Multi-OC chunked conv (max_oc_blks_override=1 forcing 3 chunks across PING/PONG) + LUT -> VM exact
    {
        auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_chunked_lut";
        std::filesystem::remove_all(tmp_dir);

        const int H = 2, W = 4, CI = 16, CO = 48;  // 3 OC blocks -> 3 separate chunks
        std::vector<int8_t> inp(static_cast<size_t>(H) * W * CI);
        for (size_t i = 0; i < inp.size(); ++i) inp[i] = static_cast<int8_t>((static_cast<int>(i * 7) % 31) - 15);
        std::vector<int8_t> w_oihw(static_cast<size_t>(CO) * CI);
        for (size_t i = 0; i < w_oihw.size(); ++i) w_oihw[i] = static_cast<int8_t>((static_cast<int>(i * 11) % 13) - 6);
        std::vector<int32_t> bias(CO, 0);
        std::vector<uint8_t> scales(CO, 128);
        for (int o = 0; o < CO; ++o) bias[o] = (o - 20) * 3;
        auto lut = make_distinct_lut(5);

        // Independent math reference
        std::vector<int8_t> ref(static_cast<size_t>(H) * W * CO, 0);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                for (int o = 0; o < CO; ++o) {
                    int64_t acc = bias[o];
                    for (int c = 0; c < CI; ++c) {
                        acc += static_cast<int64_t>(inp[(y * W + x) * CI + c]) * w_oihw[o * CI + c];
                    }
                    int64_t shifted = (acc * static_cast<int64_t>(scales[o]) + (1LL << 9)) >> 10;
                    int8_t q = static_cast<int8_t>(std::max<int64_t>(-128, std::min<int64_t>(127, shifted)));
                    ref[(y * W + x) * CO + o] = lut[static_cast<uint8_t>(q)];
                }
            }
        }

        ProgramBuilder pb(true, 1);
        uint64_t in_ddr = pb.alloc_act_ddr(inp.size());
        uint64_t out_ddr = pb.alloc_act_ddr(ref.size());
        pb.load_act(in_ddr, ACT_BANK0_BASE, H, W, CI);
        LutId lid = pb.register_lut(lut);
        pb.emit_conv_chunked(ACT_BANK0_BASE, H, W, CI, ACT_BANK1_BASE, H, W, CO,
                             w_oihw, nullptr, 1, 1, 1, 1, 0, 0,
                             1, 10, true, false, -1, 1, &bias, &scales, true, lid);
        pb.store_act(out_ddr, ACT_BANK1_BASE, H, W, CO);

        auto make_meta = [&](const std::string& nm, uint64_t off, int c, size_t sz) {
            JsonValue m = JsonValue::object();
            m.set("name", nm);
            JsonValue sh = JsonValue::array(); sh.push_back(1); sh.push_back(c); sh.push_back(H); sh.push_back(W);
            m.set("shape", sh);
            JsonValue ssh = JsonValue::array(); ssh.push_back(1); ssh.push_back(H); ssh.push_back(W); ssh.push_back(c);
            m.set("storage_shape", ssh);
            m.set("layout", "nhwc16"); m.set("dtype", "int8"); m.set("scale", 1.0);
            m.set("ddr_offset", off); m.set("size_bytes", sz);
            return m;
        };
        auto manifest = pb.save_bundle(tmp_dir.string(), make_meta("x", in_ddr, CI, inp.size()),
                                       make_meta("y", out_ddr, CO, ref.size()), inp, {1, H, W, CI}, ref);
        ANF_CHECK_EQ(manifest.at("lut_pages").as_int(), 1);
        ANF_CHECK_EQ(manifest.at("lut_loads").as_int(), 1);
        auto vm = verify_bundle_vm(tmp_dir.string());
        ANF_CHECK(vm.at("passed").as_bool());
        ANF_CHECK_EQ(vm.at("total_mismatches").as_int(), 0);
        std::filesystem::remove_all(tmp_dir);
    }

    // 3. Explicit negative fault injections into schedule_verifier for EVERY WGT/staging/slot hazard
    auto expect_err = [](const std::vector<isa::DecodedCmd>& st, const std::string& code,
                         const ScheduleVerifyOptions& opts = {}, const std::vector<LutId>& ids = {}) {
        bool ok = false;
        try {
            (void)verify_scheduled_stream(st, opts, ids);
        } catch (const CompilerError& e) {
            ok = (e.diagnostic().code == code);
        }
        ANF_CHECK(ok);
    };

    auto end_c = isa::decode(isa::encode(isa::CTRL, 0, {}));
    auto ld_stg = isa::decode(isa::encode(isa::LD, 0, {
        {"space", 1ULL}, {"wgt_half", 0ULL}, {"ddr_offset", 0x300000ULL},
        {"sram_addr", 0x3FF00ULL}, {"xfer_bytes", 256ULL},
    }));
    auto load_lut0 = isa::decode(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
        {"lut_slot", 0ULL}, {"lut_wbase", 8184ULL}, {"dep_ld", 1ULL},
    }));
    auto load_lut0_nodep = isa::decode(isa::encode(isa::VEC, isa::OP_G_LOAD_LUT, {
        {"lut_slot", 0ULL}, {"lut_wbase", 8184ULL},
    }));
    auto ld_wgt0 = isa::decode(isa::encode(isa::LD, 0, {
        {"space", 1ULL}, {"wgt_half", 0ULL}, {"ddr_offset", 0x300400ULL},
        {"sram_addr", 0ULL}, {"xfer_bytes", 512ULL},
    }));
    auto conv_nodep = isa::decode(example_cmd(isa::CONV, 0, {
        {"wgt_wbase", 0ULL}, {"op_flags", 0ULL}, {"dst_bank", 1ULL},
    }));
    auto conv_with_dep = isa::decode(example_cmd(isa::CONV, 0, {
        {"wgt_wbase", 0ULL}, {"op_flags", 0ULL}, {"dst_bank", 1ULL}, {"dep_ld", 1ULL},
    }));
    auto conv_lut_nodep = isa::decode(example_cmd(isa::CONV, 0, {
        {"wgt_wbase", 0ULL}, {"op_flags", isa::FLAG_ACT_LUT}, {"lut_slot", 0ULL}, {"dst_bank", 1ULL},
    }));
    auto conv_lut_dep = isa::decode(example_cmd(isa::CONV, 0, {
        {"wgt_wbase", 0ULL}, {"op_flags", isa::FLAG_ACT_LUT}, {"lut_slot", 0ULL},
        {"dst_bank", 1ULL}, {"dep_vec", 1ULL},
    }));

    // (a) ANF_E_DEP_LUT_RAW: LOAD_LUT without dep_ld on LD_WGT staging
    expect_err({ld_stg, load_lut0_nodep, end_c}, "ANF_E_DEP_LUT_RAW");
    // (b) ANF_E_DEP_STAGING_WAR: second LD_WGT overwrites staging without dep_vec on LOAD_LUT
    expect_err({ld_stg, load_lut0, ld_stg, end_c}, "ANF_E_DEP_STAGING_WAR");
    // (c) ANF_E_DEP_WGT_RAW: CONV reads WGT without dep_ld on LD_WGT
    expect_err({ld_wgt0, conv_nodep, end_c}, "ANF_E_DEP_WGT_RAW");
    // (d) ANF_E_DEP_WGT_WAR: second LD_WGT overwrites active WGT without dep_conv on CONV
    expect_err({ld_wgt0, conv_with_dep, ld_wgt0, end_c}, "ANF_E_DEP_WGT_WAR");
    // (e) ANF_E_DEP_SLOT_RAW: CONV+FLAG_ACT_LUT reads slot 0 without dep_vec on LOAD_LUT
    expect_err({ld_stg, load_lut0, conv_lut_nodep, end_c}, "ANF_E_DEP_SLOT_RAW");
    // (f) ANF_E_DEP_SLOT_WAR: second LOAD_LUT evicts slot 0 without dep_conv on CONV reader
    {
        auto ld_stg_ok = ld_stg;
        ld_stg_ok.set("dep_vec", 1ULL);
        auto load_lut_evict_nodep = load_lut0;  // has dep_ld=1, missing dep_conv=1!
        expect_err({ld_stg, load_lut0, conv_lut_dep, ld_stg_ok, load_lut_evict_nodep, end_c}, "ANF_E_DEP_SLOT_WAR");
    }
    // (g) ANF_E_LUT_UNINIT_SLOT: consumer reads slot 0 before any LOAD_LUT
    expect_err({conv_lut_nodep, end_c}, "ANF_E_LUT_UNINIT_SLOT");
    // (h) ANF_E_LUT_ID_MISMATCH: consumer expects LutId=2 while slot 0 holds LutId=1
    {
        ScheduleVerifyOptions opts;
        opts.verify_lut_ids = true;
        expect_err({ld_stg, load_lut0, conv_lut_dep, end_c}, "ANF_E_LUT_ID_MISMATCH",
                   opts, {kNoLut, 1, 2, kNoLut});
    }

    std::cout << "[PASS] test_chunked_wgt_and_staging_hazards\n";
}

static void test_fused_concat_heads_multistrip_replay() {
    // 1. Direct unit check of replay_delayed_heads: empty previous is valid, non-empty size mismatch throws ANF_E_REPLAY_MISMATCH
    {
        ProgramBuilder pb(true, 1);
        VirtualCommand dummy;
        dummy.id = 1;
        dummy.raw = isa::encode(isa::CTRL, 2, {});
        pb.replay_delayed_heads({{dummy}, {dummy}}, {});  // startup: previous empty -> OK
        bool caught = false;
        try {
            pb.replay_delayed_heads({{dummy}, {dummy}}, {DelayedStoreArgs{}});  // 2 heads vs 1 prev store -> throw!
        } catch (const CompilerError& e) {
            caught = (e.diagnostic().code == "ANF_E_REPLAY_MISMATCH");
        }
        ANF_CHECK(caught);
    }

    // 2. End-to-end FusedConcatHeads TwoPhase with 9 distinct SiLU heads (>8 physical pages!) across 1, 2, and 3 strips!
    // W=256 (64 groups), C_branch=16 -> C_tot=32, 9 heads x 16ch => sum_h_sram = 36864 B => step = 524288 / 73728 = 7 rows.
    // H=4 -> 1 strip; H=10 -> 2 strips; H=18 -> 3 strips (forces mid-strip Belady eviction across all strips!).
    for (int H : {4, 10, 18}) {
        auto tmp_dir = std::filesystem::temp_directory_path() / ("anf_test_fch_h" + std::to_string(H));
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);
        auto onnx_path = tmp_dir / "fch.onnx";
        auto bundle_dir = tmp_dir / "bundle";

        const int W = 256, C = 16;
        std::vector<uint8_t> graph;
        pb_emit::write_str(graph, 2, "fch_multistrip");
        auto vi_in = pb_emit::make_value_info("images", {1, C, H, W});
        pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

        // Two branches from images with different weight amplitudes so scales differ -> exercises pending rescale+concat
        for (int b = 0; b < 2; ++b) {
            std::string wn = "bw_" + std::to_string(b);
            std::string bn = "bb_" + std::to_string(b);
            std::vector<float> wv(static_cast<size_t>(C) * C, 0.0f);
            float amp = (b == 0) ? 0.15f : 0.45f;
            for (int o = 0; o < C; ++o) {
                for (int i = 0; i < C; ++i) {
                    wv[static_cast<size_t>(o) * C + i] = (o == i ? amp : 0.0f) + ((o * 5 + i * 3 + b) % 7 - 3) * 0.02f;
                }
            }
            std::vector<float> bv(C, b == 0 ? 0.05f : -0.05f);
            auto wt = pb_emit::make_float_tensor(wn, {C, C, 1, 1}, wv);
            auto bt = pb_emit::make_float_tensor(bn, {C}, bv);
            pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
            pb_emit::write_bytes(graph, 5, bt.data(), bt.size());
            std::string co = "b_" + std::to_string(b);
            auto cn = pb_emit::make_node("Conv", "bconv_" + std::to_string(b), {"images", wn, bn}, {co}, {
                pb_emit::make_attr_ints("kernel_shape", {1, 1}),
                pb_emit::make_attr_ints("strides", {1, 1}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            pb_emit::write_bytes(graph, 1, cn.data(), cn.size());
        }

        auto cat_attr = [&]() {
            std::vector<uint8_t> a;
            pb_emit::write_str(a, 1, "axis");
            pb_emit::write_int(a, 3, 1);
            pb_emit::write_int(a, 20, 2);
            return a;
        }();
        auto cat_n = pb_emit::make_node("Concat", "cat0", {"b_0", "b_1"}, {"cat_out"}, {cat_attr});
        pb_emit::write_bytes(graph, 1, cat_n.data(), cat_n.size());

        // 9 distinct 1x1 SiLU detection heads (>8 physical pages!)
        for (int hd = 0; hd < 9; ++hd) {
            std::string wn = "hw_" + std::to_string(hd);
            std::string bn = "hb_" + std::to_string(hd);
            std::vector<float> wv(static_cast<size_t>(C) * (2 * C));
            float amp = 0.05f + 0.06f * static_cast<float>(hd);
            for (size_t k = 0; k < wv.size(); ++k) {
                wv[k] = amp * (static_cast<float>((static_cast<int>(k * 13 + hd * 17) % 15) - 7) / 7.0f);
            }
            std::vector<float> bv(C, 0.04f * static_cast<float>(hd - 4));
            auto wt = pb_emit::make_float_tensor(wn, {C, 2 * C, 1, 1}, wv);
            auto bt = pb_emit::make_float_tensor(bn, {C}, bv);
            pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
            pb_emit::write_bytes(graph, 5, bt.data(), bt.size());

            std::string hc = "hc_" + std::to_string(hd);
            std::string hs = "hs_" + std::to_string(hd);
            std::string ho = "head_" + std::to_string(hd);
            auto cn = pb_emit::make_node("Conv", "hconv_" + std::to_string(hd), {"cat_out", wn, bn}, {hc}, {
                pb_emit::make_attr_ints("kernel_shape", {1, 1}),
                pb_emit::make_attr_ints("strides", {1, 1}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            auto sn = pb_emit::make_node("Sigmoid", "hsig_" + std::to_string(hd), {hc}, {hs});
            auto mn = pb_emit::make_node("Mul", "hsilu_" + std::to_string(hd), {hc, hs}, {ho});
            pb_emit::write_bytes(graph, 1, cn.data(), cn.size());
            pb_emit::write_bytes(graph, 1, sn.data(), sn.size());
            pb_emit::write_bytes(graph, 1, mn.data(), mn.size());
            auto vio = pb_emit::make_value_info(ho, {1, C, H, W});
            pb_emit::write_bytes(graph, 12, vio.data(), vio.size());
        }

        std::vector<uint8_t> model_pb;
        pb_emit::write_int(model_pb, 1, 7);
        pb_emit::write_bytes(model_pb, 7, graph.data(), graph.size());
        std::vector<uint8_t> opset;
        pb_emit::write_int(opset, 2, 12);
        pb_emit::write_bytes(model_pb, 8, opset.data(), opset.size());
        {
            std::ofstream ofs(onnx_path.string(), std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(model_pb.data()), static_cast<std::streamsize>(model_pb.size()));
        }

        CompileOptions opts;
        opts.onnx_path = onnx_path.string();
        opts.out_dir = bundle_dir.string();
        opts.pipeline = "detection";
        opts.dual_bank = true;
        auto manifest = compile_detection(opts);

        ANF_CHECK(manifest.at("lut_unique").as_int() >= 9);
        ANF_CHECK_EQ(manifest.at("lut_pages").as_int(), 8);

        auto vm = verify_bundle_vm(bundle_dir.string());
        ANF_CHECK(vm.at("passed").as_bool());
        ANF_CHECK_EQ(vm.at("total_mismatches").as_int(), 0);

        // Verify each head's full output DDR range is written exactly once (total ST bytes == expected output bytes)
        std::vector<uint8_t> prog;
        {
            std::ifstream pifs((bundle_dir / "program.bin").string(), std::ios::binary | std::ios::ate);
            auto psz = static_cast<size_t>(pifs.tellg());
            pifs.seekg(0);
            prog.resize(psz);
            pifs.read(reinterpret_cast<char*>(prog.data()), static_cast<std::streamsize>(psz));
        }
        auto decs = isa::validate_stream(prog, static_cast<uint64_t>(manifest.at("ddr_image_size").as_int()), DDR_PROG_BASE);
        for (const auto& out_j : manifest.at("outputs").as_array()) {
            uint64_t out_lo = static_cast<uint64_t>(out_j.at("ddr_offset").as_int());
            uint64_t out_sz = static_cast<uint64_t>(out_j.at("size_bytes").as_int());
            uint64_t out_hi = out_lo + out_sz;
            uint64_t written = 0;
            for (const auto& d : decs) {
                if (d.q_class() == isa::ST && d.get("xfer_bytes") > 0) {
                    auto [lo, hi] = isa::envelope(d);
                    if (lo >= out_lo && hi <= out_hi) written += isa::dma_size(d);
                }
            }
            ANF_CHECK_EQ(written, out_sz);
        }

        std::filesystem::remove_all(tmp_dir);
    }
    std::cout << "[PASS] test_fused_concat_heads_multistrip_replay (H=4/10/18 -> 1/2/3 strips, 9 SiLU heads)\n";
}

static void test_m2_unary_fusion_and_convt_blocks() {
    // 1. Exhaustive 256-entry check for compose_unary_lut across SiLU, ReLU, Sigmoid, LeakyRelu, HardSwish, none
    const std::vector<std::pair<std::string, double>> acts = {
        {"SiLU", 0.0}, {"Sigmoid", 0.0}, {"LeakyRelu", 0.1}, {"HardSwish", 0.0}
    };
    for (const auto& [kind, alpha] : acts) {
        double in_s = 0.045;
        double act_out_s = (kind == "Sigmoid") ? (1.0 / 127.0) : in_s;
        double tgt_s = act_out_s * 1.73;
        auto a_tbl = activation_table(kind, in_s, act_out_s, alpha);
        auto r_tbl = rescale_table(act_out_s, tgt_s);
        auto fused = compose_unary_lut(a_tbl, r_tbl);
        for (int u = 0; u < 256; ++u) {
            int8_t expected = r_tbl[static_cast<uint8_t>(a_tbl[static_cast<size_t>(u)])];
            ANF_CHECK_EQ(fused[static_cast<size_t>(u)], expected);
        }
        // Tail padding channel check: input 0 -> A[0] -> R[A[0]] == fused[0]
        ANF_CHECK_EQ(fused[0], r_tbl[static_cast<uint8_t>(a_tbl[0])]);
    }
    // ReLU + rescale: hardware executes FLAG_RELU before FLAG_ACT_LUT
    {
        auto r_tbl = rescale_table(0.03, 0.08);
        auto fused = compose_unary_lut(identity_lut(), r_tbl);
        for (int qi = -128; qi <= 127; ++qi) {
            int8_t after_relu = (qi < 0) ? int8_t(0) : static_cast<int8_t>(qi);
            int8_t hw = fused[static_cast<uint8_t>(after_relu)];
            int8_t ref = r_tbl[static_cast<uint8_t>(after_relu)];
            ANF_CHECK_EQ(hw, ref);
        }
    }
    ANF_CHECK(is_identity_lut(identity_lut()));
    ANF_CHECK(is_identity_lut(rescale_table(0.05, 0.05)));

    // 2. Planner unit checks: ConvT block=1/2/4, rejection on graph output, shared edge, non-16-aligned ConvT
    {
        std::vector<QuantNodeDesc> nodes;
        // op 0: Conv (block=1) -> single consumer Concat (eligible)
        QuantNodeDesc c0; c0.idx = 0; c0.kind = "Conv"; c0.out_name = "c0"; c0.inputs = {"x"};
        c0.h = 8; c0.w = 8; c0.c = 16; c0.conv_block = 1; c0.orig_scale = 0.02;
        nodes.push_back(c0);
        // op 1: ConvTranspose (block=2, c=16) -> single consumer Concat (eligible)
        QuantNodeDesc ct2; ct2.idx = 1; ct2.kind = "Conv"; ct2.out_name = "ct2"; ct2.inputs = {"x"};
        ct2.h = 8; ct2.w = 8; ct2.c = 16; ct2.conv_block = 2; ct2.conv_relu = true; ct2.orig_scale = 0.03;
        nodes.push_back(ct2);
        // op 2: ConvTranspose (block=4, c=16) -> single consumer Concat (eligible)
        QuantNodeDesc ct4; ct4.idx = 2; ct4.kind = "Conv"; ct4.out_name = "ct4"; ct4.inputs = {"x"};
        ct4.h = 8; ct4.w = 8; ct4.c = 16; ct4.conv_block = 4; ct4.conv_relu = true; ct4.orig_scale = 0.04;
        nodes.push_back(ct4);
        // op 3: Shared Conv -> consumed by BOTH Concat and graph output (MUST NOT be fused!)
        QuantNodeDesc c_shared; c_shared.idx = 3; c_shared.kind = "Conv"; c_shared.out_name = "c_shared"; c_shared.inputs = {"x"};
        c_shared.h = 8; c_shared.w = 8; c_shared.c = 16; c_shared.conv_block = 1; c_shared.orig_scale = 0.015;
        nodes.push_back(c_shared);
        // op 4: Non-16-aligned ConvT block=2 -> rejected
        QuantNodeDesc ct_bad; ct_bad.idx = 4; ct_bad.kind = "Conv"; ct_bad.out_name = "ct_bad"; ct_bad.inputs = {"x"};
        ct_bad.h = 8; ct_bad.w = 8; ct_bad.c = 10; ct_bad.conv_block = 2; ct_bad.orig_scale = 0.025;
        nodes.push_back(ct_bad);
        // op 5: Concat with target scale 0.08
        QuantNodeDesc cat; cat.idx = 5; cat.kind = "Concat"; cat.out_name = "cat";
        cat.inputs = {"c0", "ct2", "ct4", "c_shared", "ct_bad"};
        cat.h = 8; cat.w = 8; cat.c = 74; cat.orig_scale = 0.08;
        nodes.push_back(cat);

        auto plan = plan_quant_fusion(nodes, {{"x", 0.01}}, {{"x", 0}}, {"cat", "c_shared"}, true);
        ANF_CHECK(plan.conv_overrides.count(0) == 1);
        ANF_CHECK(plan.conv_overrides.count(1) == 1);
        ANF_CHECK(plan.conv_overrides.count(2) == 1);
        ANF_CHECK(plan.conv_overrides.count(3) == 0);  // graph output rejected!
        ANF_CHECK(plan.conv_overrides.count(4) == 0);  // non-16-aligned block>1 rejected!
        ANF_CHECK_EQ(plan.conv_edges_fused, 1u);
        ANF_CHECK_EQ(plan.convt_edges_fused, 2u);
        ANF_CHECK(plan.rescale_words_removed > 0u);
    }

    // 3. E2E ONNX B1 vs B2 test with Conv(SiLU), Conv(ReLU), ConvTranspose(block=2), ConvTranspose(block=4) -> Concat
    {
        auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_m2_convt_e2e";
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);
        auto onnx_path = tmp_dir / "convt_fuse.onnx";
        auto b1_dir = tmp_dir / "b1";
        auto b2_dir = tmp_dir / "b2";

        const int H = 8, W = 8, C = 16;
        std::vector<uint8_t> graph;
        pb_emit::write_str(graph, 2, "convt_fuse");
        auto vi_in = pb_emit::make_value_info("images", {1, C, H, W});
        pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

        // Branch 0: Conv 1x1 s=1 + SiLU (8x8x16)
        {
            std::vector<float> wv(static_cast<size_t>(C) * C);
            for (size_t k = 0; k < wv.size(); ++k) wv[k] = static_cast<float>((static_cast<int>(k * 7) % 11) - 5) * 0.05f;
            std::vector<float> bv(C, 0.1f);
            auto wt = pb_emit::make_float_tensor("w0", {C, C, 1, 1}, wv);
            auto bt = pb_emit::make_float_tensor("b0", {C}, bv);
            pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
            pb_emit::write_bytes(graph, 5, bt.data(), bt.size());
            auto c = pb_emit::make_node("Conv", "c0", {"images", "w0", "b0"}, {"c0_out"}, {
                pb_emit::make_attr_ints("kernel_shape", {1, 1}), pb_emit::make_attr_ints("strides", {1, 1}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            auto s = pb_emit::make_node("Sigmoid", "s0", {"c0_out"}, {"s0_out"});
            auto m = pb_emit::make_node("Mul", "m0", {"c0_out", "s0_out"}, {"br0"});
            pb_emit::write_bytes(graph, 1, c.data(), c.size());
            pb_emit::write_bytes(graph, 1, s.data(), s.size());
            pb_emit::write_bytes(graph, 1, m.data(), m.size());
        }
        // Branch 1: Downsample s=2 -> ConvTranspose k=2,s=2 (block=2) + ReLU (8x8x16)
        {
            std::vector<float> wd(static_cast<size_t>(C) * C);
            for (size_t k = 0; k < wd.size(); ++k) wd[k] = static_cast<float>((static_cast<int>(k * 13) % 13) - 6) * 0.04f;
            std::vector<float> bd(C, 0.02f);
            auto wt = pb_emit::make_float_tensor("wd1", {C, C, 1, 1}, wd);
            auto bt = pb_emit::make_float_tensor("bd1", {C}, bd);
            pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
            pb_emit::write_bytes(graph, 5, bt.data(), bt.size());
            auto c = pb_emit::make_node("Conv", "cd1", {"images", "wd1", "bd1"}, {"cd1_out"}, {
                pb_emit::make_attr_ints("kernel_shape", {1, 1}), pb_emit::make_attr_ints("strides", {2, 2}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            pb_emit::write_bytes(graph, 1, c.data(), c.size());

            // ConvTranspose weight layout is IOHW [CI, CO, 2, 2]
            std::vector<float> wct(static_cast<size_t>(C) * C * 4);
            for (size_t k = 0; k < wct.size(); ++k) wct[k] = static_cast<float>((static_cast<int>(k * 5) % 9) - 4) * 0.03f;
            std::vector<float> bct(C, 0.05f);
            auto wtt = pb_emit::make_float_tensor("wct1", {C, C, 2, 2}, wct);
            auto btt = pb_emit::make_float_tensor("bct1", {C}, bct);
            pb_emit::write_bytes(graph, 5, wtt.data(), wtt.size());
            pb_emit::write_bytes(graph, 5, btt.data(), btt.size());
            auto ct = pb_emit::make_node("ConvTranspose", "ct1", {"cd1_out", "wct1", "bct1"}, {"ct1_raw"}, {
                pb_emit::make_attr_ints("kernel_shape", {2, 2}), pb_emit::make_attr_ints("strides", {2, 2}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            auto rl = pb_emit::make_node("Relu", "rl1", {"ct1_raw"}, {"br1"});
            pb_emit::write_bytes(graph, 1, ct.data(), ct.size());
            pb_emit::write_bytes(graph, 1, rl.data(), rl.size());
        }
        // Branch 2: Downsample s=4 -> ConvTranspose k=4,s=4 (block=4) + ReLU (large scale so br0/br1 rescale!)
        {
            std::vector<float> wd(static_cast<size_t>(C) * C);
            for (size_t k = 0; k < wd.size(); ++k) wd[k] = static_cast<float>((static_cast<int>(k * 17) % 11) - 5) * 0.25f;
            std::vector<float> bd(C, 0.2f);
            auto wt = pb_emit::make_float_tensor("wd2", {C, C, 1, 1}, wd);
            auto bt = pb_emit::make_float_tensor("bd2", {C}, bd);
            pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
            pb_emit::write_bytes(graph, 5, bt.data(), bt.size());
            auto c = pb_emit::make_node("Conv", "cd2", {"images", "wd2", "bd2"}, {"cd2_out"}, {
                pb_emit::make_attr_ints("kernel_shape", {1, 1}), pb_emit::make_attr_ints("strides", {4, 4}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            pb_emit::write_bytes(graph, 1, c.data(), c.size());

            std::vector<float> wct(static_cast<size_t>(C) * C * 16);
            for (size_t k = 0; k < wct.size(); ++k) wct[k] = static_cast<float>((static_cast<int>(k * 3) % 9) - 4) * 0.12f;
            std::vector<float> bct(C, 0.1f);
            auto wtt = pb_emit::make_float_tensor("wct2", {C, C, 4, 4}, wct);
            auto btt = pb_emit::make_float_tensor("bct2", {C}, bct);
            pb_emit::write_bytes(graph, 5, wtt.data(), wtt.size());
            pb_emit::write_bytes(graph, 5, btt.data(), btt.size());
            auto ct = pb_emit::make_node("ConvTranspose", "ct2", {"cd2_out", "wct2", "bct2"}, {"ct2_raw"}, {
                pb_emit::make_attr_ints("kernel_shape", {4, 4}), pb_emit::make_attr_ints("strides", {4, 4}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            auto rl = pb_emit::make_node("Relu", "rl2", {"ct2_raw"}, {"br2"});
            pb_emit::write_bytes(graph, 1, ct.data(), ct.size());
            pb_emit::write_bytes(graph, 1, rl.data(), rl.size());
        }

        auto cat_attr = [&]() {
            std::vector<uint8_t> a;
            pb_emit::write_str(a, 1, "axis"); pb_emit::write_int(a, 3, 1); pb_emit::write_int(a, 20, 2);
            return a;
        }();
        auto cat = pb_emit::make_node("Concat", "cat_all", {"br0", "br1", "br2"}, {"out"}, {cat_attr});
        pb_emit::write_bytes(graph, 1, cat.data(), cat.size());
        auto vio = pb_emit::make_value_info("out", {1, 3 * C, H, W});
        pb_emit::write_bytes(graph, 12, vio.data(), vio.size());

        std::vector<uint8_t> model_pb;
        pb_emit::write_int(model_pb, 1, 7);
        pb_emit::write_bytes(model_pb, 7, graph.data(), graph.size());
        std::vector<uint8_t> opset; pb_emit::write_int(opset, 2, 12);
        pb_emit::write_bytes(model_pb, 8, opset.data(), opset.size());
        {
            std::ofstream ofs(onnx_path.string(), std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(model_pb.data()), static_cast<std::streamsize>(model_pb.size()));
        }

        CompileOptions o1; o1.onnx_path = onnx_path.string(); o1.out_dir = b1_dir.string();
        o1.pipeline = "detection"; o1.opt_quant_fusion = false;
        (void)compile_detection(o1);
        auto vm1 = verify_bundle_vm(b1_dir.string());
        ANF_CHECK(vm1.at("passed").as_bool());

        CompileOptions o2 = o1; o2.out_dir = b2_dir.string(); o2.opt_quant_fusion = true;
        (void)compile_detection(o2);
        auto vm2 = verify_bundle_vm(b2_dir.string());
        ANF_CHECK(vm2.at("passed").as_bool());
        ANF_CHECK_EQ(vm2.at("total_mismatches").as_int(), 0);

        auto a1 = analyze_bundle(b1_dir.string(), 250.0, 32);
        auto a2 = analyze_bundle(b2_dir.string(), 250.0, 32);
        ANF_CHECK(a2.at("schedule_report").at("rescale_words_removed").as_int() > 0);
        // Standalone ACT_LUT should drop to 0 in B2 because all non-max branches fused into Conv/ConvT!
        auto& ops2 = a2.at("compute").at("op_counts");
        ANF_CHECK(!ops2.contains("ACT_LUT") || ops2.at("ACT_LUT").as_int() == 0);

        // Byte-exact golden parity between B1 and B2
        std::ifstream g1((b1_dir / "golden.bin").string(), std::ios::binary);
        std::ifstream g2((b2_dir / "golden.bin").string(), std::ios::binary);
        std::vector<char> v1((std::istreambuf_iterator<char>(g1)), std::istreambuf_iterator<char>());
        std::vector<char> v2((std::istreambuf_iterator<char>(g2)), std::istreambuf_iterator<char>());
        g1.close(); g2.close();
        ANF_CHECK(v1 == v2);

        std::filesystem::remove_all(tmp_dir);
    }
    std::cout << "[PASS] test_m2_unary_fusion_and_convt_blocks\n";
}

static void test_m2_add_dual_scale_exhaustive_65536() {
    // 1. Fixed counterexample from Section 3.3:
    //    A = B = 100, scale_a = scale_b = compute_scale = 1.0, output_scale = 2.0
    //    Correct: 200 -> sat 127 -> round_even(127/2) = 64
    //    Broken (divide inputs before add): 50 + 50 = 100
    {
        AddScaleSpec spec;
        spec.orig_scale_a = 1.0; spec.orig_scale_b = 1.0;
        spec.emitted_scale_a = 1.0; spec.emitted_scale_b = 1.0;
        spec.compute_scale = 1.0; spec.output_scale = 2.0;
        spec.use_post_lut = true;
        spec.post_lut = rescale_table(1.0, 2.0);

        ANF_CHECK_EQ(eval_add_dual_scale_ref(100, 100, 1.0, 1.0, 1.0, 2.0), int8_t(64));
        ANF_CHECK_EQ(eval_add_dual_scale_hw(100, 100, spec), int8_t(64));
        ANF_CHECK_EQ(eval_add_broken_input_rescale(100, 100, 1.0, 1.0, 2.0), int8_t(100));

        // Exhaustive 65,536-pair sweep: 0 mismatches for dual-scale, exact 34,501 mismatches for broken path!
        size_t hw_diff = 0, broken_diff = 0;
        for (int a = -128; a <= 127; ++a) {
            for (int b = -128; b <= 127; ++b) {
                int8_t ref = eval_add_dual_scale_ref(static_cast<int8_t>(a), static_cast<int8_t>(b),
                                                     1.0, 1.0, 1.0, 2.0);
                int8_t hw = eval_add_dual_scale_hw(static_cast<int8_t>(a), static_cast<int8_t>(b), spec);
                int8_t brk = eval_add_broken_input_rescale(static_cast<int8_t>(a), static_cast<int8_t>(b),
                                                           1.0, 1.0, 2.0);
                if (hw != ref) ++hw_diff;
                if (brk != ref) ++broken_diff;
            }
        }
        ANF_CHECK_EQ(hw_diff, 0u);
        ANF_CHECK_EQ(broken_diff, 34501u);
    }

    // 2. Exhaustive 65,536-pair checks across asymmetric scales, ReLU, upstream pre-aligned input, non-zero pad
    struct AddCase { double sa, sb, out_s; bool relu; bool align_a_up; };
    const std::vector<AddCase> cases = {
        {0.03, 0.07, 0.19, false, false},
        {0.03, 0.07, 0.19, false, true},   // input A already aligned upstream to compute_scale=0.07!
        {1.0,  0.5,  2.0,  false, false},  // tie-to-even + saturation
        {0.08, 0.04, 0.12, true,  false},  // with ReLU before post_lut
        {0.05, 0.05, 0.05, false, false},  // identity output scale
    };
    for (const auto& tc : cases) {
        double comp_s = std::max(tc.sa, tc.sb);
        AddScaleSpec spec;
        spec.orig_scale_a = tc.sa; spec.orig_scale_b = tc.sb;
        spec.compute_scale = comp_s; spec.output_scale = tc.out_s;
        spec.emitted_scale_a = tc.align_a_up ? comp_s : tc.sa;
        spec.emitted_scale_b = tc.sb;
        spec.in0_aligned_upstream = tc.align_a_up || (tc.sa == comp_s);
        spec.in1_aligned_upstream = (tc.sb == comp_s);
        spec.has_relu = tc.relu;
        spec.post_lut = rescale_table(comp_s, tc.out_s);
        spec.use_post_lut = !is_identity_lut(spec.post_lut);

        auto up_a_tbl = rescale_table(tc.sa, comp_s);
        for (int a = -128; a <= 127; ++a) {
            int8_t a_in = tc.align_a_up ? up_a_tbl[static_cast<uint8_t>(a)] : static_cast<int8_t>(a);
            for (int b = -128; b <= 127; ++b) {
                int8_t ref = eval_add_dual_scale_ref(static_cast<int8_t>(a), static_cast<int8_t>(b),
                                                     tc.sa, tc.sb, comp_s, tc.out_s, tc.relu);
                int8_t hw = eval_add_dual_scale_hw(a_in, static_cast<int8_t>(b), spec);
                ANF_CHECK_EQ(hw, ref);
            }
        }
    }

    // 3. E2E ONNX B1 vs B2 test: Conv(SiLU) + Conv(ReLU) -> Add -> Concat (with large 3rd branch forcing Add post_lut!)
    {
        auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_m2_add_e2e";
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);
        auto onnx_path = tmp_dir / "add_dual.onnx";
        auto b1_dir = tmp_dir / "b1";
        auto b2_dir = tmp_dir / "b2";

        const int H = 8, W = 8, C = 16;
        std::vector<uint8_t> graph;
        pb_emit::write_str(graph, 2, "add_dual");
        auto vi_in = pb_emit::make_value_info("images", {1, C, H, W});
        pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

        auto add_conv = [&](const std::string& pfx, const std::string& in_n, const std::string& out_n,
                            float amp, bool silu) {
            std::vector<float> wv(static_cast<size_t>(C) * C);
            for (size_t k = 0; k < wv.size(); ++k) {
                wv[k] = static_cast<float>((static_cast<int>(k * 11 + pfx[0]) % 13) - 6) * amp;
            }
            std::vector<float> bv(C, amp * 2.0f);
            auto wt = pb_emit::make_float_tensor(pfx + "_w", {C, C, 1, 1}, wv);
            auto bt = pb_emit::make_float_tensor(pfx + "_b", {C}, bv);
            pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
            pb_emit::write_bytes(graph, 5, bt.data(), bt.size());
            std::string raw_o = silu ? (pfx + "_c") : out_n;
            auto cn = pb_emit::make_node("Conv", pfx + "_conv", {in_n, pfx + "_w", pfx + "_b"}, {raw_o}, {
                pb_emit::make_attr_ints("kernel_shape", {1, 1}), pb_emit::make_attr_ints("strides", {1, 1}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            pb_emit::write_bytes(graph, 1, cn.data(), cn.size());
            if (silu) {
                auto sn = pb_emit::make_node("Sigmoid", pfx + "_sig", {raw_o}, {pfx + "_s"});
                auto mn = pb_emit::make_node("Mul", pfx + "_mul", {raw_o, pfx + "_s"}, {out_n});
                pb_emit::write_bytes(graph, 1, sn.data(), sn.size());
                pb_emit::write_bytes(graph, 1, mn.data(), mn.size());
            }
        };

        // Branch A (small amp 0.03, SiLU) + Branch B (medium amp 0.08, no act) -> Add (compute_scale ~ B)
        // Branch C (huge amp 0.40, SiLU) -> Concat(Add, Branch C) forces Add post_lut (compute_scale -> C.scale)!
        add_conv("a", "images", "ta", 0.03f, true);
        add_conv("b", "images", "tb", 0.08f, false);
        auto add_n = pb_emit::make_node("Add", "add0", {"ta", "tb"}, {"t_add"});
        pb_emit::write_bytes(graph, 1, add_n.data(), add_n.size());
        add_conv("c", "images", "tc", 0.40f, true);

        auto cat_attr = [&]() {
            std::vector<uint8_t> a;
            pb_emit::write_str(a, 1, "axis"); pb_emit::write_int(a, 3, 1); pb_emit::write_int(a, 20, 2);
            return a;
        }();
        auto cat = pb_emit::make_node("Concat", "cat0", {"t_add", "tc"}, {"out"}, {cat_attr});
        pb_emit::write_bytes(graph, 1, cat.data(), cat.size());
        auto vio = pb_emit::make_value_info("out", {1, 2 * C, H, W});
        pb_emit::write_bytes(graph, 12, vio.data(), vio.size());

        std::vector<uint8_t> model_pb;
        pb_emit::write_int(model_pb, 1, 7);
        pb_emit::write_bytes(model_pb, 7, graph.data(), graph.size());
        std::vector<uint8_t> opset; pb_emit::write_int(opset, 2, 12);
        pb_emit::write_bytes(model_pb, 8, opset.data(), opset.size());
        {
            std::ofstream ofs(onnx_path.string(), std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(model_pb.data()), static_cast<std::streamsize>(model_pb.size()));
        }

        CompileOptions o1; o1.onnx_path = onnx_path.string(); o1.out_dir = b1_dir.string();
        o1.pipeline = "detection"; o1.opt_quant_fusion = false;
        (void)compile_detection(o1);
        ANF_CHECK(verify_bundle_vm(b1_dir.string()).at("passed").as_bool());

        CompileOptions o2 = o1; o2.out_dir = b2_dir.string(); o2.opt_quant_fusion = true;
        auto man2 = compile_detection(o2);
        auto vm2 = verify_bundle_vm(b2_dir.string());
        ANF_CHECK(vm2.at("passed").as_bool());
        ANF_CHECK_EQ(vm2.at("total_mismatches").as_int(), 0);

        auto a2 = analyze_bundle(b2_dir.string(), 250.0, 32);
        const auto& sr2 = a2.at("schedule_report");
        ANF_CHECK_EQ(sr2.at("add_scales").as_array().size(), 1u);
        const auto& add_j = sr2.at("add_scales").as_array()[0];
        ANF_CHECK(add_j.at("in0_aligned_upstream").as_bool());
        ANF_CHECK(add_j.at("in1_aligned_upstream").as_bool());
        ANF_CHECK(add_j.at("use_post_lut").as_bool());
        ANF_CHECK(add_j.at("compute_scale").as_double() < add_j.at("output_scale").as_double());
        ANF_CHECK(sr2.at("quant_fusion").at("add_post_edges_fused").as_int() == 1);
        ANF_CHECK(sr2.at("quant_fusion").at("conv_edges_fused").as_int() == 1);
        // Zero standalone ACT_LUT left in B2!
        ANF_CHECK(!a2.at("compute").at("op_counts").contains("ACT_LUT"));

        // Verify program.bin actually uses OP_G_EW_ADD with FLAG_ACT_LUT!
        std::vector<uint8_t> prog;
        {
            std::ifstream pifs((b2_dir / "program.bin").string(), std::ios::binary | std::ios::ate);
            prog.resize(static_cast<size_t>(pifs.tellg()));
            pifs.seekg(0);
            pifs.read(reinterpret_cast<char*>(prog.data()), static_cast<std::streamsize>(prog.size()));
        }
        auto decs = isa::validate_stream(prog, static_cast<uint64_t>(man2.at("ddr_image_size").as_int()), DDR_PROG_BASE);
        bool saw_ew_add_lut = false;
        for (const auto& d : decs) {
            if (d.q_class() == isa::VEC && d.sub_op() == isa::OP_G_EW_ADD &&
                ((d.get("op_flags") & isa::FLAG_ACT_LUT) != 0)) {
                saw_ew_add_lut = true;
            }
        }
        ANF_CHECK(saw_ew_add_lut);

        // Byte-exact golden parity between B1 and B2
        std::ifstream g1((b1_dir / "golden.bin").string(), std::ios::binary);
        std::ifstream g2((b2_dir / "golden.bin").string(), std::ios::binary);
        std::vector<char> v1((std::istreambuf_iterator<char>(g1)), std::istreambuf_iterator<char>());
        std::vector<char> v2((std::istreambuf_iterator<char>(g2)), std::istreambuf_iterator<char>());
        g1.close(); g2.close();
        ANF_CHECK(v1 == v2);

        std::filesystem::remove_all(tmp_dir);
    }
    std::cout << "[PASS] test_m2_add_dual_scale_exhaustive_65536 (counterexample 64 vs 100, 34501/65536 diff)\n";
}

static void test_m2_resize_pre_lut_and_shared_branch() {
    // Shared Conv(SiLU) feeds BOTH Resize(2x)->Concat1 (big scale) AND direct Concat2 (different scale).
    // Verifies: (1) shared Conv is NOT mutated so Concat2 stays bit-exact,
    // (2) Resize runs pre-resize OP_G_ACT_LUT on small input copy BEFORE OP_G_RESIZE_NEAREST (no FLAG_ACT_LUT on RESIZE),
    // (3) Single-consumer Conv->Resize(2x)->Concat hoists all the way into Conv!
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_m2_resize_e2e";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "resize_shared.onnx";
    auto b1_dir = tmp_dir / "b1";
    auto b2_dir = tmp_dir / "b2";

    const int H = 4, W = 4, C = 16;
    std::vector<uint8_t> graph;
    pb_emit::write_str(graph, 2, "resize_shared");
    auto vi_in = pb_emit::make_value_info("images", {1, C, H, W});
    pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

    auto roi_t = pb_emit::make_float_tensor("roi", {0}, {});
    auto sc_t = pb_emit::make_float_tensor("scales2x", {4}, {1.0f, 1.0f, 2.0f, 2.0f});
    pb_emit::write_bytes(graph, 5, roi_t.data(), roi_t.size());
    pb_emit::write_bytes(graph, 5, sc_t.data(), sc_t.size());

    auto emit_c = [&](const std::string& pfx, const std::string& in_n, const std::string& out_n, float amp) {
        std::vector<float> wv(static_cast<size_t>(C) * C);
        for (size_t k = 0; k < wv.size(); ++k) wv[k] = static_cast<float>((static_cast<int>(k * 7 + pfx[0]) % 11) - 5) * amp;
        std::vector<float> bv(C, amp);
        auto wt = pb_emit::make_float_tensor(pfx + "_w", {C, C, 1, 1}, wv);
        auto bt = pb_emit::make_float_tensor(pfx + "_b", {C}, bv);
        pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
        pb_emit::write_bytes(graph, 5, bt.data(), bt.size());
        auto cn = pb_emit::make_node("Conv", pfx + "_c", {in_n, pfx + "_w", pfx + "_b"}, {pfx + "_co"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}), pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        });
        auto sn = pb_emit::make_node("Sigmoid", pfx + "_s", {pfx + "_co"}, {pfx + "_so"});
        auto mn = pb_emit::make_node("Mul", pfx + "_m", {pfx + "_co", pfx + "_so"}, {out_n});
        pb_emit::write_bytes(graph, 1, cn.data(), cn.size());
        pb_emit::write_bytes(graph, 1, sn.data(), sn.size());
        pb_emit::write_bytes(graph, 1, mn.data(), mn.size());
    };
    auto make_str_attr = [](const std::string& nm, const std::string& val) {
        std::vector<uint8_t> a;
        pb_emit::write_str(a, 1, nm); pb_emit::write_str(a, 4, val); pb_emit::write_int(a, 20, 3);
        return a;
    };
    auto cat_attr = [&]() {
        std::vector<uint8_t> a;
        pb_emit::write_str(a, 1, "axis"); pb_emit::write_int(a, 3, 1); pb_emit::write_int(a, 20, 2);
        return a;
    }();

    // Shared small-scale Conv (consumed by Resize1 AND Concat2!)
    emit_c("sh", "images", "t_shared", 0.03f);
    // Single-consumer small-scale Conv (consumed ONLY by Resize2 -> hoisted directly into Conv!)
    emit_c("sg", "images", "t_single", 0.04f);
    // Large-scale 8x8 branch (via Resize of large-scale Conv)
    emit_c("bg", "images", "t_big", 0.35f);
    // Medium-scale 4x4 branch for Concat2
    emit_c("md", "images", "t_med", 0.12f);

    auto r1 = pb_emit::make_node("Resize", "rs_shared", {"t_shared", "roi", "scales2x"}, {"up_shared"}, {make_str_attr("mode", "nearest")});
    auto r2 = pb_emit::make_node("Resize", "rs_single", {"t_single", "roi", "scales2x"}, {"up_single"}, {make_str_attr("mode", "nearest")});
    auto r3 = pb_emit::make_node("Resize", "rs_big",    {"t_big",    "roi", "scales2x"}, {"up_big"},    {make_str_attr("mode", "nearest")});
    pb_emit::write_bytes(graph, 1, r1.data(), r1.size());
    pb_emit::write_bytes(graph, 1, r2.data(), r2.size());
    pb_emit::write_bytes(graph, 1, r3.data(), r3.size());

    auto cat1 = pb_emit::make_node("Concat", "cat_8x8", {"up_shared", "up_single", "up_big"}, {"out_8x8"}, {cat_attr});
    auto cat2 = pb_emit::make_node("Concat", "cat_4x4", {"t_shared", "t_med"}, {"out_4x4"}, {cat_attr});
    pb_emit::write_bytes(graph, 1, cat1.data(), cat1.size());
    pb_emit::write_bytes(graph, 1, cat2.data(), cat2.size());

    auto vio1 = pb_emit::make_value_info("out_8x8", {1, 3 * C, 2 * H, 2 * W});
    auto vio2 = pb_emit::make_value_info("out_4x4", {1, 2 * C, H, W});
    pb_emit::write_bytes(graph, 12, vio1.data(), vio1.size());
    pb_emit::write_bytes(graph, 12, vio2.data(), vio2.size());

    std::vector<uint8_t> model_pb;
    pb_emit::write_int(model_pb, 1, 7);
    pb_emit::write_bytes(model_pb, 7, graph.data(), graph.size());
    std::vector<uint8_t> opset; pb_emit::write_int(opset, 2, 12);
    pb_emit::write_bytes(model_pb, 8, opset.data(), opset.size());
    {
        std::ofstream ofs(onnx_path.string(), std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(model_pb.data()), static_cast<std::streamsize>(model_pb.size()));
    }

    CompileOptions o1; o1.onnx_path = onnx_path.string(); o1.out_dir = b1_dir.string();
    o1.pipeline = "detection"; o1.opt_quant_fusion = false;
    (void)compile_detection(o1);
    ANF_CHECK(verify_bundle_vm(b1_dir.string()).at("passed").as_bool());

    CompileOptions o2 = o1; o2.out_dir = b2_dir.string(); o2.opt_quant_fusion = true;
    (void)compile_detection(o2);
    auto vm2 = verify_bundle_vm(b2_dir.string());
    ANF_CHECK(vm2.at("passed").as_bool());
    ANF_CHECK_EQ(vm2.at("total_mismatches").as_int(), 0);

    auto a2 = analyze_bundle(b2_dir.string(), 250.0, 32);
    const auto& qf = a2.at("schedule_report").at("quant_fusion");
    ANF_CHECK_EQ(qf.at("resize_pre_edges_fused").as_int(), 1);  // up_shared used pre-resize LUT
    ANF_CHECK(qf.at("conv_edges_fused").as_int() >= 1);         // up_single hoisted into sg Conv
    ANF_CHECK(a2.at("schedule_report").at("ddr_bypass_candidates").as_array().size() >= 3u);

    std::ifstream g1((b1_dir / "golden.bin").string(), std::ios::binary);
    std::ifstream g2((b2_dir / "golden.bin").string(), std::ios::binary);
    std::vector<char> v1((std::istreambuf_iterator<char>(g1)), std::istreambuf_iterator<char>());
    std::vector<char> v2((std::istreambuf_iterator<char>(g2)), std::istreambuf_iterator<char>());
    g1.close(); g2.close();
    ANF_CHECK(v1 == v2);

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_m2_resize_pre_lut_and_shared_branch\n";
}

static void test_m3_lut_prefetch_k1_and_k2_hoisting() {
    // 1. Reject K=2 mode when layout only reserves K=1 slot
    {
        LutPool pool;
        LutId lid = pool.intern(make_distinct_lut(1));
        VirtualCommand vc;
        vc.id = 1;
        vc.raw = example_cmd(isa::VEC, isa::OP_G_ACT_LUT, {});
        vc.lut_id = lid;
        VCmdId nid = 1;
        bool caught = false;
        try {
            (void)lower_virtual_luts_with_prefetch(
                {vc}, pool, WgtStagingLayout(1), LutPrefetchMode::K2PingPong,
                [](const std::array<int8_t, 256>&) { return 0x300000ULL; }, nid);
        } catch (const CompilerError& e) {
            caught = (e.diagnostic().code == "ANF_E_WGT_STAGING");
        }
        ANF_CHECK(caught);
    }

    // 2. Verify K=1 vs K=2 PING usable budget boundary:
    //    259,392 B? Even sharper: 1x1 conv with CI=16, CO=16368 -> let's pick CI=16, KH=1, KW=1:
    //    bytes_per_oc_blk = 256 + 96 = 352 B. 743 blks = 261,536 B <= 261,632 (fits K=2).
    //    744 blks = 261,888 B -> fits K=1 (261,888 B) in 1 chunk, exceeds K=2 (261,632 B) -> splits into 2 chunks!
    {
        WgtStagingLayout k1(1), k2(2);
        ANF_CHECK_EQ(k1.ping_usable(), 261888);
        ANF_CHECK_EQ(k2.ping_usable(), 261632);
        const int CO_BLKS = 744;
        const int bytes_per_blk = 256 + 96;  // 352 B
        ANF_CHECK_EQ(CO_BLKS * bytes_per_blk, 261888);
        ANF_CHECK(CO_BLKS * bytes_per_blk <= k1.ping_usable());
        ANF_CHECK(CO_BLKS * bytes_per_blk > k2.ping_usable());
    }

    // 3. Synthetic double-buffered TwoPhase-style workload with 10 distinct LUTs (>8 pages) and large
    //    intervening LD_2D prefetches (modeling FusedConcatHeads head-of-line blocking!).
    //    Compare B2 (Off), B3a (K1Early), and B3b (K2PingPong):
    //    - All 3 pass schedule_verifier + AnfVm with 0 mismatches & identical golden
    //    - B3a and B3b achieve strictly lower overlap_cycles than B2 with fallback=0
    //    - B3b uses BOTH staging slots (0x3FE00 / 8176 and 0x3FF00 / 8184)!
    const int H = 16, W = 64, C = 16;  // 16*64*16 = 16384 B per strip (1024 cyc DMA)
    const size_t nbytes = static_cast<size_t>(H) * W * C;
    std::vector<int8_t> inp(nbytes);
    for (size_t i = 0; i < nbytes; ++i) inp[i] = static_cast<int8_t>((static_cast<int>(i * 7) % 127) - 63);

    std::vector<std::array<int8_t, 256>> luts;
    for (int k = 0; k < 10; ++k) luts.push_back(make_distinct_lut(k + 11));

    // Reference: apply LUTs 0..9 + revisit 0, 1 sequentially to strip 0 (while strip 1 LD_2D prefetches!)
    const std::vector<int> seq = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1};
    std::vector<int8_t> ref = inp;
    for (int idx : seq) {
        for (auto& v : ref) v = luts[static_cast<size_t>(idx)][static_cast<uint8_t>(v)];
    }

    auto run_mode = [&](LutPrefetchMode mode, const std::string& tag) {
        auto tmp_dir = std::filesystem::temp_directory_path() / ("anf_test_m3_" + tag);
        std::filesystem::remove_all(tmp_dir);
        ProgramBuilder pb(true, required_staging_slots(mode), mode);
        uint64_t in_ddr = pb.alloc_act_ddr(nbytes);
        uint64_t dummy_ddr = pb.alloc_const_zeros(nbytes);
        uint64_t out_ddr = pb.alloc_act_ddr(nbytes);

        // Strip 0 load into ACT_BANK0, plus heavy next-strip LD_2D prefetch into ACT_BANK1 (simulating TwoPhase!)
        pb.load_act(in_ddr, ACT_BANK0_BASE, H, W, C);
        pb.load_act(dummy_ddr, ACT_BANK1_BASE, H, W, C);
        pb.load_act(dummy_ddr, ACT_BANK1_BASE + static_cast<int>(nbytes), H, W, C);

        for (size_t si = 0; si < seq.size(); ++si) {
            LutId lid = pb.register_lut(luts[static_cast<size_t>(seq[si])]);
            pb.emit_vector(isa::OP_G_ACT_LUT, ACT_BANK0_BASE, ACT_BANK0_BASE, H, W, C,
                           -1, false, 0, false, false, lid);
            // Interleave background bank-1 DMA prefetch between LUT steps
            if (si % 2 == 0) {
                pb.load_act(dummy_ddr, ACT_BANK1_BASE, H, W, C);
            }
        }
        pb.store_act(out_ddr, ACT_BANK0_BASE, H, W, C);

        auto make_meta = [&](const std::string& nm, uint64_t off) {
            JsonValue m = JsonValue::object();
            m.set("name", nm);
            JsonValue sh = JsonValue::array(); sh.push_back(1); sh.push_back(C); sh.push_back(H); sh.push_back(W);
            m.set("shape", sh);
            JsonValue ssh = JsonValue::array(); ssh.push_back(1); ssh.push_back(H); ssh.push_back(W); ssh.push_back(C);
            m.set("storage_shape", ssh);
            m.set("layout", "nhwc16"); m.set("dtype", "int8"); m.set("scale", 1.0);
            m.set("ddr_offset", off); m.set("size_bytes", nbytes);
            return m;
        };
        auto man = pb.save_bundle(tmp_dir.string(), make_meta("x", in_ddr), make_meta("y", out_ddr),
                                  inp, {1, H, W, C}, ref);
        auto vm = verify_bundle_vm(tmp_dir.string());
        ANF_CHECK(vm.at("passed").as_bool());
        ANF_CHECK_EQ(vm.at("total_mismatches").as_int(), 0);

        auto ana = analyze_bundle(tmp_dir.string(), 250.0, 32);
        std::set<int> used_wgt_addrs;
        for (const auto& ev : ana.at("schedule_report").at("lut_events").as_array()) {
            used_wgt_addrs.insert(static_cast<int>(ev.at("wgt_rel_addr").as_int()));
        }
        uint64_t ov = static_cast<uint64_t>(ana.at("latency").at("overlap_cycles").as_int());
        uint64_t fb = static_cast<uint64_t>(ana.at("schedule_report").at("lut_wait_fallback_count").as_int());
        uint64_t hoisted_ld = static_cast<uint64_t>(ana.at("schedule_report").at("lut_hoisted_ld_count").as_int());
        std::filesystem::remove_all(tmp_dir);
        return std::make_tuple(ov, fb, hoisted_ld, used_wgt_addrs);
    };

    auto [ov_b2,  fb_b2,  hld_b2,  addrs_b2]  = run_mode(LutPrefetchMode::Off, "b2");
    auto [ov_b3a, fb_b3a, hld_b3a, addrs_b3a] = run_mode(LutPrefetchMode::K1Early, "b3a");
    auto [ov_b3b, fb_b3b, hld_b3b, addrs_b3b] = run_mode(LutPrefetchMode::K2PingPong, "b3b");

    ANF_CHECK_EQ(fb_b2, 0u);
    ANF_CHECK_EQ(fb_b3a, 0u);
    ANF_CHECK_EQ(fb_b3b, 0u);
    ANF_CHECK_EQ(hld_b2, 0u);
    ANF_CHECK(hld_b3a > 0u);
    ANF_CHECK(hld_b3b > 0u);
    ANF_CHECK(ov_b3a < ov_b2);
    ANF_CHECK(ov_b3b < ov_b2);
    ANF_CHECK_EQ(addrs_b3a.size(), 1u);
    ANF_CHECK(addrs_b3a.count(0x3FF00) == 1);
    ANF_CHECK_EQ(addrs_b3b.size(), 2u);
    ANF_CHECK(addrs_b3b.count(0x3FE00) == 1 && addrs_b3b.count(0x3FF00) == 1);

    std::cout << "[PASS] test_m3_lut_prefetch_k1_and_k2_hoisting (B2=" << ov_b2
              << " -> B3a=" << ov_b3a << ", B3b=" << ov_b3b << " cyc)\n";
}

static void test_m4_c3_tail_add_and_inline_conv1x1() {
    // Full YOLOv5s C3-style block:
    //   images -> cv1(1x1 SiLU) -> bn1(1x1 SiLU) -> bn2(3x3 SiLU) -> Add(cv1, bn2)
    //   images -> cv2(1x1 SiLU)
    //   Concat(Add, cv2) -> cv3(1x1 SiLU)
    // Exercises: TailAdd (bn2 -> Add), M2 Add dual-scale post-LUT, AND InlineConv1x1 (cv2 -> FusedConcatHeads)!
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_m4_c3";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "c3_block.onnx";
    auto b2_dir = tmp_dir / "b2";
    auto b4_dir = tmp_dir / "b4a";

    const int H = 16, W = 16, C = 32;
    std::vector<uint8_t> graph;
    pb_emit::write_str(graph, 2, "c3_block");
    auto vi_in = pb_emit::make_value_info("images", {1, C, H, W});
    pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

    auto emit_conv_silu = [&](const std::string& pfx, const std::string& in_n, const std::string& out_n,
                              int ci, int co, int k, float amp) {
        std::vector<float> wv(static_cast<size_t>(co) * ci * k * k);
        for (size_t i = 0; i < wv.size(); ++i) {
            wv[i] = static_cast<float>((static_cast<int>(i * 13 + pfx[0] * 7 + pfx.back()) % 15) - 7) * amp;
        }
        std::vector<float> bv(co, amp * 1.5f);
        auto wt = pb_emit::make_float_tensor(pfx + "_w", {co, ci, k, k}, wv);
        auto bt = pb_emit::make_float_tensor(pfx + "_b", {co}, bv);
        pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
        pb_emit::write_bytes(graph, 5, bt.data(), bt.size());
        int pad = k / 2;
        auto cn = pb_emit::make_node("Conv", pfx + "_c", {in_n, pfx + "_w", pfx + "_b"}, {pfx + "_co"}, {
            pb_emit::make_attr_ints("kernel_shape", {k, k}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {pad, pad, pad, pad}),
        });
        auto sn = pb_emit::make_node("Sigmoid", pfx + "_s", {pfx + "_co"}, {pfx + "_so"});
        auto mn = pb_emit::make_node("Mul", pfx + "_m", {pfx + "_co", pfx + "_so"}, {out_n});
        pb_emit::write_bytes(graph, 1, cn.data(), cn.size());
        pb_emit::write_bytes(graph, 1, sn.data(), sn.size());
        pb_emit::write_bytes(graph, 1, mn.data(), mn.size());
    };

    emit_conv_silu("cv1", "images", "t_cv1", C, 16, 1, 0.04f);
    emit_conv_silu("bn1", "t_cv1",  "t_bn1", 16, 16, 1, 0.05f);
    emit_conv_silu("bn2", "t_bn1",  "t_bn2", 16, 16, 3, 0.02f);
    auto add_n = pb_emit::make_node("Add", "add0", {"t_cv1", "t_bn2"}, {"t_add"});
    pb_emit::write_bytes(graph, 1, add_n.data(), add_n.size());
    emit_conv_silu("cv2", "images", "t_cv2", C, 16, 1, 0.14f);  // larger scale -> forces Add post_lut!

    auto cat_attr = [&]() {
        std::vector<uint8_t> a;
        pb_emit::write_str(a, 1, "axis"); pb_emit::write_int(a, 3, 1); pb_emit::write_int(a, 20, 2);
        return a;
    }();
    auto cat_n = pb_emit::make_node("Concat", "cat0", {"t_add", "t_cv2"}, {"t_cat"}, {cat_attr});
    pb_emit::write_bytes(graph, 1, cat_n.data(), cat_n.size());
    emit_conv_silu("cv3", "t_cat", "out", 32, C, 1, 0.05f);

    auto vio = pb_emit::make_value_info("out", {1, C, H, W});
    pb_emit::write_bytes(graph, 12, vio.data(), vio.size());

    std::vector<uint8_t> model_pb;
    pb_emit::write_int(model_pb, 1, 7);
    pb_emit::write_bytes(model_pb, 7, graph.data(), graph.size());
    std::vector<uint8_t> opset; pb_emit::write_int(opset, 2, 12);
    pb_emit::write_bytes(model_pb, 8, opset.data(), opset.size());
    {
        std::ofstream ofs(onnx_path.string(), std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(model_pb.data()), static_cast<std::streamsize>(model_pb.size()));
    }

    CompileOptions ob2;
    ob2.onnx_path = onnx_path.string(); ob2.out_dir = b2_dir.string();
    ob2.pipeline = "detection"; ob2.opt_quant_fusion = true; ob2.opt_onchip_chain = false;
    (void)compile_detection(ob2);
    auto vm_b2 = verify_bundle_vm(b2_dir.string());
    ANF_CHECK(vm_b2.at("passed").as_bool());

    CompileOptions ob4 = ob2;
    ob4.out_dir = b4_dir.string(); ob4.opt_onchip_chain = true;
    (void)compile_detection(ob4);
    auto vm_b4 = verify_bundle_vm(b4_dir.string());
    ANF_CHECK(vm_b4.at("passed").as_bool());
    ANF_CHECK_EQ(vm_b4.at("total_mismatches").as_int(), 0);

    auto a_b2 = analyze_bundle(b2_dir.string(), 250.0, 32);
    auto a_b4 = analyze_bundle(b4_dir.string(), 250.0, 32);
    const auto& oc = a_b4.at("schedule_report").at("onchip_chain");
    ANF_CHECK_EQ(oc.at("tail_add_count").as_int(), 1);
    ANF_CHECK_EQ(oc.at("inline_conv1x1_count").as_int(), 1);
    uint64_t saved_tot = static_cast<uint64_t>(oc.at("total_saved_bytes").as_int());
    uint64_t ddr_b2 = static_cast<uint64_t>(a_b2.at("ddr").at("total_traffic_bytes").as_int());
    uint64_t ddr_b4 = static_cast<uint64_t>(a_b4.at("ddr").at("total_traffic_bytes").as_int());
    ANF_CHECK(saved_tot > 0u);
    ANF_CHECK_EQ(ddr_b2 - ddr_b4, saved_tot);

    // Byte-exact golden parity between B2 and B4a
    std::ifstream g1((b2_dir / "golden.bin").string(), std::ios::binary);
    std::ifstream g2((b4_dir / "golden.bin").string(), std::ios::binary);
    std::vector<char> v1((std::istreambuf_iterator<char>(g1)), std::istreambuf_iterator<char>());
    std::vector<char> v2((std::istreambuf_iterator<char>(g2)), std::istreambuf_iterator<char>());
    g1.close(); g2.close();
    ANF_CHECK(v1 == v2);

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_m4_c3_tail_add_and_inline_conv1x1 (DDR saved=" << saved_tot << " B)\n";
}

static void test_m4_inline_resize_shared_branch_onchip() {
    // YOLOv5s Neck-style shared-branch Resize -> FusedConcatHeads:
    //   images -> shared_conv(1x1 SiLU, 8x8x16) -> Resize(2x, 16x16x16) -> Concat1 -> head1(1x1 SiLU)
    //   shared_conv ALSO feeds Concat2 (8x8x32) -> head2(1x1 SiLU) with a DIFFERENT scale!
    // Exercises: InlineResize + M2 pre-resize LUT inside FusedConcatHeads, shared branch preserved!
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_m4_resize";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "neck_resize.onnx";
    auto b2_dir = tmp_dir / "b2";
    auto b4_dir = tmp_dir / "b4a";

    const int H = 8, W = 8, C = 16;
    std::vector<uint8_t> graph;
    pb_emit::write_str(graph, 2, "neck_resize");
    auto vi_in = pb_emit::make_value_info("images", {1, C, H, W});
    pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

    auto roi_t = pb_emit::make_float_tensor("roi", {0}, {});
    auto sc_t = pb_emit::make_float_tensor("scales2x", {4}, {1.0f, 1.0f, 2.0f, 2.0f});
    pb_emit::write_bytes(graph, 5, roi_t.data(), roi_t.size());
    pb_emit::write_bytes(graph, 5, sc_t.data(), sc_t.size());

    auto emit_c = [&](const std::string& pfx, const std::string& in_n, const std::string& out_n,
                      int ci, int co, float amp) {
        std::vector<float> wv(static_cast<size_t>(co) * ci);
        for (size_t i = 0; i < wv.size(); ++i) wv[i] = static_cast<float>((static_cast<int>(i * 11 + pfx[0]) % 13) - 6) * amp;
        std::vector<float> bv(co, amp);
        auto wt = pb_emit::make_float_tensor(pfx + "_w", {co, ci, 1, 1}, wv);
        auto bt = pb_emit::make_float_tensor(pfx + "_b", {co}, bv);
        pb_emit::write_bytes(graph, 5, wt.data(), wt.size());
        pb_emit::write_bytes(graph, 5, bt.data(), bt.size());
        auto cn = pb_emit::make_node("Conv", pfx + "_c", {in_n, pfx + "_w", pfx + "_b"}, {pfx + "_co"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}), pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        });
        auto sn = pb_emit::make_node("Sigmoid", pfx + "_s", {pfx + "_co"}, {pfx + "_so"});
        auto mn = pb_emit::make_node("Mul", pfx + "_m", {pfx + "_co", pfx + "_so"}, {out_n});
        pb_emit::write_bytes(graph, 1, cn.data(), cn.size());
        pb_emit::write_bytes(graph, 1, sn.data(), sn.size());
        pb_emit::write_bytes(graph, 1, mn.data(), mn.size());
    };
    auto make_str_attr = [](const std::string& nm, const std::string& val) {
        std::vector<uint8_t> a;
        pb_emit::write_str(a, 1, nm); pb_emit::write_str(a, 4, val); pb_emit::write_int(a, 20, 3);
        return a;
    };
    auto cat_attr = [&]() {
        std::vector<uint8_t> a;
        pb_emit::write_str(a, 1, "axis"); pb_emit::write_int(a, 3, 1); pb_emit::write_int(a, 20, 2);
        return a;
    }();

    emit_c("sh", "images", "t_shared", C, C, 0.03f);
    emit_c("bg", "images", "t_big",    C, C, 0.25f);
    emit_c("md", "images", "t_med",    C, C, 0.10f);

    auto r1 = pb_emit::make_node("Resize", "rs1", {"t_shared", "roi", "scales2x"}, {"up_sh"}, {make_str_attr("mode", "nearest")});
    auto r2 = pb_emit::make_node("Resize", "rs2", {"t_big",    "roi", "scales2x"}, {"up_bg"}, {make_str_attr("mode", "nearest")});
    pb_emit::write_bytes(graph, 1, r1.data(), r1.size());
    pb_emit::write_bytes(graph, 1, r2.data(), r2.size());

    auto cat1 = pb_emit::make_node("Concat", "cat1", {"up_sh", "up_bg"}, {"c1_out"}, {cat_attr});
    auto cat2 = pb_emit::make_node("Concat", "cat2", {"t_shared", "t_med"}, {"c2_out"}, {cat_attr});
    pb_emit::write_bytes(graph, 1, cat1.data(), cat1.size());
    pb_emit::write_bytes(graph, 1, cat2.data(), cat2.size());
    emit_c("h1", "c1_out", "out1", 2 * C, C, 0.05f);
    emit_c("h2", "c2_out", "out2", 2 * C, C, 0.05f);

    auto vio1 = pb_emit::make_value_info("out1", {1, C, 2 * H, 2 * W});
    auto vio2 = pb_emit::make_value_info("out2", {1, C, H, W});
    pb_emit::write_bytes(graph, 12, vio1.data(), vio1.size());
    pb_emit::write_bytes(graph, 12, vio2.data(), vio2.size());

    std::vector<uint8_t> model_pb;
    pb_emit::write_int(model_pb, 1, 7);
    pb_emit::write_bytes(model_pb, 7, graph.data(), graph.size());
    std::vector<uint8_t> opset; pb_emit::write_int(opset, 2, 12);
    pb_emit::write_bytes(model_pb, 8, opset.data(), opset.size());
    {
        std::ofstream ofs(onnx_path.string(), std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(model_pb.data()), static_cast<std::streamsize>(model_pb.size()));
    }

    CompileOptions ob2;
    ob2.onnx_path = onnx_path.string(); ob2.out_dir = b2_dir.string();
    ob2.pipeline = "detection"; ob2.opt_quant_fusion = true; ob2.opt_onchip_chain = false;
    (void)compile_detection(ob2);
    ANF_CHECK(verify_bundle_vm(b2_dir.string()).at("passed").as_bool());

    CompileOptions ob4 = ob2;
    ob4.out_dir = b4_dir.string(); ob4.opt_onchip_chain = true;
    (void)compile_detection(ob4);
    auto vm_b4 = verify_bundle_vm(b4_dir.string());
    ANF_CHECK(vm_b4.at("passed").as_bool());
    ANF_CHECK_EQ(vm_b4.at("total_mismatches").as_int(), 0);

    auto a_b2 = analyze_bundle(b2_dir.string(), 250.0, 32);
    auto a_b4 = analyze_bundle(b4_dir.string(), 250.0, 32);
    const auto& oc = a_b4.at("schedule_report").at("onchip_chain");
    ANF_CHECK_EQ(oc.at("inline_resize_count").as_int(), 2);
    uint64_t saved_tot = static_cast<uint64_t>(oc.at("total_saved_bytes").as_int());
    uint64_t ddr_b2 = static_cast<uint64_t>(a_b2.at("ddr").at("total_traffic_bytes").as_int());
    uint64_t ddr_b4 = static_cast<uint64_t>(a_b4.at("ddr").at("total_traffic_bytes").as_int());
    ANF_CHECK(saved_tot > 0u);
    ANF_CHECK_EQ(ddr_b2 - ddr_b4, saved_tot);

    std::ifstream g1((b2_dir / "golden.bin").string(), std::ios::binary);
    std::ifstream g2((b4_dir / "golden.bin").string(), std::ios::binary);
    std::vector<char> v1((std::istreambuf_iterator<char>(g1)), std::istreambuf_iterator<char>());
    std::vector<char> v2((std::istreambuf_iterator<char>(g2)), std::istreambuf_iterator<char>());
    g1.close(); g2.close();
    ANF_CHECK(v1 == v2);

    // Also verify M4 6-candidate joint search (--lut-prefetch auto) in memory
    auto b4_auto_dir = tmp_dir / "b4_auto";
    CompileOptions oauto = ob4;
    oauto.out_dir = b4_auto_dir.string();
    oauto.opt_lut_prefetch = "auto";
    auto m_auto = compile_detection(oauto);
    auto vm_auto = verify_bundle_vm(b4_auto_dir.string());
    ANF_CHECK(vm_auto.at("passed").as_bool());
    ANF_CHECK_EQ(vm_auto.at("total_mismatches").as_int(), 0);
    auto a_auto = analyze_bundle(b4_auto_dir.string(), 250.0, 32);
    const auto& js = a_auto.at("schedule_report").at("joint_search");
    ANF_CHECK(js.at("enabled").as_bool());
    ANF_CHECK_EQ(js.at("candidates_evaluated").as_int(), 6);
    ANF_CHECK_EQ(js.at("candidates").as_array().size(), 6u);
    uint64_t ov_b2 = static_cast<uint64_t>(a_b2.at("latency").at("overlap_cycles").as_int());
    uint64_t ov_auto = static_cast<uint64_t>(a_auto.at("latency").at("overlap_cycles").as_int());
    ANF_CHECK(ov_auto <= ov_b2);

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_m4_inline_resize_shared_branch_onchip (DDR saved=" << saved_tot
              << " B, joint_search=" << js.at("selected").as_string()
              << ", cands=6)\n";
}

static void test_compact_store() {
    std::map<std::string,uint64_t> f{
        {"w",7},{"count",2},{"cb",2},{"cb0",1},{"cb_start",3},{"cb_end",8},
        {"ddr_offset",4096},{"xfer_bytes",0xfffff0},{"sram_span",8},
        {"op_flags",1},{"ddr_stride",uint8_t(-10)},{"lut_slot",5}};
    auto d=isa::decode(isa::encode(isa::ST,isa::ST_COMPACT,f));
    ANF_CHECK_EQ(isa::dma_byte_bound(d),224u);
    ANF_CHECK_EQ(isa::dma_size(d),0xfffff0u);
    for (auto bad : std::map<std::string,uint64_t>{{"w",0},{"count",0},{"cb_start",0},
              {"cb_end",10},{"sram_span",7},{"ddr_offset",5},{"space",1},{"xfer_bytes",15},
              {"op_flags",12},{"ddr_stride",256}}) {
        auto invalid=f;
        invalid[bad.first]=bad.second;
        bool threw=false;
        try { (void)isa::encode(isa::ST,isa::ST_COMPACT,invalid); }
        catch(const CompilerError&) {threw=true;}
        ANF_CHECK(threw);
    }
    bool threw=false;
    for (unsigned mode : {2u, 3u}) {
        auto reserved = f;
        reserved["op_flags"] = mode << 2;
        bool rejected = false;
        try { (void)isa::encode(isa::ST,isa::ST_COMPACT,reserved); }
        catch (const CompilerError&) { rejected = true; }
        ANF_CHECK(rejected);
    }
    try { (void)isa::encode(isa::LD,3,f); } catch(const CompilerError&) {threw=true;}
    ANF_CHECK(threw);
    std::array<int8_t,32> pixel{};
    pixel[0]=pixel[1]=pixel[2]=-11;
    int count=0;
    auto check=[&](const int8_t* data, unsigned n){
        ANF_CHECK_EQ(n,16u);
        ANF_CHECK_EQ(data[0],2);
        ANF_CHECK_EQ(data[1],12);
        ANF_CHECK_EQ(data[3],40);
        ANF_CHECK_EQ(data[4],-11);
        ANF_CHECK_EQ(data[5],-10);
        ANF_CHECK_EQ(data[6],-11);
        ANF_CHECK_EQ(data[7],42);
        ANF_CHECK_EQ(data[15],0);
        count++;
    };
    compact::pack(d,2,3,pixel.data(),check);
    ANF_CHECK_EQ(count,0);
    pixel[1]=-10;
    pixel[16]=42;
    compact::pack(d,2,3,pixel.data(),check);
    ANF_CHECK_EQ(count,1);
    std::cout << "[PASS] test_compact_store\n";
}

static void test_npz_and_calib_loader() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_calib_loader";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir / "samples");

    const std::vector<int64_t> sh1 = {1, 2, 2, 2};
    std::vector<float> s0 = {0.1f, 0.2f, 0.3f, 0.4f, -0.1f, -0.2f, -0.3f, -0.4f};
    std::vector<float> s1 = {1.0f, 1.1f, 1.2f, 1.3f, -1.0f, -1.1f, -1.2f, -1.3f};
    std::vector<float> s2 = {2.0f, 2.1f, 2.2f, 2.3f, -2.0f, -2.1f, -2.2f, -2.3f};

    auto f0 = tmp_dir / "samples" / "00_a.npy";
    auto f1 = tmp_dir / "samples" / "01_b.npy";
    auto f2 = tmp_dir / "samples" / "02_c.npy";
    write_npy(f0.string(), "<f4", sh1, s0.data(), s0.size() * sizeof(float));
    write_npy(f1.string(), "<f4", sh1, s1.data(), s1.size() * sizeof(float));
    write_npy(f2.string(), "<f4", sh1, s2.data(), s2.size() * sizeof(float));

    // 1. Directory loading + deterministic sort + max_samples cap
    auto ds_dir = load_calibration_dataset((tmp_dir / "samples").string(), sh1, 2);
    ANF_CHECK(ds_dir.mode == "npy_directory");
    ANF_CHECK_EQ(ds_dir.samples.size(), 2u);
    ANF_CHECK(ds_dir.samples[0].name == "00_a.npy");
    ANF_CHECK(ds_dir.samples[1].name == "01_b.npy");
    ANF_CHECK(ds_dir.samples[0].nchw == s0);
    ANF_CHECK(ds_dir.samples[1].nchw == s1);

    // 2. NPZ roundtrip + loading
    auto to_raw = [](const std::vector<float>& v) {
        std::vector<uint8_t> r(v.size() * sizeof(float));
        std::memcpy(r.data(), v.data(), r.size());
        return r;
    };
    auto npz_path = tmp_dir / "calib.npz";
    write_npz_stored(npz_path.string(), {
        {"s_b", "<f4", sh1, to_raw(s1)},
        {"s_a", "<f4", sh1, to_raw(s0)},
    });
    auto ds_npz = load_calibration_dataset(npz_path.string(), sh1);
    ANF_CHECK(ds_npz.mode == "npz_archive");
    ANF_CHECK_EQ(ds_npz.samples.size(), 2u);
    ANF_CHECK(ds_npz.samples[0].name == "s_a");
    ANF_CHECK(ds_npz.samples[0].nchw == s0);
    ANF_CHECK(ds_npz.samples[1].name == "s_b");
    ANF_CHECK(ds_npz.samples[1].nchw == s1);

    // 3. Batched .npy [3, 2, 2, 2]
    std::vector<float> batch;
    batch.insert(batch.end(), s0.begin(), s0.end());
    batch.insert(batch.end(), s1.begin(), s1.end());
    batch.insert(batch.end(), s2.begin(), s2.end());
    auto batch_path = tmp_dir / "batch.npy";
    write_npy(batch_path.string(), "<f4", {3, 2, 2, 2}, batch.data(), batch.size() * sizeof(float));
    auto ds_batch = load_calibration_dataset(batch_path.string(), sh1);
    ANF_CHECK(ds_batch.mode == "npy_batch");
    ANF_CHECK_EQ(ds_batch.samples.size(), 3u);
    ANF_CHECK(ds_batch.samples[2].nchw == s2);

    // 4. Text manifest list
    auto txt_path = tmp_dir / "list.txt";
    {
        std::ofstream ofs(txt_path);
        ofs << "# comment line\n\nsamples/02_c.npy\nsamples/00_a.npy\n";
    }
    auto ds_list = load_calibration_dataset(txt_path.string(), sh1);
    ANF_CHECK(ds_list.mode == "manifest_list");
    ANF_CHECK_EQ(ds_list.samples.size(), 2u);
    ANF_CHECK(ds_list.samples[0].nchw == s2);
    ANF_CHECK(ds_list.samples[1].nchw == s0);

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_npz_and_calib_loader\n";
}

static void test_quant_methods_and_overrides() {
    // Non-uniform realistic distribution with 99.98% mass in [0, ~5.0] and 0.02% extreme outlier at 50.0
    const int bins = 2048;
    const double absmax = 50.0;
    std::vector<uint64_t> hist(bins, 0ULL);
    for (int i = 1; i < 200; ++i) {
        hist[i] = static_cast<uint64_t>(std::max(1.0, 4000.0 * std::exp(-static_cast<double>(i) / 35.0)));
    }
    hist[bins - 1] = 10ULL;                          // extreme outliers near 50.0

    double s_mm = solve_activation_scale_from_hist(hist, absmax, ActCalibMethod::MinMax);
    double s_p99 = solve_activation_scale_from_hist(hist, absmax, ActCalibMethod::Percentile, 99.9);
    double s_kl = solve_activation_scale_from_hist(hist, absmax, ActCalibMethod::EntropyKL);
    double s_mse = solve_activation_scale_from_hist(hist, absmax, ActCalibMethod::MSE);

    ANF_CHECK(s_mm > 0.35);
    ANF_CHECK(s_p99 < s_mm * 0.25);
    ANF_CHECK(s_kl < s_mm * 0.50);
    ANF_CHECK(s_mse < s_mm);

    auto ov = parse_layer_override_spec("*head*:method=percentile,percentile=99.9,weight=per_channel_mse");
    ANF_CHECK(ov.pattern == "*head*");
    ANF_CHECK(ov.act_method.has_value() && *ov.act_method == ActCalibMethod::Percentile);
    ANF_CHECK(ov.percentile.has_value() && std::fabs(*ov.percentile - 99.9) < 1e-6);
    ANF_CHECK(ov.weight_method.has_value() && *ov.weight_method == WeightQuantMethod::PerChannelMSE);
    ANF_CHECK(matches_layer_pattern(ov.pattern, "det_head_0", "out0", "Conv"));
    ANF_CHECK(matches_layer_pattern("op:Add", "add_3", "t3", "Add"));
    ANF_CHECK(!matches_layer_pattern("op:Add", "conv_3", "t3", "Conv"));
    std::cout << "[PASS] test_quant_methods_and_overrides\n";
}

static void test_unified_classification_bn_add_vm() {
    // Build a synthetic classification ONNX with Conv + BN + Relu -> Conv + Add (mismatched scales!) + Relu -> GAP -> Flatten -> Gemm
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_unified_cls";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "synth_cls_bn_add.onnx";
    auto quant_dir = tmp_dir / "quant_out";
    auto bundle_dir = tmp_dir / "bundle_out";
    auto dump_npz = tmp_dir / "dequant_out.npz";

    std::vector<uint8_t> graph;
    pb_emit::write_str(graph, 2, "synth_cls_bn_add");

    const int C = 16, H = 8, W = 8, NUM_CLS = 16;
    auto vi_in = pb_emit::make_value_info("input", {1, C, H, W});
    pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

    // Conv1: 3x3, C->C + BN + Relu
    std::vector<float> w1(static_cast<size_t>(C) * C * 9, 0.0f);
    for (int o = 0; o < C; ++o) {
        for (int i = 0; i < C; ++i) {
            for (int k = 0; k < 9; ++k) {
                w1[(static_cast<size_t>(o) * C + i) * 9 + k] =
                    ((o == i && k == 4) ? 0.6f : 0.0f) + ((o * 5 + i * 3 + k) % 7 - 3) * 0.02f;
            }
        }
    }
    std::vector<float> b1(C, 0.1f);
    std::vector<float> bn_g(C, 1.2f), bn_b(C, 0.05f), bn_m(C, 0.02f), bn_v(C, 0.8f);
    // Conv2: 1x1, C->C with 6x larger scale to force Add scale mismatch!
    std::vector<float> w2(static_cast<size_t>(C) * C, 0.0f);
    for (int o = 0; o < C; ++o) {
        for (int i = 0; i < C; ++i) {
            w2[static_cast<size_t>(o) * C + i] = ((o == i) ? 3.2f : ((o + i) % 5 - 2) * 0.12f);
        }
    }
    std::vector<float> b2(C, -0.2f);
    // Gemm: [NUM_CLS, C]
    std::vector<float> w3(static_cast<size_t>(NUM_CLS) * C, 0.0f);
    for (int o = 0; o < NUM_CLS; ++o) {
        for (int i = 0; i < C; ++i) {
            w3[static_cast<size_t>(o) * C + i] = ((o == i) ? 0.8f : ((o * 3 + i) % 5 - 2) * 0.05f);
        }
    }
    std::vector<float> b3(NUM_CLS, 0.05f);

    auto add_init = [&](const std::string& name, const std::vector<int64_t>& dims, const std::vector<float>& vals) {
        auto t = pb_emit::make_float_tensor(name, dims, vals);
        pb_emit::write_bytes(graph, 5, t.data(), t.size());
    };
    add_init("w1", {C, C, 3, 3}, w1);
    add_init("b1", {C}, b1);
    add_init("bn_g", {C}, bn_g);
    add_init("bn_b", {C}, bn_b);
    add_init("bn_m", {C}, bn_m);
    add_init("bn_v", {C}, bn_v);
    add_init("w2", {C, C, 1, 1}, w2);
    add_init("b2", {C}, b2);
    add_init("w3", {NUM_CLS, C}, w3);
    add_init("b3", {NUM_CLS}, b3);

    auto add_node = [&](const std::vector<uint8_t>& n) { pb_emit::write_bytes(graph, 1, n.data(), n.size()); };
    add_node(pb_emit::make_node("Conv", "conv1", {"input", "w1", "b1"}, {"c1"}, {
        pb_emit::make_attr_ints("kernel_shape", {3, 3}),
        pb_emit::make_attr_ints("strides", {1, 1}),
        pb_emit::make_attr_ints("pads", {1, 1, 1, 1}),
    }));
    add_node(pb_emit::make_node("BatchNormalization", "bn1", {"c1", "bn_g", "bn_b", "bn_m", "bn_v"}, {"b1_out"}));
    add_node(pb_emit::make_node("Relu", "relu1", {"b1_out"}, {"r1"}));
    add_node(pb_emit::make_node("Conv", "conv2", {"r1", "w2", "b2"}, {"c2"}, {
        pb_emit::make_attr_ints("kernel_shape", {1, 1}),
        pb_emit::make_attr_ints("strides", {1, 1}),
        pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
    }));
    add_node(pb_emit::make_node("Add", "add1", {"r1", "c2"}, {"a1"}));
    add_node(pb_emit::make_node("Relu", "relu2", {"a1"}, {"r2"}));
    add_node(pb_emit::make_node("GlobalAveragePool", "gap1", {"r2"}, {"g1"}));
    add_node(pb_emit::make_node("Flatten", "flat1", {"g1"}, {"f1"}));
    {
        std::vector<uint8_t> attr_tb;
        pb_emit::write_str(attr_tb, 1, "transB");
        pb_emit::write_int(attr_tb, 3, 1);
        pb_emit::write_int(attr_tb, 20, 2);  // INT
        add_node(pb_emit::make_node("Gemm", "fc1", {"f1", "w3", "b3"}, {"logits"}, {attr_tb}));
    }

    auto vi_out = pb_emit::make_value_info("logits", {1, NUM_CLS});
    pb_emit::write_bytes(graph, 12, vi_out.data(), vi_out.size());

    std::vector<uint8_t> model_bytes;
    pb_emit::write_int(model_bytes, 1, 8);
    pb_emit::write_bytes(model_bytes, 7, graph.data(), graph.size());
    {
        std::vector<uint8_t> oi;
        pb_emit::write_int(oi, 2, 13);
        pb_emit::write_bytes(model_bytes, 8, oi.data(), oi.size());
    }
    {
        std::ofstream ofs(onnx_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(model_bytes.data()), static_cast<std::streamsize>(model_bytes.size()));
    }

    // Create 3-sample calibration batch .npy
    std::vector<float> batch(static_cast<size_t>(3) * C * H * W);
    for (size_t i = 0; i < batch.size(); ++i) {
        batch[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.13) * 1.5);
    }
    auto calib_path = tmp_dir / "calib_3.npy";
    write_npy(calib_path.string(), "<f4", {3, C, H, W}, batch.data(), batch.size() * sizeof(float));

    // Stage 1: anf quantize (MSE + per_channel_mse + dump outputs)
    QuantConfig qcfg;
    qcfg.pipeline = "auto";
    qcfg.calib_path = calib_path.string();
    qcfg.act_method = ActCalibMethod::MSE;
    qcfg.weight_method = WeightQuantMethod::PerChannelMSE;
    qcfg.dump_outputs_path = dump_npz.string();
    auto qout = quantize_onnx_model(onnx_path.string(), quant_dir.string(), qcfg);
    ANF_CHECK(qout.at("ok").as_bool());
    ANF_CHECK(qout.at("summary").at("pipeline").as_string() == "classification");
    ANF_CHECK_EQ(qout.at("summary").at("calib_samples").as_int(), 3);
    ANF_CHECK(qout.at("summary").at("output_sqnr_db").as_double() > 25.0);
    ANF_CHECK(std::filesystem::exists(quant_dir / "quant_profile.json"));
    ANF_CHECK(std::filesystem::exists(quant_dir / "quant_report.json"));
    ANF_CHECK(std::filesystem::exists(quant_dir / "quant_report.md"));
    ANF_CHECK(std::filesystem::exists(dump_npz));
    auto dumped = read_npz(dump_npz.string());
    ANF_CHECK_EQ(dumped.size(), 6u);  // 3 samples * (dequant + fp32)

    // Stage 2: compile using frozen quant_profile.json and verify bit-exact on AnfVm!
    CompileOptions copts;
    copts.onnx_path = onnx_path.string();
    copts.out_dir = bundle_dir.string();
    copts.sample_path = calib_path.string();
    copts.quant_profile_path = (quant_dir / "quant_profile.json").string();
    auto manifest = compile_kv260(copts);
    ANF_CHECK(manifest.contains("quant_summary"));
    auto vm = verify_bundle_vm(bundle_dir.string());
    ANF_CHECK(vm.at("passed").as_bool());

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_unified_classification_bn_add_vm (output SQNR="
              << qout.at("summary").at("output_sqnr_db").as_double() << " dB, VM=PASS)\n";
}

static void test_m3_cle_bias_correction_and_sensitivity() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_m3_cle_bc_sens";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "imbalanced_2conv.onnx";
    auto q_base_dir = tmp_dir / "q_base";
    auto q_m3_dir = tmp_dir / "q_m3";
    auto bundle_dir = tmp_dir / "bundle";

    std::vector<uint8_t> graph;
    pb_emit::write_str(graph, 2, "imbalanced_2conv");
    const int C = 16, H = 8, W = 8;
    auto vi_in = pb_emit::make_value_info("x", {1, C, H, W});
    pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

    // Conv1 has 40x channel imbalance (ch 0 = 8.0, ch 1..15 = 0.2), Conv2 inverts it (ch 0 = 0.05, ch 1..15 = 2.0)
    std::vector<float> w1(static_cast<size_t>(C) * C, 0.0f);
    std::vector<float> b1(C, 0.0f);
    std::vector<float> w2(static_cast<size_t>(C) * C, 0.0f);
    std::vector<float> b2(C, 0.0f);
    for (int o = 0; o < C; ++o) {
        float g1 = (o == 0) ? 8.0f : 0.2f;
        b1[o] = 0.1f * g1;
        for (int i = 0; i < C; ++i) {
            w1[static_cast<size_t>(o) * C + i] = ((o == i) ? 1.0f : 0.05f) * g1;
            float g2 = (i == 0) ? 0.05f : 2.0f;
            w2[static_cast<size_t>(o) * C + i] = ((o == i) ? 1.0f : ((o + i) % 3 - 1) * 0.1f) * g2;
        }
        b2[o] = 0.05f * static_cast<float>(o - 7);
    }
    auto add_init = [&](const std::string& n, const std::vector<int64_t>& d, const std::vector<float>& v) {
        auto t = pb_emit::make_float_tensor(n, d, v);
        pb_emit::write_bytes(graph, 5, t.data(), t.size());
    };
    add_init("w1", {C, C, 1, 1}, w1);
    add_init("b1", {C}, b1);
    add_init("w2", {C, C, 1, 1}, w2);
    add_init("b2", {C}, b2);

    auto c1 = pb_emit::make_node("Conv", "conv1", {"x", "w1", "b1"}, {"c1"}, {
        pb_emit::make_attr_ints("kernel_shape", {1, 1}),
        pb_emit::make_attr_ints("strides", {1, 1}),
        pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
    });
    auto r1 = pb_emit::make_node("Relu", "relu1", {"c1"}, {"r1"});
    auto c2 = pb_emit::make_node("Conv", "conv2", {"r1", "w2", "b2"}, {"y"}, {
        pb_emit::make_attr_ints("kernel_shape", {1, 1}),
        pb_emit::make_attr_ints("strides", {1, 1}),
        pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
    });
    pb_emit::write_bytes(graph, 1, c1.data(), c1.size());
    pb_emit::write_bytes(graph, 1, r1.data(), r1.size());
    pb_emit::write_bytes(graph, 1, c2.data(), c2.size());

    auto vi_out = pb_emit::make_value_info("y", {1, C, H, W});
    pb_emit::write_bytes(graph, 12, vi_out.data(), vi_out.size());
    std::vector<uint8_t> model_bytes;
    pb_emit::write_int(model_bytes, 1, 8);
    pb_emit::write_bytes(model_bytes, 7, graph.data(), graph.size());
    {
        std::vector<uint8_t> oi;
        pb_emit::write_int(oi, 2, 13);
        pb_emit::write_bytes(model_bytes, 8, oi.data(), oi.size());
    }
    {
        std::ofstream ofs(onnx_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(model_bytes.data()), static_cast<std::streamsize>(model_bytes.size()));
    }

    // 4-sample calibration batch
    std::vector<float> batch(static_cast<size_t>(4) * C * H * W);
    for (size_t i = 0; i < batch.size(); ++i) {
        batch[i] = static_cast<float>(std::cos(static_cast<double>(i) * 0.17) + 0.5);
    }
    auto calib_path = tmp_dir / "calib4.npy";
    write_npy(calib_path.string(), "<f4", {4, C, H, W}, batch.data(), batch.size() * sizeof(float));

    QuantConfig base_cfg;
    base_cfg.pipeline = "detection";
    base_cfg.calib_path = calib_path.string();
    base_cfg.act_method = ActCalibMethod::MinMax;
    auto base_res = quantize_onnx_model(onnx_path.string(), q_base_dir.string(), base_cfg);

    QuantConfig m3_cfg = base_cfg;
    m3_cfg.cle = true;
    m3_cfg.bias_correction = true;
    m3_cfg.sensitivity_scan = true;
    auto m3_res = quantize_onnx_model(onnx_path.string(), q_m3_dir.string(), m3_cfg);

    double sqnr_base = base_res.at("summary").at("output_sqnr_db").as_double();
    double sqnr_m3 = m3_res.at("summary").at("output_sqnr_db").as_double();
    ANF_CHECK(sqnr_m3 > sqnr_base + 5.0);  // CLE + BC dramatically improves imbalanced channels!
    ANF_CHECK(m3_res.at("summary").at("sensitivity_scanned").as_bool());
    const auto& larr = m3_res.at("report").at("layers").as_array();
    ANF_CHECK(larr[0].contains("sensitivity_sqnr_db"));
    ANF_CHECK(larr[0].contains("suggestion"));

    // Compile with frozen CLE+BC quant_profile and verify bit-exact on AnfVm!
    CompileOptions copts;
    copts.onnx_path = onnx_path.string();
    copts.out_dir = bundle_dir.string();
    copts.pipeline = "detection";
    copts.sample_path = calib_path.string();
    copts.quant_profile_path = (q_m3_dir / "quant_profile.json").string();
    (void)compile_kv260(copts);
    ANF_CHECK(verify_bundle_vm(bundle_dir.string()).at("passed").as_bool());

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_m3_cle_bias_correction_and_sensitivity (base=" << sqnr_base
              << " dB -> CLE+BC=" << sqnr_m3 << " dB, VM=PASS)\n";
}

static void test_m4_qdq_symmetric_import_and_asymmetric_reject() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_m4_qdq";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_sym = tmp_dir / "qdq_sym.onnx";
    auto onnx_asym = tmp_dir / "qdq_asym.onnx";
    auto q_dir = tmp_dir / "q_out";
    auto b_dir = tmp_dir / "b_out";

    auto make_int8_tensor = [](const std::string& name, const std::vector<int64_t>& dims, const std::vector<int8_t>& vals) {
        std::vector<uint8_t> t;
        for (int64_t d : dims) pb_emit::write_int(t, 1, d);
        pb_emit::write_int(t, 2, 3);  // INT8
        pb_emit::write_str(t, 8, name);
        pb_emit::write_bytes(t, 9, vals.data(), vals.size());
        return t;
    };

    auto build_qdq_onnx = [&](const std::filesystem::path& out_p, int8_t zp_val) {
        std::vector<uint8_t> graph;
        pb_emit::write_str(graph, 2, "qdq_net");
        const int C = 16, H = 8, W = 8;
        auto vi_in = pb_emit::make_value_info("x", {1, C, H, W});
        pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

        std::vector<int8_t> wq(static_cast<size_t>(C) * C, 0);
        std::vector<float> w_sc(C, 0.01f);
        for (int o = 0; o < C; ++o) {
            w_sc[o] = 0.008f + 0.001f * static_cast<float>(o % 4);
            for (int i = 0; i < C; ++i) {
                wq[static_cast<size_t>(o) * C + i] = static_cast<int8_t>((o == i) ? 80 : ((o + i) % 5 - 2) * 5);
            }
        }
        std::vector<float> b(C, 0.05f);

        auto add_t = [&](const std::vector<uint8_t>& td) { pb_emit::write_bytes(graph, 5, td.data(), td.size()); };
        add_t(pb_emit::make_float_tensor("s_in", {1}, {0.02f}));
        add_t(make_int8_tensor("z_in", {1}, {zp_val}));
        add_t(make_int8_tensor("w_i8", {C, C, 1, 1}, wq));
        add_t(pb_emit::make_float_tensor("w_sc", {C}, w_sc));
        add_t(make_int8_tensor("w_zp", {C}, std::vector<int8_t>(C, 0)));
        add_t(pb_emit::make_float_tensor("b_fp", {C}, b));
        add_t(pb_emit::make_float_tensor("s_out", {1}, {0.03f}));
        add_t(make_int8_tensor("z_out", {1}, {0}));

        auto add_n = [&](const std::vector<uint8_t>& nd) { pb_emit::write_bytes(graph, 1, nd.data(), nd.size()); };
        add_n(pb_emit::make_node("QuantizeLinear", "q_in", {"x", "s_in", "z_in"}, {"x_q"}));
        add_n(pb_emit::make_node("DequantizeLinear", "dq_in", {"x_q", "s_in", "z_in"}, {"x_dq"}));
        add_n(pb_emit::make_node("DequantizeLinear", "dq_w", {"w_i8", "w_sc", "w_zp"}, {"w_dq"}));
        add_n(pb_emit::make_node("Conv", "conv0", {"x_dq", "w_dq", "b_fp"}, {"c0"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        }));
        add_n(pb_emit::make_node("Relu", "relu0", {"c0"}, {"r0"}));
        add_n(pb_emit::make_node("QuantizeLinear", "q_out", {"r0", "s_out", "z_out"}, {"y_q"}));
        add_n(pb_emit::make_node("DequantizeLinear", "dq_out", {"y_q", "s_out", "z_out"}, {"y"}));

        auto vi_out = pb_emit::make_value_info("y", {1, C, H, W});
        pb_emit::write_bytes(graph, 12, vi_out.data(), vi_out.size());

        std::vector<uint8_t> mb;
        pb_emit::write_int(mb, 1, 8);
        pb_emit::write_bytes(mb, 7, graph.data(), graph.size());
        {
            std::vector<uint8_t> oi;
            pb_emit::write_int(oi, 2, 13);
            pb_emit::write_bytes(mb, 8, oi.data(), oi.size());
        }
        std::ofstream ofs(out_p, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(mb.data()), static_cast<std::streamsize>(mb.size()));
    };

    build_qdq_onnx(onnx_sym, 0);
    build_qdq_onnx(onnx_asym, 12);

    // 1. Asymmetric QDQ must be caught by both preflight and quantizer
    auto m_asym = onnx::load_onnx(onnx_asym.string());
    auto chk_asym = check_compatibility(m_asym, "detection");
    ANF_CHECK(!chk_asym.at("compatible").as_bool());
    ANF_CHECK(chk_asym.at("issues").as_array()[0].at("reason_key").as_string() == "compat.reason.qdq_asymmetric");

    // 2. Symmetric QDQ imports cleanly, preserves QAT scales, and passes AnfVm bit-exact!
    QuantConfig qcfg;
    qcfg.pipeline = "detection";
    auto qres = quantize_onnx_model(onnx_sym.string(), q_dir.string(), qcfg);
    ANF_CHECK(qres.at("ok").as_bool());
    const auto& l0 = qres.at("report").at("layers").as_array()[0];
    ANF_CHECK(l0.at("method_used").as_string() == "qdq_import");
    ANF_CHECK(std::fabs(l0.at("out_scale").as_double() - 0.03) < 1e-6);

    CompileOptions copts;
    copts.onnx_path = onnx_sym.string();
    copts.out_dir = b_dir.string();
    copts.pipeline = "detection";
    copts.quant_profile_path = (q_dir / "quant_profile.json").string();
    (void)compile_kv260(copts);
    ANF_CHECK(verify_bundle_vm(b_dir.string()).at("passed").as_bool());

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_m4_qdq_symmetric_import_and_asymmetric_reject (QDQ scale=0.03, VM=PASS)\n";
}

#include "anf/quant_cache.hpp"

static void test_sha256_and_incremental_quant_cache() {
    // 1. NIST SHA-256 test vectors
    ANF_CHECK(sha256_str("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    ANF_CHECK(sha256_str("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_quant_cache";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "chain12.onnx";
    auto cache_dir = tmp_dir / "cache";
    auto calib_path = tmp_dir / "calib.npy";

    // Build a 12-layer Conv+Relu chain (C=16, H=8, W=8) so strided checkpoints are created
    constexpr int kLayers = 12;
    constexpr int C = 16, H = 8, W = 8;
    {
        std::vector<uint8_t> graph;
        pb_emit::write_str(graph, 2, "chain12");
        auto vi_in = pb_emit::make_value_info("x", {1, C, H, W});
        pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());

        std::string cur = "x";
        for (int i = 0; i < kLayers; ++i) {
            std::vector<float> w(C * C, 0.0f);
            for (int oc = 0; oc < C; ++oc) {
                for (int ic = 0; ic < C; ++ic) {
                    int idx = (i + 1) * 131 + oc * 17 + ic * 7;
                    w[oc * C + ic] = ((idx % 19) - 9) * 0.03f;
                }
                w[oc * C + oc] += 0.4f;
            }
            std::vector<float> b(C, 0.01f * static_cast<float>(i % 3));
            std::string wn = "w" + std::to_string(i);
            std::string bn = "b" + std::to_string(i);
            auto tw = pb_emit::make_float_tensor(wn, {C, C, 1, 1}, w);
            auto tb = pb_emit::make_float_tensor(bn, {C}, b);
            pb_emit::write_bytes(graph, 5, tw.data(), tw.size());
            pb_emit::write_bytes(graph, 5, tb.data(), tb.size());

            std::string co = "c" + std::to_string(i);
            std::string ro = (i + 1 == kLayers) ? "y" : ("r" + std::to_string(i));
            auto nc = pb_emit::make_node("Conv", "conv_" + std::to_string(i), {cur, wn, bn}, {co}, {
                pb_emit::make_attr_ints("kernel_shape", {1, 1}),
                pb_emit::make_attr_ints("strides", {1, 1}),
                pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
            });
            auto nr = pb_emit::make_node("Relu", "relu_" + std::to_string(i), {co}, {ro});
            pb_emit::write_bytes(graph, 1, nc.data(), nc.size());
            pb_emit::write_bytes(graph, 1, nr.data(), nr.size());
            cur = ro;
        }
        auto vi_out = pb_emit::make_value_info("y", {1, C, H, W});
        pb_emit::write_bytes(graph, 12, vi_out.data(), vi_out.size());

        std::vector<uint8_t> mb;
        pb_emit::write_int(mb, 1, 8);
        pb_emit::write_bytes(mb, 7, graph.data(), graph.size());
        std::vector<uint8_t> oi;
        pb_emit::write_int(oi, 2, 13);
        pb_emit::write_bytes(mb, 8, oi.data(), oi.size());
        std::ofstream ofs(onnx_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(mb.data()), static_cast<std::streamsize>(mb.size()));
    }

    // Write 2-sample calibration .npy [2, C, H, W]
    {
        std::vector<float> xs(2 * C * H * W);
        for (size_t k = 0; k < xs.size(); ++k) {
            xs[k] = std::sin(static_cast<float>(k) * 0.13f) * 1.2f;
        }
        write_npy(calib_path.string(), "<f4", {2, C, H, W}, xs.data(), xs.size() * sizeof(float));
    }

    auto model = onnx::load_onnx(onnx_path.string());
    std::map<std::string, std::vector<int64_t>> shapes;
    onnx::infer_shapes(model, shapes);

    auto assert_bit_exact = [](const QuantExecutionResult& a, const QuantExecutionResult& b) {
        ANF_CHECK_EQ(a.profile.layers.size(), b.profile.layers.size());
        ANF_CHECK_EQ(a.report.layers.size(), b.report.layers.size());
        for (size_t i = 0; i < a.profile.layers.size(); ++i) {
            const auto& la = a.profile.layers[i];
            const auto& lb = b.profile.layers[i];
            ANF_CHECK(std::fabs(la.out_scale - lb.out_scale) == 0.0);
            ANF_CHECK_EQ(la.shift, lb.shift);
            ANF_CHECK(la.scales_u8 == lb.scales_u8);
            ANF_CHECK(la.bias_i32 == lb.bias_i32);
            const auto& ma = a.report.layers[i];
            const auto& mb = b.report.layers[i];
            ANF_CHECK(std::fabs(ma.sqnr_db - mb.sqnr_db) < 1e-12);
            ANF_CHECK(std::fabs(ma.cosine_sim - mb.cosine_sim) < 1e-12);
        }
    };

    // 2. Cold run -> miss
    QuantConfig cfg_base;
    cfg_base.pipeline = "detection";
    cfg_base.calib_path = calib_path.string();
    cfg_base.act_method = ActCalibMethod::MinMax;
    cfg_base.cache_dir = cache_dir.string();
    auto r_cold = run_quantization(model, shapes, cfg_base, onnx_path.string());
    ANF_CHECK(r_cold.report.cache_status == "miss");
    ANF_CHECK(!r_cold.report.cache_fp32_hit);
    ANF_CHECK_EQ(r_cold.report.cache_reused_layers, 0);

    // 3. Identical re-run -> full_hit (bit-exact)
    auto r_full = run_quantization(model, shapes, cfg_base, onnx_path.string());
    ANF_CHECK(r_full.report.cache_status == "full_hit");
    ANF_CHECK(r_full.report.cache_fp32_hit);
    ANF_CHECK_EQ(r_full.report.cache_reused_layers, kLayers);
    assert_bit_exact(r_cold, r_full);

    // 4. Global method switch minmax -> percentile -> fp32_hit (bit-exact vs --no-cache)
    QuantConfig cfg_pct = cfg_base;
    cfg_pct.act_method = ActCalibMethod::Percentile;
    cfg_pct.percentile = 99.5;
    auto r_pct_inc = run_quantization(model, shapes, cfg_pct, onnx_path.string());
    ANF_CHECK(r_pct_inc.report.cache_status == "fp32_hit");
    ANF_CHECK(r_pct_inc.report.cache_fp32_hit);
    QuantConfig cfg_pct_fresh = cfg_pct;
    cfg_pct_fresh.no_cache = true;
    cfg_pct_fresh.cache_dir.clear();
    auto r_pct_ref = run_quantization(model, shapes, cfg_pct_fresh, onnx_path.string());
    assert_bit_exact(r_pct_inc, r_pct_ref);

    // 5. Late single-layer override WITHOUT bias_correction -> partial_hit (bit-exact vs fresh)
    // First warm cache with cfg_base
    (void)run_quantization(model, shapes, cfg_base, onnx_path.string());
    QuantConfig cfg_late = cfg_base;
    cfg_late.overrides.push_back(parse_layer_override_spec("conv_10:method=percentile,percentile=99.0"));
    auto r_late_inc = run_quantization(model, shapes, cfg_late, onnx_path.string());
    ANF_CHECK(r_late_inc.report.cache_status == "partial_hit");
    ANF_CHECK(r_late_inc.report.cache_reused_layers > 0);
    ANF_CHECK(r_late_inc.report.cache_reused_layers <= 10);
    QuantConfig cfg_late_fresh = cfg_late;
    cfg_late_fresh.no_cache = true;
    cfg_late_fresh.cache_dir.clear();
    auto r_late_ref = run_quantization(model, shapes, cfg_late_fresh, onnx_path.string());
    assert_bit_exact(r_late_inc, r_late_ref);

    // 6. Late single-layer override WITH bias_correction=true -> partial_hit (bit-exact vs fresh)
    QuantConfig cfg_bc = cfg_base;
    cfg_bc.bias_correction = true;
    auto r_bc_warm = run_quantization(model, shapes, cfg_bc, onnx_path.string());
    (void)r_bc_warm;
    QuantConfig cfg_bc_late = cfg_bc;
    cfg_bc_late.overrides.push_back(parse_layer_override_spec("conv_9:method=percentile,percentile=98.5"));
    auto r_bc_inc = run_quantization(model, shapes, cfg_bc_late, onnx_path.string());
    ANF_CHECK(r_bc_inc.report.cache_status == "partial_hit");
    ANF_CHECK(r_bc_inc.report.cache_reused_layers > 0);
    QuantConfig cfg_bc_fresh = cfg_bc_late;
    cfg_bc_fresh.no_cache = true;
    cfg_bc_fresh.cache_dir.clear();
    auto r_bc_ref = run_quantization(model, shapes, cfg_bc_fresh, onnx_path.string());
    assert_bit_exact(r_bc_inc, r_bc_ref);

    // 7. --no-cache bypasses reads -> miss
    QuantConfig cfg_nc = cfg_base;
    cfg_nc.no_cache = true;
    auto r_nc = run_quantization(model, shapes, cfg_nc, onnx_path.string());
    ANF_CHECK(r_nc.report.cache_status == "miss");
    ANF_CHECK(!r_nc.report.cache_fp32_hit);

    // 8. Corrupt every cache file -> graceful recovery with zero crash
    for (const auto& entry : std::filesystem::directory_iterator(cache_dir)) {
        std::ofstream ofs(entry.path(), std::ios::binary | std::ios::trunc);
        ofs << "CORRUPTED!";
    }
    auto r_rec = run_quantization(model, shapes, cfg_base, onnx_path.string());
    ANF_CHECK(r_rec.report.cache_status == "miss");
    assert_bit_exact(r_cold, r_rec);

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_sha256_and_incremental_quant_cache (reused=" << r_late_inc.report.cache_reused_layers << "/" << kLayers << ", bc_reused=" << r_bc_inc.report.cache_reused_layers << "/" << kLayers << ")\n";
}

static void test_ooc_bit_exact_parity() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_ooc_parity";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "branch_net.onnx";
    auto calib_path = tmp_dir / "calib4.npy";
    auto cache_off = tmp_dir / "cache_off";
    auto cache_on = tmp_dir / "cache_on";

    constexpr int C = 32;
    constexpr int H = 8;
    constexpr int W = 8;
    constexpr int N = 4;

    // Build a multi-branch graph: x -> conv0 -> relu0 -> split(b0, b1);
    // b0 -> conv_a -> relu_a; b1 -> conv_b -> relu_b; concat(a, b) -> conv_out -> relu_out
    {
        auto make_w = [&](int seed, int co, int ci, int kh, int kw) {
            std::vector<float> w(static_cast<size_t>(co) * ci * kh * kw, 0.0f);
            for (int oc = 0; oc < co; ++oc) {
                for (int ic = 0; ic < ci; ++ic) {
                    for (int y = 0; y < kh; ++y) {
                        for (int x = 0; x < kw; ++x) {
                            size_t idx = ((static_cast<size_t>(oc) * ci + ic) * kh + y) * kw + x;
                            int h = seed * 97 + oc * 31 + ic * 13 + y * 7 + x * 3;
                            w[idx] = ((h % 23) - 11) * 0.025f;
                        }
                    }
                    if (oc < ci && kh == 1 && kw == 1) w[static_cast<size_t>(oc) * ci + oc] += 0.35f;
                }
            }
            return w;
        };
        auto make_b = [&](int seed, int co) {
            std::vector<float> b(static_cast<size_t>(co), 0.0f);
            for (int oc = 0; oc < co; ++oc) b[static_cast<size_t>(oc)] = ((seed * 17 + oc * 5) % 9 - 4) * 0.01f;
            return b;
        };

        std::vector<uint8_t> graph;
        auto vi_in = pb_emit::make_value_info("x", {1, C, H, W});
        pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());
        pb_emit::write_str(graph, 2, "ooc_branch_net");

        auto make_attr_int = [](const std::string& name, int64_t v) {
            std::vector<uint8_t> a;
            pb_emit::write_str(a, 1, name);
            pb_emit::write_int(a, 3, v);
            pb_emit::write_int(a, 20, 2);  // INT
            return a;
        };
        auto add_init_f = [&](const std::string& name, const std::vector<int64_t>& sh, const std::vector<float>& vals) {
            auto t = pb_emit::make_float_tensor(name, sh, vals);
            pb_emit::write_bytes(graph, 5, t.data(), t.size());
        };
        auto add_init_i = [&](const std::string& name, const std::vector<int64_t>& vals) {
            std::vector<uint8_t> t;
            pb_emit::write_int(t, 1, static_cast<int64_t>(vals.size()));
            pb_emit::write_int(t, 2, 7);  // INT64
            pb_emit::write_str(t, 8, name);
            pb_emit::write_bytes(t, 9, vals.data(), vals.size() * sizeof(int64_t));
            pb_emit::write_bytes(graph, 5, t.data(), t.size());
        };

        add_init_f("w0", {C, C, 1, 1}, make_w(1, C, C, 1, 1));
        add_init_f("b0", {C}, make_b(1, C));
        add_init_i("sp", {C / 2, C / 2});
        add_init_f("wa", {C / 2, C / 2, 1, 1}, make_w(2, C / 2, C / 2, 1, 1));
        add_init_f("ba", {C / 2}, make_b(2, C / 2));
        add_init_f("wb", {C / 2, C / 2, 1, 1}, make_w(3, C / 2, C / 2, 1, 1));
        add_init_f("bb", {C / 2}, make_b(3, C / 2));
        add_init_f("wo", {C, C, 1, 1}, make_w(4, C, C, 1, 1));
        add_init_f("bo", {C}, make_b(4, C));

        auto push_node = [&](const std::vector<uint8_t>& n) {
            pb_emit::write_bytes(graph, 1, n.data(), n.size());
        };
        push_node(pb_emit::make_node("Conv", "conv0", {"x", "w0", "b0"}, {"c0"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        }));
        push_node(pb_emit::make_node("Relu", "relu0", {"c0"}, {"r0"}));
        push_node(pb_emit::make_node("Split", "split0", {"r0", "sp"}, {"s0", "s1"}, {
            make_attr_int("axis", 1),
        }));
        push_node(pb_emit::make_node("Conv", "conv_a", {"s0", "wa", "ba"}, {"ca"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        }));
        push_node(pb_emit::make_node("Relu", "relu_a", {"ca"}, {"ra"}));
        push_node(pb_emit::make_node("Conv", "conv_b", {"s1", "wb", "bb"}, {"cb"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        }));
        push_node(pb_emit::make_node("Relu", "relu_b", {"cb"}, {"rb"}));
        push_node(pb_emit::make_node("Concat", "concat0", {"ra", "rb"}, {"cat"}, {
            make_attr_int("axis", 1),
        }));
        push_node(pb_emit::make_node("Conv", "conv_out", {"cat", "wo", "bo"}, {"co"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        }));
        push_node(pb_emit::make_node("Relu", "relu_out", {"co"}, {"y"}));

        auto vi_out = pb_emit::make_value_info("y", {1, C, H, W});
        pb_emit::write_bytes(graph, 12, vi_out.data(), vi_out.size());

        std::vector<uint8_t> mb;
        pb_emit::write_int(mb, 1, 8);
        pb_emit::write_bytes(mb, 7, graph.data(), graph.size());
        std::vector<uint8_t> oi;
        pb_emit::write_int(oi, 2, 13);
        pb_emit::write_bytes(mb, 8, oi.data(), oi.size());
        std::ofstream ofs(onnx_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(mb.data()), static_cast<std::streamsize>(mb.size()));
    }

    // Write 4-sample calibration .npy [4, C, H, W]
    {
        std::vector<float> xs(static_cast<size_t>(N) * C * H * W);
        for (size_t k = 0; k < xs.size(); ++k) {
            xs[k] = std::sin(static_cast<float>(k) * 0.17f) * 1.4f +
                    std::cos(static_cast<float>(k) * 0.05f) * 0.4f;
        }
        write_npy(calib_path.string(), "<f4", {N, C, H, W}, xs.data(), xs.size() * sizeof(float));
    }

    auto model = onnx::load_onnx(onnx_path.string());
    std::map<std::string, std::vector<int64_t>> shapes;
    onnx::infer_shapes(model, shapes);

    QuantConfig cfg_off;
    cfg_off.pipeline = "detection";
    cfg_off.calib_path = calib_path.string();
    cfg_off.act_method = ActCalibMethod::EntropyKL;
    cfg_off.weight_method = WeightQuantMethod::PerChannelMSE;
    cfg_off.bias_correction = true;
    cfg_off.sensitivity_scan = true;
    cfg_off.cache_dir = cache_off.string();
    cfg_off.no_cache = true;
    cfg_off.ooc_parallel = false;

    QuantConfig cfg_on = cfg_off;
    cfg_on.cache_dir = cache_on.string();
    cfg_on.ooc_parallel = true;

    QuantConfig cfg_cap = cfg_off;
    cfg_cap.cache_dir = (tmp_dir / "cache_cap").string();
    cfg_cap.ooc_parallel = true;
    cfg_cap.ooc_mem_mb = 64;

    auto r_off = run_quantization(model, shapes, cfg_off, onnx_path.string());
    auto r_on = run_quantization(model, shapes, cfg_on, onnx_path.string());
    auto r_cap = run_quantization(model, shapes, cfg_cap, onnx_path.string());

    auto check_pair = [&](const QuantExecutionResult& a, const QuantExecutionResult& b) {
        ANF_CHECK(a.report.sensitivity_scanned);
        ANF_CHECK(b.report.sensitivity_scanned);
        ANF_CHECK_EQ(a.profile.layers.size(), b.profile.layers.size());
        ANF_CHECK_EQ(a.report.layers.size(), b.report.layers.size());

        // Exact 0.0 byte-for-byte profile parity (ooc_parallel/ooc_mem_mb are not serialized into profile)
        {
            auto p_a = a.profile;
            auto p_b = b.profile;
            p_a.config.cache_dir.clear();
            p_b.config.cache_dir.clear();
            ANF_CHECK_EQ(p_a.to_json().dump(2), p_b.to_json().dump(2));
        }

        for (size_t i = 0; i < a.report.layers.size(); ++i) {
            const auto& la = a.profile.layers[i];
            const auto& lb = b.profile.layers[i];
            ANF_CHECK(la.out_scale == lb.out_scale);
            ANF_CHECK_EQ(la.shift, lb.shift);
            ANF_CHECK(la.scales_u8 == lb.scales_u8);
            ANF_CHECK(la.bias_i32 == lb.bias_i32);

            const auto& ma = a.report.layers[i];
            const auto& mb = b.report.layers[i];
            ANF_CHECK(ma.sqnr_db == mb.sqnr_db);
            ANF_CHECK(ma.cosine_sim == mb.cosine_sim);
            ANF_CHECK(ma.mse == mb.mse);
            ANF_CHECK(ma.mae == mb.mae);
            ANF_CHECK(ma.max_abs_err == mb.max_abs_err);
            ANF_CHECK_EQ(ma.has_sensitivity, mb.has_sensitivity);
            if (ma.has_sensitivity) {
                ANF_CHECK(ma.sensitivity_sqnr_db == mb.sensitivity_sqnr_db);
                ANF_CHECK(ma.sensitivity_cosine == mb.sensitivity_cosine);
            }
        }
    };
    check_pair(r_off, r_on);
    check_pair(r_off, r_cap);

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_ooc_bit_exact_parity (layers=" << r_on.report.layers.size() << ", cap64=PASS, 0.000E+000 exact)\n";
}

static void test_detection_add_relu_vm() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_det_add_relu";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "det_add_relu.onnx";
    auto out_dir = tmp_dir / "bundle";
    const int C = 16, H = 8, W = 8;

    {
        auto make_w = [&](int seed) {
            std::vector<float> w(static_cast<size_t>(C) * C, 0.0f);
            for (int oc = 0; oc < C; ++oc) {
                for (int ic = 0; ic < C; ++ic) {
                    int h = seed * 73 + oc * 29 + ic * 11;
                    w[static_cast<size_t>(oc) * C + ic] = ((h % 19) - 9) * 0.03f;
                }
                w[static_cast<size_t>(oc) * C + oc] += (oc % 2 == 0) ? -0.45f : 0.35f;
            }
            return w;
        };
        std::vector<float> b0(C, -0.2f), b1(C, -0.1f);
        std::vector<uint8_t> graph;
        auto vi_in = pb_emit::make_value_info("x", {1, C, H, W});
        pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());
        pb_emit::write_str(graph, 2, "det_add_relu_net");
        auto t_w0 = pb_emit::make_float_tensor("w0", {C, C, 1, 1}, make_w(1));
        auto t_b0 = pb_emit::make_float_tensor("b0", {C}, b0);
        auto t_w1 = pb_emit::make_float_tensor("w1", {C, C, 1, 1}, make_w(2));
        auto t_b1 = pb_emit::make_float_tensor("b1", {C}, b1);
        pb_emit::write_bytes(graph, 5, t_w0.data(), t_w0.size());
        pb_emit::write_bytes(graph, 5, t_b0.data(), t_b0.size());
        pb_emit::write_bytes(graph, 5, t_w1.data(), t_w1.size());
        pb_emit::write_bytes(graph, 5, t_b1.data(), t_b1.size());

        auto push_node = [&](const std::vector<uint8_t>& n) {
            pb_emit::write_bytes(graph, 1, n.data(), n.size());
        };
        // Branch 1: Conv -> TailAdd -> Relu
        push_node(pb_emit::make_node("Conv", "conv0", {"x", "w0", "b0"}, {"c0"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        }));
        push_node(pb_emit::make_node("Add", "tail_add", {"c0", "x"}, {"ta_raw"}));
        push_node(pb_emit::make_node("Relu", "tail_relu", {"ta_raw"}, {"ta_out"}));
        // Branch 2: Conv -> MaxPool -> standalone Add -> Relu
        push_node(pb_emit::make_node("Conv", "conv1", {"ta_out", "w1", "b1"}, {"c1"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        }));
        push_node(pb_emit::make_node("MaxPool", "mp1", {"c1"}, {"mp_out"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        }));
        push_node(pb_emit::make_node("Add", "standalone_add", {"mp_out", "x"}, {"sa_raw"}));
        push_node(pb_emit::make_node("Relu", "standalone_relu", {"sa_raw"}, {"y"}));

        auto vi_out = pb_emit::make_value_info("y", {1, C, H, W});
        pb_emit::write_bytes(graph, 12, vi_out.data(), vi_out.size());
        std::vector<uint8_t> mb;
        pb_emit::write_int(mb, 1, 8);
        pb_emit::write_bytes(mb, 7, graph.data(), graph.size());
        std::vector<uint8_t> oi;
        pb_emit::write_int(oi, 2, 13);
        pb_emit::write_bytes(mb, 8, oi.data(), oi.size());
        std::ofstream ofs(onnx_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(mb.data()), static_cast<std::streamsize>(mb.size()));
    }

    CompileOptions opts;
    opts.onnx_path = onnx_path.string();
    opts.out_dir = out_dir.string();
    opts.pipeline = "detection";
    opts.target = "kv260";
    register_builtin_targets();
    const auto* backend = TargetRegistry::instance().find("kv260");
    ANF_CHECK(backend != nullptr);
    (void)backend->compile(opts, nullptr);

    auto vres = verify_bundle_vm(out_dir.string());
    ANF_CHECK(vres.at("passed").as_bool());

    // Confirm golden output has no negative values (ReLU applied!)
    {
        std::ifstream ifs(out_dir / "golden.bin", std::ios::binary);
        std::vector<int8_t> gold((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        ANF_CHECK(!gold.empty());
        for (int8_t v : gold) {
            ANF_CHECK(v >= 0);
        }
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_detection_add_relu_vm (TailAdd + standalone Add ReLU exact VM parity)\n";
}

static void test_audit_binary_and_quant_safety() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_audit_safety";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    // 1. Overflow shape .npy header
    {
        std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (10000000000, 10000000000), }";
        while ((10 + hdr.size() + 1) % 64 != 0) hdr.push_back(' ');
        hdr.push_back('\n');
        std::vector<uint8_t> buf{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                 static_cast<uint8_t>(hdr.size() & 0xFF),
                                 static_cast<uint8_t>((hdr.size() >> 8) & 0xFF)};
        buf.insert(buf.end(), hdr.begin(), hdr.end());
        bool threw = false;
        try { (void)read_npy_bytes(buf.data(), buf.size()); }
        catch (const CompilerError& e) { threw = (e.diagnostic().code == "ANF_E_NPY_HEADER"); }
        ANF_CHECK(threw);
    }

    // 2. Huge digit string shape .npy header (std::stoll out_of_range -> CompilerError)
    {
        std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (99999999999999999999999999999,), }";
        while ((10 + hdr.size() + 1) % 64 != 0) hdr.push_back(' ');
        hdr.push_back('\n');
        std::vector<uint8_t> buf{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                 static_cast<uint8_t>(hdr.size() & 0xFF),
                                 static_cast<uint8_t>((hdr.size() >> 8) & 0xFF)};
        buf.insert(buf.end(), hdr.begin(), hdr.end());
        bool threw = false;
        try { (void)read_npy_bytes(buf.data(), buf.size()); }
        catch (const CompilerError& e) { threw = (e.diagnostic().code == "ANF_E_NPY_HEADER"); }
        ANF_CHECK(threw);
    }

    // 3. Corrupt checkpoint h*w*c overflow / oversized ne -> clean false return (no bad_alloc)
    {
        auto cp = tmp_dir / "bad.ckpt";
        std::string fp(64, 'a'), ph(64, 'b');
        {
            std::ofstream ofs(cp, std::ios::binary);
            const char magic[8] = {'A', 'N', 'F', 'Q', 'C', 'K', 'P', 'T'};
            const char emagic[8] = {'A', 'N', 'F', 'Q', 'E', 'N', 'D', '!'};
            uint32_t ver = kQuantCacheVersion;
            int32_t cut = 1;
            uint64_t ns = 1;
            ofs.write(magic, 8);
            ofs.write(reinterpret_cast<const char*>(&ver), 4);
            ofs.write(reinterpret_cast<const char*>(&cut), 4);
            ofs.write(reinterpret_cast<const char*>(&ns), 8);
            ofs.write(fp.data(), 64);
            ofs.write(ph.data(), 64);
            uint32_t n_fp = 1;
            uint32_t name_len = 1;
            int32_t h = 1000000, w = 1000000, c = 1000000;
            uint64_t ne = static_cast<uint64_t>(h) * static_cast<uint64_t>(w) * static_cast<uint64_t>(c);
            ofs.write(reinterpret_cast<const char*>(&n_fp), 4);
            ofs.write(reinterpret_cast<const char*>(&name_len), 4);
            ofs.write("t", 1);
            ofs.write(reinterpret_cast<const char*>(&h), 4);
            ofs.write(reinterpret_cast<const char*>(&w), 4);
            ofs.write(reinterpret_cast<const char*>(&c), 4);
            ofs.write(reinterpret_cast<const char*>(&ne), 8);
            ofs.write(emagic, 8);
            ofs.write(reinterpret_cast<const char*>(&ns), 8);
        }
        BoundaryCheckpointReader rdr;
        ANF_CHECK(rdr.open(cp.string(), 1, 1, fp, ph));
        std::map<std::string, TensorF32> fp_live;
        std::map<std::string, TensorI8> q_live;
        ANF_CHECK(!rdr.read_next_sample(fp_live, q_live));
    }

    // 4. Invalid quant_profile.json (shift > 40 and mismatched weight_scales)
    {
        QuantProfile base;
        QuantLayerProfile lp;
        lp.op_idx = 0;
        lp.name = "c0";
        lp.op_type = "Conv";
        lp.out_name = "y0";
        lp.has_conv_params = true;
        lp.shift = 41;
        lp.scales_u8 = {1};
        lp.bias_i32 = {0};
        lp.weight_scales = {0.1};
        base.layers.push_back(lp);
        bool threw = false;
        try { (void)QuantProfile::from_json(base.to_json()); }
        catch (const CompilerError& e) { threw = (e.diagnostic().code == "ANF_E_QUANT_PROFILE"); }
        ANF_CHECK(threw);

        base.layers[0].shift = 8;
        base.layers[0].weight_scales = {0.1, 0.2};
        threw = false;
        try { (void)QuantProfile::from_json(base.to_json()); }
        catch (const CompilerError& e) { threw = (e.diagnostic().code == "ANF_E_QUANT_PROFILE"); }
        ANF_CHECK(threw);
    }

    // 5. NaN calibration sample rejected
    {
        auto nan_npy = tmp_dir / "nan.npy";
        std::vector<float> vals(1 * 3 * 4 * 4, 0.5f);
        vals[7] = std::numeric_limits<float>::quiet_NaN();
        write_npy(nan_npy.string(), "<f4", {1, 3, 4, 4}, vals.data(), vals.size() * sizeof(float));
        bool threw = false;
        try { (void)load_calibration_dataset(nan_npy.string(), {1, 3, 4, 4}, 0, 1, 1.0); }
        catch (const CompilerError& e) { threw = (e.diagnostic().code == "ANF_E_QUANT_NONFINITE"); }
        ANF_CHECK(threw);
    }

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_audit_binary_and_quant_safety\n";
}

static void test_audit_split_sens_hist_and_profile() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "anf_test_audit_split_hist";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    auto onnx_path = tmp_dir / "split_out.onnx";
    auto calib_path = tmp_dir / "calib.npy";
    const int C = 32, H = 4, W = 4, N = 2;

    {
        std::vector<float> w0(static_cast<size_t>(C) * C, 0.0f);
        for (int oc = 0; oc < C; ++oc) {
            for (int ic = 0; ic < C; ++ic) {
                w0[static_cast<size_t>(oc) * C + ic] = (((oc * 17 + ic * 9) % 15) - 7) * 0.02f;
            }
            w0[static_cast<size_t>(oc) * C + oc] += 0.35f;
        }
        std::vector<float> b0(C, 0.0f);
        std::vector<int64_t> sp = {C / 2, C / 2};
        std::vector<uint8_t> graph;
        auto vi_in = pb_emit::make_value_info("x", {1, C, H, W});
        pb_emit::write_bytes(graph, 11, vi_in.data(), vi_in.size());
        pb_emit::write_str(graph, 2, "split_out_net");
        auto make_attr_int = [](const std::string& name, int64_t v) {
            std::vector<uint8_t> a;
            pb_emit::write_str(a, 1, name);
            pb_emit::write_int(a, 3, v);
            pb_emit::write_int(a, 20, 2);
            return a;
        };
        auto t_w0 = pb_emit::make_float_tensor("w0", {C, C, 1, 1}, w0);
        auto t_b0 = pb_emit::make_float_tensor("b0", {C}, b0);
        pb_emit::write_bytes(graph, 5, t_w0.data(), t_w0.size());
        pb_emit::write_bytes(graph, 5, t_b0.data(), t_b0.size());
        std::vector<uint8_t> t_sp;
        pb_emit::write_int(t_sp, 1, 2);
        pb_emit::write_int(t_sp, 2, 7);
        pb_emit::write_str(t_sp, 8, "sp");
        pb_emit::write_bytes(t_sp, 9, sp.data(), sp.size() * sizeof(int64_t));
        pb_emit::write_bytes(graph, 5, t_sp.data(), t_sp.size());

        auto cnode = pb_emit::make_node("Conv", "conv0", {"x", "w0", "b0"}, {"c0"}, {
            pb_emit::make_attr_ints("kernel_shape", {1, 1}),
            pb_emit::make_attr_ints("strides", {1, 1}),
            pb_emit::make_attr_ints("pads", {0, 0, 0, 0}),
        });
        auto rnode = pb_emit::make_node("Relu", "relu0", {"c0"}, {"r0"});
        auto snode = pb_emit::make_node("Split", "split0", {"r0", "sp"}, {"s0", "s1"}, {
            make_attr_int("axis", 1),
        });
        pb_emit::write_bytes(graph, 1, cnode.data(), cnode.size());
        pb_emit::write_bytes(graph, 1, rnode.data(), rnode.size());
        pb_emit::write_bytes(graph, 1, snode.data(), snode.size());
        // Expose NON-first Split output s1 as graph output!
        auto vo1 = pb_emit::make_value_info("s1", {1, C / 2, H, W});
        auto vo0 = pb_emit::make_value_info("s0", {1, C / 2, H, W});
        pb_emit::write_bytes(graph, 12, vo0.data(), vo0.size());
        pb_emit::write_bytes(graph, 12, vo1.data(), vo1.size());
        std::vector<uint8_t> mb;
        pb_emit::write_int(mb, 1, 8);
        pb_emit::write_bytes(mb, 7, graph.data(), graph.size());
        std::vector<uint8_t> oi;
        pb_emit::write_int(oi, 2, 13);
        pb_emit::write_bytes(mb, 8, oi.data(), oi.size());
        std::ofstream ofs(onnx_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(mb.data()), static_cast<std::streamsize>(mb.size()));
    }

    std::vector<float> xs(static_cast<size_t>(N) * C * H * W);
    for (size_t k = 0; k < xs.size(); ++k) xs[k] = std::sin(static_cast<float>(k) * 0.21f);
    write_npy(calib_path.string(), "<f4", {N, C, H, W}, xs.data(), xs.size() * sizeof(float));

    auto model = onnx::load_onnx(onnx_path.string());
    std::map<std::string, std::vector<int64_t>> shapes;
    onnx::infer_shapes(model, shapes);

    QuantConfig cfg_off;
    cfg_off.pipeline = "detection";
    cfg_off.calib_path = calib_path.string();
    cfg_off.act_method = ActCalibMethod::EntropyKL;
    cfg_off.histogram_bins = 1000;  // non-256 multiple
    cfg_off.sensitivity_scan = true;
    cfg_off.sensitivity_top_k = 1;
    cfg_off.ooc_parallel = false;
    cfg_off.cache_dir = (tmp_dir / "cache").string();

    QuantConfig cfg_on = cfg_off;
    cfg_on.ooc_parallel = true;

    auto r_off = run_quantization(model, shapes, cfg_off, onnx_path.string());
    auto r_on = run_quantization(model, shapes, cfg_on, onnx_path.string());
    ANF_CHECK(r_off.report.layers[0].has_sensitivity);
    ANF_CHECK(r_on.report.layers[0].has_sensitivity);
    ANF_CHECK(r_off.report.layers[0].sensitivity_sqnr_db == r_on.report.layers[0].sensitivity_sqnr_db);
    ANF_CHECK(r_off.report.layers[0].sensitivity_cosine == r_on.report.layers[0].sensitivity_cosine);

    // Check sensitivity_top_k == 1 is respected in markdown
    std::string md = r_on.report.to_markdown();
    ANF_CHECK(md.find("## Top-K Sensitive Layers") != std::string::npos);

    // Check frozen_profile + --cle conflict is rejected
    QuantConfig cfg_cle = cfg_off;
    cfg_cle.cle = true;
    bool threw = false;
    try { (void)run_quantization(model, shapes, cfg_cle, onnx_path.string(), &r_off.profile); }
    catch (const CompilerError& e) { threw = (e.diagnostic().code == "ANF_E_QUANT_CONFLICT"); }
    ANF_CHECK(threw);

    // Check non-256 multiple EntropyKL solver handles sparse tail without crash/NaN
    std::vector<uint64_t> sparse_h(1000, 0);
    sparse_h[10] = 300;
    sparse_h[999] = 10;
    double kl_sc = solve_activation_scale_from_hist(sparse_h, 4.0, ActCalibMethod::EntropyKL, 99.99);
    ANF_CHECK(std::isfinite(kl_sc) && kl_sc > 0.0);

    std::filesystem::remove_all(tmp_dir);
    std::cout << "[PASS] test_audit_split_sens_hist_and_profile\n";
}

int main() {
    test_compact_store();
    test_rint_even();
    test_isa_roundtrip_and_deps();
    test_wp486_reject();
    test_npy_roundtrip();
    test_npz_and_calib_loader();
    test_quant_methods_and_overrides();
    test_unified_classification_bn_add_vm();
    test_m3_cle_bias_correction_and_sensitivity();
    test_m4_qdq_symmetric_import_and_asymmetric_reject();
    test_sha256_and_incremental_quant_cache();
    test_ooc_bit_exact_parity();
    test_detection_add_relu_vm();
    test_audit_binary_and_quant_safety();
    test_audit_split_sens_hist_and_profile();
    test_json_and_targets();
    test_compatibility_preflight();
    test_cost_model_rtl_calibration();
    test_lut_pool_and_slot_boundaries();
    test_belady_min_vs_exhaustive_and_cyclic();
    test_wgt_address_and_half_policy_diagnostics();
    test_repack_lut_flag_rejected();
    test_schedule_verifier_deps_and_negative_faults();
    test_program_capacity_boundary();
    test_chunked_wgt_and_staging_hazards();
    test_e2e_detection_12_silu_layers();
    test_fused_concat_heads_multistrip_replay();
    test_m2_unary_fusion_and_convt_blocks();
    test_m2_add_dual_scale_exhaustive_65536();
    test_m2_resize_pre_lut_and_shared_branch();
    test_m3_lut_prefetch_k1_and_k2_hoisting();
    test_m4_c3_tail_add_and_inline_conv1x1();
    test_m4_inline_resize_shared_branch_onchip();
    std::cout << "ALL NATIVE CORE UNIT TESTS PASSED!\n";
    return 0;
}
