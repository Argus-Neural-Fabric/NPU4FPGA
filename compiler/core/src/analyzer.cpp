#include "anf/analyzer.hpp"
#include "anf/anf_isa.hpp"
#include "anf/diagnostics.hpp"
#include "anf/math_quant.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <vector>

namespace anf {

namespace {

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw CompilerError("ANF_E_IO_READ", "Failed to read file: " + path);
    auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

}  // namespace

JsonValue analyze_bundle(const std::string& bundle_dir,
                             double freq_mhz,
                             int axi_latency_cycles) {
    namespace fs = std::filesystem;
    if (freq_mhz <= 0.0) freq_mhz = 250.0;

    auto m_bytes = read_file_bytes((fs::path(bundle_dir) / "manifest.json").string());
    auto manifest = JsonValue::parse(std::string(m_bytes.begin(), m_bytes.end()));
    auto prog = read_file_bytes((fs::path(bundle_dir) / "program.bin").string());

    uint64_t ddr_img_size = static_cast<uint64_t>(manifest.at("ddr_image_size").as_int());
    uint64_t ddr_file_size = static_cast<uint64_t>(manifest.at("ddr_file_size").as_int());
    uint64_t cmd_off = static_cast<uint64_t>(manifest.at("cmd_stream_off").as_int());
    auto stream = isa::validate_stream(prog, ddr_img_size, cmd_off);

    uint64_t logical_macs = 0;
    uint64_t physical_macs = 0;
    uint64_t wgt_rd_bytes = 0;
    uint64_t lut_rd_bytes = 0;
    uint64_t act_rd_bytes = 0;
    uint64_t act_wr_bytes = 0;
    uint64_t act_bank0_peak = 0;
    uint64_t act_bank1_peak = 0;
    uint64_t wgt_ping_peak = 0;
    uint64_t wgt_pong_peak = 0;
    uint64_t lut_pages_mask = 0;

    std::array<uint64_t, 5> q_counts = {0, 0, 0, 0, 0};
    std::map<std::string, uint64_t> op_counts;

    // 4-Queue DAE dependency-aware cycle estimator (LD=0, ST=1, CONV=2, VEC=3)
    std::array<std::vector<uint64_t>, 4> q_finish;
    std::array<uint64_t, 4> q_tail = {0, 0, 0, 0};
    uint64_t serial_cycles = 0;

    auto wait_dep = [&](const isa::DecodedCmd& d, int qi) -> uint64_t {
        static const char* dep_names[4] = {"dep_ld", "dep_st", "dep_conv", "dep_vec"};
        uint64_t ready = q_tail[qi];
        for (int i = 0; i < 4; ++i) {
            uint64_t code = d.get(dep_names[i], 0);
            if (code > 0 && q_finish[i].size() >= code) {
                uint64_t t = q_finish[i][q_finish[i].size() - static_cast<size_t>(code)];
                if (t > ready) ready = t;
            }
        }
        return ready;
    };

    uint64_t total_dma_cycles = 0;
    uint64_t total_compute_cycles = 0;

    for (const auto& d : stream) {
        uint8_t q = d.q_class();
        uint8_t op = d.sub_op();
        uint8_t flags = static_cast<uint8_t>(d.get("op_flags", 0));
        q_counts[q]++;
        op_counts[isa::sub_op_name(q, op, flags)]++;

        uint64_t cmd_cycles = 0;
        if (q == isa::LD || q == isa::ST) {
            uint64_t sz = isa::dma_size(d);
            uint64_t space = d.get("space");
            if (q == isa::LD) {
                if (space == 1) {
                    wgt_rd_bytes += sz;
                    uint64_t end_addr = d.get("sram_addr") + sz;
                    if (end_addr <= 262144ULL) {
                        wgt_ping_peak = std::max(wgt_ping_peak, end_addr);
                    } else {
                        wgt_pong_peak = std::max(wgt_pong_peak, static_cast<uint64_t>(end_addr - uint64_t(262144)));
                    }
                    if (sz == 256) lut_rd_bytes += sz;
                } else {
                    act_rd_bytes += sz;
                    uint64_t end_addr = d.get("sram_addr") + d.get("sram_span") * 64ULL;
                    if (space == 0) act_bank0_peak = std::max(act_bank0_peak, end_addr);
                    else act_bank1_peak = std::max(act_bank1_peak, end_addr);
                }
            } else {
                act_wr_bytes += sz;
                uint64_t end_addr = d.get("sram_addr") + d.get("sram_span") * 64ULL;
                if (space == 0) act_bank0_peak = std::max(act_bank0_peak, end_addr);
                else act_bank1_peak = std::max(act_bank1_peak, end_addr);
            }
            // Dual-HP 128-bit AXI4 (16 B/cyc peak) + burst latency amortised
            cmd_cycles = sz ? ((sz + 15ULL) / 16ULL + static_cast<uint64_t>(axi_latency_cycles)) : 1ULL;
            total_dma_cycles += cmd_cycles;
        } else if (q == isa::CONV) {
            uint64_t oh = d.get("out_h"), ow = d.get("out_w");
            uint64_t ci = d.get("cin_blks"), co = d.get("cout_blks");
            uint64_t kh = d.get("kh"), kw = d.get("kw");
            uint64_t sw = d.get("sw");
            uint64_t out_grps = oh * ((ow + 3ULL) / 4ULL);
            bool cross_bank = (d.get("src0_bank") != d.get("dst_bank"));
            uint64_t s2_mult = (sw == 2 && !cross_bank) ? 2ULL : 1ULL;
            uint64_t mac_cyc = out_grps * s2_mult * ci * co * kh * kw;
            logical_macs += oh * ow * ci * 16ULL * co * 16ULL * kh * kw;
            physical_macs += mac_cyc * 1024ULL;
            cmd_cycles = mac_cyc + 8ULL;  // epilogue drain overhead
            total_compute_cycles += cmd_cycles;

            uint64_t s0_end = (d.get("src0_sbase") + d.get("src0_span")) * 64ULL;
            uint64_t ds_end = (d.get("dst_sbase") + d.get("dst_span")) * 64ULL;
            if (d.get("src0_bank") == 0) act_bank0_peak = std::max(act_bank0_peak, s0_end);
            else act_bank1_peak = std::max(act_bank1_peak, s0_end);
            if (d.get("dst_bank") == 0) act_bank0_peak = std::max(act_bank0_peak, ds_end);
            else act_bank1_peak = std::max(act_bank1_peak, ds_end);
        } else if (q == isa::VEC) {
            if (op == isa::OP_G_LOAD_LUT) {
                lut_pages_mask |= (1ULL << d.get("lut_slot"));
                cmd_cycles = 8ULL;
            } else {
                uint64_t words = d.get("dst_span");
                if (op == 0 || op == 1) {
                    cmd_cycles = words * d.get("kh_or_grp") * d.get("kw_or_shift") + 4ULL;
                } else {
                    cmd_cycles = words + 4ULL;  // 64B/cyc vector & repack engine
                }
                uint64_t s0_end = (d.get("src0_sbase") + d.get("src0_span")) * 64ULL;
                uint64_t ds_end = (d.get("dst_sbase") + d.get("dst_span")) * 64ULL;
                if (d.get("src0_bank") == 0) act_bank0_peak = std::max(act_bank0_peak, s0_end);
                else act_bank1_peak = std::max(act_bank1_peak, s0_end);
                if (d.get("dst_bank") == 0) act_bank0_peak = std::max(act_bank0_peak, ds_end);
                else act_bank1_peak = std::max(act_bank1_peak, ds_end);
                if (d.get("src1_valid")) {
                    uint64_t s1_end = (d.get("src1_sbase") + d.get("src1_span")) * 64ULL;
                    if (d.get("src1_bank") == 0) act_bank0_peak = std::max(act_bank0_peak, s1_end);
                    else act_bank1_peak = std::max(act_bank1_peak, s1_end);
                }
            }
            total_compute_cycles += cmd_cycles;
        } else {
            cmd_cycles = 1ULL;
        }

        serial_cycles += cmd_cycles;
        if (q >= isa::LD && q <= isa::VEC) {
            int qi = static_cast<int>(q) - 1;
            uint64_t start = wait_dep(d, qi);
            uint64_t finish = start + cmd_cycles;
            q_tail[qi] = finish;
            q_finish[qi].push_back(finish);
        }
    }

    uint64_t overlap_cycles = *std::max_element(q_tail.begin(), q_tail.end());
    if (overlap_cycles == 0) overlap_cycles = 1;

    int lut_pages_used = 0;
    for (int i = 0; i < 8; ++i) {
        if ((lut_pages_mask >> i) & 1ULL) ++lut_pages_used;
    }

    uint64_t total_rd = wgt_rd_bytes + act_rd_bytes;
    uint64_t total_wr = act_wr_bytes;
    uint64_t total_ddr = total_rd + total_wr;
    double serial_ms = (static_cast<double>(serial_cycles) / (freq_mhz * 1e6)) * 1000.0;
    double overlap_ms = (static_cast<double>(overlap_cycles) / (freq_mhz * 1e6)) * 1000.0;
    double speedup = static_cast<double>(serial_cycles) / static_cast<double>(overlap_cycles);
    double halo_pct = (logical_macs > 0)
                          ? ((static_cast<double>(physical_macs) - static_cast<double>(logical_macs)) /
                             static_cast<double>(logical_macs) * 100.0)
                          : 0.0;
    double dma_overlap_pct = 0.0;
    if (total_dma_cycles > 0 && overlap_cycles < total_dma_cycles + total_compute_cycles) {
        uint64_t hidden = (total_dma_cycles + total_compute_cycles) - overlap_cycles;
        dma_overlap_pct = std::min(100.0, (static_cast<double>(hidden) / static_cast<double>(total_dma_cycles)) * 100.0);
    }

    JsonValue compute = JsonValue::object();
    compute.set("logical_macs", logical_macs);
    compute.set("physical_macs", physical_macs);
    compute.set("total_ops", logical_macs * 2ULL);
    compute.set("halo_overhead_pct", rint_even(halo_pct * 100.0) / 100.0);
    JsonValue qc = JsonValue::object();
    qc.set("CTRL", q_counts[0]);
    qc.set("LD", q_counts[1]);
    qc.set("ST", q_counts[2]);
    qc.set("CONV", q_counts[3]);
    qc.set("VEC", q_counts[4]);
    compute.set("queue_counts", qc);
    JsonValue oc = JsonValue::object();
    for (const auto& kv : op_counts) oc.set(kv.first, kv.second);
    compute.set("op_counts", oc);
    compute.set("num_instructions", stream.size());

    JsonValue mem = JsonValue::object();
    mem.set("act_bank0_peak_bytes", act_bank0_peak);
    mem.set("act_bank0_capacity_bytes", 524288ULL);
    mem.set("act_bank1_peak_bytes", act_bank1_peak);
    mem.set("act_bank1_capacity_bytes", 524288ULL);
    mem.set("wgt_ping_peak_bytes", wgt_ping_peak);
    mem.set("wgt_pong_peak_bytes", wgt_pong_peak);
    mem.set("wgt_half_capacity_bytes", 262144ULL);
    mem.set("lut_pages_used", lut_pages_used);
    mem.set("lut_pages_capacity", 8);
    int uram_used = 16;  // WGT_URAM 512 KiB
    if (act_bank0_peak > 0) uram_used += 16;
    if (act_bank1_peak > 0) uram_used += 16;
    mem.set("uram288_used", uram_used);
    mem.set("uram288_total", 48);

    JsonValue ddr = JsonValue::object();
    ddr.set("wgt_rd_bytes", wgt_rd_bytes);
    ddr.set("lut_rd_bytes", lut_rd_bytes);
    ddr.set("act_rd_bytes", act_rd_bytes);
    ddr.set("act_wr_bytes", act_wr_bytes);
    ddr.set("total_rd_bytes", total_rd);
    ddr.set("total_wr_bytes", total_wr);
    ddr.set("total_traffic_bytes", total_ddr);
    ddr.set("ddr_file_size", ddr_file_size);
    ddr.set("cma_alloc_bytes", ddr_img_size);
    ddr.set("ops_per_byte", total_ddr > 0 ? (static_cast<double>(logical_macs * 2ULL) / static_cast<double>(total_ddr)) : 0.0);

    JsonValue lat = JsonValue::object();
    lat.set("freq_mhz", freq_mhz);
    lat.set("axi_latency_cycles", axi_latency_cycles);
    lat.set("serial_cycles", serial_cycles);
    lat.set("serial_ms", serial_ms);
    lat.set("serial_fps", serial_ms > 0.0 ? (1000.0 / serial_ms) : 0.0);
    lat.set("overlap_cycles", overlap_cycles);
    lat.set("overlap_ms", overlap_ms);
    lat.set("overlap_fps", overlap_ms > 0.0 ? (1000.0 / overlap_ms) : 0.0);
    lat.set("speedup_vs_serial", speedup);
    lat.set("dma_overlap_pct", dma_overlap_pct);
    JsonValue q_cyc = JsonValue::object();
    q_cyc.set("LD", q_tail[0]);
    q_cyc.set("ST", q_tail[1]);
    q_cyc.set("CONV", q_tail[2]);
    q_cyc.set("VEC", q_tail[3]);
    lat.set("queue_finish_cycles", q_cyc);

    JsonValue report = JsonValue::object();
    report.set("bundle_dir", bundle_dir);
    report.set("target", manifest.at("target"));
    report.set("isa", manifest.at("isa"));
    report.set("layout", manifest.at("layout"));
    report.set("compute", compute);
    report.set("memory", mem);
    report.set("ddr", ddr);
    report.set("latency", lat);
    if (manifest.contains("schedule")) {
        report.set("schedule", manifest.at("schedule"));
    }
    return report;
}

}  // namespace anf
