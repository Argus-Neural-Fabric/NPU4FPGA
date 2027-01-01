#include "anf/analyzer.hpp"
#include "anf/anf_isa.hpp"
#include "anf/cost_model.hpp"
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
    auto end_pos = ifs.tellg();
    if (end_pos < 0) throw CompilerError("ANF_E_IO_READ", "Failed to determine file size: " + path);
    auto sz = static_cast<size_t>(end_pos);
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        if (!ifs || static_cast<size_t>(ifs.gcount()) != sz) {
            throw CompilerError("ANF_E_IO_READ", "Short read on file: " + path);
        }
    }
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

    // Optional schedule_report.json written by M1+ compiler for exact LUT/DMA attribution
    JsonValue sched_report;
    bool has_sched_report = false;
    auto sr_path = fs::path(bundle_dir) / "schedule_report.json";
    if (fs::exists(sr_path)) {
        try {
            auto sr_bytes = read_file_bytes(sr_path.string());
            sched_report = JsonValue::parse(std::string(sr_bytes.begin(), sr_bytes.end()));
            has_sched_report = sched_report.is_object();
        } catch (...) {
            has_sched_report = false;
        }
    }

    uint64_t wgt_rd_bytes = 0;
    uint64_t lut_rd_bytes = 0;
    uint64_t act_rd_bytes = 0;
    uint64_t act_wr_bytes = 0;
    uint64_t act_bank0_peak = 0;
    uint64_t act_bank1_peak = 0;
    uint64_t wgt_ping_peak = 0;
    uint64_t wgt_pong_peak = 0;
    uint64_t lut_pages_mask = 0;
    uint64_t lut_loads = 0;

    std::array<uint64_t, 5> q_counts = {0, 0, 0, 0, 0};
    std::map<std::string, uint64_t> op_counts;

    for (const auto& d : stream) {
        uint8_t q = d.q_class();
        uint8_t op = d.sub_op();
        uint8_t flags = static_cast<uint8_t>(d.get("op_flags", 0));
        q_counts[q]++;
        op_counts[isa::sub_op_name(q, op, flags)]++;

        if (q == isa::LD || q == isa::ST) {
            uint64_t sz = isa::dma_byte_bound(d);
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
        } else if (q == isa::CONV) {
            uint64_t s0_end = (d.get("src0_sbase") + d.get("src0_span")) * 64ULL;
            uint64_t ds_end = (d.get("dst_sbase") + d.get("dst_span")) * 64ULL;
            if (d.get("src0_bank") == 0) act_bank0_peak = std::max(act_bank0_peak, s0_end);
            else act_bank1_peak = std::max(act_bank1_peak, s0_end);
            if (d.get("dst_bank") == 0) act_bank0_peak = std::max(act_bank0_peak, ds_end);
            else act_bank1_peak = std::max(act_bank1_peak, ds_end);
        } else if (q == isa::VEC) {
            if (op == isa::OP_G_LOAD_LUT) {
                lut_pages_mask |= (1ULL << d.get("lut_slot"));
                ++lut_loads;
            } else {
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
        }
    }

    // Use exact LUT payload attribution from schedule_report.json when available;
    // do not infer lut_rd_bytes blindly from size==256 on unknown/mixed bundles.
    bool lut_rd_known = false;
    if (has_sched_report && sched_report.contains("lut_rd_bytes")) {
        lut_rd_bytes = static_cast<uint64_t>(sched_report.at("lut_rd_bytes").as_int());
        lut_rd_known = true;
    } else if (lut_loads == 0) {
        lut_rd_bytes = 0;
        lut_rd_known = true;
    }

    // Unified 4-queue DAE event-driven cycle simulation (calibrated to RTL)
    auto sim = simulate_stream_cycles(stream, axi_latency_cycles);

    int lut_pages_used = 0;
    for (int i = 0; i < 8; ++i) {
        if ((lut_pages_mask >> i) & 1ULL) ++lut_pages_used;
    }

    uint64_t total_rd = wgt_rd_bytes + act_rd_bytes;
    uint64_t total_wr = act_wr_bytes;
    uint64_t total_ddr = total_rd + total_wr;
    double serial_ms = (static_cast<double>(sim.serial_cycles) / (freq_mhz * 1e6)) * 1000.0;
    double overlap_ms = (static_cast<double>(sim.overlap_cycles) / (freq_mhz * 1e6)) * 1000.0;
    double speedup = static_cast<double>(sim.serial_cycles) / static_cast<double>(sim.overlap_cycles);
    double halo_pct = (sim.logical_macs > 0)
                          ? ((static_cast<double>(sim.physical_macs) - static_cast<double>(sim.logical_macs)) /
                             static_cast<double>(sim.logical_macs) * 100.0)
                          : 0.0;
    double dma_overlap_pct = 0.0;
    if (sim.total_dma_cycles > 0 && sim.overlap_cycles < sim.total_dma_cycles + sim.total_compute_cycles) {
        uint64_t hidden = (sim.total_dma_cycles + sim.total_compute_cycles) - sim.overlap_cycles;
        dma_overlap_pct = std::min(100.0, (static_cast<double>(hidden) / static_cast<double>(sim.total_dma_cycles)) * 100.0);
    }

    JsonValue compute = JsonValue::object();
    compute.set("logical_macs", sim.logical_macs);
    compute.set("physical_macs", sim.physical_macs);
    compute.set("total_ops", sim.logical_macs * 2ULL);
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
    mem.set("lut_loads", lut_loads);
    if (has_sched_report && sched_report.contains("lut_unique")) {
        mem.set("lut_unique", sched_report.at("lut_unique"));
    } else if (manifest.contains("lut_unique")) {
        mem.set("lut_unique", manifest.at("lut_unique"));
    }
    int uram_used = 16;  // WGT_URAM 512 KiB
    if (act_bank0_peak > 0) uram_used += 16;
    if (act_bank1_peak > 0) uram_used += 16;
    mem.set("uram288_used", uram_used);
    mem.set("uram288_total", 48);

    JsonValue ddr = JsonValue::object();
    ddr.set("wgt_rd_bytes", wgt_rd_bytes);
    ddr.set("lut_rd_bytes", lut_rd_bytes);
    ddr.set("lut_rd_bytes_known", lut_rd_known);
    ddr.set("act_rd_bytes", act_rd_bytes);
    if (manifest.contains("compact")) {
        ddr.set("write_estimate", "all_candidates_upper_bound");
        ddr.set("compact_sample_bytes", manifest.at("golden_size"));
    }
    ddr.set("act_wr_bytes", act_wr_bytes);
    ddr.set("total_rd_bytes", total_rd);
    ddr.set("total_wr_bytes", total_wr);
    ddr.set("total_traffic_bytes", total_ddr);
    ddr.set("ddr_file_size", ddr_file_size);
    ddr.set("cma_alloc_bytes", ddr_img_size);
    ddr.set("ops_per_byte", total_ddr > 0 ? (static_cast<double>(sim.logical_macs * 2ULL) / static_cast<double>(total_ddr)) : 0.0);

    JsonValue lat = JsonValue::object();
    lat.set("freq_mhz", freq_mhz);
    lat.set("axi_latency_cycles", axi_latency_cycles);
    lat.set("serial_cycles", sim.serial_cycles);
    lat.set("serial_ms", serial_ms);
    lat.set("serial_fps", serial_ms > 0.0 ? (1000.0 / serial_ms) : 0.0);
    lat.set("overlap_cycles", sim.overlap_cycles);
    lat.set("overlap_ms", overlap_ms);
    lat.set("overlap_fps", overlap_ms > 0.0 ? (1000.0 / overlap_ms) : 0.0);
    lat.set("speedup_vs_serial", speedup);
    lat.set("dma_overlap_pct", dma_overlap_pct);
    lat.set("compute_busy_cycles", sim.compute_busy_cycles);
    lat.set("dma_exposed_cycles", sim.dma_exposed_cycles);
    lat.set("idle_gap_cycles", sim.idle_gap_cycles);
    lat.set("lut_wait_cycles_est", sim.lut_wait_cycles_est);
    lat.set("lut_wait_fallback_count", sim.lut_wait_fallback_count);
    JsonValue q_cyc = JsonValue::object();
    q_cyc.set("LD", sim.queue_finish_cycles[0]);
    q_cyc.set("ST", sim.queue_finish_cycles[1]);
    q_cyc.set("CONV", sim.queue_finish_cycles[2]);
    q_cyc.set("VEC", sim.queue_finish_cycles[3]);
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
    if (has_sched_report) {
        report.set("schedule_report", sched_report);
    }
    return report;
}

}  // namespace anf
