`ifndef ANF_TESTS_SVH
`define ANF_TESTS_SVH

class anf_base_test extends uvm_test;
    `uvm_component_utils(anf_base_test)

    anf_env env;

    // CSR offsets (matching hw/rtl/frontend/npu_ctrl_csr.sv)
    localparam bit [31:0] CSR_DOORBELL   = 32'h00;
    localparam bit [31:0] CSR_STATUS     = 32'h04;
    localparam bit [31:0] CSR_DDR_BASE_L = 32'h08;
    localparam bit [31:0] CSR_DDR_BASE_H = 32'h0C;
    localparam bit [31:0] CSR_COUNT      = 32'h10;
    localparam bit [31:0] CSR_STREAM_OFF = 32'h14;
    localparam bit [31:0] CSR_OVERLAP    = 32'h18;
    localparam bit [31:0] CSR_MAGIC      = 32'h1C;
    localparam bit [31:0] CSR_DDR_LIMIT  = 32'h20;
    localparam bit [31:0] CSR_VERSION    = 32'h24;
    localparam bit [31:0] CSR_ABI_CAPS   = 32'h28;
    localparam bit [31:0] CSR_ISA_COMPAT = 32'h2C;
    localparam bit [31:0] CSR_BUILD_GIT  = 32'h30;
    localparam bit [31:0] CSR_BUILD_META = 32'h34;
    localparam bit [31:0] CSR_PERF_BASE  = 32'h40;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        env = anf_env::type_id::create("env", this);
    endfunction

    task csr_write(bit [31:0] addr, bit [31:0] data, bit [3:0] strb = 4'hF, int unsigned skew = 0);
        anf_csr_wr_seq seq = anf_csr_wr_seq::type_id::create("wr_seq");
        seq.addr = addr;
        seq.data = data;
        seq.strb = strb;
        seq.skew = skew;
        seq.start(env.axil_agent.sqr);
    endtask

    task csr_read(bit [31:0] addr, output bit [31:0] data);
        anf_csr_rd_seq seq = anf_csr_rd_seq::type_id::create("rd_seq");
        seq.addr = addr;
        seq.start(env.axil_agent.sqr);
        data = seq.rdata;
    endtask

    task program_and_start(
        longint unsigned ddr_base,
        int unsigned     ddr_limit,
        int unsigned     stream_off,
        int unsigned     num_ins,
        bit              overlap_en,
        int unsigned     skew = 0
    );
        csr_write(CSR_DDR_BASE_L, ddr_base[31:0],  4'hF, skew);
        csr_write(CSR_DDR_BASE_H, ddr_base[39:32], 4'hF, skew);
        csr_write(CSR_DDR_LIMIT,  ddr_limit,       4'hF, skew);
        csr_write(CSR_STREAM_OFF, stream_off,      4'hF, skew);
        csr_write(CSR_COUNT,      num_ins,         4'hF, skew);
        csr_write(CSR_OVERLAP,    {31'd0, overlap_en}, 4'hF, skew);
        // Trigger doorbell start
        csr_write(CSR_DOORBELL,   32'h0000_0001,   4'hF, skew);
    endtask

    function logic [255:0] make_ctrl_word(bit [5:0] sub_op, bit [3:0] fence_mask = 4'h0);
        anf_ctrl_t w;
        w            = '0;
        w.q_class    = 4'd0;
        w.sub_op     = sub_op;
        w.fence_mask = fence_mask;
        return w;
    endfunction

    function logic [255:0] make_ld_linear(
        bit [31:0] ddr_offset,
        bit [1:0]  space,
        bit [19:0] sram_addr,
        bit [13:0] sram_span,
        bit [23:0] xfer_bytes,
        bit [1:0]  dep_ld   = 2'd0,
        bit [1:0]  dep_st   = 2'd0,
        bit [1:0]  dep_conv = 2'd0,
        bit [1:0]  dep_vec  = 2'd0
    );
        anf_ld_t w;
        w            = '0;
        w.q_class    = 4'd1;
        w.sub_op     = 6'd0;
        w.dep_ld     = dep_ld;
        w.dep_st     = dep_st;
        w.dep_conv   = dep_conv;
        w.dep_vec    = dep_vec;
        w.ddr_offset = ddr_offset;
        w.space      = space;
        w.sram_addr  = sram_addr;
        w.sram_span  = sram_span;
        w.xfer_bytes = xfer_bytes;
        return w;
    endfunction

    function logic [255:0] make_st_linear(
        bit [31:0] ddr_offset,
        bit [1:0]  space,
        bit [19:0] sram_addr,
        bit [13:0] sram_span,
        bit [23:0] xfer_bytes,
        bit [1:0]  dep_ld   = 2'd0,
        bit [1:0]  dep_st   = 2'd0,
        bit [1:0]  dep_conv = 2'd0,
        bit [1:0]  dep_vec  = 2'd0
    );
        anf_st_t w;
        w            = '0;
        w.q_class    = 4'd2;
        w.sub_op     = 6'd0;
        w.dep_ld     = dep_ld;
        w.dep_st     = dep_st;
        w.dep_conv   = dep_conv;
        w.dep_vec    = dep_vec;
        w.ddr_offset = ddr_offset;
        w.space      = space;
        w.sram_addr  = sram_addr;
        w.sram_span  = sram_span;
        w.xfer_bytes = xfer_bytes;
        return w;
    endfunction
endclass

// =============================================================================
// 1. Minimal Closed-Loop Smoke Test (CSR + LD/ST/END in SERIAL & OVERLAP)
// =============================================================================
class anf_smoke_test extends anf_base_test;
    `uvm_component_utils(anf_smoke_test)

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    task run_phase(uvm_phase phase);
        bit [31:0]       val;
        bit [31:0]       status;
        bit [31:0]       perf0;
        bit              timed_out;
        longint unsigned ddr_base;
        int unsigned     ddr_limit;
        int unsigned     stream_off;

        phase.raise_objection(this);
        env.apply_reset(12);

        // Check static ID & 4-slot hardware fingerprint CSRs against anf_version_pkg
        csr_read(CSR_MAGIC, val);
        if (val !== ANF_HW_SIGNATURE) begin
            `uvm_error("SMOKE_CSR", $sformatf("MAGIC mismatch: got 0x%08h exp 0x%08h", val, ANF_HW_SIGNATURE))
        end else begin
            `uvm_info("SMOKE_CSR", $sformatf("MAGIC OK: 0x%08h (ANF1)", val), UVM_LOW)
        end

        csr_read(CSR_VERSION, val);
        if (val !== ANF_HW_VERSION) begin
            `uvm_error("SMOKE_CSR", $sformatf("VERSION mismatch: got 0x%08h exp 0x%08h", val, ANF_HW_VERSION))
        end else begin
            `uvm_info("SMOKE_CSR", $sformatf("VERSION OK: 0x%08h", val), UVM_LOW)
        end

        begin
            bit [31:0] exp_caps = ANF_BASE_ABI_CAPS | ANF_CAP_DUAL_HP
`ifdef ANF_ENABLE_2X
                | (`ANF_ENABLE_2X ? ANF_CAP_DUAL_CLK_2X : 32'd0)
`endif
                ;
            csr_read(CSR_ABI_CAPS, val);
            if (val !== exp_caps) begin
                `uvm_error("SMOKE_CSR", $sformatf("ABI_CAPS mismatch: got 0x%08h exp 0x%08h", val, exp_caps))
            end else begin
                `uvm_info("SMOKE_CSR", $sformatf("ABI_CAPS OK: 0x%08h", val), UVM_LOW)
            end
        end

        csr_read(CSR_ISA_COMPAT, val);
        if (val !== ANF_ISA_COMPAT) begin
            `uvm_error("SMOKE_CSR", $sformatf("ISA_COMPAT mismatch: got 0x%08h exp 0x%08h", val, ANF_ISA_COMPAT))
        end else begin
            `uvm_info("SMOKE_CSR", $sformatf("ISA_COMPAT OK: 0x%08h", val), UVM_LOW)
        end

        csr_read(CSR_BUILD_GIT, val);
        if (val !== 32'h0000_0000) begin
            `uvm_error("SMOKE_CSR", $sformatf("BUILD_GIT mismatch: got 0x%08h exp 0x00000000", val))
        end else begin
            `uvm_info("SMOKE_CSR", $sformatf("BUILD_GIT OK: 0x%08h", val), UVM_LOW)
        end

        begin
            bit        exp_2x;
            bit [31:0] exp_meta;
`ifdef ANF_ENABLE_2X
            exp_2x = (`ANF_ENABLE_2X != 0);
`else
            exp_2x = 1'b0;
`endif
            exp_meta = {16'd250, ANF_BOARD_ID_KV260, 5'd0, exp_2x, 1'b0, 1'b1};
            csr_read(CSR_BUILD_META, val);
            if (val !== exp_meta) begin
                `uvm_error("SMOKE_CSR", $sformatf("BUILD_META mismatch: got 0x%08h exp 0x%08h", val, exp_meta))
            end else begin
                `uvm_info("SMOKE_CSR", $sformatf("BUILD_META OK: 0x%08h", val), UVM_LOW)
            end
        end

        ddr_base   = 64'h0000_0000_1000_0000;
        ddr_limit  = 32'h0002_0000; // 128 KiB
        stream_off = 32'h0001_0000; // 64 KiB
        env.mem.allocate(ddr_base, ddr_limit);

        // Run both SERIAL (mode=0) and OVERLAP (mode=1) with AW/W skew variation
        for (int mode = 0; mode <= 1; mode++) begin
            env.scb.reset_counts();
            env.rd_cfg.reset_defaults();
            env.wr_cfg.reset_defaults();

            // Fill source region [0x0000 .. 0x01FF] (512 bytes) and clear dst [0x2000 .. 0x21FF]
            for (int i = 0; i < 512; i++) begin
                env.mem.write_byte(ddr_base + i, byte'((i * 7 + mode * 53 + 11) & 8'hFF));
                env.mem.write_byte(ddr_base + 32'h2000 + i, 8'hA5);
            end

            // Build 3-instruction program: LD (ACT_BANK0) -> ST (ACT_BANK0, dep_ld=1) -> END
            env.mem.write_word256(stream_off + 0,  make_ld_linear(32'h0000, 2'd0, 20'h00000, 14'd8, 24'd512));
            env.mem.write_word256(stream_off + 32, make_st_linear(32'h2000, 2'd0, 20'h00000, 14'd8, 24'd512, 2'd1));
            env.mem.write_word256(stream_off + 64, make_ctrl_word(6'd0));

            program_and_start(ddr_base, ddr_limit, stream_off, 3, bit'(mode), mode + 1);
            env.wait_irq_done(200000, timed_out);
            if (timed_out) begin
                `uvm_fatal("SMOKE_TO", $sformatf("Timeout waiting for irq_done in mode=%0d", mode))
            end

            csr_read(CSR_STATUS, status);
            csr_read(CSR_PERF_BASE, perf0);
            `uvm_info("SMOKE", $sformatf("Mode=%0d finished in perf[0]=%0d cycles", mode, perf0), UVM_LOW)
            env.scb.check_status(status, 1'b1, 1'b0, 1'b0, 1'b0, 8'd0, (mode == 0) ? "SMOKE_SERIAL" : "SMOKE_OVERLAP");
            env.scb.check_ddr_range_eq(32'h0000, 32'h2000, 512, (mode == 0) ? "SMOKE_SERIAL" : "SMOKE_OVERLAP");
        end

        phase.drop_objection(this);
    endtask
endclass

// =============================================================================
// 2. Generic Offline-VM Bundle Runner Test (plusarg driven)
//    Runs any VM-verified bundle (micro-ISA, ResNet-18)
//    in SERIAL and/or OVERLAP with optional AXI backpressure & ID interleaving.
// =============================================================================
class anf_bundle_test extends anf_base_test;
    `uvm_component_utils(anf_bundle_test)

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    task run_phase(uvm_phase phase);
        string           ddr_path;
        string           golden_path;
        int unsigned     ddr_size;
        int unsigned     cmd_off;
        int unsigned     num_ins;
        int unsigned     out_off;
        int unsigned     out_len;
        int unsigned     golden_off;
        int              overlap_arg;
        int              stress_arg;
        int unsigned     timeout_cyc;
        longint unsigned ddr_base;
        bit [31:0]       status;
        bit [31:0]       perf0;
        bit              timed_out;
        int unsigned     loaded;

        phase.raise_objection(this);

        if (!$value$plusargs("BUNDLE_DDR=%s", ddr_path))
            `uvm_fatal("ARG", "Missing +BUNDLE_DDR=<path>")
        if (!$value$plusargs("BUNDLE_GOLDEN=%s", golden_path))
            `uvm_fatal("ARG", "Missing +BUNDLE_GOLDEN=<path>")
        if (!$value$plusargs("DDR_SIZE=%d", ddr_size))
            `uvm_fatal("ARG", "Missing +DDR_SIZE=<bytes>")
        if (!$value$plusargs("CMD_OFF=%d", cmd_off))
            `uvm_fatal("ARG", "Missing +CMD_OFF=<bytes>")
        if (!$value$plusargs("NUM_INS=%d", num_ins))
            `uvm_fatal("ARG", "Missing +NUM_INS=<count>")
        if (!$value$plusargs("OUT_OFF=%d", out_off))
            `uvm_fatal("ARG", "Missing +OUT_OFF=<bytes>")
        if (!$value$plusargs("OUT_LEN=%d", out_len))
            `uvm_fatal("ARG", "Missing +OUT_LEN=<bytes>")
        if (!$value$plusargs("GOLDEN_OFF=%d", golden_off))
            golden_off = out_off;
        if (!$value$plusargs("OVERLAP=%d", overlap_arg))
            overlap_arg = 1;
        if (!$value$plusargs("STRESS=%d", stress_arg))
            stress_arg = 0;
        if (!$value$plusargs("TIMEOUT=%d", timeout_cyc))
            timeout_cyc = 20000000;

        env.apply_reset(12);
        ddr_base = 64'h0000_0000_2000_0000;
        env.mem.allocate(ddr_base, ddr_size);
        loaded = env.mem.load_bin(ddr_path, 0);
        `uvm_info("BUNDLE", $sformatf("Loaded %0d bytes from %s (num_ins=%0d, cmd_off=0x%0h, overlap=%0d, stress=%0d)",
                  loaded, ddr_path, num_ins, cmd_off, overlap_arg, stress_arg), UVM_LOW)

        env.scb.reset_counts();
        env.rd_cfg.reset_defaults();
        env.wr_cfg.reset_defaults();
        if (stress_arg != 0) begin
            env.rd_cfg.ar_ready_pct   = 65;
            env.rd_cfg.r_valid_pct    = 75;
            env.rd_cfg.min_lat        = 2;
            env.rd_cfg.max_lat        = 12;
            env.rd_cfg.interleave_ids = 1'b1;
            env.wr_cfg.aw_ready_pct   = 65;
            env.wr_cfg.w_ready_pct    = 75;
            env.wr_cfg.b_valid_pct    = 70;
            env.wr_cfg.min_b_lat      = 2;
            env.wr_cfg.max_b_lat      = 10;
        end

        program_and_start(ddr_base, ddr_size, cmd_off, num_ins, bit'(overlap_arg != 0), stress_arg ? 2 : 0);
        env.wait_irq_done(timeout_cyc, timed_out);
        if (timed_out) begin
            csr_read(CSR_STATUS, status);
            `uvm_fatal("BUNDLE_TO", $sformatf("Timeout after %0d cycles! status=0x%08h", timeout_cyc, status))
        end

        csr_read(CSR_STATUS, status);
        csr_read(CSR_PERF_BASE, perf0);
        `uvm_info("BUNDLE", $sformatf("Completed in perf[0]=%0d cycles", perf0), UVM_LOW)
        env.scb.check_status(status, 1'b1, 1'b0, 1'b0, 1'b0, 8'd0, "BUNDLE");
        begin
            bit [31:0] exp_compact, got_compact;
            if ($value$plusargs("COMPACT_STATUS=%d", exp_compact)) begin
                csr_read(32'h3c, got_compact);
                if (got_compact !== exp_compact)
                    `uvm_error("COMPACT_STATUS", $sformatf("got %h expected %h", got_compact, exp_compact))
            end
        end
        env.scb.check_ddr_against_file(golden_path, out_off, out_len, golden_off, "BUNDLE");

        phase.drop_objection(this);
    endtask
endclass

// =============================================================================
// 3. Hardware Fault / Exception / Cancel / Drain / Recovery Suite
//    (Validated against v1.0.0 baseline RTL behavior)
// =============================================================================
class anf_fault_test extends anf_base_test;
    `uvm_component_utils(anf_fault_test)

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    task run_phase(uvm_phase phase);
        bit [31:0]       status;
        bit              timed_out;
        longint unsigned ddr_base;
        int unsigned     ddr_limit;
        int unsigned     stream_off;

        phase.raise_objection(this);
        env.apply_reset(12);

        ddr_base   = 64'h0000_0000_1000_0000;
        ddr_limit  = 32'h0002_0000;
        stream_off = 32'h0001_0000;
        env.mem.allocate(ddr_base, ddr_limit);

        // Case 1: Bad config (unaligned ddr_base -> cause=5)
        env.scb.reset_counts();
        program_and_start(ddr_base + 4, ddr_limit, stream_off, 1, 1'b1);
        env.wait_irq_done(5000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 1 (unaligned base)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b0, 1'b0, 1'b1, 1'b0, 8'd5, "FLT_BAD_CFG");

        // Case 2: Invalid opcode (q_class=7 -> cause=1)
        env.scb.reset_counts();
        env.mem.write_word256(stream_off + 0, 256'h7);
        program_and_start(ddr_base, ddr_limit, stream_off, 1, 1'b1);
        env.wait_irq_done(20000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 2 (bad opcode)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b0, 1'b0, 1'b1, 1'b0, 8'd1, "FLT_BAD_OP");

        // Case 3: Early END before last instruction (cause=3)
        env.scb.reset_counts();
        env.mem.write_word256(stream_off + 0,  make_ctrl_word(6'd0));
        env.mem.write_word256(stream_off + 32, make_ctrl_word(6'd0));
        program_and_start(ddr_base, ddr_limit, stream_off, 2, 1'b1);
        env.wait_irq_done(20000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 3 (early END)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b0, 1'b0, 1'b1, 1'b0, 8'd3, "FLT_EARLY_END");

        // Case 4: Missing END on last instruction (NOP -> cause=4)
        env.scb.reset_counts();
        env.mem.write_word256(stream_off + 0, make_ctrl_word(6'd2));
        program_and_start(ddr_base, ddr_limit, stream_off, 1, 1'b1);
        env.wait_irq_done(20000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 4 (missing END)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b0, 1'b0, 1'b1, 1'b0, 8'd4, "FLT_NO_END");

        // Case 5: ST overlapping instruction stream (cause=6)
        env.scb.reset_counts();
        env.mem.write_word256(stream_off + 0,  make_st_linear(stream_off, 2'd0, 20'h00000, 14'd1, 24'd64));
        env.mem.write_word256(stream_off + 32, make_ctrl_word(6'd0));
        program_and_start(ddr_base, ddr_limit, stream_off, 2, 1'b1);
        env.wait_irq_done(20000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 5 (ST overlaps stream)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b0, 1'b0, 1'b1, 1'b0, 8'd6, "FLT_ST_STREAM");

        // Case 6: AXI Read SLVERR on data read (RID=0 -> cause=7)
        env.scb.reset_counts();
        env.rd_cfg.reset_defaults();
        env.wr_cfg.reset_defaults();
        env.rd_cfg.inject_rresp_en    = 1'b1;
        env.rd_cfg.inject_rresp_val   = 2'b10;
        env.rd_cfg.inject_rresp_id    = 0; // data channel
        env.rd_cfg.inject_rresp_after = 0;
        env.rd_slave.clear_state();
        env.mem.write_word256(stream_off + 0,  make_ld_linear(32'h0000, 2'd0, 20'h00000, 14'd8, 24'd512));
        env.mem.write_word256(stream_off + 32, make_ctrl_word(6'd0));
        program_and_start(ddr_base, ddr_limit, stream_off, 2, 1'b1);
        env.wait_irq_done(50000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 6 (AXI RD SLVERR)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b0, 1'b0, 1'b1, 1'b0, 8'd7, "FLT_AXI_RD_ERR");

        // Case 7: AXI Write SLVERR on HP1 (cause=7)
        env.scb.reset_counts();
        env.rd_cfg.reset_defaults();
        env.wr_cfg.reset_defaults();
        env.wr_cfg.inject_bresp_en    = 1'b1;
        env.wr_cfg.inject_bresp_val   = 2'b10;
        env.wr_cfg.inject_bresp_after = 0;
        env.rd_slave.clear_state();
        env.wr_slave.clear_state();
        env.mem.write_word256(stream_off + 0,  make_st_linear(32'h2000, 2'd0, 20'h00000, 14'd8, 24'd512));
        env.mem.write_word256(stream_off + 32, make_ctrl_word(6'd0));
        program_and_start(ddr_base, ddr_limit, stream_off, 2, 1'b1);
        env.wait_irq_done(50000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 7 (AXI WR SLVERR)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b0, 1'b0, 1'b1, 1'b0, 8'd7, "FLT_AXI_WR_ERR");

        // Case 8: Mid-flight Host CANCEL (DOORBELL=2 -> drain -> cause=8)
        env.scb.reset_counts();
        env.rd_cfg.reset_defaults();
        env.wr_cfg.reset_defaults();
        env.rd_cfg.r_valid_pct = 20;
        env.rd_cfg.min_lat     = 10;
        env.rd_cfg.max_lat     = 20;
        env.rd_slave.clear_state();
        env.wr_slave.clear_state();
        env.mem.write_word256(stream_off + 0,  make_ld_linear(32'h0000, 2'd0, 20'h00000, 14'd256, 24'd16384));
        env.mem.write_word256(stream_off + 32, make_ctrl_word(6'd0));
        program_and_start(ddr_base, ddr_limit, stream_off, 2, 1'b1);
        repeat (40) @(posedge env.ctrl_vif.clk);
        csr_write(CSR_DOORBELL, 32'h0000_0002); // cancel
        env.wait_irq_done(100000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 8 (CANCEL)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b0, 1'b0, 1'b1, 1'b0, 8'd8, "FLT_CANCEL");

        // Cancel after the first compact burst starts draining. A subsequent
        // job must not inherit an outstanding write, cursor or overflow flag.
        begin
            anf_st_t compact_st;
            bit [31:0] progress;
            env.scb.reset_counts();
            env.rd_cfg.reset_defaults();
            env.wr_cfg.reset_defaults();
            env.wr_cfg.w_ready_pct = 35;
            env.rd_slave.clear_state();
            env.wr_slave.clear_state();
            for (int i = 0; i < 4096; ++i)
                env.mem.write_byte(ddr_base + i, 8'h01);
            compact_st = make_st_linear(32'h4000, 2'd0, 20'h0, 14'd64, 24'd2048, 2'd1);
            compact_st.sub_op = 3;
            compact_st.op_flags = 1;
            compact_st.w = 128;
            compact_st.count = 1;
            compact_st.cb = 2;
            compact_st.cb0 = 1;
            compact_st.cb_start = 3;
            compact_st.cb_end = 8;
            env.mem.write_word256(stream_off, make_ld_linear(0, 0, 0, 64, 4096));
            env.mem.write_word256(stream_off + 32, compact_st);
            env.mem.write_word256(stream_off + 64, make_ctrl_word(0));
            program_and_start(ddr_base, ddr_limit, stream_off, 3, 1'b1);
            for (int i = 0; i < 2000; ++i) begin
                csr_read(32'h3c, progress);
                if (progress[31]) `uvm_fatal("COMPACT_CANCEL", "Unexpected compact overflow")
                if (progress[19:0] >= 32) break;
            end
            if (progress[19:0] < 32) `uvm_fatal("COMPACT_CANCEL", "Did not reach first compact burst")
            repeat (12) @(posedge env.ctrl_vif.clk);
            csr_write(CSR_DOORBELL, 32'h2);
            env.wait_irq_done(100000, timed_out);
            if (timed_out) `uvm_fatal("COMPACT_CANCEL", "Failed to drain compact writes")
            csr_read(CSR_STATUS, status);
            env.scb.check_status(status, 0, 0, 1, 0, 8, "COMPACT_CANCEL");
            csr_read(32'h3c, progress);
            if (progress != 0) `uvm_error("COMPACT_CANCEL", "Stale cursor after abort")
        end

        // Case 9: Post-fault clean recovery run
        env.scb.reset_counts();
        env.rd_cfg.reset_defaults();
        env.wr_cfg.reset_defaults();
        env.rd_slave.clear_state();
        env.wr_slave.clear_state();
        for (int i = 0; i < 256; i++) begin
            env.mem.write_byte(ddr_base + i, byte'((i * 13 + 3) & 8'hFF));
            env.mem.write_byte(ddr_base + 32'h4000 + i, 8'h00);
        end
        env.mem.write_word256(stream_off + 0,  make_ld_linear(32'h0000, 2'd0, 20'h00000, 14'd4, 24'd256));
        env.mem.write_word256(stream_off + 32, make_st_linear(32'h4000, 2'd0, 20'h00000, 14'd4, 24'd256, 2'd1));
        env.mem.write_word256(stream_off + 64, make_ctrl_word(6'd0));
        program_and_start(ddr_base, ddr_limit, stream_off, 3, 1'b1);
        env.wait_irq_done(100000, timed_out);
        if (timed_out) `uvm_fatal("FLT_TO", "Timeout in case 9 (Recovery)")
        csr_read(CSR_STATUS, status);
        env.scb.check_status(status, 1'b1, 1'b0, 1'b0, 1'b0, 8'd0, "FLT_RECOVERY");
        env.scb.check_ddr_range_eq(32'h0000, 32'h4000, 256, "FLT_RECOVERY");

        phase.drop_objection(this);
    endtask
endclass

`endif
