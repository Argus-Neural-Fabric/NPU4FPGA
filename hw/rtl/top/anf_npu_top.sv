// ANF v1 single-stream KV260 accelerator
`default_nettype none

module anf_npu_top
    import anf_isa_pkg::*;
    import anf_rtl_types_pkg::*;
#(
    parameter int AXI_ADDR_W      = 40,
    parameter int AXI_DATA_W      = 128,
    parameter int AXI_ID_W        = 4,
    parameter int SB_DEPTH        = 8192,
    parameter int WGT_DEPTH       = 16384,
    parameter int MAX_OUTSTANDING = 8,
    parameter int BUILD_GIT_HI    = 0,
    parameter int BUILD_GIT_LO    = 0,
    parameter int BUILD_FREQ_MHZ  = 250,
    parameter int BUILD_BOARD_ID  = 1,
    parameter int BUILD_DUAL_HP   = 1,
    parameter int BUILD_USE_MMCM  = 0,
    parameter int BUILD_ENABLE_2X = 0
)(
    input  wire                     clk,
    input  wire                     clk_2x,
    input  wire                     rst_n,

    // AXI4-Lite Slave (Control Plane)
    input  wire [31:0]              s_axil_awaddr,
    input  wire                     s_axil_awvalid,
    output wire                     s_axil_awready,
    input  wire [31:0]              s_axil_wdata,
    input  wire [3:0]               s_axil_wstrb,
    input  wire                     s_axil_wvalid,
    output wire                     s_axil_wready,
    output wire [1:0]               s_axil_bresp,
    output wire                     s_axil_bvalid,
    input  wire                     s_axil_bready,
    input  wire [31:0]              s_axil_araddr,
    input  wire                     s_axil_arvalid,
    output wire                     s_axil_arready,
    output wire [31:0]              s_axil_rdata,
    output wire [1:0]               s_axil_rresp,
    output wire                     s_axil_rvalid,
    input  wire                     s_axil_rready,

    // AXI4 Read Master (Data Read Plane -> S_AXI_HP0_FPD)
    output wire [AXI_ID_W-1:0]      m_axi_arid,
    output wire [AXI_ADDR_W-1:0]    m_axi_araddr,
    output wire [7:0]               m_axi_arlen,
    output wire [2:0]               m_axi_arsize,
    output wire [1:0]               m_axi_arburst,
    output wire                     m_axi_arlock,
    output wire [3:0]               m_axi_arcache,
    output wire [2:0]               m_axi_arprot,
    output wire [3:0]               m_axi_arqos,
    output wire                     m_axi_arvalid,
    input  wire                     m_axi_arready,

    input  wire [AXI_ID_W-1:0]      m_axi_rid,
    input  wire [AXI_DATA_W-1:0]    m_axi_rdata,
    input  wire [1:0]               m_axi_rresp,
    input  wire                     m_axi_rlast,
    input  wire                     m_axi_rvalid,
    output wire                     m_axi_rready,

    // AXI4 Write Master (Data Write Plane -> S_AXI_HP1_FPD)
    output wire [AXI_ID_W-1:0]      m_axi_awid,
    output wire [AXI_ADDR_W-1:0]    m_axi_awaddr,
    output wire [7:0]               m_axi_awlen,
    output wire [2:0]               m_axi_awsize,
    output wire [1:0]               m_axi_awburst,
    output wire                     m_axi_awlock,
    output wire [3:0]               m_axi_awcache,
    output wire [2:0]               m_axi_awprot,
    output wire [3:0]               m_axi_awqos,
    output wire                     m_axi_awvalid,
    input  wire                     m_axi_awready,

    output wire [AXI_DATA_W-1:0]    m_axi_wdata,
    output wire [AXI_DATA_W/8-1:0]  m_axi_wstrb,
    output wire                     m_axi_wlast,
    output wire                     m_axi_wvalid,
    input  wire                     m_axi_wready,

    input  wire [AXI_ID_W-1:0]      m_axi_bid,
    input  wire [1:0]               m_axi_bresp,
    input  wire                     m_axi_bvalid,
    output wire                     m_axi_bready,

    output wire                     irq_done
);
    localparam int SB_AW  = $clog2(SB_DEPTH);   // 13
    localparam int WGT_AW = $clog2(WGT_DEPTH);  // 14

    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'd0;
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'd0;

    // =========================================================================
    // Single-Instance Internal Interfaces (Vivado 2023.2 Synthesis Safe)
    // =========================================================================
    anf_dma_rd_if #(.AXI_ADDR_W(AXI_ADDR_W), .AXI_DATA_W(AXI_DATA_W)) dma_rd_if();
    anf_dma_wr_if #(.AXI_ADDR_W(AXI_ADDR_W), .AXI_DATA_W(AXI_DATA_W)) dma_wr_if();

    anf_act_rd_if #(.SB_AW(SB_AW)) act0_rd0_if();
    anf_act_rd_if #(.SB_AW(SB_AW)) act0_rd1_if();
    anf_act_wr_if #(.SB_AW(SB_AW)) act0_wr_if();

    anf_act_rd_if #(.SB_AW(SB_AW)) act1_rd0_if();
    anf_act_rd_if #(.SB_AW(SB_AW)) act1_rd1_if();
    anf_act_wr_if #(.SB_AW(SB_AW)) act1_wr_if();

    anf_act_rd_if #(.SB_AW(SB_AW)) cv_rd0_if();
    anf_act_rd_if #(.SB_AW(SB_AW)) cv_rd1_if();
    anf_act_wr_if #(.SB_AW(SB_AW)) cv_wr_if();

    anf_act_rd_if #(.SB_AW(SB_AW)) vc_rd_if();
    anf_act_wr_if #(.SB_AW(SB_AW)) vc_wr_if();

    anf_act_rd_if #(.SB_AW(SB_AW)) rp_rd_if();
    anf_act_wr_if #(.SB_AW(SB_AW)) rp_wr_if();

    anf_act_rd_if #(.SB_AW(SB_AW)) dma_act_rd_if();
    anf_act_wr_if #(.SB_AW(SB_AW)) dma_act_wr_if();

    anf_wgt_rd_if #(.WGT_AW(WGT_AW)) wgt_rd_if();
    anf_wgt_rd_if #(.WGT_AW(WGT_AW)) cv_wgt_rd_if();
    anf_wgt_wr_if #(.WGT_AW(WGT_AW)) wgt_wr_if();

    anf_ext_lut_if ext_lut_if();

    // Packed engine command buses & handshakes
    logic            conv_cmd_valid, conv_done, conv_busy, conv_w_illegal_err;
    anf_conv_cmd_t   conv_cmd;

    logic            vec_cmd_valid, vec_done, vec_busy, rp_busy, rp_done;
    anf_vec_cmd_t    vec_cmd;
    anf_repack_cmd_t repack_cmd;

    logic            gp_rd_cmd_valid, gp_rd_done;
    logic            gp_wr_cmd_valid, gp_wr_done;
    anf_dma_cmd_t    gp_rd_cmd, gp_wr_cmd;

    logic            rd_beat_fire, wr_beat_fire;
    logic            dma_rd_grant, dma_wr_grant;

    // =========================================================================
    // Control Plane CSR, Frontend Fetch / Decode / DAE Scheduler
    // =========================================================================
    logic        start, cancel, overlap, busy, draining, locked, completed;
    logic [39:0] reg_ddr_base;
    logic [31:0] count, stream_off, ddr_limit, position;
    logic [31:0] perf [0:15];
    logic [31:0] perf_2x [0:3];
    logic        tlm_dual_issue, tlm_single_issue, tlm_wgt_wait, tlm_drain_cyc;
    logic [7:0]  cause, decode_error, failure;
    logic [23:0] watchdog;
    wire  [31:0] status = {16'd0, cause, 4'd0, locked, (!busy && |cause), busy, completed};
    assign irq_done = completed || (!busy && |cause) || locked;

    logic [31:0] compact_threshold, compact_status;
    npu_ctrl_csr #(
        .BUILD_GIT_HI    (BUILD_GIT_HI),
        .BUILD_GIT_LO    (BUILD_GIT_LO),
        .BUILD_FREQ_MHZ  (BUILD_FREQ_MHZ),
        .BUILD_BOARD_ID  (BUILD_BOARD_ID),
        .BUILD_DUAL_HP   (BUILD_DUAL_HP),
        .BUILD_USE_MMCM  (BUILD_USE_MMCM),
        .BUILD_ENABLE_2X (BUILD_ENABLE_2X)
    ) csr (.*);

    // AXI-Lite writes complete before the next doorbell can be accepted.
    // Pipeline the address sums and the validity comparison to remove
    // wide arithmetic from the distributed launch/clear fanout.
    logic [36:0] stream_end;
    logic [40:0] physical_end;
    logic [39:0] stream_base;
    logic [31:0] limit_q;
    logic        basic_ok, config_ok;
    always_ff @(posedge clk) begin
        stream_end   <= {5'd0, stream_off} + {count, 5'd0};
        physical_end <= {1'b0, reg_ddr_base} + {9'd0, ddr_limit};
        stream_base  <= reg_ddr_base + {8'd0, stream_off};
        limit_q      <= ddr_limit;
        basic_ok     <= count != 0 && ~|reg_ddr_base[4:0] && ~|stream_off[4:0];
        config_ok    <= basic_ok && stream_end <= {5'd0, limit_q} && !physical_end[40];
    end
    wire host_start_pulse = start && config_ok;
    wire abort_i = draining || locked;
    wire clear_i = start;
    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Per-Engine Local Reset Tree & Fanout Cloning
    // -------------------------------------------------------------------------
    /**
     * @brief  Replicate internal soft-reset across 5 independent engine domains
     *         with `(* max_fanout = 64 *)` instead of a single global `rst_int_n`.
     * @details In v1.0.0, a single `rst_int_n` register drove >20k async CLR
     *          pins across the die (~3.7 ns route delay at 250 MHz). Splitting
     *          into per-engine registers and annotating `max_fanout = 64` lets
     *          Vivado opt/phys_opt clone flops locally near each load cluster.
     * @warning Do NOT collapse back into a single `rst_int_n` net, and do NOT
     *          replace `max_fanout = 64` with `(* dont_touch = "yes" *)`:
     *          empirical Vivado 2023.2 builds showed `dont_touch` blocks auto-
     *          replication and degrades WNS by >0.25 ns at 280-300 MHz.
     */
    // =========================================================================
    wire rst_int_next = rst_n && !abort_i && !start;
    (* max_fanout = 64 *) logic rst_conv_n;
    (* max_fanout = 64 *) logic rst_vec_n;
    (* max_fanout = 64 *) logic rst_repack_n;
    (* max_fanout = 64 *) logic rst_dma_n;
    (* max_fanout = 64 *) logic rst_bank_n;
    always_ff @(posedge clk) begin
        rst_conv_n   <= rst_int_next;
        rst_vec_n    <= rst_int_next;
        rst_repack_n <= rst_int_next;
        rst_dma_n    <= rst_int_next;
        rst_bank_n   <= rst_int_next;
    end

    logic         fetch_req, load_req, fetch_grant, load_grant, load_ready, load_valid, bad_id;
    logic [39:0]  fetch_addr, load_addr;
    logic [7:0]   fetch_len, load_len;
    logic         fetch_beat, fetch_idle, fetch_error, rd_idle, wr_idle, dma_error;
    logic [255:0] word_i;
    logic         valid, ready, ended, empty;
    logic [3:0]   launch, active, stalled;
    logic [255:0] cmd [0:3];
    wire          running = busy && !abort_i;
    logic [255:0] fetched, holding, checking;
    logic         fetched_valid, holding_valid, checked, decoded;
    logic [7:0]   fault_q;

    wire consume    = decoded && ready && fault_q == 0;
    wire transfer   = valid && checked && (!decoded || consume);
    wire pop        = !holding_valid && running;
    wire feed_check = holding_valid && (!valid || transfer);

    always_ff @(posedge clk) begin
        if (!rst_n || start) begin
            holding_valid <= 0;
            valid         <= 0;
            decoded       <= 0;
        end else begin
            if (pop) begin
                holding       <= fetched;
                holding_valid <= fetched_valid;
            end else if (feed_check) holding_valid <= 0;
            if (feed_check) begin
                checking <= holding;
                valid    <= 1;
            end else if (transfer) valid <= 0;
            if (consume || transfer) decoded <= transfer;
            if (transfer) begin
                word_i  <= checking;
                fault_q <= decode_error;
            end
        end
    end

    assign m_axi_arburst = 2'b01;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awid    = 0;
    assign m_axi_arsize  = 4;
    assign m_axi_awsize  = 4;
    assign rd_beat_fire  = load_valid && load_ready;
    assign wr_beat_fire  = m_axi_wvalid && m_axi_wready;

    npu_axi_rd_arb arb (.*);
    npu_axi_rd_master reader (
        .clk         (clk),
        .rst_n       (rst_n),
        .abort_i     (abort_i),
        .clear_i     (clear_i),
        .dma_rd      (dma_rd_if.master),
        .rd_idle     (rd_idle),
        .load_addr   (load_addr),
        .load_len    (load_len),
        .load_req    (load_req),
        .load_ready  (load_ready),
        .load_grant  (load_grant),
        .load_valid  (load_valid),
        .m_axi_rlast (m_axi_rlast),
        .m_axi_rresp (m_axi_rresp),
        .m_axi_rdata (m_axi_rdata)
    );
    npu_axi_wr_master writer (
        .clk           (clk),
        .rst_n         (rst_n),
        .abort_i       (abort_i),
        .clear_i       (clear_i),
        .dma_wr        (dma_wr_if.master),
        .wr_idle       (wr_idle),
        .m_axi_awaddr  (m_axi_awaddr),
        .m_axi_awlen   (m_axi_awlen),
        .m_axi_awvalid (m_axi_awvalid),
        .m_axi_awready (m_axi_awready),
        .m_axi_wdata   (m_axi_wdata),
        .m_axi_wstrb   (m_axi_wstrb),
        .m_axi_wvalid  (m_axi_wvalid),
        .m_axi_wlast   (m_axi_wlast),
        .m_axi_wready  (m_axi_wready),
        .m_axi_bresp   (m_axi_bresp),
        .m_axi_bid     (m_axi_bid),
        .m_axi_bvalid  (m_axi_bvalid),
        .m_axi_bready  (m_axi_bready)
    );
    npu_ifetch_ring fetch (
        .clk, .rst_n, .start(host_start_pulse), .abort_i, .count,
        .base(stream_base), .addr(fetch_addr), .len(fetch_len),
        .request(fetch_req), .grant(fetch_grant), .beat(fetch_beat),
        .data(m_axi_rdata), .last(m_axi_rlast), .valid(fetched_valid), .idle(fetch_idle),
        .error(fetch_error), .word_o(fetched), .consume(pop)
    );
    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Pre-Registered Stream-End Flag (`at_last`)
    // -------------------------------------------------------------------------
    /**
     * @brief  Precompute `last_pos = count - 1` at start and register `at_last`
     *         on each `transfer` instead of driving `decode.last_i` with a live
     *         32-bit `position == count - 1` subtractor + comparator.
     * @warning Restoring the combinational comparator reintroduces a 12-level
     *          `csr/count -> decode/fault_q` critical path that fails >260 MHz.
     */
    // =========================================================================
    logic [31:0] last_pos;
    logic        at_last;
    npu_dae_decode decode (
        .clk, .rst_n, .start, .available(valid), .advance(transfer), .checked,
        .word_i(checking), .stream_off_i(stream_off), .limit_i(ddr_limit),
        .stream_end_i(stream_end[32:0]), .last_i(at_last), .fault_o(decode_error)
    );
    npu_dae_sched scheduler (
        .clk, .rst_n, .clear_i, .run_i(running), .overlap_i(overlap), .word_i,
        .valid_i(decoded && fault_q == 0), .ready_o(ready), .end_o(ended), .empty_o(empty),
        .done_i({vec_done, conv_done, gp_wr_done, gp_rd_done}), .start_o(launch),
        .active_o(active), .stalled_o(stalled), .cmd_o(cmd)
    );

    wire bus_idle = fetch_idle && rd_idle && wr_idle;
    always_comb begin
        failure = 0;
        if (cancel) failure = 8;
        else if (bad_id || fetch_error || dma_rd_if.error || dma_wr_if.error || dma_error ||
                 (fetch_beat && |m_axi_rresp)) failure = 7;
        else if (conv_w_illegal_err) failure = 9;
        else if (decoded) failure = fault_q;
    end
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy      <= 0;
            completed <= 0;
            draining  <= 0;
            locked    <= 0;
            cause     <= 0;
            position  <= 0;
            last_pos  <= 0;
            at_last   <= 0;
            watchdog  <= 0;
        end else if (start && !busy) begin
            busy      <= config_ok;
            cause     <= config_ok ? 0 : 5;
            completed <= 0;
            position  <= 0;
            last_pos  <= count - 32'd1;
            at_last   <= (count == 32'd1);
            watchdog  <= 0;
        end else if (busy && !locked) begin
            if (draining) begin
                if (bus_idle) begin
                    busy     <= 0;
                    draining <= 0;
                end else if (&watchdog) locked <= 1;
                else watchdog <= watchdog + 1'b1;
            end else if (failure != 0) begin
                cause    <= failure;
                draining <= 1;
            end else if (ended && bus_idle) begin
                busy      <= 0;
                completed <= 1;
            end else if (transfer) begin
                position <= position + 1'b1;
                at_last  <= ((position + 32'd1) == last_pos);
            end
        end
    end

    wire dma     = |active[1:0];
    wire compute = |active[3:2];
    always_ff @(posedge clk) begin
        if (!rst_n || start) begin
            for (int j = 0; j < 16; j++) perf[j] <= 0;
            for (int j = 0; j < 4;  j++) perf_2x[j] <= 0;
        end else if (running) begin
            perf[0] <= perf[0] + 1;
            if (active[2])           perf[1]  <= perf[1] + 1;
            if (compute && &active[1:0]) perf[2] <= perf[2] + 1;
            if (dma)                 perf[3]  <= perf[3] + 1;
            if (dma && !compute)     perf[4]  <= perf[4] + 1;
            if (rd_beat_fire)        perf[5]  <= perf[5] + 1;
            if (wr_beat_fire)        perf[6]  <= perf[6] + 1;
            if (fetch_beat)          perf[7]  <= perf[7] + 1;
            if (!compute && !dma)    perf[8]  <= perf[8] + 1;
            if (compute)             perf[9]  <= perf[9] + 1;
            if (active[3])           perf[10] <= perf[10] + 1;
            if (dma && compute)      perf[11] <= perf[11] + 1;
            for (int j = 0; j < 4; j++) if (stalled[j]) perf[12+j] <= perf[12+j] + 1;
            if (tlm_dual_issue)      perf_2x[0] <= perf_2x[0] + 1;
            if (tlm_single_issue)    perf_2x[1] <= perf_2x[1] + 1;
            if (tlm_wgt_wait)        perf_2x[2] <= perf_2x[2] + 1;
            if (tlm_drain_cyc)       perf_2x[3] <= perf_2x[3] + 1;
        end
    end

    // =========================================================================
    // ISA -> Packed Engine Command Mapping
    // =========================================================================
    anf_ld_t   ld;
    anf_st_t   st;
    anf_conv_t cv;
    anf_vec_t  vc;
    assign ld = cmd[0];
    assign st = cmd[1];
    assign cv = cmd[2];
    assign vc = cmd[3];
    assign {vec_cmd_valid, conv_cmd_valid, gp_wr_cmd_valid, gp_rd_cmd_valid} = launch;

    wire [3:0]        vec_mode      = vc.sub_op[3:0];
    wire [WGT_AW-1:0] vec_lut_wbase = vc.lut_wbase;
    wire              repack        = (vec_mode == 4'd8) || (vec_mode == 4'd9) || (vec_mode == 4'd11);
    wire              loading       = (vec_mode == 4'd12);
    wire              lut_wgt_rd_en, lut_load_done, ew_done;
    wire [WGT_AW-1:0] lut_wgt_rd_addr;
    assign vec_done = loading ? lut_load_done : (repack ? rp_done : ew_done);

    always_comb begin
        gp_rd_cmd.sub_op   = ld.sub_op;
        gp_rd_cmd.op_flags = ld.op_flags;
        gp_rd_cmd.head_id  = ld.lut_slot;
        gp_rd_cmd.ddr_addr  = ld.ddr_offset;
        gp_rd_cmd.sram_addr = {3'b0, ld.space, ld.sram_addr[18:0]};
        gp_rd_cmd.length    = ld.xfer_bytes;
        gp_rd_cmd.strided   = ld.is_strided;
        gp_rd_cmd.stride    = ld.ddr_stride;
        gp_rd_cmd.count     = ld.count;
        gp_rd_cmd.block_len = ld.xfer_bytes;
        gp_rd_cmd.w         = (ld.sub_op == 1) ? ld.w : 16'd32768;
        gp_rd_cmd.cb        = ld.cb;
        gp_rd_cmd.x0        = ld.x0;
        gp_rd_cmd.y0        = ld.y0;
        gp_rd_cmd.cb0       = ld.cb0;
        gp_rd_cmd.cb_start  = ld.cb_start;
        gp_rd_cmd.cb_end    = ld.cb_end;

        gp_wr_cmd.sub_op   = st.sub_op;
        gp_wr_cmd.op_flags = st.op_flags;
        gp_wr_cmd.head_id  = st.lut_slot;
        gp_wr_cmd.ddr_addr  = st.ddr_offset;
        gp_wr_cmd.sram_addr = {3'b0, st.space, st.sram_addr[18:0]};
        gp_wr_cmd.length    = st.xfer_bytes;
        gp_wr_cmd.strided   = st.is_strided;
        gp_wr_cmd.stride    = st.ddr_stride;
        gp_wr_cmd.count     = st.count;
        gp_wr_cmd.block_len = st.xfer_bytes;
        gp_wr_cmd.w         = (st.sub_op == 1 || st.sub_op == 3) ? st.w : 16'd32768;
        gp_wr_cmd.cb        = st.cb;
        gp_wr_cmd.x0        = st.x0;
        gp_wr_cmd.y0        = st.y0;
        gp_wr_cmd.cb0       = st.cb0;
        gp_wr_cmd.cb_start  = st.cb_start;
        gp_wr_cmd.cb_end    = st.cb_end;

        conv_cmd.src0_bank   = cv.src0_bank;
        conv_cmd.dst_bank    = cv.dst_bank;
        conv_cmd.dp_rd_avail = (cv.sw == 2) && (cv.src0_bank != cv.dst_bank);
        conv_cmd.src0_sbase  = cv.src0_sbase;
        conv_cmd.wgt_wbase   = cv.wgt_wbase;
        conv_cmd.dst_sbase   = cv.dst_sbase;
        conv_cmd.bias_wbase  = cv.bias_wbase;
        conv_cmd.cin_blks    = cv.cin_blks;
        conv_cmd.cout_blks   = cv.cout_blks;
        conv_cmd.dst_c_blks  = cv.dst_c_blks;
        conv_cmd.in_h        = cv.in_h;
        conv_cmd.in_w        = cv.in_w;
        conv_cmd.out_h       = cv.out_h;
        conv_cmd.out_w       = cv.out_w;
        conv_cmd.kh          = {2'b0, cv.kh};
        conv_cmd.kw          = {2'b0, cv.kw};
        conv_cmd.sh          = {4'b0, cv.sh};
        conv_cmd.sw          = {4'b0, cv.sw};
        conv_cmd.pad_top     = {2'b0, cv.pad_top};
        conv_cmd.pad_left    = {2'b0, cv.pad_left};
        conv_cmd.flags       = {2'b0, cv.op_flags[4:0], 1'b0};
        conv_cmd.imm         = {cv.shift, cv.scale};

        vec_cmd.mode         = vec_mode;
        vec_cmd.src0_bank    = vc.src0_bank;
        vec_cmd.src1_bank    = vc.src1_bank;
        vec_cmd.dst_bank     = vc.dst_bank;
        vec_cmd.src0_sbase   = vc.src0_sbase;
        vec_cmd.src1_sbase   = vc.src1_sbase;
        vec_cmd.dst_sbase    = vc.dst_sbase;
        vec_cmd.c_blks       = vc.c_blks;
        vec_cmd.in_h         = {3'b0, vc.in_h};
        vec_cmd.in_w         = {3'b0, vc.in_w};
        vec_cmd.out_h        = {3'b0, vc.out_h};
        vec_cmd.out_w        = {3'b0, vc.out_w};
        vec_cmd.kh           = vc.kh_or_grp;
        vec_cmd.kw           = (vc.sub_op == 8 || vc.sub_op == 9 || vc.sub_op == 11) ? vc.kh_or_grp : vc.kw_or_shift;
        vec_cmd.sh           = vc.sh_or_sy;
        vec_cmd.sw           = vc.sw_or_sx;
        vec_cmd.pad_top      = vc.pt_or_sstep;
        vec_cmd.pad_left     = vc.pl_or_dstep;
        vec_cmd.num_sb_words = {2'b0, vc.dst_span};
        vec_cmd.flags        = {2'b0, vc.op_flags[4:0], vc.op_flags[5]};

        repack_cmd.mode       = vec_mode;
        repack_cmd.src_bank   = vc.src0_bank;
        repack_cmd.dst_bank   = vc.dst_bank;
        repack_cmd.src_sbase  = vc.src0_sbase;
        repack_cmd.dst_sbase  = vc.dst_sbase;
        repack_cmd.src_cb_off = vc.src_cb_off;
        repack_cmd.dst_cb_off = vc.dst_cb_off;
        repack_cmd.height     = {3'b0, vc.in_h};
        repack_cmd.width      = {3'b0, vc.in_w};
        repack_cmd.scale_y    = vc.sh_or_sy;
        repack_cmd.scale_x    = vc.sw_or_sx;
        repack_cmd.src_step   = vc.pt_or_sstep;
        repack_cmd.dst_step   = vc.pl_or_dstep;
        repack_cmd.groups     = vc.kh_or_grp;
    end

    // =========================================================================
    // Compute Engines: Conv (1x or 2x dual-clock) + Repack + Vec/Pool
    // =========================================================================
    // Master 1x toggle for 2x DSP phase recovery (reset ONLY on top-level MMCM-locked rst_n)
    logic clk1x_tog;
    always_ff @(posedge clk) begin
        if (!rst_n) clk1x_tog <= 1'b0;
        else        clk1x_tog <= ~clk1x_tog;
    end

    generate
        if (BUILD_ENABLE_2X != 0) begin : g_conv_2x
            ws_conv_engine_2x #(
                .SB_AW          (SB_AW),
                .WGT_AW         (WGT_AW),
                .MAX_M_TILE_GRP (512)
            ) u_ws_conv (
                .clk              (clk),
                .clk_2x           (clk_2x),
                .clk1x_tog        (clk1x_tog),
                .rst_n            (rst_conv_n),
                .cmd_valid        (conv_cmd_valid),
                .cmd              (conv_cmd),
                .act_rd0          (cv_rd0_if.master),
                .act_rd1          (cv_rd1_if.master),
                .wgt_rd           (cv_wgt_rd_if.master),
                .act_wr           (cv_wr_if.master),
                .lut_page         (active[3] ? vc.lut_slot : cv.lut_slot),
                .lut_load_start   (vec_cmd_valid && loading),
                .lut_load_base    (vec_lut_wbase),
                .lut_wgt_rd_en    (lut_wgt_rd_en),
                .lut_wgt_rd_addr  (lut_wgt_rd_addr),
                .lut_load_done    (lut_load_done),
                .ext_lut          (ext_lut_if.slave),
                .tlm_dual_issue   (tlm_dual_issue),
                .tlm_single_issue (tlm_single_issue),
                .tlm_wgt_wait     (tlm_wgt_wait),
                .tlm_drain_cyc    (tlm_drain_cyc),
                .busy             (conv_busy),
                .done             (conv_done),
                .w_illegal_err    (conv_w_illegal_err)
            );
        end else begin : g_conv_1x
            assign tlm_dual_issue   = 1'b0;
            assign tlm_single_issue = 1'b0;
            assign tlm_wgt_wait     = 1'b0;
            assign tlm_drain_cyc    = 1'b0;
            ws_conv_engine #(
                .SB_AW          (SB_AW),
                .WGT_AW         (WGT_AW),
                .MAX_M_TILE_GRP (512)
            ) u_ws_conv (
                .clk             (clk),
                .rst_n           (rst_conv_n),
                .cmd_valid       (conv_cmd_valid),
                .cmd             (conv_cmd),
                .act_rd0         (cv_rd0_if.master),
                .act_rd1         (cv_rd1_if.master),
                .wgt_rd          (cv_wgt_rd_if.master),
                .act_wr          (cv_wr_if.master),
                .lut_page        (active[3] ? vc.lut_slot : cv.lut_slot),
                .lut_load_start  (vec_cmd_valid && loading),
                .lut_load_base   (vec_lut_wbase),
                .lut_wgt_rd_en   (lut_wgt_rd_en),
                .lut_wgt_rd_addr (lut_wgt_rd_addr),
                .lut_load_done   (lut_load_done),
                .ext_lut         (ext_lut_if.slave),
                .busy            (conv_busy),
                .done            (conv_done),
                .w_illegal_err   (conv_w_illegal_err)
            );
        end
    endgenerate

    nhwc_repack #(.SB_AW(SB_AW)) u_repack (
        .clk    (clk),
        .rst_n  (rst_repack_n),
        .start  (vec_cmd_valid && repack),
        .cmd    (repack_cmd),
        .act_rd (rp_rd_if.master),
        .act_wr (rp_wr_if.master),
        .busy   (rp_busy),
        .done   (rp_done)
    );

    nhwc_vec_engine #(.SB_AW(SB_AW)) u_nhwc_vec (
        .clk       (clk),
        .rst_n     (rst_vec_n),
        .cmd_valid (vec_cmd_valid && !repack && !loading),
        .cmd       (vec_cmd),
        .act_rd    (vc_rd_if.master),
        .act_wr    (vc_wr_if.master),
        .ext_lut   (ext_lut_if.master),
        .busy      (vec_busy),
        .done      (ew_done)
    );

    // =========================================================================
    // Dual Independent DMA Bridge
    // =========================================================================
    npu_data_bridge #(
        .AXI_ADDR_W (AXI_ADDR_W),
        .AXI_DATA_W (AXI_DATA_W),
        .SB_AW      (SB_AW),
        .WGT_AW     (WGT_AW)
    ) u_dma_bridge (
        .clk              (clk),
        .rst_n            (rst_dma_n),
        .host_start_pulse (host_start_pulse),
        .ddr_base         (reg_ddr_base),
        .dma_error        (dma_error),
        .gp_rd_cmd_valid  (gp_rd_cmd_valid),
        .gp_rd_cmd        (gp_rd_cmd),
        .gp_rd_done       (gp_rd_done),
        .compact_threshold, .compact_status,
        .gp_wr_cmd_valid  (gp_wr_cmd_valid),
        .gp_wr_cmd        (gp_wr_cmd),
        .gp_wr_done       (gp_wr_done),
        .act_rd           (dma_act_rd_if.master),
        .act_rd_grant     (dma_rd_grant),
        .act_wr           (dma_act_wr_if.master),
        .act_wr_grant     (dma_wr_grant),
        .wgt_wr           (wgt_wr_if.master),
        .dma_rd           (dma_rd_if.bridge),
        .dma_wr           (dma_wr_if.bridge)
    );

    // =========================================================================
    // Per-Bank 4-SubBank ACT_BANK0 / ACT_BANK1 Port Arbitration
    // =========================================================================
    logic comp_rd_bank_d1, comp_rd_bank_d2;
    logic cv_rd1_bank_d1,  cv_rd1_bank_d2;
    logic dma_rd_bank_d1,  dma_rd_bank_d2;

    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Registered ACT URAM Bank0/Bank1 Read Demux
    // -------------------------------------------------------------------------
    /**
     * @brief  Pipeline the 512-bit Bank0/Bank1 ACT URAM read data mux by 1 cycle
     *         before fanning out across the chip to Conv/Vec/Repack/DMA.
     * @details Total ACT URAM read latency seen by all consumers is EXACTLY
     *          3 cycles from `act_rd_en/addr` at the bank boundary:
     *          2 cycles URAM288 OREG + 1 cycle `*_dout_r` demux register.
     *          Without this stage, URAM288 -> cross-chip 4:1 rotator fails at
     *          >250 MHz.
     * @warning LATENCY CONTRACT: Modifying the latency of `comp_act_dout_r`,
     *          `cv_rd1_dout_r`, or `dma_act_dout_r` MUST be synchronized across
     *          ALL 5 consumers:
     *          - `act_4pix_fetcher` (`d0..d3` 4-cycle metadata pipe),
     *          - `ws_conv_engine` (`ad1..ad5` 5-cycle pipe & `ST_PRE_W0` 1-cyc pre-issue),
     *          - `nhwc_repack` (`d0..d3` pipe & `drain_cnt = 5`),
     *          - `nhwc_vec_engine` (`pd0..pd4` & `ST_POOL_D0`/`ST_EW_WAIT`/`ST_EW_WAIT2`),
     *          - `npu_data_bridge` (`st_pipe0..st_pipe3` skid occupancy).
     */
    // =========================================================================
    logic [3:0][127:0] comp_act_dout_r;
    logic [3:0][127:0] cv_rd1_dout_r;
    logic [3:0][127:0] dma_act_dout_r;

    always_ff @(posedge clk) begin
        comp_act_dout_r <= comp_rd_bank_d2 ? act1_rd0_if.data : act0_rd0_if.data;
        cv_rd1_dout_r   <= cv_rd1_bank_d2  ? act1_rd1_if.data : act0_rd1_if.data;
        dma_act_dout_r  <= dma_rd_bank_d2  ? act1_rd0_if.data : act0_rd0_if.data;
    end

    always_comb begin
        cv_rd0_if.data     = comp_act_dout_r;
        vc_rd_if.data      = comp_act_dout_r;
        rp_rd_if.data      = comp_act_dout_r;
        cv_rd1_if.data     = cv_rd1_dout_r;
        dma_act_rd_if.data = dma_act_dout_r;
    end

    wire comp_rd_owner = rp_busy || conv_busy || vec_busy;
    wire comp_rd_bank  = rp_busy ? rp_rd_if.bank : (conv_busy ? cv_rd0_if.bank : vc_rd_if.bank);
    logic [3:0]            comp_rd_en;
    logic [3:0][SB_AW-1:0] comp_rd_addr;

    always_comb begin
        if (rp_busy) begin
            comp_rd_en   = rp_rd_if.en;
            comp_rd_addr = rp_rd_if.addr;
        end else if (conv_busy) begin
            comp_rd_en   = cv_rd0_if.en;
            comp_rd_addr = cv_rd0_if.addr;
        end else if (vec_busy) begin
            comp_rd_en   = vc_rd_if.en;
            comp_rd_addr = vc_rd_if.addr;
        end else begin
            comp_rd_en   = 4'b0000;
            comp_rd_addr = '0;
        end
    end
    wire comp_rd_any = |comp_rd_en;
    wire cv_rd1_any  = |cv_rd1_if.en;
    wire dma_rd_any  = |dma_act_rd_if.en;

    wire comp_wr_owner = rp_busy || conv_busy || vec_busy;
    wire comp_wr_bank  = rp_busy ? rp_wr_if.bank : (conv_busy ? cv_wr_if.bank : vc_wr_if.bank);
    logic [3:0]            comp_wr_en;
    logic [3:0][15:0]      comp_wr_wstrb;
    logic [3:0][SB_AW-1:0] comp_wr_addr;
    logic [3:0][127:0]     comp_wr_data;

    always_comb begin
        if (rp_busy) begin
            comp_wr_en    = rp_wr_if.en;
            comp_wr_wstrb = rp_wr_if.wstrb;
            comp_wr_addr  = rp_wr_if.addr;
            comp_wr_data  = rp_wr_if.data;
        end else if (conv_busy) begin
            comp_wr_en    = cv_wr_if.en;
            comp_wr_wstrb = cv_wr_if.wstrb;
            comp_wr_addr  = cv_wr_if.addr;
            comp_wr_data  = cv_wr_if.data;
        end else if (vec_busy) begin
            comp_wr_en    = vc_wr_if.en;
            comp_wr_wstrb = vc_wr_if.wstrb;
            comp_wr_addr  = vc_wr_if.addr;
            comp_wr_data  = vc_wr_if.data;
        end else begin
            comp_wr_en    = 4'b0000;
            comp_wr_wstrb = '0;
            comp_wr_addr  = '0;
            comp_wr_data  = '0;
        end
    end

    // Port ownership and same-bank exclusions are enforced at issue.
    assign dma_rd_grant = 1'b1;
    assign dma_wr_grant = 1'b1;

    // ACT_BANK0 Port A (rd0), Port B Write (wr), Port B Secondary Read (rd1)
    always_comb begin
        if (comp_rd_owner && !comp_rd_bank) begin
            act0_rd0_if.en   = comp_rd_en;
            act0_rd0_if.addr = comp_rd_addr;
        end else if (!dma_act_rd_if.bank) begin
            act0_rd0_if.en   = dma_act_rd_if.en;
            act0_rd0_if.addr = dma_act_rd_if.addr;
        end else begin
            act0_rd0_if.en   = 4'b0000;
            act0_rd0_if.addr = '0;
        end

        if (comp_wr_owner && !comp_wr_bank) begin
            act0_wr_if.en    = comp_wr_en;
            act0_wr_if.wstrb = comp_wr_wstrb;
            act0_wr_if.addr  = comp_wr_addr;
            act0_wr_if.data  = comp_wr_data;
        end else if (!dma_act_wr_if.bank) begin
            act0_wr_if.en    = dma_act_wr_if.en;
            act0_wr_if.wstrb = dma_act_wr_if.wstrb;
            act0_wr_if.addr  = dma_act_wr_if.addr;
            act0_wr_if.data  = dma_act_wr_if.data;
        end else begin
            act0_wr_if.en    = 4'b0000;
            act0_wr_if.wstrb = '0;
            act0_wr_if.addr  = '0;
            act0_wr_if.data  = '0;
        end

        if (conv_busy && !cv_rd1_if.bank) begin
            act0_rd1_if.en   = cv_rd1_if.en;
            act0_rd1_if.addr = cv_rd1_if.addr;
        end else begin
            act0_rd1_if.en   = 4'b0000;
            act0_rd1_if.addr = '0;
        end
    end

    // ACT_BANK1 Port A (rd0), Port B Write (wr), Port B Secondary Read (rd1)
    always_comb begin
        if (comp_rd_owner && comp_rd_bank) begin
            act1_rd0_if.en   = comp_rd_en;
            act1_rd0_if.addr = comp_rd_addr;
        end else if (dma_act_rd_if.bank) begin
            act1_rd0_if.en   = dma_act_rd_if.en;
            act1_rd0_if.addr = dma_act_rd_if.addr;
        end else begin
            act1_rd0_if.en   = 4'b0000;
            act1_rd0_if.addr = '0;
        end

        if (comp_wr_owner && comp_wr_bank) begin
            act1_wr_if.en    = comp_wr_en;
            act1_wr_if.wstrb = comp_wr_wstrb;
            act1_wr_if.addr  = comp_wr_addr;
            act1_wr_if.data  = comp_wr_data;
        end else if (dma_act_wr_if.bank) begin
            act1_wr_if.en    = dma_act_wr_if.en;
            act1_wr_if.wstrb = dma_act_wr_if.wstrb;
            act1_wr_if.addr  = dma_act_wr_if.addr;
            act1_wr_if.data  = dma_act_wr_if.data;
        end else begin
            act1_wr_if.en    = 4'b0000;
            act1_wr_if.wstrb = '0;
            act1_wr_if.addr  = '0;
            act1_wr_if.data  = '0;
        end

        if (conv_busy && cv_rd1_if.bank) begin
            act1_rd1_if.en   = cv_rd1_if.en;
            act1_rd1_if.addr = cv_rd1_if.addr;
        end else begin
            act1_rd1_if.en   = 4'b0000;
            act1_rd1_if.addr = '0;
        end
    end

    // Pipeline read-bank selects 2 cycles to match URAM OREG latency
    always_ff @(posedge clk) begin
        if (!rst_bank_n) begin
            comp_rd_bank_d1 <= 1'b0;
            comp_rd_bank_d2 <= 1'b0;
            cv_rd1_bank_d1  <= 1'b0;
            cv_rd1_bank_d2  <= 1'b0;
            dma_rd_bank_d1  <= 1'b0;
            dma_rd_bank_d2  <= 1'b0;
        end else begin
            comp_rd_bank_d1 <= comp_rd_any ? comp_rd_bank : comp_rd_bank_d1;
            comp_rd_bank_d2 <= comp_rd_bank_d1;
            cv_rd1_bank_d1  <= cv_rd1_any  ? cv_rd1_if.bank : cv_rd1_bank_d1;
            cv_rd1_bank_d2  <= cv_rd1_bank_d1;
            dma_rd_bank_d1  <= (dma_rd_any && dma_rd_grant) ? dma_act_rd_if.bank : dma_rd_bank_d1;
            dma_rd_bank_d2  <= dma_rd_bank_d1;
        end
    end

    // WGT_URAM Port A (Conv or LUT load) & Port B (DMA_RD write)
    assign wgt_rd_if.en      = lut_wgt_rd_en || cv_wgt_rd_if.en;
    assign wgt_rd_if.waddr   = lut_wgt_rd_en ? lut_wgt_rd_addr : cv_wgt_rd_if.waddr;
    assign cv_wgt_rd_if.data = wgt_rd_if.data;

    // =========================================================================
    // 48-URAM Physical Memory Instantiations (16 + 16 + 16 = 48 URAM288)
    // =========================================================================
    uram_act_4subbank #(.SB_DEPTH(SB_DEPTH)) u_act_bank0 (
        .clk (clk),
        .rd0 (act0_rd0_if.bank_slave),
        .wr  (act0_wr_if.bank_slave),
        .rd1 (act0_rd1_if.bank_slave)
    );

    uram_act_4subbank #(.SB_DEPTH(SB_DEPTH)) u_act_bank1 (
        .clk (clk),
        .rd0 (act1_rd0_if.bank_slave),
        .wr  (act1_wr_if.bank_slave),
        .rd1 (act1_rd1_if.bank_slave)
    );

    uram_dp_256b_be #(.DEPTH(WGT_DEPTH)) u_wgt_uram (
        .clk (clk),
        .rd  (wgt_rd_if.slave),
        .wr  (wgt_wr_if.slave)
    );
endmodule

`default_nettype wire
