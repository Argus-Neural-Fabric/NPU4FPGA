// ANF v1 single-stream KV260 accelerator
`default_nettype none

module anf_npu_top
    import anf_isa_pkg::*;
#(
    parameter int AXI_ADDR_W      = 40,
    parameter int AXI_DATA_W      = 128,
    parameter int AXI_ID_W        = 4,
    parameter int SB_DEPTH        = 8192,
    parameter int WGT_DEPTH       = 16384,
    parameter int MAX_OUTSTANDING = 8
)(
    input  wire                     clk,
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
    localparam int SB_AW   = $clog2(SB_DEPTH);   // 13
    localparam int WGT_AW  = $clog2(WGT_DEPTH);  // 14

    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'd0;
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = 4'd0;

    logic                  rd_cmd_valid, rd_cmd_ready, rd_data_valid, rd_data_ready, rd_data_last, rd_done, rd_error;
    logic                  rd_beat_fire;
    logic [AXI_ADDR_W-1:0] rd_cmd_addr;
    logic [23:0]           rd_cmd_len;
    logic [3:0]            rd_cmd_tag;
    logic [AXI_DATA_W-1:0] rd_data_out;
    logic                  wr_cmd_valid, wr_cmd_ready, wr_data_valid, wr_data_ready, wr_data_last, wr_done, wr_error;
    logic                  wr_beat_fire;
    logic [AXI_ADDR_W-1:0] wr_cmd_addr;
    logic [23:0]           wr_cmd_len;
    logic [3:0]            wr_cmd_tag;
    logic [AXI_DATA_W-1:0] wr_data_in;
    // Conv command wires
    logic              conv_cmd_valid, conv_src0_bank, conv_dst_bank, conv_dp_rd_avail;
    logic              conv_done, conv_busy, conv_w_illegal_err;
    logic [SB_AW-1:0]  conv_src0_sbase, conv_dst_sbase;
    logic [WGT_AW-1:0] conv_wgt_wbase, conv_bias_wbase;
    logic [7:0]        conv_cin_blks, conv_cout_blks, conv_dst_c_blks;
    logic [15:0]       conv_in_h, conv_in_w, conv_out_h, conv_out_w, conv_imm;
    logic [7:0]        conv_kh, conv_kw, conv_sh, conv_sw, conv_pad_top, conv_pad_left, conv_flags;

    // Vec / Repack / LUT command wires
    logic              vec_cmd_valid, vec_src0_bank, vec_src1_bank, vec_dst_bank, vec_done, vec_busy;
    logic [3:0]        vec_mode;
    logic [SB_AW-1:0]  vec_src0_sbase, vec_src1_sbase, vec_dst_sbase;
    logic [WGT_AW-1:0] vec_lut_wbase;
    logic [7:0]        vec_src_cb_off, vec_dst_cb_off;
    logic [7:0]        vec_c_blks, vec_kh, vec_kw, vec_sh, vec_sw, vec_pad_top, vec_pad_left, vec_flags;
    logic [15:0]       vec_in_h, vec_in_w, vec_out_h, vec_out_w, vec_num_sb_words;

    // DMA command wires
    logic              gp_rd_cmd_valid, gp_rd_strided, gp_rd_done;
    logic [31:0]       gp_rd_ddr_addr, gp_rd_stride;
    logic [23:0]       gp_rd_sram_addr, gp_rd_length, gp_rd_block_len;
    logic [15:0]       gp_rd_count, gp_rd_w, gp_rd_x0, gp_rd_y0;
    logic [7:0]        gp_rd_cb, gp_rd_cb0, gp_rd_cb_start, gp_rd_cb_end;

    logic              gp_wr_cmd_valid, gp_wr_strided, gp_wr_done;
    logic [31:0]       gp_wr_ddr_addr, gp_wr_stride;
    logic [23:0]       gp_wr_sram_addr, gp_wr_length, gp_wr_block_len;
    logic [15:0]       gp_wr_count, gp_wr_w, gp_wr_x0, gp_wr_y0;
    logic [7:0]        gp_wr_cb, gp_wr_cb0, gp_wr_cb_start, gp_wr_cb_end;


    logic start, cancel, overlap, busy, draining, locked, completed;
    logic [39:0] reg_ddr_base;
    logic [31:0] count, stream_off, ddr_limit, position;
    logic [31:0] perf [0:15];
    logic [7:0] cause, decode_error, failure;
    logic [23:0] watchdog;
    wire [31:0] status = {16'd0,cause,4'd0,locked,(!busy && |cause),busy,completed};
    assign irq_done = completed || (!busy && |cause) || locked;
    npu_ctrl_csr csr (.*);

    // AXI-Lite writes complete before the next doorbell can be accepted.
    // Pipeline the address sums and the validity comparison to remove
    // wide arithmetic from the distributed launch/clear fanout.
    logic [36:0] stream_end;
    logic [40:0] physical_end;
    logic [39:0] stream_base;
    logic [31:0] limit_q;
    logic basic_ok, config_ok;
    always_ff @(posedge clk) begin
        stream_end <= {5'd0,stream_off}+{count,5'd0};
        physical_end <= {1'b0,reg_ddr_base}+{9'd0,ddr_limit};
        stream_base <= reg_ddr_base+{8'd0,stream_off};
        limit_q <= ddr_limit;
        basic_ok <= count != 0 && ~|reg_ddr_base[4:0] && ~|stream_off[4:0];
        config_ok <= basic_ok && stream_end <= {5'd0,limit_q} && !physical_end[40];
    end
    wire host_start_pulse = start && config_ok;
    wire abort_i = draining || locked;
    wire clear_i = start;
    logic rst_int_n;
    always_ff @(posedge clk) rst_int_n <= rst_n && !abort_i && !start;
    logic fetch_req, load_req, fetch_grant, load_grant, load_ready, load_valid, bad_id;
    logic [39:0] fetch_addr, load_addr;
    logic [7:0] fetch_len, load_len;
    logic fetch_beat, fetch_idle, fetch_error, rd_idle, wr_idle, dma_error;
    logic [255:0] word_i;
    logic valid, ready, ended, empty;
    logic [3:0] launch, active, stalled;
    logic [255:0] cmd [0:3];
    wire running = busy && !abort_i;
    logic [255:0] fetched, holding, checking;
    logic fetched_valid, holding_valid, checked, decoded;
    logic [7:0] fault_q;
    // Isolate the XPM output from queue WE and backpressure. The first
    // elastic stage holds the word while the address checks run. The
    // second holds a checked instruction until the target FIFO accepts it.
    wire consume = decoded && ready && fault_q == 0;
    wire transfer = valid && checked && (!decoded || consume);
    // The holding slot breaks the downstream ready-to-BRAM-enable
    // combinational feedback path. It is filled only when empty.
    wire pop = !holding_valid && running;
    wire feed_check = holding_valid && (!valid || transfer);
    always_ff @(posedge clk) begin
        if (!rst_n || start) begin
            holding_valid <= 0;
            valid <= 0;
            decoded <= 0;
        end else begin
            if (pop) begin
                holding <= fetched;
                holding_valid <= fetched_valid;
            end else if (feed_check) holding_valid <= 0;
            if (feed_check) begin
                checking <= holding;
                valid <= 1;
            end else if (transfer) valid <= 0;
            if (consume || transfer) decoded <= transfer;
            if (transfer) begin
                word_i <= checking;
                fault_q <= decode_error;
            end
        end
    end
    assign m_axi_arburst = 2'b01;
    assign m_axi_awburst = 2'b01;
    assign m_axi_awid = 0;
    assign m_axi_arsize = 4;
    assign m_axi_awsize = 4;
    assign rd_beat_fire = load_valid && load_ready;
    assign wr_beat_fire = m_axi_wvalid && m_axi_wready;
    npu_axi_rd_arb arb (.*);
    npu_axi_rd_master reader (.*);
    npu_axi_wr_master writer (.*);
    npu_ifetch_ring fetch (
        .clk, .rst_n, .start(host_start_pulse), .abort_i, .count,
        .base(stream_base), .addr(fetch_addr), .len(fetch_len),
        .request(fetch_req), .grant(fetch_grant), .beat(fetch_beat),
        .data(m_axi_rdata), .last(m_axi_rlast), .valid(fetched_valid), .idle(fetch_idle),
        .error(fetch_error), .word_o(fetched), .consume(pop));
    npu_dae_decode decode (
        .clk, .rst_n, .start, .available(valid), .advance(transfer), .checked,
        .word_i(checking), .stream_off_i(stream_off), .limit_i(ddr_limit),
        .stream_end_i(stream_end[32:0]), .last_i(position == count-1), .fault_o(decode_error));
    npu_dae_sched scheduler (
        .clk, .rst_n, .clear_i, .run_i(running), .overlap_i(overlap), .word_i,
        .valid_i(decoded && fault_q == 0), .ready_o(ready), .end_o(ended), .empty_o(empty),
        .done_i({vec_done,conv_done,gp_wr_done,gp_rd_done}), .start_o(launch),
        .active_o(active), .stalled_o(stalled), .cmd_o(cmd));

    wire bus_idle = fetch_idle && rd_idle && wr_idle;
    always_comb begin
        failure = 0;
        if (cancel) failure = 8;
        else if (bad_id || fetch_error || rd_error || wr_error || dma_error ||
                 (fetch_beat && |m_axi_rresp)) failure = 7;
        else if (conv_w_illegal_err) failure = 9;
        else if (decoded) failure = fault_q;
    end
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            busy <= 0;
            completed <= 0;
            draining <= 0;
            locked <= 0;
            cause <= 0;
            position <= 0;
            watchdog <= 0;
        end else if (start && !busy) begin
            busy <= config_ok;
            cause <= config_ok ? 0 : 5;
            completed <= 0;
            position <= 0;
            watchdog <= 0;
        end else if (busy && !locked) begin
            if (draining) begin
                if (bus_idle) begin
                    busy <= 0;
                    draining <= 0;
                end else if (&watchdog) locked <= 1;
                else watchdog <= watchdog+1'b1;
            end else if (failure != 0) begin
                cause <= failure;
                draining <= 1;
            end else if (ended && bus_idle) begin
                busy <= 0;
                completed <= 1;
            end else if (transfer) position <= position+1'b1;
        end
    end

    wire dma = |active[1:0];
    wire compute = |active[3:2];
    always_ff @(posedge clk) begin
        if (!rst_n || start) begin
            for (int j=0; j<16; j++) perf[j] <= 0;
        end else if (running) begin
            perf[0] <= perf[0]+1;
            if (active[2]) perf[1] <= perf[1]+1;
            if (compute && &active[1:0]) perf[2] <= perf[2]+1;
            if (dma) perf[3] <= perf[3]+1;
            if (dma && !compute) perf[4] <= perf[4]+1;
            if (rd_beat_fire) perf[5] <= perf[5]+1;
            if (wr_beat_fire) perf[6] <= perf[6]+1;
            if (fetch_beat) perf[7] <= perf[7]+1;
            if (!compute && !dma) perf[8] <= perf[8]+1;
            if (compute) perf[9] <= perf[9]+1;
            if (active[3]) perf[10] <= perf[10]+1;
            if (dma && compute) perf[11] <= perf[11]+1;
            for (int j=0; j<4; j++) if (stalled[j]) perf[12+j] <= perf[12+j]+1;
        end
    end
    anf_ld_t ld;
    anf_st_t st;
    anf_conv_t cv;
    anf_vec_t vc;
    assign ld = cmd[0];
    assign st = cmd[1];
    assign cv = cmd[2];
    assign vc = cmd[3];
    assign {vec_cmd_valid,conv_cmd_valid,gp_wr_cmd_valid,gp_rd_cmd_valid} = launch;
    assign gp_rd_ddr_addr = ld.ddr_offset;
    assign gp_rd_length = ld.xfer_bytes;
    assign gp_rd_strided = ld.is_strided;
    assign gp_rd_stride = ld.ddr_stride;
    assign gp_rd_count = ld.count;
    assign gp_rd_block_len = ld.xfer_bytes;
    assign gp_rd_cb = ld.cb;
    assign gp_rd_x0 = ld.x0;
    assign gp_rd_y0 = ld.y0;
    assign gp_rd_cb0 = ld.cb0;
    assign gp_rd_cb_start = ld.cb_start;
    assign gp_rd_cb_end = ld.cb_end;
    assign gp_rd_sram_addr = {3'b0,ld.space,ld.sram_addr[18:0]};
    assign gp_rd_w = ld.sub_op == 1 ? ld.w : 16'd32768;
    assign gp_wr_ddr_addr = st.ddr_offset;
    assign gp_wr_length = st.xfer_bytes;
    assign gp_wr_strided = st.is_strided;
    assign gp_wr_stride = st.ddr_stride;
    assign gp_wr_count = st.count;
    assign gp_wr_block_len = st.xfer_bytes;
    assign gp_wr_cb = st.cb;
    assign gp_wr_x0 = st.x0;
    assign gp_wr_y0 = st.y0;
    assign gp_wr_cb0 = st.cb0;
    assign gp_wr_cb_start = st.cb_start;
    assign gp_wr_cb_end = st.cb_end;
    assign gp_wr_sram_addr = {3'b0,st.space,st.sram_addr[18:0]};
    assign gp_wr_w = st.sub_op == 1 ? st.w : 16'd32768;
    assign conv_src0_bank = cv.src0_bank;
    assign conv_dst_bank = cv.dst_bank;
    assign conv_src0_sbase = cv.src0_sbase;
    assign conv_dst_sbase = cv.dst_sbase;
    assign conv_wgt_wbase = cv.wgt_wbase;
    assign conv_bias_wbase = cv.bias_wbase;
    assign conv_cin_blks = cv.cin_blks;
    assign conv_cout_blks = cv.cout_blks;
    assign conv_dst_c_blks = cv.dst_c_blks;
    assign conv_in_h = cv.in_h;
    assign conv_in_w = cv.in_w;
    assign conv_out_h = cv.out_h;
    assign conv_out_w = cv.out_w;
    assign conv_kh = {2'b0,cv.kh};
    assign conv_kw = {2'b0,cv.kw};
    assign conv_sh = {4'b0,cv.sh};
    assign conv_sw = {4'b0,cv.sw};
    assign conv_pad_top = {2'b0,cv.pad_top};
    assign conv_pad_left = {2'b0,cv.pad_left};
    assign vec_src0_bank = vc.src0_bank;
    assign vec_src1_bank = vc.src1_bank;
    assign vec_dst_bank = vc.dst_bank;
    assign vec_src0_sbase = vc.src0_sbase;
    assign vec_src1_sbase = vc.src1_sbase;
    assign vec_dst_sbase = vc.dst_sbase;
    assign vec_lut_wbase = vc.lut_wbase;
    assign vec_src_cb_off = vc.src_cb_off;
    assign vec_dst_cb_off = vc.dst_cb_off;
    assign vec_c_blks = vc.c_blks;
    assign vec_in_h = {3'b0,vc.in_h};
    assign vec_in_w = {3'b0,vc.in_w};
    assign vec_out_h = {3'b0,vc.out_h};
    assign vec_out_w = {3'b0,vc.out_w};

    assign conv_flags = {2'b0,cv.op_flags[4:0],1'b0};
    assign conv_imm = {cv.shift,cv.scale};
    assign conv_dp_rd_avail = cv.sw == 2 && cv.src0_bank != cv.dst_bank;
    assign vec_flags = {2'b0,vc.op_flags[4:0],vc.op_flags[5]};
    assign vec_mode = vc.sub_op[3:0];
    assign vec_num_sb_words = {2'b0,vc.dst_span};
    assign vec_kh = vc.kh_or_grp;
    assign vec_kw = (vc.sub_op == 8 || vc.sub_op == 9 || vc.sub_op == 11) ? vc.kh_or_grp : vc.kw_or_shift;
    assign vec_sh = vc.sh_or_sy;
    assign vec_sw = vc.sw_or_sx;
    assign vec_pad_top = vc.pt_or_sstep;
    assign vec_pad_left = vc.pl_or_dstep;
    // =========================================================================
    // 48-URAM Triple-Bank Memory Wires
    // =========================================================================
    logic [3:0]        act0_rd0_en,   act0_wr_en,   act0_rd1_en;
    logic [SB_AW-1:0]  act0_rd0_addr [0:3], act0_wr_addr [0:3], act0_rd1_addr [0:3];
    logic [15:0]       act0_wr_wstrb [0:3];
    logic [127:0]      act0_rd0_data [0:3], act0_wr_data [0:3], act0_rd1_data [0:3];

    logic [3:0]        act1_rd0_en,   act1_wr_en,   act1_rd1_en;
    logic [SB_AW-1:0]  act1_rd0_addr [0:3], act1_wr_addr [0:3], act1_rd1_addr [0:3];
    logic [15:0]       act1_wr_wstrb [0:3];
    logic [127:0]      act1_rd0_data [0:3], act1_wr_data [0:3], act1_rd1_data [0:3];

    logic              wgt_a_en, wgt_b_en;
    logic [WGT_AW-1:0] wgt_a_waddr, wgt_b_waddr;
    logic [31:0]       wgt_b_wstrb;
    logic [255:0]      wgt_a_dout, wgt_b_din;

    // Engine URAM ports
    logic              cv_rd_bank, cv_wr_bank, cv_wgt_rd_en;
    logic [3:0]        cv_rd0_en, cv_rd1_en, cv_wr_en;
    logic [SB_AW-1:0]  cv_rd0_addr [0:3], cv_rd1_addr [0:3], cv_wr_addr [0:3];
    logic [15:0]       cv_wr_wstrb [0:3];
    logic [127:0]      cv_wr_data  [0:3];
    logic [WGT_AW-1:0] cv_wgt_rd_waddr;

    logic              vc_rd_bank, vc_wr_bank;
    logic [3:0]        vc_rd_en, vc_wr_en;
    logic [SB_AW-1:0]  vc_rd_addr [0:3], vc_wr_addr [0:3];
    logic [15:0]       vc_wr_wstrb [0:3];
    logic [127:0]      vc_wr_data  [0:3];

    logic              rp_rd_bank, rp_wr_bank, rp_busy, rp_done;
    logic [3:0]        rp_rd_en, rp_wr_en;
    logic [SB_AW-1:0]  rp_rd_addr [0:3], rp_wr_addr [0:3];
    logic [15:0]       rp_wr_wstrb [0:3];
    logic [127:0]      rp_wr_data  [0:3];

    logic              dma_rd_bank, dma_wr_bank, dma_rd_grant, dma_wr_grant;
    logic [3:0]        dma_rd_en, dma_wr_en;
    logic [SB_AW-1:0]  dma_rd_addr [0:3], dma_wr_addr [0:3];
    logic [15:0]       dma_wr_wstrb [0:3];
    logic [127:0]      dma_wr_data  [0:3];

    // 2-cycle pipelined read-bank demuxes matching 2-cycle URAM OREG latency
    logic comp_rd_bank_d1, comp_rd_bank_d2;
    logic cv_rd1_bank_d1,  cv_rd1_bank_d2;
    logic dma_rd_bank_d1,  dma_rd_bank_d2;

    logic [127:0] comp_act_dout [0:3];
    logic [127:0] cv_rd1_dout   [0:3];
    logic [127:0] dma_act_dout  [0:3];

    always_comb begin
        for (int sb = 0; sb < 4; sb++) begin
            comp_act_dout[sb] = comp_rd_bank_d2 ? act1_rd0_data[sb] : act0_rd0_data[sb];
            cv_rd1_dout[sb]   = cv_rd1_bank_d2  ? act1_rd1_data[sb] : act0_rd1_data[sb];
            dma_act_dout[sb]  = dma_rd_bank_d2  ? act1_rd0_data[sb] : act0_rd0_data[sb];
        end
    end

    // Shared 64-lane ACT_LUT interface between ws_conv_engine and nhwc_vec_engine
    wire              repack  = (vec_mode == 4'd8) || (vec_mode == 4'd9) || (vec_mode == 4'd11);
    wire              loading = (vec_mode == 4'd12);
    wire              lut_wgt_rd_en, lut_load_done, ew_done;
    wire [WGT_AW-1:0] lut_wgt_rd_addr;
    logic             vc_ext_lut_en;
    logic [511:0]     vc_ext_lut_indices;
    wire  [511:0]     vc_ext_lut_values;

    assign vec_done = loading ? lut_load_done : (repack ? rp_done : ew_done);

    // =========================================================================
    // Compute Engines: Conv + Repack + Vec/Pool
    // =========================================================================
    ws_conv_engine #(
        .SB_AW          (SB_AW),
        .WGT_AW         (WGT_AW),
        .MAX_M_TILE_GRP (512)
    ) u_ws_conv (
        .clk             (clk),
        .rst_n           (rst_int_n),
        .cmd_valid       (conv_cmd_valid),
        .cmd_src0_bank   (conv_src0_bank),
        .cmd_dst_bank    (conv_dst_bank),
        .cmd_dp_rd_avail (conv_dp_rd_avail),
        .cmd_src0_sbase  (conv_src0_sbase),
        .cmd_wgt_wbase   (conv_wgt_wbase),
        .cmd_dst_sbase   (conv_dst_sbase),
        .cmd_bias_wbase  (conv_bias_wbase),
        .cmd_cin_blks    (conv_cin_blks),
        .cmd_cout_blks   (conv_cout_blks),
        .cmd_dst_c_blks  (conv_dst_c_blks),
        .cmd_in_h        (conv_in_h),
        .cmd_in_w        (conv_in_w),
        .cmd_out_h       (conv_out_h),
        .cmd_out_w       (conv_out_w),
        .cmd_kh          (conv_kh),
        .cmd_kw          (conv_kw),
        .cmd_sh          (conv_sh),
        .cmd_sw          (conv_sw),
        .cmd_pad_top     (conv_pad_top),
        .cmd_pad_left    (conv_pad_left),
        .cmd_flags       (conv_flags),
        .cmd_imm         (conv_imm),
        .act_rd_bank     (cv_rd_bank),
        .act_rd0_en      (cv_rd0_en),
        .act_rd0_addr    (cv_rd0_addr),
        .act_rd0_data    (comp_act_dout),
        .act_rd1_en      (cv_rd1_en),
        .act_rd1_addr    (cv_rd1_addr),
        .act_rd1_data    (cv_rd1_dout),
        .wgt_rd_en       (cv_wgt_rd_en),
        .wgt_rd_waddr    (cv_wgt_rd_waddr),
        .wgt_rd_data     (wgt_a_dout),
        .act_wr_bank     (cv_wr_bank),
        .act_wr_en       (cv_wr_en),
        .act_wr_wstrb    (cv_wr_wstrb),
        .act_wr_addr     (cv_wr_addr),
        .act_wr_data     (cv_wr_data),
        .lut_page(active[3] ? vc.lut_slot : cv.lut_slot),
        .lut_load_start  (vec_cmd_valid && loading),
        .lut_load_base   (vec_lut_wbase),
        .lut_wgt_rd_en   (lut_wgt_rd_en),
        .lut_wgt_rd_addr (lut_wgt_rd_addr),
        .lut_load_done   (lut_load_done),
        .ext_lut_en      (vc_ext_lut_en),
        .ext_lut_indices (vc_ext_lut_indices),
        .ext_lut_values  (vc_ext_lut_values),
        .busy            (conv_busy),
        .done            (conv_done),
        .w_illegal_err   (conv_w_illegal_err)
    );

    nhwc_repack #(.SB_AW(SB_AW)) u_repack (
        .clk        (clk),
        .rst_n      (rst_int_n),
        .start      (vec_cmd_valid && repack),
        .mode       (vec_mode),
        .src_bank   (vec_src0_bank),
        .dst_bank   (vec_dst_bank),
        .src_sbase  (vec_src0_sbase),
        .dst_sbase  (vec_dst_sbase),
        .src_cb_off (vec_src_cb_off),
        .dst_cb_off (vec_dst_cb_off),
        .height     (vec_in_h),
        .width      (vec_in_w),
        .scale_y    (vec_sh),
        .scale_x    (vec_sw),
        .src_step   (vec_pad_top),
        .dst_step   (vec_pad_left),
        .groups     (vec_kw),
        .rd_bank    (rp_rd_bank),
        .rd_en      (rp_rd_en),
        .rd_addr    (rp_rd_addr),
        .rd_data    (comp_act_dout),
        .wr_bank    (rp_wr_bank),
        .wr_en      (rp_wr_en),
        .wr_wstrb   (rp_wr_wstrb),
        .wr_addr    (rp_wr_addr),
        .wr_data    (rp_wr_data),
        .busy       (rp_busy),
        .done       (rp_done)
    );

    nhwc_vec_engine #(.SB_AW(SB_AW)) u_nhwc_vec (
        .clk              (clk),
        .rst_n            (rst_int_n),
        .cmd_valid        (vec_cmd_valid && !repack && !loading),
        .cmd_mode         (vec_mode),
        .cmd_src0_bank    (vec_src0_bank),
        .cmd_src1_bank    (vec_src1_bank),
        .cmd_dst_bank     (vec_dst_bank),
        .cmd_src0_sbase   (vec_src0_sbase),
        .cmd_src1_sbase   (vec_src1_sbase),
        .cmd_dst_sbase    (vec_dst_sbase),
        .cmd_c_blks       (vec_c_blks),
        .cmd_in_h         (vec_in_h),
        .cmd_in_w         (vec_in_w),
        .cmd_out_h        (vec_out_h),
        .cmd_out_w        (vec_out_w),
        .cmd_kh           (vec_kh),
        .cmd_kw           (vec_kw),
        .cmd_sh           (vec_sh),
        .cmd_sw           (vec_sw),
        .cmd_pad_top      (vec_pad_top),
        .cmd_pad_left     (vec_pad_left),
        .cmd_num_sb_words (vec_num_sb_words),
        .cmd_flags        (vec_flags),
        .act_rd_bank      (vc_rd_bank),
        .act_rd_en        (vc_rd_en),
        .act_rd_addr      (vc_rd_addr),
        .act_rd_data      (comp_act_dout),
        .act_wr_bank      (vc_wr_bank),
        .act_wr_en        (vc_wr_en),
        .act_wr_wstrb     (vc_wr_wstrb),
        .act_wr_addr      (vc_wr_addr),
        .act_wr_data      (vc_wr_data),
        .ext_lut_en       (vc_ext_lut_en),
        .ext_lut_indices  (vc_ext_lut_indices),
        .ext_lut_values   (vc_ext_lut_values),
        .busy             (vec_busy),
        .done             (ew_done)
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
        .clk               (clk),
        .rst_n             (rst_int_n),
        .host_start_pulse  (host_start_pulse),
        .ddr_base          (reg_ddr_base),
        .dma_error         (dma_error),
        .gp_rd_cmd_valid   (gp_rd_cmd_valid),
        .gp_rd_ddr_addr    (gp_rd_ddr_addr),
        .gp_rd_sram_addr   (gp_rd_sram_addr),
        .gp_rd_length      (gp_rd_length),
        .gp_rd_strided     (gp_rd_strided),
        .gp_rd_stride      (gp_rd_stride),
        .gp_rd_count       (gp_rd_count),
        .gp_rd_block_len   (gp_rd_block_len),
        .gp_rd_w           (gp_rd_w),
        .gp_rd_cb          (gp_rd_cb),
        .gp_rd_x0          (gp_rd_x0),
        .gp_rd_y0          (gp_rd_y0),
        .gp_rd_cb0         (gp_rd_cb0),
        .gp_rd_cb_start    (gp_rd_cb_start),
        .gp_rd_cb_end      (gp_rd_cb_end),
        .gp_rd_done        (gp_rd_done),
        .gp_wr_cmd_valid   (gp_wr_cmd_valid),
        .gp_wr_ddr_addr    (gp_wr_ddr_addr),
        .gp_wr_sram_addr   (gp_wr_sram_addr),
        .gp_wr_length      (gp_wr_length),
        .gp_wr_strided     (gp_wr_strided),
        .gp_wr_stride      (gp_wr_stride),
        .gp_wr_count       (gp_wr_count),
        .gp_wr_block_len   (gp_wr_block_len),
        .gp_wr_w           (gp_wr_w),
        .gp_wr_cb          (gp_wr_cb),
        .gp_wr_x0          (gp_wr_x0),
        .gp_wr_y0          (gp_wr_y0),
        .gp_wr_cb0         (gp_wr_cb0),
        .gp_wr_cb_start    (gp_wr_cb_start),
        .gp_wr_cb_end      (gp_wr_cb_end),
        .gp_wr_done        (gp_wr_done),
        .act_rd_bank       (dma_rd_bank),
        .act_rd_en         (dma_rd_en),
        .act_rd_addr       (dma_rd_addr),
        .act_rd_data       (dma_act_dout),
        .act_rd_grant      (dma_rd_grant),
        .act_wr_bank       (dma_wr_bank),
        .act_wr_en         (dma_wr_en),
        .act_wr_wstrb      (dma_wr_wstrb),
        .act_wr_addr       (dma_wr_addr),
        .act_wr_data       (dma_wr_data),
        .act_wr_grant      (dma_wr_grant),
        .wgt_wr_en         (wgt_b_en),
        .wgt_wr_waddr      (wgt_b_waddr),
        .wgt_wr_wstrb      (wgt_b_wstrb),
        .wgt_wr_data       (wgt_b_din),
        .rd_cmd_valid      (rd_cmd_valid),
        .rd_cmd_ready      (rd_cmd_ready),
        .rd_cmd_addr       (rd_cmd_addr),
        .rd_cmd_len        (rd_cmd_len),
        .rd_cmd_tag        (rd_cmd_tag),
        .rd_data_valid     (rd_data_valid),
        .rd_data_ready     (rd_data_ready),
        .rd_data_out       (rd_data_out),
        .rd_data_last      (rd_data_last),
        .rd_done           (rd_done),
        .rd_error          (rd_error),
        .wr_cmd_valid      (wr_cmd_valid),
        .wr_cmd_ready      (wr_cmd_ready),
        .wr_cmd_addr       (wr_cmd_addr),
        .wr_cmd_len        (wr_cmd_len),
        .wr_cmd_tag        (wr_cmd_tag),
        .wr_data_valid     (wr_data_valid),
        .wr_data_ready     (wr_data_ready),
        .wr_data_in        (wr_data_in),
        .wr_data_last      (wr_data_last),
        .wr_done           (wr_done),
        .wr_error          (wr_error)
    );

    // =========================================================================
    // Per-Bank 4-SubBank ACT_BANK0 / ACT_BANK1 Port Arbitration
    // =========================================================================
    wire rp_rd_any  = |rp_rd_en;
    wire cv_rd0_any = |cv_rd0_en;
    wire cv_rd1_any = |cv_rd1_en;
    wire vc_rd_any  = |vc_rd_en;

    wire rp_wr_any  = |rp_wr_en;
    wire cv_wr_any  = |cv_wr_en;
    wire vc_wr_any  = |vc_wr_en;

    wire dma_rd_any = |dma_rd_en;
    wire dma_wr_any = |dma_wr_en;

    // Use mutually-exclusive registered engine busy flags to steer URAM muxes
    // (cuts 4-bit OR |cv_rd0_en -> 2-level priority mux -> URAM EN_A/ADDR_A!)
    wire comp_rd_owner = rp_busy || conv_busy || vec_busy;
    wire comp_rd_bank  = rp_busy ? rp_rd_bank : (conv_busy ? cv_rd_bank : vc_rd_bank);
    logic [3:0]       comp_rd_en;
    logic [SB_AW-1:0] comp_rd_addr [0:3];

    always_comb begin
        if (rp_busy) begin
            comp_rd_en   = rp_rd_en;
            comp_rd_addr = rp_rd_addr;
        end else if (conv_busy) begin
            comp_rd_en   = cv_rd0_en;
            comp_rd_addr = cv_rd0_addr;
        end else if (vec_busy) begin
            comp_rd_en   = vc_rd_en;
            comp_rd_addr = vc_rd_addr;
        end else begin
            comp_rd_en = 4'b0000;
            for (int sb = 0; sb < 4; sb++) comp_rd_addr[sb] = '0;
        end
    end
    wire comp_rd_any = |comp_rd_en;

    wire comp_wr_owner = rp_busy || conv_busy || vec_busy;
    wire comp_wr_bank  = rp_busy ? rp_wr_bank : (conv_busy ? cv_wr_bank : vc_wr_bank);
    logic [3:0]       comp_wr_en;
    logic [15:0]      comp_wr_wstrb [0:3];
    logic [SB_AW-1:0] comp_wr_addr  [0:3];
    logic [127:0]     comp_wr_data  [0:3];

    always_comb begin
        if (rp_busy) begin
            comp_wr_en    = rp_wr_en;
            comp_wr_wstrb = rp_wr_wstrb;
            comp_wr_addr  = rp_wr_addr;
            comp_wr_data  = rp_wr_data;
        end else if (conv_busy) begin
            comp_wr_en    = cv_wr_en;
            comp_wr_wstrb = cv_wr_wstrb;
            comp_wr_addr  = cv_wr_addr;
            comp_wr_data  = cv_wr_data;
        end else if (vec_busy) begin
            comp_wr_en    = vc_wr_en;
            comp_wr_wstrb = vc_wr_wstrb;
            comp_wr_addr  = vc_wr_addr;
            comp_wr_data  = vc_wr_data;
        end else begin
            comp_wr_en = 4'b0000;
            for (int sb = 0; sb < 4; sb++) begin
                comp_wr_wstrb[sb] = 16'h0000;
                comp_wr_addr[sb]  = '0;
                comp_wr_data[sb]  = 128'd0;
            end
        end
    end
    wire comp_wr_any = |comp_wr_en;

    // Port ownership and same-bank exclusions are enforced at issue.
    assign dma_rd_grant = 1'b1;
    assign dma_wr_grant = 1'b1;
    // ACT_BANK0 Port A (rd0), Port B Write (wr), Port B Secondary Read (rd1)
    always_comb begin
        if (comp_rd_owner && !comp_rd_bank) begin
            act0_rd0_en   = comp_rd_en;
            act0_rd0_addr = comp_rd_addr;
        end else if (!dma_rd_bank) begin
            act0_rd0_en   = dma_rd_en;
            act0_rd0_addr = dma_rd_addr;
        end else begin
            act0_rd0_en = 4'b0000;
            for (int sb = 0; sb < 4; sb++) act0_rd0_addr[sb] = '0;
        end

        if (comp_wr_owner && !comp_wr_bank) begin
            act0_wr_en    = comp_wr_en;
            act0_wr_wstrb = comp_wr_wstrb;
            act0_wr_addr  = comp_wr_addr;
            act0_wr_data  = comp_wr_data;
        end else if (!dma_wr_bank) begin
            act0_wr_en    = dma_wr_en;
            act0_wr_wstrb = dma_wr_wstrb;
            act0_wr_addr  = dma_wr_addr;
            act0_wr_data  = dma_wr_data;
        end else begin
            act0_wr_en = 4'b0000;
            for (int sb = 0; sb < 4; sb++) begin
                act0_wr_wstrb[sb] = 16'h0000;
                act0_wr_addr[sb]  = '0;
                act0_wr_data[sb]  = 128'd0;
            end
        end

        if (conv_busy && !cv_rd_bank) begin
            act0_rd1_en   = cv_rd1_en;
            act0_rd1_addr = cv_rd1_addr;
        end else begin
            act0_rd1_en = 4'b0000;
            for (int sb = 0; sb < 4; sb++) act0_rd1_addr[sb] = '0;
        end
    end

    // ACT_BANK1 Port A (rd0), Port B Write (wr), Port B Secondary Read (rd1)
    always_comb begin
        if (comp_rd_owner && comp_rd_bank) begin
            act1_rd0_en   = comp_rd_en;
            act1_rd0_addr = comp_rd_addr;
        end else if (dma_rd_bank) begin
            act1_rd0_en   = dma_rd_en;
            act1_rd0_addr = dma_rd_addr;
        end else begin
            act1_rd0_en = 4'b0000;
            for (int sb = 0; sb < 4; sb++) act1_rd0_addr[sb] = '0;
        end

        if (comp_wr_owner && comp_wr_bank) begin
            act1_wr_en    = comp_wr_en;
            act1_wr_wstrb = comp_wr_wstrb;
            act1_wr_addr  = comp_wr_addr;
            act1_wr_data  = comp_wr_data;
        end else if (dma_wr_bank) begin
            act1_wr_en    = dma_wr_en;
            act1_wr_wstrb = dma_wr_wstrb;
            act1_wr_addr  = dma_wr_addr;
            act1_wr_data  = dma_wr_data;
        end else begin
            act1_wr_en = 4'b0000;
            for (int sb = 0; sb < 4; sb++) begin
                act1_wr_wstrb[sb] = 16'h0000;
                act1_wr_addr[sb]  = '0;
                act1_wr_data[sb]  = 128'd0;
            end
        end

        if (conv_busy && cv_rd_bank) begin
            act1_rd1_en   = cv_rd1_en;
            act1_rd1_addr = cv_rd1_addr;
        end else begin
            act1_rd1_en = 4'b0000;
            for (int sb = 0; sb < 4; sb++) act1_rd1_addr[sb] = '0;
        end
    end

    // Pipeline read-bank selects 2 cycles to match URAM OREG latency
    always_ff @(posedge clk) begin
        if (!rst_int_n) begin
            comp_rd_bank_d1 <= 1'b0;
            comp_rd_bank_d2 <= 1'b0;
            cv_rd1_bank_d1  <= 1'b0;
            cv_rd1_bank_d2  <= 1'b0;
            dma_rd_bank_d1  <= 1'b0;
            dma_rd_bank_d2  <= 1'b0;
        end else begin
            comp_rd_bank_d1 <= comp_rd_any ? comp_rd_bank : comp_rd_bank_d1;
            comp_rd_bank_d2 <= comp_rd_bank_d1;
            cv_rd1_bank_d1  <= cv_rd1_any  ? cv_rd_bank   : cv_rd1_bank_d1;
            cv_rd1_bank_d2  <= cv_rd1_bank_d1;
            dma_rd_bank_d1  <= (dma_rd_any && dma_rd_grant) ? dma_rd_bank : dma_rd_bank_d1;
            dma_rd_bank_d2  <= dma_rd_bank_d1;
        end
    end

    // WGT_URAM Port A (Conv or LUT load) & Port B (DMA_RD write)
    assign wgt_a_en    = lut_wgt_rd_en || cv_wgt_rd_en;
    assign wgt_a_waddr = lut_wgt_rd_en ? lut_wgt_rd_addr : cv_wgt_rd_waddr;

    // =========================================================================
    // 48-URAM Physical Memory Instantiations (16 + 16 + 16 = 48 URAM288)
    // =========================================================================
    uram_act_4subbank #(.SB_DEPTH(SB_DEPTH)) u_act_bank0 (
        .clk      (clk),
        .rd0_en   (act0_rd0_en),
        .rd0_addr (act0_rd0_addr),
        .rd0_data (act0_rd0_data),
        .wr_en    (act0_wr_en),
        .wr_wstrb (act0_wr_wstrb),
        .wr_addr  (act0_wr_addr),
        .wr_data  (act0_wr_data),
        .rd1_en   (act0_rd1_en),
        .rd1_addr (act0_rd1_addr),
        .rd1_data (act0_rd1_data)
    );

    uram_act_4subbank #(.SB_DEPTH(SB_DEPTH)) u_act_bank1 (
        .clk      (clk),
        .rd0_en   (act1_rd0_en),
        .rd0_addr (act1_rd0_addr),
        .rd0_data (act1_rd0_data),
        .wr_en    (act1_wr_en),
        .wr_wstrb (act1_wr_wstrb),
        .wr_addr  (act1_wr_addr),
        .wr_data  (act1_wr_data),
        .rd1_en   (act1_rd1_en),
        .rd1_addr (act1_rd1_addr),
        .rd1_data (act1_rd1_data)
    );

    uram_dp_256b_be #(.DEPTH(WGT_DEPTH)) u_wgt_uram (
        .clk    (clk),
        .en_a   (wgt_a_en),
        .addr_a (wgt_a_waddr),
        .dout_a (wgt_a_dout),
        .en_b   (wgt_b_en),
        .we_b   (wgt_b_wstrb),
        .addr_b (wgt_b_waddr),
        .din_b  (wgt_b_din)
    );
endmodule

`default_nettype wire
