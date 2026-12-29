// =============================================================================
// ws_conv_engine_2x.sv - 2x Dual-Clock 3D Parallel (PP=4, ICP=16, OCP=32)
//                        WP486 Dual-MAC NHWC16 Conv2D / GEMM Engine
//
// Features:
//   - Pairs adjacent OC16 blocks (oc_blk, oc_blk+1) within the same ANF CONV
//     instruction with zero changes to external NHWC16, weight, or ISA formats.
//   - Bank-safe shadow weight pre-loading during the tail of each K-block:
//       k_stride_cyc >= 30 (paired) / 22 (single) guarantees zero bank-overwrite
//       hazard at col 15 and 100% weight-load hiding on all tiles with M >= 30.
//   - Paced last-K emission (1-cycle bubble when paired & !s2_fallback) matches
//     the 1-beat/cyc ACT_URAM Port B writeback bandwidth with zero extra FIFOs.
//   - Exports 1x-cycle telemetry pulses: tlm_dual_issue, tlm_single_issue,
//     tlm_wgt_wait, tlm_drain_cyc.
// =============================================================================
`default_nettype none

module ws_conv_engine_2x
    import anf_rtl_types_pkg::*;
#(
    parameter int SB_AW          = 13,
    parameter int WGT_AW         = 14,
    parameter int MAX_M_TILE_GRP = 512
)(
    input  wire                  clk,
    input  wire                  clk_2x,
    input  wire                  clk1x_tog,
    input  wire                  rst_n,

    input  wire                  cmd_valid,
    input  anf_conv_cmd_t        cmd,

    anf_act_rd_if.master         act_rd0,
    anf_act_rd_if.master         act_rd1,
    anf_wgt_rd_if.master         wgt_rd,
    anf_act_wr_if.master         act_wr,

    input  wire [2:0]            lut_page,
    input  wire                  lut_load_start,
    input  wire [WGT_AW-1:0]     lut_load_base,
    output wire                  lut_wgt_rd_en,
    output wire [WGT_AW-1:0]     lut_wgt_rd_addr,
    output wire                  lut_load_done,
    anf_ext_lut_if.slave         ext_lut,

    // 2x phase telemetry pulses (1x clock domain)
    output logic                 tlm_dual_issue,
    output logic                 tlm_single_issue,
    output logic                 tlm_wgt_wait,
    output logic                 tlm_drain_cyc,

    output logic                 busy,
    output logic                 done,
    output logic                 w_illegal_err
);
    localparam int COLS  = 16;
    localparam int IDX_W = $clog2(MAX_M_TILE_GRP);         // 9
    localparam int CNT_W = $clog2(MAX_M_TILE_GRP * 2 + 1); // 11 (up to 1024)

    typedef enum logic [4:0] {
        ST_IDLE         = 5'd0,
        ST_SETUP        = 5'd1,
        ST_GEOMETRY     = 5'd2,
        ST_OC_BIAS_RD   = 5'd3,
        ST_OC_BIAS_W1   = 5'd4,
        ST_OC_BIAS_W2   = 5'd5,
        ST_OC_BIAS_CAP  = 5'd6,
        ST_TILE_INIT    = 5'd7,
        ST_TILE_OFFSETS = 5'd8,
        ST_TILE_BASE    = 5'd9,
        ST_TILE_COMMIT  = 5'd10,
        ST_PRE_W        = 5'd11,
        ST_RUN          = 5'd12,
        ST_DRAIN        = 5'd13,
        ST_TILE_NEXT    = 5'd14,
        ST_DONE         = 5'd15
    } state_t;

    state_t state;

    // Registered command parameters
    logic                r_src0_bank, r_dst_bank, r_dp_rd_avail;
    (* max_fanout = 24 *) logic r_src0_bank_rd0, r_src0_bank_rd1, r_dst_bank_wr;
    logic [SB_AW-1:0]    r_src0_sbase, r_dst_sbase;
    logic [WGT_AW-1:0]   r_wgt_wbase, r_bias_wbase;
    logic [7:0]          r_cin_blks, r_cout_blks, r_dst_c_blks;
    logic [15:0]         r_in_h, r_in_w, r_out_h, r_out_w;
    logic [13:0]         r_in_wq, r_out_wq;
    logic [7:0]          r_kh, r_kw, r_sh, r_sw, r_pad_top, r_pad_left;
    logic                r_bias_en, r_relu_en, r_lut_en, r_per_ch;
    logic [7:0]          r_scale, r_shift;
    logic                r_sw_is2, r_s2_fallback;

    // Per-column, per-phase quantization parameters (Phase A & Phase B)
    logic [1:0]          param_word;
    logic                bias_phase; // 0: loading Phase A, 1: loading Phase B
    logic signed [31:0]  ch_bias_a  [0:COLS-1];
    logic [7:0]          ch_scale_a [0:COLS-1];
    logic signed [7:0]   r_bias_a   [0:COLS-1];
    logic signed [31:0]  ch_bias_b  [0:COLS-1];
    logic [7:0]          ch_scale_b [0:COLS-1];
    logic signed [7:0]   r_bias_b   [0:COLS-1];

    // Precomputed strides & geometry
    logic [15:0]         kernel_area;
    logic [15:0]         r_in_row_sb;
    logic [15:0]         r_in_sh_sb;
    logic [SB_AW-1:0]    r_in_step_g0;
    logic [15:0]         r_dst_row_sb;
    (* use_dsp = "no" *) logic [15:0] r_k_blks;
    logic [15:0]         r_tile_max_h;
    logic [15:0]         r_wgt_oc_stride; // k_blks * 8
    logic [WGT_AW-1:0]   bias_rd_ptr;

    // Tile setup pipeline registers
    logic [16:0]         tile_y;
    logic signed [16:0]  tile_ih, tile_iw;
    logic [SB_AW-1:0]    tile_row, tile_col, tile_src, tile_dst, tile_offset;
    logic [15:0]         tile_grp_cnt;

    // Outer loop state
    logic [7:0]          oc_blk;
    logic                oc_pair_active;
    logic [15:0]         oh_start, h_tile;
    logic [IDX_W:0]      m_tile_grp;      // 1..512
    logic [CNT_W-1:0]    eff_m_cyc;       // m_tile_grp (or 2*m_tile_grp in s2 fallback)
    logic [CNT_W-1:0]    k_stride_cyc;    // bank-safe stride per K-block
    logic [CNT_W-1:0]    w_start_cyc;     // k_stride_cyc - w_beats_per_k
    logic [CNT_W-1:0]    last_k_cyc;      // 2*m_tile_grp when paired, else eff_m_cyc
    logic [IDX_W+1:0]    wb_target;       // up to 1024 beats!
    logic [4:0]          w_beats_per_k;   // 16 (paired) or 8 (single)
    logic [WGT_AW-1:0]   oc_wgt_base;

    // Weight streaming state
    logic [4:0]          pre_cyc;
    logic [3:0]          w_beat;
    logic [WGT_AW-1:0]   wgt_ptr_a, wgt_ptr_b;

    // 3-cycle WGT_URAM latency pipe -> drives ws_systolic_pp4_16x16_2x
    logic                wd1_en,    wd2_en,    wd3_en;
    logic [2:0]          wd1_pair,  wd2_pair,  wd3_pair;
    logic                wd1_bank,  wd2_bank,  wd3_bank;
    logic                wd1_phase, wd2_phase, wd3_phase;
    logic                has_more_tiles, has_more_oc;

    // Next K-block precomputation registers
    logic [7:0]          nxt_ic, nxt_ky, nxt_kx;
    logic signed [16:0]  next_ih, next_iw;
    logic [SB_AW-1:0]    next_row, next_col, next_base, next_pix;

    // Activation streaming counters
    logic [15:0]         a_k_idx;
    logic [CNT_W-1:0]    a_cyc;
    logic                a_s2_phase;
    logic [IDX_W-1:0]    a_pidx;
    logic [7:0]          a_ic, a_ky, a_kx;
    logic [15:0]         a_oh;
    logic [13:0]         a_ow_grp;
    logic [15:0]         a_ow_pix;
    logic signed [16:0]  a_ih, a_iw;
    logic [SB_AW-1:0]    a_row_g0_base;
    logic [SB_AW-1:0]    a_pix_g0;
    logic [SB_AW-1:0]    a_dst_row_base;
    logic [SB_AW-1:0]    a_dst_addr;

    logic [IDX_W+1:0]    wb_cnt;
    (* dont_touch = "yes" *) logic busy_r;

    assign busy = busy_r;
    assign done = (state == ST_DONE);

    function automatic logic signed [16:0] calc_iw0(input logic [7:0] kx, input logic [7:0] pl);
        return $signed({9'd0, kx}) - $signed({9'd0, pl});
    endfunction

    logic [3:0] a_pix_valid;
    always_comb begin
        for (int p = 0; p < 4; p++)
            a_pix_valid[p] = (a_ow_pix + 16'(p)) < r_out_w;
    end

    wire is_last_k     = (a_k_idx + 16'd1 == r_k_blks);
    wire last_k_pace   = is_last_k && oc_pair_active && !r_s2_fallback;
    wire act_issue_now = (state == ST_RUN) && (
        is_last_k
            ? (last_k_pace ? ((a_cyc < last_k_cyc) && !a_cyc[0]) : (a_cyc < last_k_cyc))
            : (a_cyc < eff_m_cyc)
    );
    wire act_y_inb = (a_ih >= 17'sd0) && (a_ih < $signed({1'b0, r_in_h}));

    // Shadow weight loading:
    //   - ST_PRE_W: loads K-block 0 into bank 0 (pre_cyc = 0..w_beats_per_k-1)
    //   - ST_RUN:   loads K-block (a_k_idx+1) into bank (!a_k_idx[0]) during last w_beats_per_k cycles
    wire w_run_en       = (state == ST_RUN) && !is_last_k && (a_cyc >= w_start_cyc);
    wire wgt_issue_now  = (state == ST_PRE_W) || w_run_en;
    wire w_cur_phase    = (state == ST_PRE_W) ? pre_cyc[3]   : w_beat[3];
    wire [2:0] w_cur_pr = (state == ST_PRE_W) ? pre_cyc[2:0] : w_beat[2:0];
    wire w_cur_bank     = (state == ST_PRE_W) ? 1'b0         : !a_k_idx[0];

    // Telemetry pulses (registered 1x domain)
    wire emit_now = act_issue_now && (!r_s2_fallback || a_s2_phase);
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            tlm_dual_issue   <= 1'b0;
            tlm_single_issue <= 1'b0;
            tlm_wgt_wait     <= 1'b0;
            tlm_drain_cyc    <= 1'b0;
        end else begin
            tlm_dual_issue   <= emit_now && oc_pair_active;
            tlm_single_issue <= emit_now && !oc_pair_active;
            tlm_wgt_wait     <= (state == ST_PRE_W) || ((state == ST_RUN) && !is_last_k && (a_cyc >= eff_m_cyc));
            tlm_drain_cyc    <= (state == ST_DRAIN) || (state == ST_OC_BIAS_RD) || (state == ST_OC_BIAS_W1) ||
                                (state == ST_OC_BIAS_W2) || (state == ST_OC_BIAS_CAP) ||
                                (state == ST_TILE_INIT) || (state == ST_TILE_OFFSETS) ||
                                (state == ST_TILE_BASE) || (state == ST_TILE_COMMIT) || (state == ST_TILE_NEXT);
        end
    end

    // =========================================================================
    // 4-Pixel NHWC16 SubBank Fetcher (unchanged 1x 5-cycle pipeline)
    // =========================================================================
    logic             fetch_out_valid;
    logic [127:0]     fetch_out_pix [0:3];
    logic [3:0]       fetch_rd0_en, fetch_rd1_en;
    logic [SB_AW-1:0] fetch_rd0_addr [0:3], fetch_rd1_addr [0:3];
    logic [127:0]     fetch_rd0_data [0:3], fetch_rd1_data [0:3];

    always_comb begin
        act_rd0.bank = r_src0_bank_rd0;
        act_rd1.bank = r_src0_bank_rd1;
        act_rd0.en   = fetch_rd0_en;
        act_rd1.en   = fetch_rd1_en;
        for (int sb = 0; sb < 4; sb++) begin
            act_rd0.addr[sb]   = fetch_rd0_addr[sb];
            act_rd1.addr[sb]   = fetch_rd1_addr[sb];
            fetch_rd0_data[sb] = act_rd0.data[sb];
            fetch_rd1_data[sb] = act_rd1.data[sb];
        end
    end

    act_4pix_fetcher #(.SB_AW(SB_AW)) u_fetcher (
        .clk         (clk),
        .rst_n       (rst_n),
        .issue_en    (act_issue_now),
        .sw_is2      (r_sw_is2),
        .dp_rd_avail (r_dp_rd_avail),
        .s2_phase    (a_s2_phase),
        .y_inb       (act_y_inb),
        .x0          (a_iw),
        .in_w        (r_in_w),
        .addr_g0     (a_pix_g0),
        .cb          (r_cin_blks),
        .rd0_en      (fetch_rd0_en),
        .rd0_addr    (fetch_rd0_addr),
        .rd0_data    (fetch_rd0_data),
        .rd1_en      (fetch_rd1_en),
        .rd1_addr    (fetch_rd1_addr),
        .rd1_data    (fetch_rd1_data),
        .out_valid   (fetch_out_valid),
        .out_pix     (fetch_out_pix)
    );

    // 5-Cycle Activation Metadata Pipe matching act_4pix_fetcher
    logic             ad1_emit,  ad2_emit,  ad3_emit,  ad4_emit,  ad5_emit;
    logic             ad1_bank,  ad2_bank,  ad3_bank,  ad4_bank,  ad5_bank;
    logic             ad1_first, ad2_first, ad3_first, ad4_first, ad5_first;
    logic             ad1_last,  ad2_last,  ad3_last,  ad4_last,  ad5_last;
    logic             ad1_pair,  ad2_pair,  ad3_pair,  ad4_pair,  ad5_pair;
    logic [3:0]       ad1_pv,    ad2_pv,    ad3_pv,    ad4_pv,    ad5_pv;
    logic [SB_AW-1:0] ad1_waddr, ad2_waddr, ad3_waddr, ad4_waddr, ad5_waddr;
    logic [IDX_W-1:0] ad1_pidx,  ad2_pidx,  ad3_pidx,  ad4_pidx,  ad5_pidx;

    // =========================================================================
    // Dual-Clock Quad-Pixel 16x16 WP486 Systolic Array (512 DSP48E2 @ 2x)
    // =========================================================================
    logic               sa_ill_pulse, sa_ill_sticky;
    logic signed [31:0] sa_p0_a [0:COLS-1], sa_p1_a [0:COLS-1];
    logic signed [31:0] sa_p2_a [0:COLS-1], sa_p3_a [0:COLS-1];
    logic signed [31:0] sa_p0_b [0:COLS-1], sa_p1_b [0:COLS-1];
    logic signed [31:0] sa_p2_b [0:COLS-1], sa_p3_b [0:COLS-1];

    wire [127:0] sa_act0 = ad5_emit ? fetch_out_pix[0] : 128'd0;
    wire [127:0] sa_act1 = ad5_emit ? fetch_out_pix[1] : 128'd0;
    wire [127:0] sa_act2 = ad5_emit ? fetch_out_pix[2] : 128'd0;
    wire [127:0] sa_act3 = ad5_emit ? fetch_out_pix[3] : 128'd0;

    ws_systolic_pp4_16x16_2x u_systolic (
        .clk              (clk),
        .clk_2x           (clk_2x),
        .clk1x_tog        (clk1x_tog),
        .rst_n            (rst_n),
        .err_clr          (cmd_valid),
        .w_we             (wd3_en),
        .w_pair           (wd3_pair),
        .w_wr_bank        (wd3_bank),
        .w_wr_phase       (wd3_phase),
        .w_wr_data        (wgt_rd.data),
        .act0_vec_in      (sa_act0),
        .act1_vec_in      (sa_act1),
        .act2_vec_in      (sa_act2),
        .act3_vec_in      (sa_act3),
        .act_bank_in      (ad5_bank),
        .w_illegal_pulse  (sa_ill_pulse),
        .w_illegal_sticky (sa_ill_sticky),
        .p0_a_out         (sa_p0_a),
        .p1_a_out         (sa_p1_a),
        .p2_a_out         (sa_p2_a),
        .p3_a_out         (sa_p3_a),
        .p0_b_out         (sa_p0_b),
        .p1_b_out         (sa_p1_b),
        .p2_b_out         (sa_p2_b),
        .p3_b_out         (sa_p3_b)
    );
    assign w_illegal_err = sa_ill_sticky;

    // =========================================================================
    // 9-Cycle Tag SRL (aligns pre2_tag_col0 exactly 2 cyc before sa_p*[0]@+11)
    // =========================================================================
    localparam int TAG_W   = 4 + 4 + SB_AW + IDX_W;
    localparam int TAG_DLY = 9;

    wire [TAG_W-1:0] tag_in = {
        ad5_emit, ad5_first, ad5_last, ad5_pair,
        ad5_pv, ad5_waddr, ad5_pidx
    };
    logic [TAG_W-1:0] tag_sr [0:TAG_DLY-1];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int s = 0; s < TAG_DLY; s++)
                tag_sr[s] <= '0;
        end else begin
            tag_sr[0] <= tag_in;
            for (int s = 1; s < TAG_DLY; s++)
                tag_sr[s] <= tag_sr[s-1];
        end
    end

    wire [TAG_W-1:0] tag_out = tag_sr[TAG_DLY-1];

    // =========================================================================
    // Dual-Phase 128-Lane Accumulator + Shared 64-Lane Requant/LUT/WB
    // =========================================================================
    logic             wb_valid;
    logic [3:0]       wb_pix_valid;
    logic [SB_AW-1:0] wb_addr;
    logic [127:0]     wb_data [0:3];
    wire [17:0]       ep_ctrl = {r_shift[5:0], r_scale, r_per_ch, r_bias_en, r_relu_en, r_lut_en};

    ws_epilogue_64lane_2x #(
        .COLS           (COLS),
        .MAX_M_TILE_GRP (MAX_M_TILE_GRP),
        .SB_AW          (SB_AW),
        .WGT_AW         (WGT_AW)
    ) u_epilogue (
        .clk                (clk),
        .rst_n              (rst_n),
        .ch_bias_a          (ch_bias_a),
        .ch_scale_a         (ch_scale_a),
        .r_bias_a           (r_bias_a),
        .ch_bias_b          (ch_bias_b),
        .ch_scale_b         (ch_scale_b),
        .r_bias_b           (r_bias_b),
        .ctrl_in            (ep_ctrl),
        .pre_valid_col0     (tag_out[TAG_W-1]),
        .pre_first_col0     (tag_out[TAG_W-2]),
        .pre_last_col0      (tag_out[TAG_W-3]),
        .pre_pair_col0      (tag_out[TAG_W-4]),
        .pre_pix_valid_col0 (tag_out[IDX_W+SB_AW +: 4]),
        .pre_wr_addr_col0   (tag_out[IDX_W +: SB_AW]),
        .pre_pidx_col0      (tag_out[IDX_W-1:0]),
        .sa_p0_a            (sa_p0_a),
        .sa_p1_a            (sa_p1_a),
        .sa_p2_a            (sa_p2_a),
        .sa_p3_a            (sa_p3_a),
        .sa_p0_b            (sa_p0_b),
        .sa_p1_b            (sa_p1_b),
        .sa_p2_b            (sa_p2_b),
        .sa_p3_b            (sa_p3_b),
        .lut_page           (lut_page),
        .lut_load_start     (lut_load_start),
        .lut_load_base      (lut_load_base),
        .lut_wgt_rd_en      (lut_wgt_rd_en),
        .lut_wgt_rd_addr    (lut_wgt_rd_addr),
        .lut_wgt_rd_data    (wgt_rd.data),
        .lut_load_done      (lut_load_done),
        .ext_lut_en         (ext_lut.en),
        .ext_lut_indices    (ext_lut.indices),
        .ext_lut_values     (ext_lut.values),
        .wb_valid           (wb_valid),
        .wb_ready           (1'b1),
        .wb_pix_valid       (wb_pix_valid),
        .wb_addr            (wb_addr),
        .wb_data            (wb_data),
        .skid_level         (),
        .skid_overflow      ()
    );

    wire wb_fire = ((state == ST_RUN) || (state == ST_DRAIN)) && wb_valid;
    always_comb begin
        act_wr.bank = r_dst_bank_wr;
        for (int sb = 0; sb < 4; sb++) begin
            act_wr.en[sb]    = wb_fire && wb_pix_valid[sb];
            act_wr.wstrb[sb] = 16'hFFFF;
            act_wr.addr[sb]  = wb_addr;
            act_wr.data[sb]  = wb_data[sb];
        end
    end

    // Registered WGT_URAM Port A drive (0 LUTs to URAM EN_A/ADDR_A)
    logic              wgt_rd_en_r;
    logic [WGT_AW-1:0] wgt_rd_waddr_r;
    assign wgt_rd.en    = wgt_rd_en_r;
    assign wgt_rd.waddr = wgt_rd_waddr_r;

    logic              n_wgt_rd_en;
    logic [WGT_AW-1:0] n_wgt_rd_waddr;
    always_comb begin
        n_wgt_rd_en    = 1'b0;
        n_wgt_rd_waddr = w_cur_phase ? wgt_ptr_b : wgt_ptr_a;
        if (state == ST_OC_BIAS_RD) begin
            n_wgt_rd_en    = 1'b1;
            n_wgt_rd_waddr = bias_rd_ptr;
        end else if (wgt_issue_now) begin
            n_wgt_rd_en    = 1'b1;
            n_wgt_rd_waddr = w_cur_phase ? wgt_ptr_b : wgt_ptr_a;
        end
    end

    // =========================================================================
    // Main Sequential Control FSM
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= ST_IDLE;
            busy_r          <= 1'b0;
            r_src0_bank     <= 1'b0;
            r_dst_bank      <= 1'b0;
            r_src0_bank_rd0 <= 1'b0;
            r_src0_bank_rd1 <= 1'b0;
            r_dst_bank_wr   <= 1'b0;
            r_dp_rd_avail   <= 1'b0;
            r_src0_sbase    <= '0;
            r_wgt_wbase     <= '0;
            r_dst_sbase     <= '0;
            r_bias_wbase    <= '0;
            r_cin_blks      <= 8'd1;
            r_cout_blks     <= 8'd1;
            r_dst_c_blks    <= 8'd1;
            r_in_h          <= '0;
            r_in_w          <= '0;
            r_out_h         <= '0;
            r_out_w         <= '0;
            r_in_wq         <= '0;
            r_out_wq        <= '0;
            r_kh            <= 8'd1;
            r_kw            <= 8'd1;
            r_sh            <= 8'd1;
            r_sw            <= 8'd1;
            r_pad_top       <= '0;
            r_pad_left      <= '0;
            r_bias_en       <= 1'b0;
            r_relu_en       <= 1'b0;
            r_lut_en        <= 1'b0;
            r_per_ch        <= 1'b0;
            r_scale         <= 8'd1;
            r_shift         <= 8'd0;
            r_sw_is2        <= 1'b0;
            r_s2_fallback   <= 1'b0;
            param_word      <= '0;
            bias_phase      <= 1'b0;
            kernel_area     <= '0;
            r_in_row_sb     <= '0;
            r_in_sh_sb      <= '0;
            r_in_step_g0    <= '0;
            r_dst_row_sb    <= '0;
            r_k_blks        <= '0;
            r_tile_max_h    <= 16'd1;
            r_wgt_oc_stride <= '0;
            bias_rd_ptr     <= '0;
            tile_y          <= '0;
            tile_ih         <= '0;
            tile_iw         <= '0;
            tile_row        <= '0;
            tile_col        <= '0;
            tile_src        <= '0;
            tile_dst        <= '0;
            tile_offset     <= '0;
            tile_grp_cnt    <= '0;
            oc_blk          <= '0;
            oc_pair_active  <= 1'b0;
            oh_start        <= '0;
            h_tile          <= 16'd1;
            m_tile_grp      <= '0;
            eff_m_cyc       <= '0;
            k_stride_cyc    <= CNT_W'(16);
            w_start_cyc     <= '0;
            last_k_cyc      <= '0;
            wb_target       <= '0;
            w_beats_per_k   <= 5'd8;
            oc_wgt_base     <= '0;
            pre_cyc         <= '0;
            w_beat          <= '0;
            wgt_ptr_a       <= '0;
            wgt_ptr_b       <= '0;
            wgt_rd_en_r     <= 1'b0;
            wgt_rd_waddr_r  <= '0;
            wd1_en          <= 1'b0; wd2_en    <= 1'b0; wd3_en    <= 1'b0;
            wd1_pair        <= '0;   wd2_pair  <= '0;   wd3_pair  <= '0;
            wd1_bank        <= 1'b0; wd2_bank  <= 1'b0; wd3_bank  <= 1'b0;
            wd1_phase       <= 1'b0; wd2_phase <= 1'b0; wd3_phase <= 1'b0;
            has_more_tiles  <= 1'b0;
            has_more_oc     <= 1'b0;
            nxt_ic          <= '0; nxt_ky <= '0; nxt_kx <= '0;
            next_ih         <= '0; next_iw <= '0;
            next_row        <= '0; next_col <= '0; next_base <= '0; next_pix <= '0;
            a_k_idx         <= '0;
            a_cyc           <= '0;
            a_s2_phase      <= 1'b0;
            a_pidx          <= '0;
            a_ic            <= '0; a_ky <= '0; a_kx <= '0;
            a_oh            <= '0; a_ow_grp <= '0; a_ow_pix <= '0;
            a_ih            <= '0; a_iw <= '0;
            a_row_g0_base   <= '0; a_pix_g0 <= '0;
            a_dst_row_base  <= '0; a_dst_addr <= '0;
            ad1_emit        <= 1'b0; ad2_emit  <= 1'b0; ad3_emit  <= 1'b0; ad4_emit  <= 1'b0; ad5_emit  <= 1'b0;
            ad1_bank        <= 1'b0; ad2_bank  <= 1'b0; ad3_bank  <= 1'b0; ad4_bank  <= 1'b0; ad5_bank  <= 1'b0;
            ad1_first       <= 1'b0; ad2_first <= 1'b0; ad3_first <= 1'b0; ad4_first <= 1'b0; ad5_first <= 1'b0;
            ad1_last        <= 1'b0; ad2_last  <= 1'b0; ad3_last  <= 1'b0; ad4_last  <= 1'b0; ad5_last  <= 1'b0;
            ad1_pair        <= 1'b0; ad2_pair  <= 1'b0; ad3_pair  <= 1'b0; ad4_pair  <= 1'b0; ad5_pair  <= 1'b0;
            ad1_pv          <= '0;   ad2_pv    <= '0;   ad3_pv    <= '0;   ad4_pv    <= '0;   ad5_pv    <= '0;
            ad1_waddr       <= '0;   ad2_waddr <= '0;   ad3_waddr <= '0;   ad4_waddr <= '0;   ad5_waddr <= '0;
            ad1_pidx        <= '0;   ad2_pidx  <= '0;   ad3_pidx  <= '0;   ad4_pidx  <= '0;   ad5_pidx  <= '0;
            wb_cnt          <= '0;
        end else begin
            wgt_rd_en_r    <= n_wgt_rd_en;
            wgt_rd_waddr_r <= n_wgt_rd_waddr;

            wd1_en    <= wgt_issue_now;
            wd1_pair  <= w_cur_pr;
            wd1_bank  <= w_cur_bank;
            wd1_phase <= w_cur_phase;
            wd2_en    <= wd1_en;    wd3_en    <= wd2_en;
            wd2_pair  <= wd1_pair;  wd3_pair  <= wd2_pair;
            wd2_bank  <= wd1_bank;  wd3_bank  <= wd2_bank;
            wd2_phase <= wd1_phase; wd3_phase <= wd2_phase;

            ad1_emit  <= emit_now;
            ad1_bank  <= a_k_idx[0];
            ad1_first <= (a_k_idx == 16'd0);
            ad1_last  <= is_last_k;
            ad1_pair  <= oc_pair_active;
            ad1_pv    <= a_pix_valid;
            ad1_waddr <= a_dst_addr;
            ad1_pidx  <= a_pidx;

            ad2_emit  <= ad1_emit;  ad3_emit  <= ad2_emit;  ad4_emit  <= ad3_emit;  ad5_emit  <= ad4_emit;
            ad2_bank  <= ad1_bank;  ad3_bank  <= ad2_bank;  ad4_bank  <= ad3_bank;  ad5_bank  <= ad4_bank;
            ad2_first <= ad1_first; ad3_first <= ad2_first; ad4_first <= ad3_first; ad5_first <= ad4_first;
            ad2_last  <= ad1_last;  ad3_last  <= ad2_last;  ad4_last  <= ad3_last;  ad5_last  <= ad4_last;
            ad2_pair  <= ad1_pair;  ad3_pair  <= ad2_pair;  ad4_pair  <= ad3_pair;  ad5_pair  <= ad4_pair;
            ad2_pv    <= ad1_pv;    ad3_pv    <= ad2_pv;    ad4_pv    <= ad3_pv;    ad5_pv    <= ad4_pv;
            ad2_waddr <= ad1_waddr; ad3_waddr <= ad2_waddr; ad4_waddr <= ad3_waddr; ad5_waddr <= ad4_waddr;
            ad2_pidx  <= ad1_pidx;  ad3_pidx  <= ad2_pidx;  ad4_pidx  <= ad3_pidx;  ad5_pidx  <= ad4_pidx;

            if (wb_fire)
                wb_cnt <= wb_cnt + (IDX_W+2)'(1);

            case (state)
                ST_IDLE: begin
                    if (cmd_valid) begin
                        automatic logic [15:0] in_wq_t  = (cmd.in_w  + 16'd3) >> 2;
                        automatic logic [15:0] out_wq_t = (cmd.out_w + 16'd3) >> 2;
                        r_src0_bank     <= cmd.src0_bank;
                        r_dst_bank      <= cmd.dst_bank;
                        r_src0_bank_rd0 <= cmd.src0_bank;
                        r_src0_bank_rd1 <= cmd.src0_bank;
                        r_dst_bank_wr   <= cmd.dst_bank;
                        r_dp_rd_avail <= cmd.dp_rd_avail;
                        r_src0_sbase  <= cmd.src0_sbase;
                        r_wgt_wbase   <= cmd.wgt_wbase;
                        r_dst_sbase   <= cmd.dst_sbase;
                        r_bias_wbase  <= cmd.bias_wbase;
                        r_cin_blks    <= (cmd.cin_blks == 8'd0) ? 8'd1 : cmd.cin_blks;
                        r_cout_blks   <= (cmd.cout_blks == 8'd0) ? 8'd1 : cmd.cout_blks;
                        r_dst_c_blks  <= (cmd.dst_c_blks == 8'd0)
                                         ? ((cmd.cout_blks == 8'd0) ? 8'd1 : cmd.cout_blks)
                                         : cmd.dst_c_blks;
                        r_in_h        <= cmd.in_h;
                        r_in_w        <= cmd.in_w;
                        r_out_h       <= cmd.out_h;
                        r_out_w       <= cmd.out_w;
                        r_in_wq       <= in_wq_t[13:0];
                        r_out_wq      <= out_wq_t[13:0];
                        r_kh          <= cmd.kh;
                        r_kw          <= cmd.kw;
                        r_sh          <= cmd.sh;
                        r_sw          <= cmd.sw;
                        r_sw_is2      <= (cmd.sw == 8'd2);
                        r_s2_fallback <= (cmd.sw == 8'd2) && !cmd.dp_rd_avail;
                        r_pad_top     <= cmd.pad_top;
                        r_pad_left    <= cmd.pad_left;
                        r_bias_en     <= cmd.flags[1];
                        r_relu_en     <= cmd.flags[3];
                        r_lut_en      <= cmd.flags[4];
                        r_per_ch      <= cmd.flags[5] && cmd.flags[1] && cmd.flags[2];
                        param_word    <= 2'd0;
                        bias_phase    <= 1'b0;
                        r_scale       <= cmd.flags[2] ? cmd.imm[7:0] : 8'd1;
                        r_shift       <= cmd.flags[2] ? cmd.imm[15:8] : 8'd0;
                        busy_r        <= 1'b1;
                        state         <= ST_SETUP;
                    end
                end

                ST_SETUP: begin
                    kernel_area  <= {8'd0, r_kh} * {8'd0, r_kw};
                    r_in_row_sb  <= {2'd0, r_in_wq}  * {8'd0, r_cin_blks};
                    r_dst_row_sb <= {2'd0, r_out_wq} * {8'd0, r_dst_c_blks};
                    r_in_step_g0 <= r_sw_is2 ? (SB_AW'(r_cin_blks) << 1) : SB_AW'(r_cin_blks);
                    state        <= ST_GEOMETRY;
                end

                ST_GEOMETRY: begin
                    (* use_dsp = "no" *) automatic logic [15:0] kblks = kernel_area * {8'd0, r_cin_blks};
                    automatic logic [15:0] max_h = 16'd1;
                    if (r_out_wq <= 14'd512) max_h = 16'(MAX_M_TILE_GRP / 512);
                    if (r_out_wq <= 14'd256) max_h = 16'(MAX_M_TILE_GRP / 256);
                    if (r_out_wq <= 14'd170) max_h = 16'(MAX_M_TILE_GRP / 170);
                    if (r_out_wq <= 14'd128) max_h = 16'(MAX_M_TILE_GRP / 128);
                    if (r_out_wq <= 14'd108) max_h = 16'(MAX_M_TILE_GRP / 108);
                    if (r_out_wq <= 14'd85)  max_h = 16'(MAX_M_TILE_GRP / 85);
                    if (r_out_wq <= 14'd64)  max_h = 16'(MAX_M_TILE_GRP / 64);
                    if (r_out_wq <= 14'd54)  max_h = 16'(MAX_M_TILE_GRP / 54);
                    if (r_out_wq <= 14'd42)  max_h = 16'(MAX_M_TILE_GRP / 42);
                    if (r_out_wq <= 14'd32)  max_h = 16'(MAX_M_TILE_GRP / 32);
                    if (r_out_wq <= 14'd28)  max_h = 16'(MAX_M_TILE_GRP / 28);
                    if (r_out_wq <= 14'd27)  max_h = 16'(MAX_M_TILE_GRP / 27);
                    if (r_out_wq <= 14'd20)  max_h = 16'(MAX_M_TILE_GRP / 20);
                    if (r_out_wq <= 14'd16)  max_h = 16'(MAX_M_TILE_GRP / 16);
                    if (r_out_wq <= 14'd14)  max_h = 16'(MAX_M_TILE_GRP / 14);
                    if (r_out_wq <= 14'd10)  max_h = 16'(MAX_M_TILE_GRP / 10);
                    if (r_out_wq <= 14'd8)   max_h = 16'(MAX_M_TILE_GRP / 8);
                    if (r_out_wq <= 14'd7)   max_h = 16'(MAX_M_TILE_GRP / 7);
                    if (r_out_wq <= 14'd4)   max_h = 16'(MAX_M_TILE_GRP / 4);
                    if (r_out_wq <= 14'd2)   max_h = 16'(MAX_M_TILE_GRP / 2);
                    if (r_out_wq <= 14'd1)   max_h = 16'(MAX_M_TILE_GRP / 1);

                    r_in_sh_sb      <= r_in_row_sb * {8'd0, r_sh};
                    r_k_blks        <= kblks;
                    r_tile_max_h    <= max_h;
                    r_wgt_oc_stride <= kblks << 3;
                    bias_rd_ptr     <= r_bias_wbase;
                    oc_blk          <= 8'd0;
                    oc_pair_active  <= (r_cout_blks > 8'd1);
                    oc_wgt_base     <= r_wgt_wbase;
                    oh_start        <= 16'd0;
                    bias_phase      <= 1'b0;
                    param_word      <= 2'd0;

                    if (r_out_h == 16'd0 || r_out_w == 16'd0 || kernel_area == 16'd0)
                        state <= ST_DONE;
                    else if (r_bias_en)
                        state <= ST_OC_BIAS_RD;
                    else
                        state <= ST_TILE_INIT;
                end

                // -------------------------------------------------------------
                // Load Per-Channel Bias + Scale for Phase A (and Phase B if paired)
                // -------------------------------------------------------------
                ST_OC_BIAS_RD: begin
                    bias_rd_ptr <= bias_rd_ptr + WGT_AW'(1);
                    state       <= ST_OC_BIAS_W1;
                end

                ST_OC_BIAS_W1: state <= ST_OC_BIAS_W2;
                ST_OC_BIAS_W2: state <= ST_OC_BIAS_CAP;

                ST_OC_BIAS_CAP: begin
                    if (r_per_ch && param_word < 2'd2) begin
                        for (int i = 0; i < 8; i++) begin
                            if (!bias_phase)
                                ch_bias_a[{param_word[0], i[2:0]}] <= wgt_rd.data[i*32 +: 32];
                            else
                                ch_bias_b[{param_word[0], i[2:0]}] <= wgt_rd.data[i*32 +: 32];
                        end
                        param_word <= param_word + 2'd1;
                        state      <= ST_OC_BIAS_RD;
                    end else begin
                        for (int i = 0; i < COLS; i++) begin
                            if (!bias_phase) begin
                                r_bias_a[i]   <= signed'(wgt_rd.data[i*8 +: 8]);
                                ch_scale_a[i] <= wgt_rd.data[i*8 +: 8];
                            end else begin
                                r_bias_b[i]   <= signed'(wgt_rd.data[i*8 +: 8]);
                                ch_scale_b[i] <= wgt_rd.data[i*8 +: 8];
                            end
                        end
                        param_word <= 2'd0;
                        if (!bias_phase && oc_pair_active) begin
                            bias_phase <= 1'b1;
                            state      <= ST_OC_BIAS_RD;
                        end else begin
                            bias_phase <= 1'b0;
                            state      <= ST_TILE_INIT;
                        end
                    end
                end

                // -------------------------------------------------------------
                // Spatial Strip Tile Setup (4 pipelined cycles)
                // -------------------------------------------------------------
                ST_TILE_INIT: begin
                    automatic logic [15:0] rem_h = r_out_h - oh_start;
                    automatic logic [15:0] ht    = (rem_h > r_tile_max_h) ? r_tile_max_h : rem_h;
                    tile_y      <= {1'b0, oh_start} * {9'd0, r_sh};
                    tile_iw     <= calc_iw0(8'd0, r_pad_left);
                    tile_offset <= SB_AW'(oh_start * r_dst_row_sb);
                    h_tile      <= ht;
                    state       <= ST_TILE_OFFSETS;
                end

                ST_TILE_OFFSETS: begin
                    automatic logic signed [16:0] g0_t = tile_iw >>> 2;
                    tile_ih      <= $signed(tile_y) - $signed({9'd0, r_pad_top});
                    tile_col     <= SB_AW'(g0_t * $signed({9'd0, r_cin_blks}));
                    tile_grp_cnt <= h_tile * {2'd0, r_out_wq};
                    tile_dst     <= r_dst_sbase + tile_offset + SB_AW'(oc_blk);
                    state        <= ST_TILE_BASE;
                end

                ST_TILE_BASE: begin
                    tile_row <= SB_AW'(tile_ih * $signed({1'b0, r_in_row_sb}));
                    tile_src <= r_src0_sbase + tile_col;
                    state    <= ST_TILE_COMMIT;
                end

                ST_TILE_COMMIT: begin
                    automatic logic [CNT_W-1:0] em = r_s2_fallback
                        ? {tile_grp_cnt[IDX_W:0], 1'b0}
                        : {1'b0, tile_grp_cnt[IDX_W:0]};
                    automatic logic [4:0] wbpk = oc_pair_active ? 5'd16 : 5'd8;
                    automatic logic [CNT_W-1:0] ks = oc_pair_active
                        ? ((em >= CNT_W'(30)) ? em : ((em + CNT_W'(31)) >> 1))
                        : ((em >= CNT_W'(22)) ? em : ((em + CNT_W'(23)) >> 1));

                    m_tile_grp     <= tile_grp_cnt[IDX_W:0];
                    eff_m_cyc      <= em;
                    w_beats_per_k  <= wbpk;
                    k_stride_cyc   <= ks;
                    w_start_cyc    <= ks - CNT_W'(wbpk);
                    last_k_cyc     <= (oc_pair_active && !r_s2_fallback)
                                      ? {tile_grp_cnt[IDX_W:0], 1'b0}
                                      : em;
                    wb_target      <= oc_pair_active
                                      ? {tile_grp_cnt[IDX_W:0], 1'b0}
                                      : {1'b0, tile_grp_cnt[IDX_W:0]};

                    pre_cyc        <= 5'd0;
                    w_beat         <= 4'd0;
                    wgt_ptr_a      <= oc_wgt_base;
                    wgt_ptr_b      <= oc_wgt_base + r_wgt_oc_stride[WGT_AW-1:0];

                    a_k_idx        <= 16'd0;
                    a_cyc          <= '0;
                    a_s2_phase     <= 1'b0;
                    a_pidx         <= '0;
                    a_ic           <= 8'd0;
                    a_ky           <= 8'd0;
                    a_kx           <= 8'd0;
                    a_oh           <= 16'd0;
                    a_ow_grp       <= 14'd0;
                    a_ow_pix       <= 16'd0;
                    a_ih           <= tile_ih;
                    a_iw           <= tile_iw;
                    a_row_g0_base  <= tile_src + tile_row;
                    a_pix_g0       <= tile_src + tile_row;
                    a_dst_row_base <= tile_dst;
                    a_dst_addr     <= tile_dst;

                    wb_cnt         <= '0;
                    state          <= ST_PRE_W;
                end

                // -------------------------------------------------------------
                // Pre-load K-block 0 into bank 0 (8 cycles single, 16 paired)
                // -------------------------------------------------------------
                ST_PRE_W: begin
                    if (!pre_cyc[3])
                        wgt_ptr_a <= wgt_ptr_a + WGT_AW'(1);
                    else
                        wgt_ptr_b <= wgt_ptr_b + WGT_AW'(1);

                    if (pre_cyc + 5'd1 == w_beats_per_k) begin
                        pre_cyc <= 5'd0;
                        w_beat  <= 4'd0;
                        state   <= ST_RUN;
                    end else begin
                        pre_cyc <= pre_cyc + 5'd1;
                    end
                end

                // -------------------------------------------------------------
                // Continuous K-Block & 4-Pixel Spatial Streaming
                // -------------------------------------------------------------
                ST_RUN: begin
                    // 1. Shadow weight loader for K-block (a_k_idx + 1)
                    if (w_run_en) begin
                        if (!w_beat[3])
                            wgt_ptr_a <= wgt_ptr_a + WGT_AW'(1);
                        else
                            wgt_ptr_b <= wgt_ptr_b + WGT_AW'(1);
                        w_beat <= w_beat + 4'd1;
                    end

                    // 2. Multi-cycle Next K-Block Base Precomputation (cycles 0..3)
                    if (a_cyc == CNT_W'(0)) begin
                        if (a_ic + 8'd1 < r_cin_blks) begin
                            nxt_ic <= a_ic + 8'd1; nxt_kx <= a_kx; nxt_ky <= a_ky;
                        end else if (a_kx + 8'd1 < r_kw) begin
                            nxt_ic <= 8'd0; nxt_kx <= a_kx + 8'd1; nxt_ky <= a_ky;
                        end else begin
                            nxt_ic <= 8'd0; nxt_kx <= 8'd0; nxt_ky <= a_ky + 8'd1;
                        end
                    end
                    if (a_cyc == CNT_W'(1)) begin
                        next_ih <= tile_ih + $signed({9'd0, nxt_ky});
                        next_iw <= calc_iw0(nxt_kx, r_pad_left);
                    end
                    if (a_cyc == CNT_W'(2)) begin
                        automatic logic signed [16:0] ng0 = next_iw >>> 2;
                        next_row  <= SB_AW'(next_ih * $signed({1'b0, r_in_row_sb}));
                        next_col  <= SB_AW'(ng0 * $signed({9'd0, r_cin_blks})) + SB_AW'(nxt_ic);
                        next_base <= r_src0_sbase;
                    end
                    if (a_cyc == CNT_W'(3)) begin
                        next_pix <= next_base + next_row + next_col;
                    end

                    // 3. Advance Activation Issuer (respecting last_k_pace even-cycle emission)
                    if (act_issue_now) begin
                        if (r_s2_fallback && !a_s2_phase) begin
                            a_s2_phase <= 1'b1;
                        end else begin
                            a_s2_phase <= 1'b0;
                            a_pidx     <= a_pidx + IDX_W'(1);
                            if (a_ow_grp + 14'd1 < r_out_wq) begin
                                a_ow_grp   <= a_ow_grp + 14'd1;
                                a_ow_pix   <= a_ow_pix + 16'd4;
                                a_iw       <= a_iw + (r_sw_is2 ? 17'sd8 : 17'sd4);
                                a_pix_g0   <= a_pix_g0 + r_in_step_g0;
                                a_dst_addr <= a_dst_addr + SB_AW'(r_dst_c_blks);
                            end else begin
                                a_ow_grp       <= 14'd0;
                                a_ow_pix       <= 16'd0;
                                a_oh           <= a_oh + 16'd1;
                                a_ih           <= a_ih + $signed({9'd0, r_sh});
                                a_iw           <= calc_iw0(a_kx, r_pad_left);
                                a_row_g0_base  <= a_row_g0_base + SB_AW'(r_in_sh_sb);
                                a_pix_g0       <= a_row_g0_base + SB_AW'(r_in_sh_sb);
                                a_dst_row_base <= a_dst_row_base + SB_AW'(r_dst_row_sb);
                                a_dst_addr     <= a_dst_row_base + SB_AW'(r_dst_row_sb);
                            end
                        end
                    end

                    // 4. End of K-Block or End of Tile
                    if (is_last_k && (a_cyc + CNT_W'(1) >= last_k_cyc)) begin
                        state <= ST_DRAIN;
                    end else if (!is_last_k && (a_cyc + CNT_W'(1) == k_stride_cyc)) begin
                        a_cyc          <= '0;
                        w_beat         <= 4'd0;
                        a_s2_phase     <= 1'b0;
                        a_pidx         <= '0;
                        a_k_idx        <= a_k_idx + 16'd1;
                        a_ic           <= nxt_ic;
                        a_kx           <= nxt_kx;
                        a_ky           <= nxt_ky;
                        a_oh           <= 16'd0;
                        a_ow_grp       <= 14'd0;
                        a_ow_pix       <= 16'd0;
                        a_ih           <= next_ih;
                        a_iw           <= next_iw;
                        a_row_g0_base  <= next_pix;
                        a_pix_g0       <= next_pix;
                        a_dst_row_base <= tile_dst;
                        a_dst_addr     <= tile_dst;
                    end else begin
                        a_cyc <= a_cyc + CNT_W'(1);
                    end
                end

                ST_DRAIN: begin
                    has_more_tiles <= (oh_start + h_tile < r_out_h);
                    has_more_oc    <= oc_pair_active
                                      ? (oc_blk + 8'd2 < r_cout_blks)
                                      : (oc_blk + 8'd1 < r_cout_blks);
                    if (wb_cnt >= wb_target)
                        state <= ST_TILE_NEXT;
                end

                ST_TILE_NEXT: begin
                    if (has_more_tiles) begin
                        oh_start <= oh_start + h_tile;
                        state    <= ST_TILE_INIT;
                    end else if (has_more_oc) begin
                        automatic logic [7:0] next_oc = oc_blk + (oc_pair_active ? 8'd2 : 8'd1);
                        oc_blk         <= next_oc;
                        oc_pair_active <= (next_oc + 8'd1 < r_cout_blks);
                        oc_wgt_base    <= oc_wgt_base + (oc_pair_active
                                           ? (r_wgt_oc_stride[WGT_AW-1:0] << 1)
                                           : r_wgt_oc_stride[WGT_AW-1:0]);
                        oh_start       <= 16'd0;
                        bias_phase     <= 1'b0;
                        param_word     <= 2'd0;
                        if (r_bias_en)
                            state <= ST_OC_BIAS_RD;
                        else
                            state <= ST_TILE_INIT;
                    end else begin
                        state <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    busy_r <= 1'b0;
                    state  <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
