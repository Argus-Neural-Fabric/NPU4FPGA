// =============================================================================
// ws_col_2x_ooc_proto.sv - V1 Single-Column PP4 2x Dual-Clock OOC Prototype
//
// Combines:
//   - 2 x ws_dsp_dual_mac_col_2x (32 DSP48E2: P0/P1 + P2/P3, 2x clock cascade)
//   - 1x west triangular input skew: floor((r % 8) / 2) cycles (0,0,1,1,2,2,3,3)
//   - Dual 512 x 128-bit Simple Dual-Port BRAM accumulators (4 RAMB36E2 total):
//       Phase A (oc_blk) and Phase B (oc_blk+1) accumulate at full 1x rate
//       (256 bits/col/clk -> 4,096 bits/clk across 16 columns)
//   - Shared 4-pixel bit-exact 33x9 requant pipeline (8 DSP48E2) with per-phase
//     bias/scale/r_bias selection + 16-entry skid FIFO with wb_ready backpressure
// =============================================================================
`default_nettype none

module ws_col_2x_ooc_proto #(
    parameter int SEG_ROWS       = 8,
    parameter int NUM_SEGS       = 2,
    parameter int ROWS           = SEG_ROWS * NUM_SEGS, // 16
    parameter int MAX_M_TILE_GRP = 512,
    parameter int SB_AW          = 13,
    parameter int IDX_W          = $clog2(MAX_M_TILE_GRP)
)(
    input  wire                        clk,
    input  wire                        clk_2x,
    input  wire                        rst_n,        // synchronized to clk (MMCM locked)
    input  wire                        soft_rst_n,   // per-job reset in clk

    // Dual-row shadow weight write (1x domain)
    input  wire                        w_we,
    input  wire [$clog2(SEG_ROWS)-1:0] w_pair,
    input  wire                        w_wr_bank,
    input  wire                        w_wr_phase,   // 0: Phase A, 1: Phase B
    input  wire signed [7:0]           w_wr_data_lo, // rows 0..7
    input  wire signed [7:0]           w_wr_data_hi, // rows 8..15

    // Unskewed 4 x 128-bit NHWC16 activation vectors + metadata (1x domain)
    input  wire [ROWS*8-1:0]           act0_vec_in,
    input  wire [ROWS*8-1:0]           act1_vec_in,
    input  wire [ROWS*8-1:0]           act2_vec_in,
    input  wire [ROWS*8-1:0]           act3_vec_in,
    input  wire                        act_bank_in,

    // Aligned with act*_vec_in at west edge
    input  wire                        in_valid,
    input  wire                        in_first_k,
    input  wire                        in_last_k,
    input  wire                        in_pair,      // 1: both Phase A & B active, 0: Phase A only
    input  wire [3:0]                  in_pix_valid,
    input  wire [SB_AW-1:0]            in_wr_addr,
    input  wire [IDX_W-1:0]            in_pidx,

    // Per-phase quantization parameters (1x domain)
    input  wire signed [31:0]          ch_bias_a,
    input  wire [7:0]                  ch_scale_a,
    input  wire signed [7:0]           r_bias_a,
    input  wire signed [31:0]          ch_bias_b,
    input  wire [7:0]                  ch_scale_b,
    input  wire signed [7:0]           r_bias_b,
    input  wire [17:0]                 ctrl_in,      // {shift[5:0], scale[7:0], per_ch, bias_en, relu_en, lut_en}

    // Raw INT32 dual-phase dot-product taps for direct scalar verification
    output logic                       sa_out_valid,
    output logic signed [31:0]         sa_p0_a, sa_p1_a, sa_p2_a, sa_p3_a,
    output logic signed [31:0]         sa_p0_b, sa_p1_b, sa_p2_b, sa_p3_b,

    // Writeback stream (with backpressure)
    output logic                       wb_valid,
    input  wire                        wb_ready,
    output logic                       wb_is_phB,
    output logic [3:0]                 wb_pix_valid,
    output logic [SB_AW-1:0]           wb_addr,
    output logic [31:0]                wb_data,      // 4 pixels x INT8 for this column
    output logic [4:0]                 skid_level,
    output logic                       skid_overflow
);
    function automatic logic signed [7:0] sat_add_i8(
        input logic signed [7:0] a,
        input logic signed [7:0] b
    );
        logic signed [8:0] s;
        s = 9'(a) + 9'(b);
        if (s > 9'sd127)       return 8'sd127;
        else if (s < -9'sd128) return -8'sd128;
        else                   return s[7:0];
    endfunction

    // -------------------------------------------------------------------------
    // Master 1x Toggle (driven by top-level MMCM-locked rst_n, never soft_rst_n)
    // -------------------------------------------------------------------------
    logic clk1x_tog;
    always_ff @(posedge clk) begin
        if (!rst_n) clk1x_tog <= 1'b0;
        else        clk1x_tog <= ~clk1x_tog;
    end

    // -------------------------------------------------------------------------
    // 1x Half-Depth Triangular Input Skew: row r delayed by floor((r % 8) / 2)
    // -------------------------------------------------------------------------
    logic signed [7:0] a0_sk [0:ROWS-1], a1_sk [0:ROWS-1];
    logic signed [7:0] a2_sk [0:ROWS-1], a3_sk [0:ROWS-1];
    logic              bk_sk [0:ROWS-1];

    genvar r;
    generate
        for (r = 0; r < ROWS; r++) begin : g_skew
            localparam int D = (r % SEG_ROWS) / 2;
            if (D == 0) begin : g_d0
                assign a0_sk[r] = signed'(act0_vec_in[r*8 +: 8]);
                assign a1_sk[r] = signed'(act1_vec_in[r*8 +: 8]);
                assign a2_sk[r] = signed'(act2_vec_in[r*8 +: 8]);
                assign a3_sk[r] = signed'(act3_vec_in[r*8 +: 8]);
                assign bk_sk[r] = act_bank_in;
            end else begin : g_dn
                logic signed [7:0] sr0 [0:D-1], sr1 [0:D-1], sr2 [0:D-1], sr3 [0:D-1];
                logic              srb [0:D-1];
                always_ff @(posedge clk) begin
                    sr0[0] <= signed'(act0_vec_in[r*8 +: 8]);
                    sr1[0] <= signed'(act1_vec_in[r*8 +: 8]);
                    sr2[0] <= signed'(act2_vec_in[r*8 +: 8]);
                    sr3[0] <= signed'(act3_vec_in[r*8 +: 8]);
                    srb[0] <= act_bank_in;
                    for (int s = 1; s < D; s++) begin
                        sr0[s] <= sr0[s-1];
                        sr1[s] <= sr1[s-1];
                        sr2[s] <= sr2[s-1];
                        sr3[s] <= sr3[s-1];
                        srb[s] <= srb[s-1];
                    end
                end
                assign a0_sk[r] = sr0[D-1];
                assign a1_sk[r] = sr1[D-1];
                assign a2_sk[r] = sr2[D-1];
                assign a3_sk[r] = sr3[D-1];
                assign bk_sk[r] = srb[D-1];
            end
        end
    endgenerate

    // Replicated quarter-column weight write registers (matching PP4 timing arch)
    (* dont_touch = "yes" *) logic                        w_we_a, w_we_b;
    (* dont_touch = "yes" *) logic [$clog2(SEG_ROWS)-1:0] w_pair_a, w_pair_b;
    (* dont_touch = "yes" *) logic                        w_bk_a, w_bk_b;
    (* dont_touch = "yes" *) logic                        w_ph_a, w_ph_b;
    (* dont_touch = "yes" *) logic signed [7:0]           w_lo0_a, w_lo1_a, w_hi0_a, w_hi1_a;
    (* dont_touch = "yes" *) logic signed [7:0]           w_lo0_b, w_lo1_b, w_hi0_b, w_hi1_b;

    always_ff @(posedge clk) begin
        if (!soft_rst_n) begin
            w_we_a <= 1'b0; w_we_b <= 1'b0;
        end else begin
            w_we_a <= w_we; w_we_b <= w_we;
        end
        w_pair_a <= w_pair;       w_pair_b <= w_pair;
        w_bk_a   <= w_wr_bank;    w_bk_b   <= w_wr_bank;
        w_ph_a   <= w_wr_phase;   w_ph_b   <= w_wr_phase;
        w_lo0_a  <= w_wr_data_lo; w_lo1_a  <= w_wr_data_lo;
        w_hi0_a  <= w_wr_data_hi; w_hi1_a  <= w_wr_data_hi;
        w_lo0_b  <= w_wr_data_lo; w_lo1_b  <= w_wr_data_lo;
        w_hi0_b  <= w_wr_data_hi; w_hi1_b  <= w_wr_data_hi;
    end

    // -------------------------------------------------------------------------
    // Dual 2x DSP Columns (Array A: P0,P1; Array B: P2,P3 -> 32 DSP48E2)
    // Latency from act*_vec_in to sa_p*_{a,b} = 11 cycles of clk
    // -------------------------------------------------------------------------
    logic signed [7:0] dummy_a0 [0:ROWS-1], dummy_a1 [0:ROWS-1];
    logic signed [7:0] dummy_a2 [0:ROWS-1], dummy_a3 [0:ROWS-1];
    logic              dummy_bk0 [0:ROWS-1], dummy_bk1 [0:ROWS-1];

    ws_dsp_dual_mac_col_2x #(
        .SEG_ROWS (SEG_ROWS),
        .NUM_SEGS (NUM_SEGS),
        .ROWS     (ROWS)
    ) u_col_p01 (
        .clk            (clk),
        .clk_2x         (clk_2x),
        .clk1x_tog      (clk1x_tog),
        .w_we           (w_we_a),
        .w_pair         (w_pair_a),
        .w_wr_bank      (w_bk_a),
        .w_wr_phase     (w_ph_a),
        .w_wr_data_lo_0 (w_lo0_a),
        .w_wr_data_lo_1 (w_lo1_a),
        .w_wr_data_hi_0 (w_hi0_a),
        .w_wr_data_hi_1 (w_hi1_a),
        .a0_in          (a0_sk),
        .a1_in          (a1_sk),
        .bank_in        (bk_sk),
        .a0_out         (dummy_a0),
        .a1_out         (dummy_a1),
        .bank_out       (dummy_bk0),
        .p0_a_out       (sa_p0_a),
        .p1_a_out       (sa_p1_a),
        .p0_b_out       (sa_p0_b),
        .p1_b_out       (sa_p1_b)
    );

    ws_dsp_dual_mac_col_2x #(
        .SEG_ROWS (SEG_ROWS),
        .NUM_SEGS (NUM_SEGS),
        .ROWS     (ROWS)
    ) u_col_p23 (
        .clk            (clk),
        .clk_2x         (clk_2x),
        .clk1x_tog      (clk1x_tog),
        .w_we           (w_we_b),
        .w_pair         (w_pair_b),
        .w_wr_bank      (w_bk_b),
        .w_wr_phase     (w_ph_b),
        .w_wr_data_lo_0 (w_lo0_b),
        .w_wr_data_lo_1 (w_lo1_b),
        .w_wr_data_hi_0 (w_hi0_b),
        .w_wr_data_hi_1 (w_hi1_b),
        .a0_in          (a2_sk),
        .a1_in          (a3_sk),
        .bank_in        (bk_sk),
        .a0_out         (dummy_a2),
        .a1_out         (dummy_a3),
        .bank_out       (dummy_bk1),
        .p0_a_out       (sa_p2_a),
        .p1_a_out       (sa_p3_a),
        .p0_b_out       (sa_p2_b),
        .p1_b_out       (sa_p3_b)
    );

    // -------------------------------------------------------------------------
    // 9-Cycle Tag SRL -> pre2 (T+9), pre1 (T+10), cur (T+11 aligned w/ sa_p*)
    // -------------------------------------------------------------------------
    localparam int TAG_W   = 4 + 4 + SB_AW + IDX_W;
    localparam int TAG_DLY = 9;

    wire [TAG_W-1:0] tag_in = {
        in_valid, in_first_k, in_last_k, in_pair,
        in_pix_valid, in_wr_addr, in_pidx
    };
    logic [TAG_W-1:0] tag_sr [0:TAG_DLY-1];
    logic [TAG_W-1:0] tag_pre1, tag_cur;

    always_ff @(posedge clk) begin
        if (!soft_rst_n) begin
            for (int s = 0; s < TAG_DLY; s++) tag_sr[s] <= '0;
            tag_pre1 <= '0;
            tag_cur  <= '0;
        end else begin
            tag_sr[0] <= tag_in;
            for (int s = 1; s < TAG_DLY; s++) tag_sr[s] <= tag_sr[s-1];
            tag_pre1 <= tag_sr[TAG_DLY-1];
            tag_cur  <= tag_pre1;
        end
    end

    wire [TAG_W-1:0] tag_pre2   = tag_sr[TAG_DLY-1];
    wire             pre2_v     = tag_pre2[TAG_W-1];
    wire             pre2_first = tag_pre2[TAG_W-2];
    wire             pre2_pair  = tag_pre2[TAG_W-4];
    wire [IDX_W-1:0] pre2_pidx  = tag_pre2[IDX_W-1:0];

    wire             cur_v      = tag_cur[TAG_W-1];
    wire             cur_first  = tag_cur[TAG_W-2];
    wire             cur_last   = tag_cur[TAG_W-3];
    wire             cur_pair   = tag_cur[TAG_W-4];
    wire [3:0]       cur_pv     = tag_cur[IDX_W+SB_AW +: 4];
    wire [SB_AW-1:0] cur_waddr  = tag_cur[IDX_W +: SB_AW];
    wire [IDX_W-1:0] cur_pidx   = tag_cur[IDX_W-1:0];

    assign sa_out_valid = cur_v;

    // -------------------------------------------------------------------------
    // Dual 512 x 128-bit Simple Dual-Port BRAM Accumulators (4 x RAMB36E2)
    //   Both Phase A & Phase B accumulate simultaneously every 1x cycle!
    //   On cur_last && cur_pair, Phase A enters requant on cycle T+1 and
    //   Phase B enters requant on cycle T+2 (paced by 1-cycle bubble on last K).
    // -------------------------------------------------------------------------
    (* ram_style = "block" *) logic [127:0] acc_mem_a [0:MAX_M_TILE_GRP-1];
    (* ram_style = "block" *) logic [127:0] acc_mem_b [0:MAX_M_TILE_GRP-1];

    logic [127:0]     acc_rd_a_q0, acc_rd_a_q;
    logic [127:0]     acc_rd_b_q0, acc_rd_b_q;
    logic             acc_wr_en_a_q, acc_wr_en_b_q;
    logic [IDX_W-1:0] acc_wr_pidx_q;
    logic signed [31:0] acc_wb_a [0:3];
    logic signed [31:0] acc_wb_b [0:3];

    wire signed [31:0] sa_a_arr [0:3];
    wire signed [31:0] sa_b_arr [0:3];
    assign sa_a_arr[0] = sa_p0_a; assign sa_a_arr[1] = sa_p1_a;
    assign sa_a_arr[2] = sa_p2_a; assign sa_a_arr[3] = sa_p3_a;
    assign sa_b_arr[0] = sa_p0_b; assign sa_b_arr[1] = sa_p1_b;
    assign sa_b_arr[2] = sa_p2_b; assign sa_b_arr[3] = sa_p3_b;

    logic signed [31:0] sum_val_a [0:3];
    logic signed [31:0] sum_val_b [0:3];
    always_comb begin
        for (int p = 0; p < 4; p++) begin
            automatic logic signed [31:0] prev_a = signed'(acc_rd_a_q[p*32 +: 32]);
            automatic logic signed [31:0] prev_b = signed'(acc_rd_b_q[p*32 +: 32]);
            sum_val_a[p] = cur_first ? sa_a_arr[p] : (prev_a + sa_a_arr[p]);
            sum_val_b[p] = cur_first ? sa_b_arr[p] : (prev_b + sa_b_arr[p]);
        end
    end

    // Shared 4-pixel requant pipeline (10 stages) + Phase B 1-cycle hold
    logic             phB_pend;
    logic [3:0]       phB_pv_hold;
    logic [SB_AW-1:0] phB_addr_hold;
    logic signed [31:0] ep_acc_b_hold [0:3];

    wire [5:0] c_shift_w   = ctrl_in[17:12];
    wire [7:0] c_scale_w   = ctrl_in[11:4];
    wire       c_per_ch_w  = ctrl_in[3];
    wire       c_bias_en_w = ctrl_in[2];
    wire       c_relu_en_w = ctrl_in[1];

    logic               per_ch_local, bias_en_local, relu_en_local;
    logic [7:0]         scale_local;
    logic [5:0]         shift_local;
    logic signed [41:0] rounding_local;
    logic signed [8:0]  ep_scale_s2;

    logic [8:0]         phB_pipe; // phB_pipe[0]=s1(ep_acc) .. phB_pipe[8]=s9(ep_sat)
    logic signed [31:0] ep_acc     [0:3];
    logic signed [32:0] ep_sum     [0:3];
    (* use_dsp = "yes" *) logic signed [25:0] prod_hi [0:3];
    (* use_dsp = "yes" *) logic signed [25:0] prod_lo [0:3];
    logic signed [25:0] hi_q       [0:3];
    logic signed [25:0] lo_q       [0:3];
    (* use_dsp = "no" *) logic signed [41:0] ep_prod    [0:3];
    (* use_dsp = "no" *) logic signed [41:0] ep_rounded [0:3];
    logic signed [41:0] ep_fine    [0:3];
    logic signed [41:0] ep_shifted [0:3];
    logic signed [7:0]  ep_sat     [0:3];
    logic signed [7:0]  ep_out     [0:3];

    logic [9:0]       v_sr;
    logic [9:0]       is_phB_sr;
    logic [3:0]       pv_sr   [0:9];
    logic [SB_AW-1:0] addr_sr [0:9];

    always_ff @(posedge clk) begin
        // Port A: 2-cycle pipelined BRAM read (DOA_REG=1)
        if (pre2_v && !pre2_first) begin
            acc_rd_a_q0 <= acc_mem_a[pre2_pidx];
            if (pre2_pair)
                acc_rd_b_q0 <= acc_mem_b[pre2_pidx];
        end
        acc_rd_a_q <= acc_rd_a_q0;
        acc_rd_b_q <= acc_rd_b_q0;

        // Port B: 1-cycle registered BRAM writeback (breaks BRAM->Add->BRAM)
        if (!soft_rst_n) begin
            acc_wr_en_a_q <= 1'b0;
            acc_wr_en_b_q <= 1'b0;
            phB_pend      <= 1'b0;
            v_sr          <= '0;
            is_phB_sr     <= '0;
            phB_pipe      <= '0;
        end else begin
            acc_wr_en_a_q <= cur_v && !cur_last;
            acc_wr_en_b_q <= cur_v && !cur_last && cur_pair;
            phB_pend      <= cur_v && cur_last && cur_pair;
            v_sr          <= {v_sr[8:0], (cur_v && cur_last) || phB_pend};
            is_phB_sr     <= {is_phB_sr[8:0], phB_pend};
            phB_pipe      <= {phB_pipe[7:0], phB_pend};
        end
        acc_wr_pidx_q <= cur_pidx;
        if (acc_wr_en_a_q)
            acc_mem_a[acc_wr_pidx_q] <= {acc_wb_a[3], acc_wb_a[2], acc_wb_a[1], acc_wb_a[0]};
        if (acc_wr_en_b_q)
            acc_mem_b[acc_wr_pidx_q] <= {acc_wb_b[3], acc_wb_b[2], acc_wb_b[1], acc_wb_b[0]};

        // Hold Phase B metadata & partial sum for the next cycle (last-K bubble)
        phB_pv_hold   <= cur_pv;
        phB_addr_hold <= cur_waddr + SB_AW'(1);

        pv_sr[0]   <= phB_pend ? phB_pv_hold   : cur_pv;
        addr_sr[0] <= phB_pend ? phB_addr_hold : cur_waddr;
        for (int s = 1; s < 10; s++) begin
            pv_sr[s]   <= pv_sr[s-1];
            addr_sr[s] <= addr_sr[s-1];
        end

        // Shared requant control registers
        per_ch_local   <= c_per_ch_w;
        bias_en_local  <= c_bias_en_w;
        relu_en_local  <= c_relu_en_w;
        scale_local    <= c_scale_w;
        shift_local    <= c_shift_w;
        rounding_local <= (c_shift_w != 6'd0) ? (42'sd1 <<< (c_shift_w - 6'd1)) : 42'sd0;

        // Stage 2 per-phase scale aligned with ep_sum
        ep_scale_s2 <= $signed({1'b0, per_ch_local ? (phB_pipe[0] ? ch_scale_b : ch_scale_a) : scale_local});

        for (int p = 0; p < 4; p++) begin
            automatic logic signed [7:0] qv;
            acc_wb_a[p]      <= sum_val_a[p];
            acc_wb_b[p]      <= sum_val_b[p];
            ep_acc_b_hold[p] <= sum_val_b[p];

            // Stage 1: mux Phase A (cur_last) or Phase B (next cycle) into shared requant
            ep_acc[p]     <= phB_pend ? ep_acc_b_hold[p] : sum_val_a[p];

            // Stage 2: add per-phase bias
            ep_sum[p]     <= 33'(ep_acc[p]) + (per_ch_local ? 33'(phB_pipe[0] ? ch_bias_b : ch_bias_a) : 33'sd0);

            // Stage 3..9: bit-exact 33x9 split multiply + rounding + arithmetic shift + sat
            prod_hi[p]    <= $signed(ep_sum[p][32:16]) * ep_scale_s2;
            prod_lo[p]    <= $signed({1'b0, ep_sum[p][15:0]}) * ep_scale_s2;
            hi_q[p]       <= prod_hi[p];
            lo_q[p]       <= prod_lo[p];
            ep_prod[p]    <= $signed({hi_q[p], 16'b0}) + 42'(lo_q[p]);
            ep_rounded[p] <= ep_prod[p] + rounding_local;
            ep_fine[p]    <= ep_rounded[p] >>> shift_local[2:0];
            ep_shifted[p] <= ep_fine[p] >>> {shift_local[5:3], 3'b0};

            if (ep_shifted[p] > 42'sd127)       ep_sat[p] <= 8'sd127;
            else if (ep_shifted[p] < -42'sd128) ep_sat[p] <= -8'sd128;
            else                                ep_sat[p] <= ep_shifted[p][7:0];

            // Stage 10: per-phase non-per-channel INT8 bias + ReLU
            qv = (bias_en_local && !per_ch_local)
                 ? sat_add_i8(ep_sat[p], phB_pipe[8] ? r_bias_b : r_bias_a)
                 : ep_sat[p];
            ep_out[p] <= (relu_en_local && qv[7]) ? 8'sd0 : qv;
        end
    end

    // -------------------------------------------------------------------------
    // 16-Entry Output Skid FIFO (handles downstream wb_ready backpressure)
    // -------------------------------------------------------------------------
    localparam int SKID_DEPTH = 16;
    localparam int SKID_AW    = 4;

    logic [31:0]      skid_data [0:SKID_DEPTH-1];
    logic [3:0]       skid_pv   [0:SKID_DEPTH-1];
    logic [SB_AW-1:0] skid_addr [0:SKID_DEPTH-1];
    logic             skid_phB  [0:SKID_DEPTH-1];
    logic [SKID_AW:0] s_wr_ptr, s_rd_ptr;

    logic             wb_v_r, wb_phB_r;
    logic [3:0]       wb_pv_r;
    logic [SB_AW-1:0] wb_addr_r;
    logic [31:0]      wb_data_r;

    wire [SKID_AW:0] s_cnt    = s_wr_ptr - s_rd_ptr;
    wire             s_full   = (s_cnt == (SKID_AW+1)'(SKID_DEPTH));
    wire             out_take = (!wb_v_r) || wb_ready;
    wire             s_pop    = (s_cnt != '0) && out_take;
    wire             s_push   = v_sr[9];

    always_ff @(posedge clk) begin
        if (!soft_rst_n) begin
            s_wr_ptr      <= '0;
            s_rd_ptr      <= '0;
            skid_overflow <= 1'b0;
            wb_v_r        <= 1'b0;
            wb_phB_r      <= 1'b0;
            wb_pv_r       <= '0;
            wb_addr_r     <= '0;
            wb_data_r     <= '0;
        end else begin
            if (s_push) begin
                if (!s_full || s_pop) begin
                    skid_data[s_wr_ptr[SKID_AW-1:0]] <= {ep_out[3], ep_out[2], ep_out[1], ep_out[0]};
                    skid_pv[s_wr_ptr[SKID_AW-1:0]]   <= pv_sr[9];
                    skid_addr[s_wr_ptr[SKID_AW-1:0]] <= addr_sr[9];
                    skid_phB[s_wr_ptr[SKID_AW-1:0]]  <= is_phB_sr[9];
                    s_wr_ptr <= s_wr_ptr + 1'b1;
                end else begin
                    skid_overflow <= 1'b1;
                end
            end
            if (s_pop) s_rd_ptr <= s_rd_ptr + 1'b1;
            if (out_take) begin
                wb_v_r <= (s_cnt != '0);
                if (s_cnt != '0) begin
                    wb_data_r <= skid_data[s_rd_ptr[SKID_AW-1:0]];
                    wb_pv_r   <= skid_pv[s_rd_ptr[SKID_AW-1:0]];
                    wb_addr_r <= skid_addr[s_rd_ptr[SKID_AW-1:0]];
                    wb_phB_r  <= skid_phB[s_rd_ptr[SKID_AW-1:0]];
                end
            end
        end
    end

    assign wb_valid     = wb_v_r;
    assign wb_is_phB    = wb_phB_r;
    assign wb_pix_valid = wb_pv_r;
    assign wb_addr      = wb_addr_r;
    assign wb_data      = wb_data_r;
    assign skid_level   = s_cnt;
endmodule

`default_nettype wire
