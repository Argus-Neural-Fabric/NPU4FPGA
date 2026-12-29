// =============================================================================
// ws_epilogue_64lane_2x.sv - Dual-Phase 128-Lane Streaming Accumulator +
//                            Shared 64-Lane Bit-Exact Requant, ACT_LUT & WB
//
// Architecture (4,096 bits/1x-clk accumulation throughput, zero extra requant DSPs):
//   - Per-column Dual Accumulator BRAM (16 cols x 4 RAMB36E2 = 64 RAMB36E2,
//     +32 RAMB36E2 / +64 BRAM18 vs 1x baseline):
//       acc_mem_a (Phase A: oc_blk) and acc_mem_b (Phase B: oc_blk+1), each
//       512 x 128-bit Simple Dual-Port w/ DOA_REG=1 & registered Port B WB.
//   - Non-last K-blocks: both Phase A and Phase B accumulate simultaneously at
//     full 1x rate (128 x INT32 = 4,096 bits/clk).
//   - Last K-block (paced by 1-cycle bubble in ws_conv_engine_2x when paired):
//     Phase A enters the shared 64-lane 33x9 requant + 64-lane ACT_LUT + WB on
//     cycle T+1 (wr_addr), Phase B enters on cycle T+2 (wr_addr + 1), selecting
//     per-phase ch_bias_{a,b}, ch_scale_{a,b}, r_bias_{a,b} along the pipeline.
// =============================================================================
`default_nettype none

module ws_epilogue_64lane_2x #(
    parameter int COLS           = 16,
    parameter int MAX_M_TILE_GRP = 512,
    parameter int SB_AW          = 13,
    parameter int WGT_AW         = 14,
    parameter int IDX_W          = $clog2(MAX_M_TILE_GRP)
)(
    input  wire                     clk,
    input  wire                     rst_n,

    // Per-column per-phase static quantization parameters (loaded per OC pair)
    input  wire signed [31:0]       ch_bias_a  [0:COLS-1],
    input  wire [7:0]               ch_scale_a [0:COLS-1],
    input  wire signed [7:0]        r_bias_a   [0:COLS-1],
    input  wire signed [31:0]       ch_bias_b  [0:COLS-1],
    input  wire [7:0]               ch_scale_b [0:COLS-1],
    input  wire signed [7:0]        r_bias_b   [0:COLS-1],

    // Systolic control word injected at col 0: {shift[5:0], scale[7:0], per_ch, bias_en, relu_en, lut_en}
    input  wire [17:0]              ctrl_in,

    // Skewed control tags aligned 2 cycles before sa_p*_{a,b}[0]
    input  wire                     pre_valid_col0,
    input  wire                     pre_first_col0,
    input  wire                     pre_last_col0,
    input  wire                     pre_pair_col0,
    input  wire [3:0]               pre_pix_valid_col0,
    input  wire [SB_AW-1:0]         pre_wr_addr_col0,
    input  wire [IDX_W-1:0]         pre_pidx_col0,

    // Skewed 128-lane INT32 inputs from ws_systolic_pp4_16x16_2x (4,096 bits/clk)
    input  wire signed [31:0]       sa_p0_a [0:COLS-1],
    input  wire signed [31:0]       sa_p1_a [0:COLS-1],
    input  wire signed [31:0]       sa_p2_a [0:COLS-1],
    input  wire signed [31:0]       sa_p3_a [0:COLS-1],
    input  wire signed [31:0]       sa_p0_b [0:COLS-1],
    input  wire signed [31:0]       sa_p1_b [0:COLS-1],
    input  wire signed [31:0]       sa_p2_b [0:COLS-1],
    input  wire signed [31:0]       sa_p3_b [0:COLS-1],

    // Shared 64-lane 8-page ACT_LUT table load & Vec engine lookup share
    input  wire [2:0]               lut_page,
    input  wire                     lut_load_start,
    input  wire [WGT_AW-1:0]        lut_load_base,
    output wire                     lut_wgt_rd_en,
    output wire [WGT_AW-1:0]        lut_wgt_rd_addr,
    input  wire [255:0]             lut_wgt_rd_data,
    output wire                     lut_load_done,
    input  wire                     ext_lut_en,
    input  wire [511:0]             ext_lut_indices,
    output wire [511:0]             ext_lut_values,

    // Aligned 4-SubBank Writeback Stream
    output logic                    wb_valid,
    input  wire                     wb_ready,
    output logic [3:0]              wb_pix_valid,
    output logic [SB_AW-1:0]        wb_addr,
    output logic [127:0]            wb_data [0:3],

    output logic [4:0]              skid_level,
    output logic                    skid_overflow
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

    // =========================================================================
    // Systolic Tag & Control Propagation Across 16 Columns
    // =========================================================================
    localparam int TAG_W = 4 + 4 + SB_AW + IDX_W;

    wire [TAG_W-1:0] pre_tag0 = {
        pre_valid_col0, pre_first_col0, pre_last_col0, pre_pair_col0,
        pre_pix_valid_col0, pre_wr_addr_col0, pre_pidx_col0
    };

    logic [TAG_W-1:0] col_tag_pre2 [0:COLS-1];
    logic [TAG_W-1:0] col_tag_pre1 [0:COLS-1];
    logic [TAG_W-1:0] col_tag_cur  [0:COLS-1];
    logic [17:0]      col_ctrl     [0:COLS-1];

    assign col_tag_pre2[0] = pre_tag0;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int c = 1; c < COLS; c++)
                col_tag_pre2[c] <= '0;
            for (int c = 0; c < COLS; c++) begin
                col_tag_pre1[c] <= '0;
                col_tag_cur[c]  <= '0;
                col_ctrl[c]     <= '0;
            end
        end else begin
            for (int c = 1; c < COLS; c++)
                col_tag_pre2[c] <= col_tag_pre2[c-1];
            for (int c = 0; c < COLS; c++) begin
                col_tag_pre1[c] <= col_tag_pre2[c];
                col_tag_cur[c]  <= col_tag_pre1[c];
            end

            col_ctrl[0] <= ctrl_in;
            for (int c = 1; c < COLS; c++)
                col_ctrl[c] <= col_ctrl[c-1];
        end
    end

    // =========================================================================
    // Per-Column Dual 128-bit Accumulator BRAM + Shared 4-Pixel Requant + Deskew
    // =========================================================================
    logic [7:0]        ep_q_aligned [0:3][0:COLS-1];
    logic              ep_v_aligned;
    logic [3:0]        ep_pv_aligned;
    logic [SB_AW-1:0]  ep_addr_aligned;
    logic              ep_lut_en_aligned;

    genvar c;
    generate
        for (c = 0; c < COLS; c++) begin : g_col
            // Dual 512 x 128-bit Simple Dual-Port BRAM (4 x RAMB36E2/col)
            (* ram_style = "block" *) logic [127:0] acc_mem_a [0:MAX_M_TILE_GRP-1];
            (* ram_style = "block" *) logic [127:0] acc_mem_b [0:MAX_M_TILE_GRP-1];

            logic [127:0]       acc_rd_a_q0, acc_rd_a_q;
            logic [127:0]       acc_rd_b_q0, acc_rd_b_q;
            logic               acc_wr_en_a_q, acc_wr_en_b_q;
            logic [IDX_W-1:0]   acc_wr_pidx_q;
            logic signed [31:0] acc_wb_a [0:3];
            logic signed [31:0] acc_wb_b [0:3];

            wire             pre2_v     = col_tag_pre2[c][TAG_W-1];
            wire             pre2_first = col_tag_pre2[c][TAG_W-2];
            wire             pre2_pair  = col_tag_pre2[c][TAG_W-4];
            wire [IDX_W-1:0] pre2_pidx  = col_tag_pre2[c][IDX_W-1:0];

            wire             cur_v      = col_tag_cur[c][TAG_W-1];
            wire             cur_first  = col_tag_cur[c][TAG_W-2];
            wire             cur_last   = col_tag_cur[c][TAG_W-3];
            wire             cur_pair   = col_tag_cur[c][TAG_W-4];
            wire [3:0]       cur_pv     = col_tag_cur[c][IDX_W+SB_AW +: 4];
            wire [SB_AW-1:0] cur_waddr  = col_tag_cur[c][IDX_W +: SB_AW];
            wire [IDX_W-1:0] cur_pidx   = col_tag_cur[c][IDX_W-1:0];

            wire signed [31:0] sa_a_arr [0:3];
            wire signed [31:0] sa_b_arr [0:3];
            assign sa_a_arr[0] = sa_p0_a[c]; assign sa_a_arr[1] = sa_p1_a[c];
            assign sa_a_arr[2] = sa_p2_a[c]; assign sa_a_arr[3] = sa_p3_a[c];
            assign sa_b_arr[0] = sa_p0_b[c]; assign sa_b_arr[1] = sa_p1_b[c];
            assign sa_b_arr[2] = sa_p2_b[c]; assign sa_b_arr[3] = sa_p3_b[c];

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

            // Column-shared requant controls
            wire [5:0]  c_shift_w   = col_ctrl[c][17:12];
            wire [7:0]  c_scale_w   = col_ctrl[c][11:4];
            wire        c_per_ch_w  = col_ctrl[c][3];
            wire        c_bias_en_w = col_ctrl[c][2];
            wire        c_relu_en_w = col_ctrl[c][1];
            wire        c_lut_en_w  = col_ctrl[c][0];

            logic               phB_pend;
            logic signed [31:0] ep_acc_b_hold [0:3];
            logic [8:0]         phB_pipe;

            logic               per_ch_local, bias_en_local, relu_en_local;
            logic [7:0]         scale_local;
            logic [5:0]         shift_local;
            logic signed [41:0] rounding_local;
            logic signed [8:0]  ep_scale_s2;

            // Local per-column copies of static OC-pair quantization params (breaks cross-chip fanout!)
            logic signed [31:0] ch_bias_a_loc, ch_bias_b_loc;
            logic [7:0]         ch_scale_a_loc, ch_scale_b_loc;
            logic signed [7:0]  r_bias_a_loc, r_bias_b_loc;

            // 4-pixel parallel requant pipeline (10 cycles)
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

            always_ff @(posedge clk) begin
                // Port A: 2-cycle pipelined BRAM read (absorbs DOA_REG=1)
                if (pre2_v && !pre2_first) begin
                    acc_rd_a_q0 <= acc_mem_a[pre2_pidx];
                    if (pre2_pair)
                        acc_rd_b_q0 <= acc_mem_b[pre2_pidx];
                end
                acc_rd_a_q <= acc_rd_a_q0;
                acc_rd_b_q <= acc_rd_b_q0;

                // Port B: 1-cycle registered BRAM writeback
                if (!rst_n) begin
                    acc_wr_en_a_q <= 1'b0;
                    acc_wr_en_b_q <= 1'b0;
                    phB_pend      <= 1'b0;
                    phB_pipe      <= '0;
                end else begin
                    acc_wr_en_a_q <= cur_v && !cur_last;
                    acc_wr_en_b_q <= cur_v && !cur_last && cur_pair;
                    phB_pend      <= cur_v && cur_last && cur_pair;
                    phB_pipe      <= {phB_pipe[7:0], phB_pend};
                end
                acc_wr_pidx_q <= cur_pidx;
                if (acc_wr_en_a_q)
                    acc_mem_a[acc_wr_pidx_q] <= {acc_wb_a[3], acc_wb_a[2], acc_wb_a[1], acc_wb_a[0]};
                if (acc_wr_en_b_q)
                    acc_mem_b[acc_wr_pidx_q] <= {acc_wb_b[3], acc_wb_b[2], acc_wb_b[1], acc_wb_b[0]};

                // Column-shared requant controls & local static OC-pair param copies
                ch_bias_a_loc  <= ch_bias_a[c];
                ch_bias_b_loc  <= ch_bias_b[c];
                ch_scale_a_loc <= ch_scale_a[c];
                ch_scale_b_loc <= ch_scale_b[c];
                r_bias_a_loc   <= r_bias_a[c];
                r_bias_b_loc   <= r_bias_b[c];

                per_ch_local   <= c_per_ch_w;
                bias_en_local  <= c_bias_en_w;
                relu_en_local  <= c_relu_en_w;
                scale_local    <= c_scale_w;
                shift_local    <= c_shift_w;
                rounding_local <= (c_shift_w != 6'd0)
                                ? (42'sd1 <<< (c_shift_w - 6'd1)) : 42'sd0;

                // Stage 2 per-phase scale aligned with ep_sum
                ep_scale_s2 <= $signed({1'b0, per_ch_local ? (phB_pipe[0] ? ch_scale_b_loc : ch_scale_a_loc) : scale_local});

                for (int p = 0; p < 4; p++) begin
                    automatic logic signed [7:0] qv;
                    acc_wb_a[p]      <= sum_val_a[p];
                    acc_wb_b[p]      <= sum_val_b[p];
                    ep_acc_b_hold[p] <= sum_val_b[p];

                    // Stage 1: mux Phase A or held Phase B
                    ep_acc[p]     <= phB_pend ? ep_acc_b_hold[p] : sum_val_a[p];
                    // Stage 2: add per-phase bias
                    ep_sum[p]     <= 33'(ep_acc[p]) + (per_ch_local ? 33'(phB_pipe[0] ? ch_bias_b_loc : ch_bias_a_loc) : 33'sd0);
                    // Stages 3..9: bit-exact 33x9 multiply + rounding + shift + sat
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
                         ? sat_add_i8(ep_sat[p], phB_pipe[8] ? r_bias_b_loc : r_bias_a_loc)
                         : ep_sat[p];
                    ep_out[p] <= (relu_en_local && qv[7]) ? 8'sd0 : qv;
                end
            end

            // Output Deskew: col c delayed by (COLS - 1 - c) cycles (max 15)
            localparam int DSK = (COLS - 1) - c;
            if (DSK == 0) begin : g_dsk0
                logic [9:0]        v_sr;
                logic [3:0]        pv_sr   [0:9];
                logic [SB_AW-1:0]  addr_sr [0:9];
                logic [9:0]        lut_sr;
                logic [3:0]        phB_pv_hold;
                logic [SB_AW-1:0]  phB_addr_hold;
                logic              phB_lut_hold;

                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        v_sr          <= '0;
                        lut_sr        <= '0;
                        phB_pv_hold   <= '0;
                        phB_addr_hold <= '0;
                        phB_lut_hold  <= 1'b0;
                        for (int s = 0; s < 10; s++) begin
                            pv_sr[s]   <= '0;
                            addr_sr[s] <= '0;
                        end
                    end else begin
                        phB_pv_hold   <= cur_pv;
                        phB_addr_hold <= cur_waddr + SB_AW'(1);
                        phB_lut_hold  <= c_lut_en_w;

                        v_sr       <= {v_sr[8:0], (cur_v && cur_last) || phB_pend};
                        lut_sr     <= {lut_sr[8:0], phB_pend ? phB_lut_hold : c_lut_en_w};
                        pv_sr[0]   <= phB_pend ? phB_pv_hold   : cur_pv;
                        addr_sr[0] <= phB_pend ? phB_addr_hold : cur_waddr;
                        for (int s = 1; s < 10; s++) begin
                            pv_sr[s]   <= pv_sr[s-1];
                            addr_sr[s] <= addr_sr[s-1];
                        end
                    end
                end

                assign ep_v_aligned      = v_sr[9];
                assign ep_pv_aligned     = pv_sr[9];
                assign ep_addr_aligned   = addr_sr[9];
                assign ep_lut_en_aligned = lut_sr[9];
                for (genvar p = 0; p < 4; p++) begin : g_p0
                    assign ep_q_aligned[p][c] = ep_out[p];
                end
            end else begin : g_dskn
                logic [31:0] dsk_sr [0:DSK-1];
                always_ff @(posedge clk) begin
                    dsk_sr[0] <= {ep_out[3], ep_out[2], ep_out[1], ep_out[0]};
                    for (int s = 1; s < DSK; s++)
                        dsk_sr[s] <= dsk_sr[s-1];
                end
                for (genvar p = 0; p < 4; p++) begin : g_pn
                    assign ep_q_aligned[p][c] = dsk_sr[DSK-1][p*8 +: 8];
                end
            end
        end
    endgenerate

    // =========================================================================
    // Pack 4 x 128-bit Pixels -> 64-Lane ACT_LUT (1-cycle) -> Output Skid FIFO
    // =========================================================================
    logic [511:0] lut_in_vec;
    logic [511:0] lut_out_vec;

    always_comb begin
        for (int p = 0; p < 4; p++)
            for (int ch = 0; ch < COLS; ch++)
                lut_in_vec[(p*COLS + ch)*8 +: 8] = ep_q_aligned[p][ch];
    end

    wire [511:0] lut_mux_in = ext_lut_en ? ext_lut_indices : lut_in_vec;
    wire         lut_mux_bp = ext_lut_en ? 1'b0            : !ep_lut_en_aligned;

    act_lut_64lane_8page #(.AW(WGT_AW)) u_act_lut (
        .clk       (clk),
        .rst_n     (rst_n),
        .lut_page  (lut_page),
        .start     (lut_load_start),
        .base      (lut_load_base),
        .rd_en     (lut_wgt_rd_en),
        .rd_addr   (lut_wgt_rd_addr),
        .rd_data   (lut_wgt_rd_data),
        .done      (lut_load_done),
        .bypass_en (lut_mux_bp),
        .indices   (lut_mux_in),
        .values    (lut_out_vec)
    );

    logic [511:0] ext_lut_values_q;
    always_ff @(posedge clk)
        ext_lut_values_q <= lut_out_vec;
    assign ext_lut_values = ext_lut_values_q;

    logic             post_v,    post_v_q;
    logic [3:0]       post_pv,   post_pv_q;
    logic [SB_AW-1:0] post_addr, post_addr_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            post_v      <= 1'b0; post_v_q    <= 1'b0;
            post_pv     <= '0;   post_pv_q   <= '0;
            post_addr   <= '0;   post_addr_q <= '0;
        end else begin
            post_v      <= ep_v_aligned;
            post_pv     <= ep_pv_aligned;
            post_addr   <= ep_addr_aligned;
            post_v_q    <= post_v;
            post_pv_q   <= post_pv;
            post_addr_q <= post_addr;
        end
    end

    localparam int SKID_DEPTH = 16;
    localparam int SKID_AW    = 4;

    logic [511:0]     skid_data [0:SKID_DEPTH-1];
    logic [3:0]       skid_pv   [0:SKID_DEPTH-1];
    logic [SB_AW-1:0] skid_addr [0:SKID_DEPTH-1];
    logic [SKID_AW:0] s_wr_ptr, s_rd_ptr;

    logic             wb_v_r;
    logic [3:0]       wb_pv_r;
    logic [SB_AW-1:0] wb_addr_r;
    logic [511:0]     wb_data_r;

    wire [SKID_AW:0] s_cnt    = s_wr_ptr - s_rd_ptr;
    wire             s_full   = (s_cnt == (SKID_AW+1)'(SKID_DEPTH));
    wire             out_take = (!wb_v_r) || wb_ready;
    wire             s_pop    = (s_cnt != '0) && out_take;
    wire             s_push   = post_v_q;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            s_wr_ptr      <= '0;
            s_rd_ptr      <= '0;
            skid_overflow <= 1'b0;
            wb_v_r        <= 1'b0;
            wb_pv_r       <= '0;
            wb_addr_r     <= '0;
            wb_data_r     <= '0;
        end else begin
            if (s_push) begin
                if (!s_full || s_pop) begin
                    skid_data[s_wr_ptr[SKID_AW-1:0]] <= ext_lut_values_q;
                    skid_pv[s_wr_ptr[SKID_AW-1:0]]   <= post_pv_q;
                    skid_addr[s_wr_ptr[SKID_AW-1:0]] <= post_addr_q;
                    s_wr_ptr <= s_wr_ptr + 1'b1;
                end else begin
                    skid_overflow <= 1'b1;
                end
            end
            if (s_pop) begin
                s_rd_ptr <= s_rd_ptr + 1'b1;
            end
            if (out_take) begin
                wb_v_r <= (s_cnt != '0);
                if (s_cnt != '0) begin
                    wb_pv_r   <= skid_pv[s_rd_ptr[SKID_AW-1:0]];
                    wb_addr_r <= skid_addr[s_rd_ptr[SKID_AW-1:0]];
                    wb_data_r <= skid_data[s_rd_ptr[SKID_AW-1:0]];
                end
            end
        end
    end

    assign wb_valid     = wb_v_r;
    assign wb_pix_valid = wb_pv_r;
    assign wb_addr      = wb_addr_r;
    assign skid_level   = s_cnt;

    always_comb begin
        for (int p = 0; p < 4; p++)
            wb_data[p] = wb_data_r[p*128 +: 128];
    end
endmodule

`default_nettype wire
