// =============================================================================
// ws_systolic_pp2_16x16.sv - Single 16x16 WP486 Dual-Pixel Systolic Array
//                            (256 DSP48E2 = 512 INT8 MACs/cycle, PP=2, ICP=16, OCP=16)
//
// Features:
//   - Dual-segment 8-stage DSP48E2 hard cascade per column (r=0..7 and r=8..15).
//   - Shared 0..7 cycle triangular input skew for both segments (half SRL depth).
//   - 256-bit shadow weight load writes 2 rows x 16 OC per cycle:
//       w_wr_data[127:0]   -> row = w_pair      (upper segment, 0..7)
//       w_wr_data[255:128] -> row = w_pair + 8  (lower segment, 8..15)
//   - 4-group replicated weight write controls (4 columns/group) for 250-300 MHz.
//   - Hardware illegal weight (-128 / 8'h80) detector & write-rejection guard.
//   - Skewed column outputs: p0_out[c], p1_out[c] valid (14 + c) cycles after
//     act0_vec_in / act1_vec_in arrive at the west edge.
// =============================================================================
`default_nettype none

module ws_systolic_pp2_16x16 #(
    parameter int SEG_ROWS = 8,
    parameter int NUM_SEGS = 2,
    parameter int ROWS         = SEG_ROWS * NUM_SEGS, // 16
    parameter int COLS         = 16,
    parameter bit CHECK_NEG128 = 1'b1
)(
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        err_clr,

    // Dual-row shadow weight write interface (2 rows x 16 OC = 256 bits/cycle)
    input  wire                        w_we,
    input  wire [$clog2(SEG_ROWS)-1:0] w_pair,
    input  wire                        w_wr_bank,
    input  wire [2*COLS*8-1:0]         w_wr_data,

    // Unskewed 128-bit NHWC16 activation vectors for 2 pixels + active weight bank
    input  wire [ROWS*8-1:0]           act0_vec_in,
    input  wire [ROWS*8-1:0]           act1_vec_in,
    input  wire                        act_bank_in,

    // Illegal weight (-128) detection flags
    output logic                       w_illegal_pulse,
    output logic                       w_illegal_sticky,

    // Skewed column outputs: valid (14 + c) cycles after act*_vec_in
    output logic signed [31:0]         p0_out [0:COLS-1],
    output logic signed [31:0]         p1_out [0:COLS-1]
);
    // -------------------------------------------------------------------------
    // Dual-Segment Triangular Input Skew: row r delayed by (r % SEG_ROWS) cycles
    // Both r=0..7 and r=8..15 use skew 0..7 -> matches dual-row weight load!
    // -------------------------------------------------------------------------
    logic signed [7:0] a0_skewed   [0:ROWS-1];
    logic signed [7:0] a1_skewed   [0:ROWS-1];
    logic              bank_skewed [0:ROWS-1];

    genvar r;
    generate
        for (r = 0; r < ROWS; r++) begin : g_skew
            localparam int D = r % SEG_ROWS;
            if (D == 0) begin : g_d0
                assign a0_skewed[r]   = signed'(act0_vec_in[r*8 +: 8]);
                assign a1_skewed[r]   = signed'(act1_vec_in[r*8 +: 8]);
                assign bank_skewed[r] = act_bank_in;
            end else begin : g_dn
                logic signed [7:0] sr_a0 [0:D-1];
                logic signed [7:0] sr_a1 [0:D-1];
                logic              sr_bk [0:D-1];
                always_ff @(posedge clk) begin
                    sr_a0[0] <= signed'(act0_vec_in[r*8 +: 8]);
                    sr_a1[0] <= signed'(act1_vec_in[r*8 +: 8]);
                    sr_bk[0] <= act_bank_in;
                    for (int s = 1; s < D; s++) begin
                        sr_a0[s] <= sr_a0[s-1];
                        sr_a1[s] <= sr_a1[s-1];
                        sr_bk[s] <= sr_bk[s-1];
                    end
                end
                assign a0_skewed[r]   = sr_a0[D-1];
                assign a1_skewed[r]   = sr_a1[D-1];
                assign bank_skewed[r] = sr_bk[D-1];
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Illegal Weight (-128 / 8'h80) Check + 4-Group Replicated Weight Write Ctrl
    // -------------------------------------------------------------------------
    logic any_neg128;
    always_comb begin
        any_neg128 = 1'b0;
        if (CHECK_NEG128) begin
            for (int b = 0; b < 2 * COLS; b++) begin
                if (w_wr_data[b*8 +: 8] == 8'h80)
                    any_neg128 = 1'b1;
            end
        end
    end

    localparam int NGRP = COLS;
    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] 4-Way Per-Column Shadow Weight Replication
    // -------------------------------------------------------------------------
    /**
     * @brief  Duplicate each column's upper/lower shadow weight register into
     *         quarter-column copies (`w_lo_g0`: rows 0..3, `w_lo_g1`: rows 4..7,
     *         `w_hi_g0`: rows 8..11, `w_hi_g1`: rows 12..15) with `dont_touch`.
     * @details Each 16-row DSP48E2 column spans a tall vertical slice on xck26;
     *          a single `w_wr_data_r` driving 8 rows vertically caused >3.2 ns
     *          route delay in baseline OOC.
     * @warning Do NOT remove `dont_touch` or merge `w_lo_g0/g1` (`w_hi_g0/g1`),
     *          or Vivado will re-merge identical flops and recreate long vertical
     *          routes into `w_bank0/w_bank1`.
     */
    // =========================================================================
    (* dont_touch = "yes" *) logic                        w_we_g      [0:NGRP-1];
    (* dont_touch = "yes" *) logic [$clog2(SEG_ROWS)-1:0] w_pair_g    [0:NGRP-1];
    (* dont_touch = "yes" *) logic                        w_wr_bank_g [0:NGRP-1];
    (* dont_touch = "yes" *) logic signed [7:0]           w_lo_g0     [0:COLS-1];
    (* dont_touch = "yes" *) logic signed [7:0]           w_lo_g1     [0:COLS-1];
    (* dont_touch = "yes" *) logic signed [7:0]           w_hi_g0     [0:COLS-1];
    (* dont_touch = "yes" *) logic signed [7:0]           w_hi_g1     [0:COLS-1];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int g = 0; g < NGRP; g++) begin
                w_we_g[g]      <= 1'b0;
                w_pair_g[g]    <= '0;
                w_wr_bank_g[g] <= 1'b0;
            end
            w_illegal_pulse  <= 1'b0;
            w_illegal_sticky <= 1'b0;
        end else begin
            for (int g = 0; g < NGRP; g++) begin
                // Reject writing the illegal -128 row pair into shadow banks
                w_we_g[g]      <= w_we && !any_neg128;
                w_pair_g[g]    <= w_pair;
                w_wr_bank_g[g] <= w_wr_bank;
            end
            w_illegal_pulse <= w_we && any_neg128;
            if (err_clr)
                w_illegal_sticky <= 1'b0;
            else if (w_we && any_neg128)
                w_illegal_sticky <= 1'b1;
        end
        for (int cc = 0; cc < COLS; cc++) begin
            w_lo_g0[cc] <= signed'(w_wr_data[cc*8 +: 8]);
            w_lo_g1[cc] <= signed'(w_wr_data[cc*8 +: 8]);
            w_hi_g0[cc] <= signed'(w_wr_data[(COLS + cc)*8 +: 8]);
            w_hi_g1[cc] <= signed'(w_wr_data[(COLS + cc)*8 +: 8]);
        end
    end

    // -------------------------------------------------------------------------
    // 16-Column Systolic Mesh of Dual-Segment 8-DSP Cascade Columns
    // -------------------------------------------------------------------------
    logic signed [7:0] a0_mesh   [0:COLS][0:ROWS-1];
    logic signed [7:0] a1_mesh   [0:COLS][0:ROWS-1];
    logic              bank_mesh [0:COLS][0:ROWS-1];

    always_comb begin
        for (int i = 0; i < ROWS; i++) begin
            a0_mesh[0][i]   = a0_skewed[i];
            a1_mesh[0][i]   = a1_skewed[i];
            bank_mesh[0][i] = bank_skewed[i];
        end
    end

    genvar c;
    generate
        for (c = 0; c < COLS; c++) begin : g_col
            localparam int G = (c * NGRP) / COLS;
            ws_dsp_dual_mac_col #(
                .SEG_ROWS (SEG_ROWS),
                .NUM_SEGS (NUM_SEGS),
                .ROWS     (ROWS)
            ) u_col (
                .clk          (clk),
                .w_we            (w_we_g[G]),
                .w_pair          (w_pair_g[G]),
                .w_wr_bank       (w_wr_bank_g[G]),
                .w_wr_data_lo_0  (w_lo_g0[c]),
                .w_wr_data_lo_1  (w_lo_g1[c]),
                .w_wr_data_hi_0  (w_hi_g0[c]),
                .w_wr_data_hi_1  (w_hi_g1[c]),
                .a0_in        (a0_mesh[c]),
                .a1_in        (a1_mesh[c]),
                .bank_in      (bank_mesh[c]),
                .a0_out       (a0_mesh[c+1]),
                .a1_out       (a1_mesh[c+1]),
                .bank_out     (bank_mesh[c+1]),
                .p0_out       (p0_out[c]),
                .p1_out       (p1_out[c])
            );
        end
    endgenerate
endmodule

`default_nettype wire
