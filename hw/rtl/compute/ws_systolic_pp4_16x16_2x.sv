// =============================================================================
// ws_systolic_pp4_16x16_2x.sv - Dual-Clock Quad-Pixel 16x16 WP486 Systolic Array
//                               (512 DSP48E2 @ 2x clock = 2,048 INT8 MACs/1x-cyc)
//                               Logical PP=4, ICP=16, OCP=32 (Phase A + Phase B)
//
// Features:
//   - Two identical 16x16 2x WP486 arrays (Array A: P0,P1; Array B: P2,P3)
//     totaling exactly 512 physical DSP48E2s (zero extra DSPs vs 1x baseline).
//   - Dedicated A/B broadcast register stage with 2-stage pipelined `-128` guard.
//   - Skewed column outputs p{0..3}_{a,b}_out[c] valid (11 + c) 1x cycles.
// =============================================================================
`default_nettype none

module ws_systolic_pp4_16x16_2x #(
    parameter int SEG_ROWS = 8,
    parameter int NUM_SEGS = 2,
    parameter int ROWS     = SEG_ROWS * NUM_SEGS, // 16
    parameter int COLS     = 16
)(
    input  wire                        clk,
    input  wire                        clk_2x,
    input  wire                        clk1x_tog,
    input  wire                        rst_n,
    input  wire                        err_clr,

    // Shared dual-row shadow weight write interface (1x domain)
    input  wire                        w_we,
    input  wire [$clog2(SEG_ROWS)-1:0] w_pair,
    input  wire                        w_wr_bank,
    input  wire                        w_wr_phase,
    input  wire [2*COLS*8-1:0]         w_wr_data,

    // Unskewed 4 x 128-bit NHWC16 activation vectors + active weight bank
    input  wire [ROWS*8-1:0]           act0_vec_in,
    input  wire [ROWS*8-1:0]           act1_vec_in,
    input  wire [ROWS*8-1:0]           act2_vec_in,
    input  wire [ROWS*8-1:0]           act3_vec_in,
    input  wire                        act_bank_in,

    // Illegal weight (-128) detection flags
    output logic                       w_illegal_pulse,
    output logic                       w_illegal_sticky,

    // Skewed column outputs for 4 pixels x 2 OC phases: valid (11 + c) 1x cycles
    output logic signed [31:0]         p0_a_out [0:COLS-1],
    output logic signed [31:0]         p1_a_out [0:COLS-1],
    output logic signed [31:0]         p2_a_out [0:COLS-1],
    output logic signed [31:0]         p3_a_out [0:COLS-1],
    output logic signed [31:0]         p0_b_out [0:COLS-1],
    output logic signed [31:0]         p1_b_out [0:COLS-1],
    output logic signed [31:0]         p2_b_out [0:COLS-1],
    output logic signed [31:0]         p3_b_out [0:COLS-1]
);
    // 2-Stage Pipelined `-128` (`8'h80`) Weight Guard (300 MHz timing-critical)
    logic [7:0] neg128_grp;
    always_comb begin
        for (int g = 0; g < 8; g++) begin
            neg128_grp[g] = (w_wr_data[(g*4+0)*8 +: 8] == 8'h80) ||
                            (w_wr_data[(g*4+1)*8 +: 8] == 8'h80) ||
                            (w_wr_data[(g*4+2)*8 +: 8] == 8'h80) ||
                            (w_wr_data[(g*4+3)*8 +: 8] == 8'h80);
        end
    end

    // Dedicated A/B broadcast registers to isolate cross-array routing fanout
    (* dont_touch = "yes" *) logic                        w_we_a,       w_we_b;
    (* dont_touch = "yes" *) logic [$clog2(SEG_ROWS)-1:0] w_pair_a,     w_pair_b;
    (* dont_touch = "yes" *) logic                        w_wr_bank_a,  w_wr_bank_b;
    (* dont_touch = "yes" *) logic                        w_wr_phase_a, w_wr_phase_b;
    (* dont_touch = "yes" *) logic [2*COLS*8-1:0]         w_wr_data_a,  w_wr_data_b;
    (* dont_touch = "yes" *) logic [7:0]                  neg128_grp_a, neg128_grp_b;
    logic                                                 w_we_d1;
    logic [7:0]                                           neg128_grp_s;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            w_we_a           <= 1'b0;
            w_we_b           <= 1'b0;
            w_pair_a         <= '0;
            w_pair_b         <= '0;
            w_wr_bank_a      <= 1'b0;
            w_wr_bank_b      <= 1'b0;
            w_wr_phase_a     <= 1'b0;
            w_wr_phase_b     <= 1'b0;
            neg128_grp_a     <= 8'd0;
            neg128_grp_b     <= 8'd0;
            w_we_d1          <= 1'b0;
            neg128_grp_s     <= 8'd0;
            w_illegal_pulse  <= 1'b0;
            w_illegal_sticky <= 1'b0;
        end else begin
            w_we_a       <= w_we;
            w_we_b       <= w_we;
            w_pair_a     <= w_pair;
            w_pair_b     <= w_pair;
            w_wr_bank_a  <= w_wr_bank;
            w_wr_bank_b  <= w_wr_bank;
            w_wr_phase_a <= w_wr_phase;
            w_wr_phase_b <= w_wr_phase;
            neg128_grp_a <= neg128_grp;
            neg128_grp_b <= neg128_grp;
            w_we_d1      <= w_we;
            neg128_grp_s <= neg128_grp;
            w_illegal_pulse <= w_we_d1 && (|neg128_grp_s);
            if (err_clr)
                w_illegal_sticky <= 1'b0;
            else if (w_we_d1 && (|neg128_grp_s))
                w_illegal_sticky <= 1'b1;
        end
        w_wr_data_a <= w_wr_data;
        w_wr_data_b <= w_wr_data;
    end

    ws_systolic_pp2_16x16_2x #(
        .SEG_ROWS     (SEG_ROWS),
        .NUM_SEGS     (NUM_SEGS),
        .ROWS         (ROWS),
        .COLS         (COLS),
        .CHECK_NEG128 (1'b0)
    ) u_arr_a (
        .clk              (clk),
        .clk_2x           (clk_2x),
        .clk1x_tog        (clk1x_tog),
        .rst_n            (rst_n),
        .err_clr          (err_clr),
        .w_we             (w_we_a && !(|neg128_grp_a)),
        .w_pair           (w_pair_a),
        .w_wr_bank        (w_wr_bank_a),
        .w_wr_phase       (w_wr_phase_a),
        .w_wr_data        (w_wr_data_a),
        .act0_vec_in      (act0_vec_in),
        .act1_vec_in      (act1_vec_in),
        .act_bank_in      (act_bank_in),
        .w_illegal_pulse  (),
        .w_illegal_sticky (),
        .p0_a_out         (p0_a_out),
        .p1_a_out         (p1_a_out),
        .p0_b_out         (p0_b_out),
        .p1_b_out         (p1_b_out)
    );

    ws_systolic_pp2_16x16_2x #(
        .SEG_ROWS     (SEG_ROWS),
        .NUM_SEGS     (NUM_SEGS),
        .ROWS         (ROWS),
        .COLS         (COLS),
        .CHECK_NEG128 (1'b0)
    ) u_arr_b (
        .clk              (clk),
        .clk_2x           (clk_2x),
        .clk1x_tog        (clk1x_tog),
        .rst_n            (rst_n),
        .err_clr          (err_clr),
        .w_we             (w_we_b && !(|neg128_grp_b)),
        .w_pair           (w_pair_b),
        .w_wr_bank        (w_wr_bank_b),
        .w_wr_phase       (w_wr_phase_b),
        .w_wr_data        (w_wr_data_b),
        .act0_vec_in      (act2_vec_in),
        .act1_vec_in      (act3_vec_in),
        .act_bank_in      (act_bank_in),
        .w_illegal_pulse  (),
        .w_illegal_sticky (),
        .p0_a_out         (p2_a_out),
        .p1_a_out         (p3_a_out),
        .p0_b_out         (p2_b_out),
        .p1_b_out         (p3_b_out)
    );
endmodule

`default_nettype wire
