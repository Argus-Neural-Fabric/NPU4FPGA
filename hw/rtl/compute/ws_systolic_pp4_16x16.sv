// =============================================================================
// ws_systolic_pp4_16x16.sv - Dual 16x16 WP486 Quad-Pixel Systolic Array
//                            (512 DSP48E2 = 1,024 INT8 MACs/cycle, PP=4, ICP=16, OCP=16)
//
// Features:
//   - Two identical 16x16 WP486 arrays (Array A: P0,P1; Array B: P2,P3) sharing
//     a single 256-bit dual-row shadow weight write port (8 cycles / 16x16 block).
//   - Dedicated replicated broadcast register stage (A/B) decouples cross-array
//     weight fanout for 250-300 MHz timing closure.
//   - Centralized illegal weight (-128 / 8'h80) check & write-rejection guard.
//   - Note: Because of the 1-cycle A/B broadcast stage, w_we arrives 1 cycle
//     earlier than in ws_systolic_pp2_16x16 (total weight write pipe = 3 cycles).
// =============================================================================
`default_nettype none

module ws_systolic_pp4_16x16 #(
    parameter int SEG_ROWS = 8,
    parameter int NUM_SEGS = 2,
    parameter int ROWS     = SEG_ROWS * NUM_SEGS, // 16
    parameter int COLS     = 16
)(
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        err_clr,

    // Shared dual-row shadow weight write interface (2 rows x 16 OC = 256b/cyc)
    input  wire                        w_we,
    input  wire [$clog2(SEG_ROWS)-1:0] w_pair,
    input  wire                        w_wr_bank,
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

    // Skewed column outputs for 4 pixels: valid (14 + c) cycles after act*_vec_in
    output logic signed [31:0]         p0_out [0:COLS-1],
    output logic signed [31:0]         p1_out [0:COLS-1],
    output logic signed [31:0]         p2_out [0:COLS-1],
    output logic signed [31:0]         p3_out [0:COLS-1]
);
    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] 2-Stage Pipelined `-128` (`8'h80`) Weight Guard
    // -------------------------------------------------------------------------
    /**
     * @brief  Split the 32-byte WP486 illegal-weight (`-128 / 8'h80`) reduction
     *         into two 2-LUT stages across the A/B fanout register boundary.
     * @details Stage 1 (`neg128_grp[7:0]`) checks 4 bytes per group directly
     *          after `WGT_URAM` and registers duplicated copies (`neg128_grp_a`,
     *          `neg128_grp_b`, `neg128_grp_s`). Stage 2 gates `u_arr_a/b.w_we`
     *          with `!(|neg128_grp_a/b)` at zero extra load-latency cycles.
     * @warning Collapsing back into a single combinational 32-byte `any_neg128`
     *          tree puts 6 LUT levels directly on `WGT_URAM -> w_we_a/b`,
     *          breaking 280-300 MHz timing.
     */
    // =========================================================================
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
    (* dont_touch = "yes" *) logic                        w_we_a,      w_we_b;
    (* dont_touch = "yes" *) logic [$clog2(SEG_ROWS)-1:0] w_pair_a,    w_pair_b;
    (* dont_touch = "yes" *) logic                        w_wr_bank_a, w_wr_bank_b;
    (* dont_touch = "yes" *) logic [2*COLS*8-1:0]         w_wr_data_a, w_wr_data_b;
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

    ws_systolic_pp2_16x16 #(
        .SEG_ROWS     (SEG_ROWS),
        .NUM_SEGS     (NUM_SEGS),
        .ROWS         (ROWS),
        .COLS         (COLS),
        .CHECK_NEG128 (1'b0)
    ) u_arr_a (
        .clk              (clk),
        .rst_n            (rst_n),
        .err_clr          (err_clr),
        .w_we             (w_we_a && !(|neg128_grp_a)),
        .w_pair           (w_pair_a),
        .w_wr_bank        (w_wr_bank_a),
        .w_wr_data        (w_wr_data_a),
        .act0_vec_in      (act0_vec_in),
        .act1_vec_in      (act1_vec_in),
        .act_bank_in      (act_bank_in),
        .w_illegal_pulse  (),
        .w_illegal_sticky (),
        .p0_out           (p0_out),
        .p1_out           (p1_out)
    );

    ws_systolic_pp2_16x16 #(
        .SEG_ROWS     (SEG_ROWS),
        .NUM_SEGS     (NUM_SEGS),
        .ROWS         (ROWS),
        .COLS         (COLS),
        .CHECK_NEG128 (1'b0)
    ) u_arr_b (
        .clk              (clk),
        .rst_n            (rst_n),
        .err_clr          (err_clr),
        .w_we             (w_we_b && !(|neg128_grp_b)),
        .w_pair           (w_pair_b),
        .w_wr_bank        (w_wr_bank_b),
        .w_wr_data        (w_wr_data_b),
        .act0_vec_in      (act2_vec_in),
        .act1_vec_in      (act3_vec_in),
        .act_bank_in      (act_bank_in),
        .w_illegal_pulse  (),
        .w_illegal_sticky (),
        .p0_out           (p2_out),
        .p1_out           (p3_out)
    );
endmodule

`default_nettype wire
