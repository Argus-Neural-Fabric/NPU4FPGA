// =============================================================================
// ws_dsp_dual_mac.sv - WP486 Dual INT8 MAC DSP48E2 Dual-Segment Column
//
// Computes 2 pixels (P0, P1) sharing 1 output channel's 16 INT8 weights:
//   p0_out = sum_{r=0..15} a0_in[r] * w_active[r]
//   p1_out = sum_{r=0..15} a1_in[r] * w_active[r]
//
// WP486 DSP48E2 Pre-Adder Packing (per row r):
//   D  = {a1[7], a1[7:0], 18'd0}     (27-bit signed: a1 * 2^18)
//   A  = {{19{a0[7]}}, a0[7:0]}      (27-bit signed: a0)
//   AD = D + A                       (27-bit signed, zero overflow)
//   B  = {{10{w[7]}}, w[7:0]}        (18-bit signed, w in [-127, +127])
//   M  = AD * B                      (45-bit signed, sign-extended to 48-bit)
//   P  = (k == 0) ? M : PCIN + M     (48-bit DSP48E2 hard cascade, 8 rows/seg)
//
// Dual-Segment 8-Stage Hard Cascade:
//   - Upper segment: r = 0..7   (8 DSP48E2 in hard PCOUT->PCIN chain)
//   - Lower segment: r = 8..15  (8 DSP48E2 in hard PCOUT->PCIN chain)
//   - Both segments share skew (r % 8), so p_reg[7] and p_reg[15] emerge on
//     the exact same cycle (T + 12 after a_in[0]/a_in[8] enter column 0).
//   - Exact 1-bit sign-borrow unpack (valid for a in [-128,127], w in [-127,127]):
//       S0 = signed'(P[17:0])
//       S1 = signed'(P[36:18]) + P[17]
//   - Registered unpack (T + 13) + registered 20-bit segment merge (T + 14).
//   - Total column latency from a0_in[0]/a0_in[8] valid to p0_out/p1_out valid:
//       SEG_ROWS + 6 = 14 cycles.
// =============================================================================
`default_nettype none

module ws_dsp_dual_mac_col #(
    parameter int SEG_ROWS = 8,
    parameter int NUM_SEGS = 2,
    parameter int ROWS     = SEG_ROWS * NUM_SEGS
)(
    input  wire                        clk,

    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Split Quarter-Column Weight Write Ports
    // -------------------------------------------------------------------------
    /**
     * @brief  Accept pre-replicated quarter-column weight copies (`lo_0/lo_1`,
     *         `hi_0/hi_1`) from `ws_systolic_pp2_16x16` to halve vertical wire
     *         span along the 16-DSP48E2 column.
     * @warning Keep the `0..3` / `4..7` split loops intact; collapsing back to
     *          a single `w_wr_data_lo/hi` port re-exposes the vertical DSP route
     *          bottleneck at >260 MHz.
     */
    // =========================================================================
    input  wire                        w_we,
    input  wire [$clog2(SEG_ROWS)-1:0] w_pair,
    input  wire                        w_wr_bank,
    input  wire signed [7:0]           w_wr_data_lo_0, // rows 0..3
    input  wire signed [7:0]           w_wr_data_lo_1, // rows 4..7
    input  wire signed [7:0]           w_wr_data_hi_0, // rows 8..11
    input  wire signed [7:0]           w_wr_data_hi_1, // rows 12..15

    // Systolic activation & bank-select inputs from west
    input  wire signed [7:0]           a0_in    [0:ROWS-1],
    input  wire signed [7:0]           a1_in    [0:ROWS-1],
    input  wire                        bank_in  [0:ROWS-1],

    // Systolic pass-through outputs to east (1-cycle registered)
    output logic signed [7:0]          a0_out   [0:ROWS-1],
    output logic signed [7:0]          a1_out   [0:ROWS-1],
    (* dont_touch = "yes" *) output logic bank_out [0:ROWS-1],

    // Exact 32-bit sign-extended dot products (valid SEG_ROWS + 6 = 14 cycles after row 0/8)
    output logic signed [31:0]         p0_out,
    output logic signed [31:0]         p1_out
);
    // Double-buffered INT8 weights per row (w in [-127, +127])
    logic signed [7:0] w_bank0 [0:ROWS-1];
    logic signed [7:0] w_bank1 [0:ROWS-1];

    // Capture selected weight before DSP input registers so east pass-through
    // stays independent of DSP A1/D/B1 internal pipeline registers.
    (* keep = "true" *) logic signed [7:0] selected_w [0:ROWS-1];

    // DSP48E2 internal pipeline registers (no async reset -> pure DSP48E2 inference)
    // Stage 1: A1, D, B1
    (* use_dsp = "yes" *) logic signed [26:0] a_r1   [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [26:0] d_r1   [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [17:0] b_r1   [0:ROWS-1];
    // Stage 2: ADREG (D + A), B2
    (* use_dsp = "yes" *) logic signed [26:0] ad_reg [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [17:0] b_r2   [0:ROWS-1];
    // Stage 3: MREG (27x18 -> 45-bit signed, stored in 48-bit)
    (* use_dsp = "yes" *) logic signed [47:0] m_reg  [0:ROWS-1];
    // Stage 4: PREG with hard PCOUT -> PCIN cascade within each 8-row segment
    (* use_dsp = "yes" *) logic signed [47:0] p_reg  [0:ROWS-1];

    // Registered unpack stage (breaks DSP PREG -> fabric routing at 300 MHz)
    logic signed [17:0] seg_s0 [0:NUM_SEGS-1];
    logic signed [18:0] seg_s1 [0:NUM_SEGS-1];

    // Registered 20-bit segment merge stage (range: [-260,096, +260,096])
    logic signed [19:0] p0_merge;
    logic signed [19:0] p1_merge;

    wire [$clog2(ROWS)-1:0] row_lo_idx = {1'b0, w_pair};
    wire [$clog2(ROWS)-1:0] row_hi_idx = {1'b1, w_pair};

    always_ff @(posedge clk) begin
        // Dual-row background shadow weight load (2 rows/cycle -> 8 cycles/block)
        if (w_we) begin
            for (int r = 0; r < 4; r++) begin
                if (w_pair == r[2:0]) begin
                    if (w_wr_bank) begin
                        w_bank1[r]     <= w_wr_data_lo_0;
                        w_bank1[r + 8] <= w_wr_data_hi_0;
                    end else begin
                        w_bank0[r]     <= w_wr_data_lo_0;
                        w_bank0[r + 8] <= w_wr_data_hi_0;
                    end
                end
            end
            for (int r = 4; r < 8; r++) begin
                if (w_pair == r[2:0]) begin
                    if (w_wr_bank) begin
                        w_bank1[r]     <= w_wr_data_lo_1;
                        w_bank1[r + 8] <= w_wr_data_hi_1;
                    end else begin
                        w_bank0[r]     <= w_wr_data_lo_1;
                        w_bank0[r + 8] <= w_wr_data_hi_1;
                    end
                end
            end
        end

        // Systolic east pass-through + dual-segment 8-stage DSP48E2 MAC cascade
        for (int s = 0; s < NUM_SEGS; s++) begin
            for (int k = 0; k < SEG_ROWS; k++) begin
                automatic int r = s * SEG_ROWS + k;

                a0_out[r]     <= a0_in[r];
                a1_out[r]     <= a1_in[r];
                bank_out[r]   <= bank_in[r];
                selected_w[r] <= bank_in[r] ? w_bank1[r] : w_bank0[r];

                // DSP48E2 Stage 1: A1, D, B1
                a_r1[r] <= {{19{a0_out[r][7]}}, a0_out[r]};
                d_r1[r] <= {a1_out[r][7], a1_out[r], 18'd0};
                b_r1[r] <= {{10{selected_w[r][7]}}, selected_w[r]};

                // DSP48E2 Stage 2: ADREG = D + A, B2 = B1
                ad_reg[r] <= d_r1[r] + a_r1[r];
                b_r2[r]   <= b_r1[r];

                // DSP48E2 Stage 3: MREG = AD * B2
                m_reg[r] <= 48'(ad_reg[r] * b_r2[r]);

                // DSP48E2 Stage 4: PREG = (k == 0) ? M : PCIN + M
                if (k == 0)
                    p_reg[r] <= m_reg[r];
                else
                    p_reg[r] <= p_reg[r-1] + m_reg[r];
            end
        end

        // Stage 5 (T + 13): Exact WP486 1-bit sign-borrow unpack per 8-row segment
        for (int s = 0; s < NUM_SEGS; s++) begin
            automatic int tail = s * SEG_ROWS + (SEG_ROWS - 1);
            seg_s0[s] <= signed'(p_reg[tail][17:0]);
            seg_s1[s] <= signed'(p_reg[tail][36:18]) + (p_reg[tail][17] ? 19'sd1 : 19'sd0);
        end

        // Stage 6 (T + 14): Merge upper (r=0..7) and lower (r=8..15) segments
        p0_merge <= 20'(seg_s0[0]) + 20'(seg_s0[1]);
        p1_merge <= 20'(seg_s1[0]) + 20'(seg_s1[1]);
    end

    assign p0_out = 32'(p0_merge);
    assign p1_out = 32'(p1_merge);
endmodule

`default_nettype wire
