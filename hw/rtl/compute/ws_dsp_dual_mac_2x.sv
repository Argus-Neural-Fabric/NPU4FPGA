// =============================================================================
// ws_dsp_dual_mac_2x.sv - 2x Dual-Clock WP486 Dual INT8 MAC DSP48E2 Column
//
// Preserves the exact 16-DSP48E2 (2 x 8-stage hard PCOUT->PCIN) column
// topology while running the DSP48E2 cascade at 2x clock (clk_2x, phase-
// aligned with 1x clk from the same MMCM).
//
// Per 1x clk cycle, computes 2 pixels (P0, P1) against 2 adjacent OC16 weights
// (Phase A = oc_blk, Phase B = oc_blk + 1) using the same 16 physical DSPs:
//   p0_a_out = sum_{r=0..15} a0[r] * w_active_a[r]
//   p1_a_out = sum_{r=0..15} a1[r] * w_active_a[r]
//   p0_b_out = sum_{r=0..15} a0[r] * w_active_b[r]
//   p1_b_out = sum_{r=0..15} a1[r] * w_active_b[r]
//
// Timing / Latency Contract:
//   - West input skew in 1x clk domain: row r delayed by floor((r % 8) / 2)
//     cycles of clk (0, 0, 1, 1, 2, 2, 3, 3 for r=0..7 and r=8..15).
//   - East systolic pass-through (a0_out, a1_out, bank_out) stays in 1x clk
//     domain (zero 600 MHz inter-column routing).
//   - Odd rows (r % 2 == 1) add 1 clk_2x register stage so row k enters DSP
//     A1/D/B1 exactly k clk_2x cycles after row 0, matching the 1-cycle-per-row
//     2x DSP48E2 hard cascade.
//   - Both Phase A and Phase B emerge aligned in the 1x clk domain exactly
//     11 cycles of clk after row 0/8 enters the column (total systolic latency
//     from unskewed west edge to col c output = 11 + c cycles of clk).
// =============================================================================
`default_nettype none

module ws_dsp_dual_mac_col_2x #(
    parameter int SEG_ROWS = 8,
    parameter int NUM_SEGS = 2,
    parameter int ROWS     = SEG_ROWS * NUM_SEGS
)(
    input  wire                        clk,
    input  wire                        clk_2x,
    input  wire                        clk1x_tog,       // 1x toggle from top-level rst_n domain

    // 1x Shadow Weight Write Interface (quarter-column pre-replicated copies)
    input  wire                        w_we,
    input  wire [$clog2(SEG_ROWS)-1:0] w_pair,
    input  wire                        w_wr_bank,
    input  wire                        w_wr_phase,      // 0: Phase A (OC even), 1: Phase B (OC odd)
    input  wire signed [7:0]           w_wr_data_lo_0,  // rows 0..3
    input  wire signed [7:0]           w_wr_data_lo_1,  // rows 4..7
    input  wire signed [7:0]           w_wr_data_hi_0,  // rows 8..11
    input  wire signed [7:0]           w_wr_data_hi_1,  // rows 12..15

    // 1x Systolic activation & bank-select inputs from west
    input  wire signed [7:0]           a0_in    [0:ROWS-1],
    input  wire signed [7:0]           a1_in    [0:ROWS-1],
    input  wire                        bank_in  [0:ROWS-1],

    // 1x Systolic pass-through outputs to east (1-cycle registered in clk)
    output logic signed [7:0]          a0_out   [0:ROWS-1],
    output logic signed [7:0]          a1_out   [0:ROWS-1],
    (* dont_touch = "yes" *) output logic bank_out [0:ROWS-1],

    // Exact 32-bit sign-extended dot products for Phase A & Phase B (valid 11 clk cycles after row 0/8)
    output logic signed [31:0]         p0_a_out,
    output logic signed [31:0]         p1_a_out,
    output logic signed [31:0]         p0_b_out,
    output logic signed [31:0]         p1_b_out
);
    // =========================================================================
    // Local Phase Recovery (per-segment toggle + per-row/tail scalar phase FFs)
    //   phase_* == 0 during first half of 1x clk cycle (2k, 2k+1)
    //   phase_* == 1 during second half of 1x clk cycle (2k+1, 2k+2)
    //   Scalar registers inside generate loops with (* dont_touch *) prevent
    //   Vivado synthesis from merging all 16 rows back into 1 high-fanout flop.
    // =========================================================================
    logic phase_row    [0:ROWS-1];
    logic phase_tail_a [0:NUM_SEGS-1];
    logic phase_tail_b [0:NUM_SEGS-1];

    genvar gs, gk;
    generate
        for (gs = 0; gs < NUM_SEGS; gs++) begin : g_ph_seg
            (* dont_touch = "yes" *) logic tog_1x_s;
            (* dont_touch = "yes" *) logic tog_2x_d1_s;
            (* dont_touch = "yes" *) logic tog_2x_d2_s;
            (* dont_touch = "yes" *) logic ph_tail_a_s;
            (* dont_touch = "yes" *) logic ph_tail_b_s;

            always_ff @(posedge clk) begin
                tog_1x_s <= clk1x_tog;
            end

            always_ff @(posedge clk_2x) begin
                tog_2x_d1_s <= tog_1x_s;
                tog_2x_d2_s <= tog_2x_d1_s;
                ph_tail_a_s <= (tog_2x_d1_s == tog_2x_d2_s);
                ph_tail_b_s <= (tog_2x_d1_s == tog_2x_d2_s);
            end

            assign phase_tail_a[gs] = ph_tail_a_s;
            assign phase_tail_b[gs] = ph_tail_b_s;

            for (gk = 0; gk < SEG_ROWS; gk++) begin : g_ph_row
                (* dont_touch = "yes" *) logic ph_r;
                always_ff @(posedge clk_2x) begin
                    ph_r <= (tog_2x_d1_s == tog_2x_d2_s);
                end
                assign phase_row[gs * SEG_ROWS + gk] = ph_r;
            end
        end
    endgenerate

    // =========================================================================
    // 1x Domain: Double-Buffered Dual-Phase INT8 Weights + Systolic East Regs
    // =========================================================================
    logic signed [7:0] w_bank0_a [0:ROWS-1];
    logic signed [7:0] w_bank1_a [0:ROWS-1];
    logic signed [7:0] w_bank0_b [0:ROWS-1];
    logic signed [7:0] w_bank1_b [0:ROWS-1];

    (* keep = "true" *) logic signed [7:0] selected_w_a [0:ROWS-1];
    (* keep = "true" *) logic signed [7:0] selected_w_b [0:ROWS-1];

    // 2x -> 1x capture & WP486 unpack/merge registers (1x domain, force FDRE not SRL16E)
    (* shreg_extract = "no" *) logic [36:0] p_phA_1x_pre [0:NUM_SEGS-1];
    (* shreg_extract = "no" *) logic [36:0] p_phA_1x     [0:NUM_SEGS-1];
    (* shreg_extract = "no" *) logic [36:0] p_phB_1x     [0:NUM_SEGS-1];

    logic signed [17:0] seg_s0_a [0:NUM_SEGS-1];
    logic signed [18:0] seg_s1_a [0:NUM_SEGS-1];
    logic signed [17:0] seg_s0_b [0:NUM_SEGS-1];
    logic signed [18:0] seg_s1_b [0:NUM_SEGS-1];

    logic signed [19:0] p0_merge_a, p1_merge_a;
    logic signed [19:0] p0_merge_b, p1_merge_b;

    // 2x Domain: Scalar capture FFs per row with (* dont_touch *) so Vivado
    // NEVER absorbs a0_2x/a1_2x into DSP48E2 A1/A2 across the 1x->2x boundary!
    logic signed [7:0] a0_2x     [0:ROWS-1];
    logic signed [7:0] a1_2x     [0:ROWS-1];
    logic signed [7:0] w_2x      [0:ROWS-1];
    logic signed [7:0] a0_2x_odd [0:ROWS-1];
    logic signed [7:0] a1_2x_odd [0:ROWS-1];
    logic signed [7:0] w_2x_odd  [0:ROWS-1];

    genvar gr;
    generate
        for (gr = 0; gr < ROWS; gr++) begin : g_cap2x
            (* dont_touch = "yes" *) logic signed [7:0] a0_cap_r;
            (* dont_touch = "yes" *) logic signed [7:0] a1_cap_r;
            (* dont_touch = "yes" *) logic signed [7:0] w_cap_r;
            always_ff @(posedge clk_2x) begin
                a0_cap_r <= a0_out[gr];
                a1_cap_r <= a1_out[gr];
                w_cap_r  <= phase_row[gr] ? selected_w_b[gr] : selected_w_a[gr];
            end
            assign a0_2x[gr] = a0_cap_r;
            assign a1_2x[gr] = a1_cap_r;
            assign w_2x[gr]  = w_cap_r;

            if (((gr % SEG_ROWS) & 1) != 0) begin : g_odd
                (* dont_touch = "yes" *) logic signed [7:0] a0_odd_r;
                (* dont_touch = "yes" *) logic signed [7:0] a1_odd_r;
                (* dont_touch = "yes" *) logic signed [7:0] w_odd_r;
                always_ff @(posedge clk_2x) begin
                    a0_odd_r <= a0_cap_r;
                    a1_odd_r <= a1_cap_r;
                    w_odd_r  <= w_cap_r;
                end
                assign a0_2x_odd[gr] = a0_odd_r;
                assign a1_2x_odd[gr] = a1_odd_r;
                assign w_2x_odd[gr]  = w_odd_r;
            end else begin : g_even
                assign a0_2x_odd[gr] = 8'sd0;
                assign a1_2x_odd[gr] = 8'sd0;
                assign w_2x_odd[gr]  = 8'sd0;
            end
        end
    endgenerate

    // DSP48E2 internal pipeline registers (pure DSP48E2 inference, no reset)
    (* use_dsp = "yes" *) logic signed [26:0] a_r1   [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [26:0] d_r1   [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [17:0] b_r1   [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [26:0] ad_reg [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [17:0] b_r2   [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [47:0] m_reg  [0:ROWS-1];
    (* use_dsp = "yes" *) logic signed [47:0] p_reg  [0:ROWS-1];

    // 2x Tail capture FFs (0 LUTs from DSP PREG -> local fabric FF)
    (* keep = "true" *) logic [36:0] p_phA_2x [0:NUM_SEGS-1];
    (* keep = "true" *) logic [36:0] p_phB_2x [0:NUM_SEGS-1];

    // -------------------------------------------------------------------------
    // 1x Sequential Block: Shadow Weight Writes, East Pass-Through, Unpack/Merge
    // -------------------------------------------------------------------------
    always_ff @(posedge clk) begin
        if (w_we) begin
            for (int r = 0; r < 4; r++) begin
                if (w_pair == r[2:0]) begin
                    if (!w_wr_phase) begin
                        if (w_wr_bank) begin
                            w_bank1_a[r]     <= w_wr_data_lo_0;
                            w_bank1_a[r + 8] <= w_wr_data_hi_0;
                        end else begin
                            w_bank0_a[r]     <= w_wr_data_lo_0;
                            w_bank0_a[r + 8] <= w_wr_data_hi_0;
                        end
                    end else begin
                        if (w_wr_bank) begin
                            w_bank1_b[r]     <= w_wr_data_lo_0;
                            w_bank1_b[r + 8] <= w_wr_data_hi_0;
                        end else begin
                            w_bank0_b[r]     <= w_wr_data_lo_0;
                            w_bank0_b[r + 8] <= w_wr_data_hi_0;
                        end
                    end
                end
            end
            for (int r = 4; r < 8; r++) begin
                if (w_pair == r[2:0]) begin
                    if (!w_wr_phase) begin
                        if (w_wr_bank) begin
                            w_bank1_a[r]     <= w_wr_data_lo_1;
                            w_bank1_a[r + 8] <= w_wr_data_hi_1;
                        end else begin
                            w_bank0_a[r]     <= w_wr_data_lo_1;
                            w_bank0_a[r + 8] <= w_wr_data_hi_1;
                        end
                    end else begin
                        if (w_wr_bank) begin
                            w_bank1_b[r]     <= w_wr_data_lo_1;
                            w_bank1_b[r + 8] <= w_wr_data_hi_1;
                        end else begin
                            w_bank0_b[r]     <= w_wr_data_lo_1;
                            w_bank0_b[r + 8] <= w_wr_data_hi_1;
                        end
                    end
                end
            end
        end

        for (int r = 0; r < ROWS; r++) begin
            a0_out[r]       <= a0_in[r];
            a1_out[r]       <= a1_in[r];
            bank_out[r]     <= bank_in[r];
            selected_w_a[r] <= bank_in[r] ? w_bank1_a[r] : w_bank0_a[r];
            selected_w_b[r] <= bank_in[r] ? w_bank1_b[r] : w_bank0_b[r];
        end

        // 2x -> 1x phase-aligned capture (Phase A arrives 1 clk_2x cycle earlier,
        // captured at T+8 into p_phA_1x_pre and aligned with Phase B at T+9)
        for (int s = 0; s < NUM_SEGS; s++) begin
            p_phA_1x_pre[s] <= p_phA_2x[s];
            p_phA_1x[s]     <= p_phA_1x_pre[s];
            p_phB_1x[s]     <= p_phB_2x[s];

            // T+10: Exact WP486 1-bit sign-borrow unpack per 8-row segment
            seg_s0_a[s] <= signed'(p_phA_1x[s][17:0]);
            seg_s1_a[s] <= signed'(p_phA_1x[s][36:18]) + (p_phA_1x[s][17] ? 19'sd1 : 19'sd0);

            seg_s0_b[s] <= signed'(p_phB_1x[s][17:0]);
            seg_s1_b[s] <= signed'(p_phB_1x[s][36:18]) + (p_phB_1x[s][17] ? 19'sd1 : 19'sd0);
        end

        // T+11: Merge upper (r=0..7) and lower (r=8..15) segments
        p0_merge_a <= 20'(seg_s0_a[0]) + 20'(seg_s0_a[1]);
        p1_merge_a <= 20'(seg_s1_a[0]) + 20'(seg_s1_a[1]);
        p0_merge_b <= 20'(seg_s0_b[0]) + 20'(seg_s0_b[1]);
        p1_merge_b <= 20'(seg_s1_b[0]) + 20'(seg_s1_b[1]);
    end

    // -------------------------------------------------------------------------
    // 2x Sequential Block: 2x8 DSP48E2 Hard Cascade + Tail Capture
    // -------------------------------------------------------------------------
    always_ff @(posedge clk_2x) begin
        for (int s = 0; s < NUM_SEGS; s++) begin
            for (int k = 0; k < SEG_ROWS; k++) begin
                automatic int r = s * SEG_ROWS + k;

                if ((k & 1) != 0) begin
                    a_r1[r] <= {{19{a0_2x_odd[r][7]}}, a0_2x_odd[r]};
                    d_r1[r] <= {a1_2x_odd[r][7], a1_2x_odd[r], 18'd0};
                    b_r1[r] <= {{10{w_2x_odd[r][7]}}, w_2x_odd[r]};
                end else begin
                    a_r1[r] <= {{19{a0_2x[r][7]}}, a0_2x[r]};
                    d_r1[r] <= {a1_2x[r][7], a1_2x[r], 18'd0};
                    b_r1[r] <= {{10{w_2x[r][7]}}, w_2x[r]};
                end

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

        // Tail DSP PREG -> 2x holding FFs (Phase A on !phase_tail_a, Phase B on phase_tail_b)
        for (int s = 0; s < NUM_SEGS; s++) begin
            automatic int tail = s * SEG_ROWS + (SEG_ROWS - 1);
            if (!phase_tail_a[s])
                p_phA_2x[s] <= p_reg[tail][36:0];
            if (phase_tail_b[s])
                p_phB_2x[s] <= p_reg[tail][36:0];
        end
    end

    assign p0_a_out = 32'(p0_merge_a);
    assign p1_a_out = 32'(p1_merge_a);
    assign p0_b_out = 32'(p0_merge_b);
    assign p1_b_out = 32'(p1_merge_b);
endmodule

`default_nettype wire
