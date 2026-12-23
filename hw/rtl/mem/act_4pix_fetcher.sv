// =============================================================================
// act_4pix_fetcher.sv - 4-Pixel NHWC16 SubBank Fetcher + Barrel Rotator
//
// Supports all 3 fetch modes seamlessly:
//   1. stride_w == 1:
//        1 cycle / 4 pixels via Port A only (4 distinct SubBanks, 0 conflicts).
//   2. stride_w == 2, dp_rd_avail == 1 (TDP URAM Read on read-only ACT Bank):
//        1 cycle / 4 pixels via Port A (P0,P1) + Port B (P2,P3) simultaneously!
//        Eliminates 100% of stride=2 stalls across VFE-S, VFE-M, and ResNet-18.
//   3. stride_w == 2, dp_rd_avail == 0 (Fallback when src_bank == dst_bank or
//        DMA is concurrently writing src_bank):
//        2 cycles / 4 pixels via Port A only:
//          phase=0 fetches (P0,P1) -> latched in 2-pixel hold register
//          phase=1 fetches (P2,P3) -> emitted together with held (P0,P1).
//
// Latency:
//   - Registered SubBank request stage = 1 cycle (0-LUT output to URAM ADDR).
//   - Port A & Port B URAM read latency = 2 cycles.
//   - Output register stage = 1 cycle -> total 4 cycles from issue_en (or from
//     phase=1 in 2-cycle fallback) to out_valid / out_pix[0:3].
// =============================================================================
`default_nettype none

module act_4pix_fetcher #(
    parameter int SB_AW = 13
)(
    input  wire                   clk,
    input  wire                   rst_n,

    // Issue request from Conv Engine address controller
    input  wire                   issue_en,
    input  wire                   sw_is2,         // 0: sw=1, 1: sw=2
    input  wire                   dp_rd_avail,    // 1: Port B free for TDP stride=2
    input  wire                   s2_phase,       // 0/1 when sw_is2 && !dp_rd_avail
    input  wire                   y_inb,          // 0 <= ih < in_h
    input  wire signed [16:0]     x0,             // input x for P0 (may be negative)
    input  wire [15:0]            in_w,           // input tensor width W
    input  wire [SB_AW-1:0]       addr_g0,        // base_row_addr + (x0 >>> 2) * Cb (mod 2^SB_AW)
    input  wire [7:0]             cb,             // Cb = ceil(Cin / 16)

    // 4-SubBank URAM Port A Read Interface
    output logic [3:0]            rd0_en,
    output logic [SB_AW-1:0]      rd0_addr [0:3],
    input  wire  [127:0]          rd0_data [0:3],

    // 4-SubBank URAM Port B Secondary Read Interface (only active when sw_is2 && dp_rd_avail)
    output logic [3:0]            rd1_en,
    output logic [SB_AW-1:0]      rd1_addr [0:3],
    input  wire  [127:0]          rd1_data [0:3],

    // Aligned 4-pixel output (zero-padded for out-of-bounds pixels)
    output logic                  out_valid,
    output logic [127:0]          out_pix [0:3]
);
    wire [SB_AW-1:0] addr_g1 = addr_g0 + SB_AW'(cb);
    wire [SB_AW-1:0] addr_g2 = addr_g0 + (SB_AW'(cb) << 1);

    wire [1:0] rot = x0[1:0];

    // Exact bounds check for all 4 pixels
    logic signed [16:0] xp [0:3];
    logic [3:0]         inb;
    always_comb begin
        for (int p = 0; p < 4; p++) begin
            xp[p]  = sw_is2 ? (x0 + 17'(p * 2)) : (x0 + 17'(p));
            inb[p] = y_inb && (xp[p] >= 17'sd0) && (xp[p] < $signed({1'b0, in_w}));
        end
    end

    // Combinational SubBank Port A / Port B address & enable generation (registered below!)
    logic [3:0]       n_rd0_en,   n_rd1_en;
    logic [SB_AW-1:0] n_rd0_addr [0:3];
    logic [SB_AW-1:0] n_rd1_addr [0:3];

    always_comb begin
        n_rd0_en = 4'b0000;
        n_rd1_en = 4'b0000;
        for (int sb = 0; sb < 4; sb++) begin
            n_rd0_addr[sb] = addr_g0;
            n_rd1_addr[sb] = addr_g1;
        end

        if (issue_en) begin
            if (!sw_is2) begin
                for (int p = 0; p < 4; p++) begin
                    automatic logic [2:0] sum_sb = {1'b0, rot} + 3'(p);
                    automatic logic [1:0] sb     = sum_sb[1:0];
                    n_rd0_en[sb]   = inb[p];
                    n_rd0_addr[sb] = sum_sb[2] ? addr_g1 : addr_g0;
                end
            end else if (dp_rd_avail) begin
                automatic logic [1:0] sb0 = rot;
                automatic logic [1:0] sb1 = rot ^ 2'd2;
                n_rd0_en[sb0]   = inb[0];
                n_rd0_addr[sb0] = addr_g0;
                n_rd0_en[sb1]   = inb[1];
                n_rd0_addr[sb1] = rot[1] ? addr_g1 : addr_g0;

                n_rd1_en[sb0]   = inb[2];
                n_rd1_addr[sb0] = addr_g1;
                n_rd1_en[sb1]   = inb[3];
                n_rd1_addr[sb1] = rot[1] ? addr_g2 : addr_g1;
            end else begin
                automatic logic [1:0] sb0 = rot;
                automatic logic [1:0] sb1 = rot ^ 2'd2;
                if (!s2_phase) begin
                    n_rd0_en[sb0]   = inb[0];
                    n_rd0_addr[sb0] = addr_g0;
                    n_rd0_en[sb1]   = inb[1];
                    n_rd0_addr[sb1] = rot[1] ? addr_g1 : addr_g0;
                end else begin
                    n_rd0_en[sb0]   = inb[2];
                    n_rd0_addr[sb0] = addr_g1;
                    n_rd0_en[sb1]   = inb[3];
                    n_rd0_addr[sb1] = rot[1] ? addr_g2 : addr_g1;
                end
            end
        end
    end

    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] 4-Cycle URAM Read Metadata Pipe & Fanout Cap
    // -------------------------------------------------------------------------
    /**
     * @brief  Align subbank rotation/inbound metadata with the 4-cycle read path
     *         (`1-cyc req reg + 2-cyc URAM OREG + 1-cyc top bank demux reg`),
     *         producing valid `out_pix` on cycle 5.
     * @details `(* max_fanout = 32 *)` on `d3_*` limits fanout into the 512-bit
     *          4x4 barrel rotator; datapath registers `hold_p0/p1` and `out_pix`
     *          intentionally omit async reset to avoid bloating `rst_conv_n`.
     * @warning Keep stage count locked to `anf_npu_top.comp_act_dout_r` and
     *          `ws_conv_engine.ad1..ad5` / `ST_PRE_W0`.
     */
    // =========================================================================
    logic       d0_v,     d1_v,     d2_v,     d3_v;
    logic       d0_sw2,   d1_sw2,   d2_sw2;
    logic       d0_dp,    d1_dp,    d2_dp;
    logic       d0_ph,    d1_ph,    d2_ph;
    logic [1:0] d0_rot,   d1_rot,   d2_rot;
    logic [3:0] d0_inb,   d1_inb,   d2_inb;
    (* max_fanout = 32 *) logic       d3_sw2;
    (* max_fanout = 32 *) logic       d3_dp;
    (* max_fanout = 32 *) logic       d3_ph;
    (* max_fanout = 32 *) logic [1:0] d3_rot;
    (* max_fanout = 32 *) logic [3:0] d3_inb;

    // 2-pixel holding register for 2-cycle stride=2 fallback
    logic [127:0] hold_p0, hold_p1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd0_en <= 4'b0000;
            rd1_en <= 4'b0000;
            for (int sb = 0; sb < 4; sb++) begin
                rd0_addr[sb] <= '0;
                rd1_addr[sb] <= '0;
            end
            d0_v   <= 1'b0; d1_v   <= 1'b0; d2_v   <= 1'b0; d3_v   <= 1'b0;
            d0_sw2 <= 1'b0; d1_sw2 <= 1'b0; d2_sw2 <= 1'b0; d3_sw2 <= 1'b0;
            d0_dp  <= 1'b0; d1_dp  <= 1'b0; d2_dp  <= 1'b0; d3_dp  <= 1'b0;
            d0_ph  <= 1'b0; d1_ph  <= 1'b0; d2_ph  <= 1'b0; d3_ph  <= 1'b0;
            d0_rot <= 2'd0; d1_rot <= 2'd0; d2_rot <= 2'd0; d3_rot <= 2'd0;
            d0_inb <= 4'd0; d1_inb <= 4'd0; d2_inb <= 4'd0; d3_inb <= 4'd0;
            out_valid <= 1'b0;
        end else begin
            // Stage 0: registered SubBank read request directly to URAM mux
            rd0_en   <= n_rd0_en;
            rd1_en   <= n_rd1_en;
            for (int sb = 0; sb < 4; sb++) begin
                rd0_addr[sb] <= n_rd0_addr[sb];
                rd1_addr[sb] <= n_rd1_addr[sb];
            end

            d0_v   <= issue_en;
            d0_sw2 <= sw_is2;
            d0_dp  <= dp_rd_avail;
            d0_ph  <= s2_phase;
            d0_rot <= rot;
            d0_inb <= inb;

            d1_v   <= d0_v;
            d1_sw2 <= d0_sw2;
            d1_dp  <= d0_dp;
            d1_ph  <= d0_ph;
            d1_rot <= d0_rot;
            d1_inb <= d0_inb;

            d2_v   <= d1_v;
            d2_sw2 <= d1_sw2;
            d2_dp  <= d1_dp;
            d2_ph  <= d1_ph;
            d2_rot <= d1_rot;
            d2_inb <= d1_inb;

            d3_v   <= d2_v;
            d3_sw2 <= d2_sw2;
            d3_dp  <= d2_dp;
            d3_ph  <= d2_ph;
            d3_rot <= d2_rot;
            d3_inb <= d2_inb;

            out_valid <= 1'b0;

            if (d3_v) begin
                if (!d3_sw2) begin
                    // 4x4 128-bit barrel rotator (rotate left by d3_rot)
                    out_valid <= 1'b1;
                    for (int p = 0; p < 4; p++) begin
                        automatic logic [1:0] sb = d3_rot + 2'(p);
                        out_pix[p] <= d3_inb[p] ? rd0_data[sb] : 128'd0;
                    end
                end else if (d3_dp) begin
                    // 1-cycle TDP stride=2: P0,P1 from Port A; P2,P3 from Port B
                    automatic logic [1:0] sb0 = d3_rot;
                    automatic logic [1:0] sb1 = d3_rot ^ 2'd2;
                    out_valid  <= 1'b1;
                    out_pix[0] <= d3_inb[0] ? rd0_data[sb0] : 128'd0;
                    out_pix[1] <= d3_inb[1] ? rd0_data[sb1] : 128'd0;
                    out_pix[2] <= d3_inb[2] ? rd1_data[sb0] : 128'd0;
                    out_pix[3] <= d3_inb[3] ? rd1_data[sb1] : 128'd0;
                end else begin
                    // 2-cycle fallback stride=2
                    automatic logic [1:0] sb0 = d3_rot;
                    automatic logic [1:0] sb1 = d3_rot ^ 2'd2;
                    if (!d3_ph) begin
                        hold_p0 <= d3_inb[0] ? rd0_data[sb0] : 128'd0;
                        hold_p1 <= d3_inb[1] ? rd0_data[sb1] : 128'd0;
                    end else begin
                        out_valid  <= 1'b1;
                        out_pix[0] <= hold_p0;
                        out_pix[1] <= hold_p1;
                        out_pix[2] <= d3_inb[2] ? rd0_data[sb0] : 128'd0;
                        out_pix[3] <= d3_inb[3] ? rd0_data[sb1] : 128'd0;
                    end
                end
            end
        end
    end
endmodule

`default_nettype wire
