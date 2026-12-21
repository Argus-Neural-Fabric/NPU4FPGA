// =============================================================================
// ws_epilogue_64lane.sv - Full 64-Lane Streaming Accumulator,
//                            Bit-Exact Requant, 64-Lane ACT_LUT & 4-SubBank WB
//
// Architecture (Zero Backlog, Zero Stall for K=1, 2, 3, Long K & Back-to-Back Tiles):
//   - Per-column Accumulator BRAM (16 cols x 2 RAMB36E2 = 32 RAMB36E2):
//       512 x 128-bit Simple Dual-Port (stores 4 pixels x INT32 per pidx -> 2,048 pix/Tile).
//       Port A reads pre_pidx 1 cycle ahead; Port B writes cur_pidx for !cur_last.
//   - Full 64-lane bit-exact 33x9 Requant (16 cols x 4 pixels = 64 lanes = 128 DSP48E2):
//       Bit-exact rounding/saturation/per-channel bias+scale semantics.
//   - Output Deskew: col c delayed by (15 - c) cycles.
//   - Fused 64-lane ACT_LUT (1-cycle lookup or 1-cycle matched bypass).
//   - Direct 4-SubBank writeback (4 x 128-bit) with per-pixel valid mask pix_valid[3:0]
//     and optional output skid FIFO to handle downstream write-port backpressure.
// =============================================================================
`default_nettype none

module ws_epilogue_64lane #(
    parameter int COLS           = 16,
    parameter int MAX_M_TILE_GRP = 512,  // 512 groups x 4 pixels = 2,048 pixels/Tile
    parameter int SB_AW          = 13,
    parameter int WGT_AW         = 14,
    parameter int IDX_W          = $clog2(MAX_M_TILE_GRP)
)(
    input  wire                     clk,
    input  wire                     rst_n,

    // Per-column static/layer quantization parameters (loaded per oc_blk)
    input  wire signed [31:0]       ch_bias   [0:COLS-1],
    input  wire [7:0]               ch_scale  [0:COLS-1],
    input  wire signed [7:0]        r_bias    [0:COLS-1],
    // Systolic control word injected at col 0: {shift[5:0], scale[7:0], per_ch, bias_en, relu_en, lut_en}
    input  wire [17:0]              ctrl_in,

    // Skewed control tags aligned with array outputs:
    //   pre_tag_col0 arrives 2 cycles before p*_out[0] (enables RAMB36E2 DOA_REG=1 -> 300+ MHz!)
    //   Tag fields: {valid(1), first_k(1), last_k(1), pix_valid(4), wr_addr(SB_AW), pidx(IDX_W)}
    input  wire                     pre_valid_col0,
    input  wire                     pre_first_col0,
    input  wire                     pre_last_col0,
    input  wire [3:0]               pre_pix_valid_col0,
    input  wire [SB_AW-1:0]         pre_wr_addr_col0,
    input  wire [IDX_W-1:0]         pre_pidx_col0,

    // Skewed 64-lane INT32 inputs from ws_systolic_pp4_16x16 (col c valid 1 cyc after pre_tag[c])
    input  wire signed [31:0]       sa_p0 [0:COLS-1],
    input  wire signed [31:0]       sa_p1 [0:COLS-1],
    input  wire signed [31:0]       sa_p2 [0:COLS-1],
    input  wire signed [31:0]       sa_p3 [0:COLS-1],

    // ACT_LUT table load interface (from WGT_URAM) & optional external lookup share (for Vec engine)
    input wire [2:0] lut_page,
    input  wire                     lut_load_start,
    input  wire [WGT_AW-1:0]        lut_load_base,
    output wire                     lut_wgt_rd_en,
    output wire [WGT_AW-1:0]        lut_wgt_rd_addr,
    input  wire [255:0]             lut_wgt_rd_data,
    output wire                     lut_load_done,
    input  wire                     ext_lut_en,
    input  wire [511:0]             ext_lut_indices,
    output wire [511:0]             ext_lut_values,

    // Aligned 4-SubBank Writeback Stream (supports optional backpressure via wb_ready)
    output logic                    wb_valid,
    input  wire                     wb_ready,
    output logic [3:0]              wb_pix_valid,    // 1-bit per SubBank (handles W % 4 != 0)
    output logic [SB_AW-1:0]        wb_addr,         // Shared local SubBank addr for all 4 SBs
    output logic [127:0]            wb_data [0:3],

    // Telemetry for epilogue benchmarking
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
    localparam int TAG_W = 3 + 4 + SB_AW + IDX_W;

    wire [TAG_W-1:0] pre_tag0 = {
        pre_valid_col0, pre_first_col0, pre_last_col0,
        pre_pix_valid_col0, pre_wr_addr_col0, pre_pidx_col0
    };

    logic [TAG_W-1:0] col_tag_pre2 [0:COLS-1]; // T-2: drives BRAM Port A RDADDR
    logic [TAG_W-1:0] col_tag_pre1 [0:COLS-1]; // T-1: BRAM internal DOA_REG latches
    logic [TAG_W-1:0] col_tag_cur  [0:COLS-1]; // T+0: aligned with sa_p0..p3[c]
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
    // Per-Column 128-bit Accumulator BRAM + 4-Pixel Requant + Deskew
    // =========================================================================
    logic [7:0]        ep_q_aligned [0:3][0:COLS-1];
    logic              ep_v_aligned;
    logic [3:0]        ep_pv_aligned;
    logic [SB_AW-1:0]  ep_addr_aligned;
    logic              ep_lut_en_aligned;

    genvar c;
    generate
        for (c = 0; c < COLS; c++) begin : g_col
            // 512 x 128-bit Simple Dual-Port BRAM (2 x RAMB36E2/col) with 2-cycle
            // read latency (packs acc_rd_q into BRAM internal DOA_REG=1 -> 300+ MHz!)
            // and registered Port B writeback (ep_acc -> acc_mem) breaking the
            // BRAM->Add->BRAM critical loop completely! (Safe for k_stride >= 4;
            // weight load guarantees k_stride >= 8.)
            (* ram_style = "block" *)
            logic [127:0] acc_mem [0:MAX_M_TILE_GRP-1];
            logic [127:0] acc_rd_q0;
            logic [127:0] acc_rd_q;
            logic         acc_wr_en_q;
            logic [IDX_W-1:0] acc_wr_pidx_q;

            wire             pre2_v     = col_tag_pre2[c][TAG_W-1];
            wire             pre2_first = col_tag_pre2[c][TAG_W-2];
            wire [IDX_W-1:0] pre2_pidx  = col_tag_pre2[c][IDX_W-1:0];

            wire             cur_v      = col_tag_cur[c][TAG_W-1];
            wire             cur_first  = col_tag_cur[c][TAG_W-2];
            wire             cur_last   = col_tag_cur[c][TAG_W-3];
            wire [3:0]       cur_pv     = col_tag_cur[c][IDX_W+SB_AW +: 4];
            wire [SB_AW-1:0] cur_waddr  = col_tag_cur[c][IDX_W +: SB_AW];
            wire [IDX_W-1:0] cur_pidx   = col_tag_cur[c][IDX_W-1:0];

            wire signed [31:0] sa_in_arr [0:3];
            assign sa_in_arr[0] = sa_p0[c];
            assign sa_in_arr[1] = sa_p1[c];
            assign sa_in_arr[2] = sa_p2[c];
            assign sa_in_arr[3] = sa_p3[c];

            logic signed [31:0] sum_val [0:3];
            always_comb begin
                for (int p = 0; p < 4; p++) begin
                    automatic logic signed [31:0] prev_v = signed'(acc_rd_q[p*32 +: 32]);
                    sum_val[p] = cur_first ? sa_in_arr[p] : (prev_v + sa_in_arr[p]);
                end
            end

            // Shared per-column requant parameters (16 copies instead of 32!)
            wire [5:0]  c_shift_w   = col_ctrl[c][17:12];
            wire [7:0]  c_scale_w   = col_ctrl[c][11:4];
            wire        c_per_ch_w  = col_ctrl[c][3];
            wire        c_bias_en_w = col_ctrl[c][2];
            wire        c_relu_en_w = col_ctrl[c][1];
            wire        c_lut_en_w  = col_ctrl[c][0];

            logic signed [8:0]  ep_scale;
            logic [5:0]         shift_local;
            logic signed [41:0] rounding_local;
            logic               per_ch_local, bias_en_local, relu_en_local;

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
                // Port A: 2-cycle pipelined BRAM read (absorbs acc_rd_q into RAMB36E2 DOA_REG=1)
                if (pre2_v && !pre2_first)
                    acc_rd_q0 <= acc_mem[pre2_pidx];
                acc_rd_q <= acc_rd_q0;

                // Port B: registered writeback (uses ep_acc from previous cycle -> breaks BRAM->Add->BRAM!)
                acc_wr_en_q   <= cur_v && !cur_last;
                acc_wr_pidx_q <= cur_pidx;
                if (acc_wr_en_q)
                    acc_mem[acc_wr_pidx_q] <= {ep_acc[3], ep_acc[2], ep_acc[1], ep_acc[0]};

                // Column-shared requant controls
                per_ch_local   <= c_per_ch_w;
                bias_en_local  <= c_bias_en_w;
                relu_en_local  <= c_relu_en_w;
                ep_scale       <= $signed({1'b0, c_per_ch_w ? ch_scale[c] : c_scale_w});
                shift_local    <= c_shift_w;
                rounding_local <= (c_shift_w != 6'd0)
                                ? (42'sd1 <<< (c_shift_w - 6'd1)) : 42'sd0;

                // 4 parallel pixel lanes
                for (int p = 0; p < 4; p++) begin
                    automatic logic signed [7:0] qv;
                    ep_acc[p]     <= sum_val[p];
                    ep_sum[p]     <= 33'(ep_acc[p]) + (per_ch_local ? 33'(ch_bias[c]) : 33'sd0);
                    prod_hi[p]    <= $signed(ep_sum[p][32:16]) * ep_scale;
                    prod_lo[p]    <= $signed({1'b0, ep_sum[p][15:0]}) * ep_scale;
                    hi_q[p]       <= prod_hi[p];
                    lo_q[p]       <= prod_lo[p];
                    ep_prod[p]    <= $signed({hi_q[p], 16'b0}) + 42'(lo_q[p]);
                    ep_rounded[p] <= ep_prod[p] + rounding_local;
                    ep_fine[p]    <= ep_rounded[p] >>> shift_local[2:0];
                    ep_shifted[p] <= ep_fine[p] >>> {shift_local[5:3], 3'b0};

                    if (ep_shifted[p] > 42'sd127)       ep_sat[p] <= 8'sd127;
                    else if (ep_shifted[p] < -42'sd128) ep_sat[p] <= -8'sd128;
                    else                                ep_sat[p] <= ep_shifted[p][7:0];

                    qv = (bias_en_local && !per_ch_local) ? sat_add_i8(ep_sat[p], r_bias[c]) : ep_sat[p];
                    ep_out[p] <= (relu_en_local && qv[7]) ? 8'sd0 : qv;
                end
            end

            // Output Deskew: col c delayed by (COLS - 1 - c) cycles (max 15!)
            localparam int DSK = (COLS - 1) - c;
            if (DSK == 0) begin : g_dsk0
                // Column 15 carries aligned output valid + metadata (10-stage delay)
                logic [9:0]        v_sr;
                logic [3:0]        pv_sr   [0:9];
                logic [SB_AW-1:0]  addr_sr [0:9];
                logic [9:0]        lut_sr;

                always_ff @(posedge clk) begin
                    if (!rst_n) begin
                        v_sr   <= '0;
                        lut_sr <= '0;
                        for (int s = 0; s < 10; s++) begin
                            pv_sr[s]   <= '0;
                            addr_sr[s] <= '0;
                        end
                    end else begin
                        v_sr       <= {v_sr[8:0], cur_v && cur_last};
                        lut_sr     <= {lut_sr[8:0], c_lut_en_w};
                        pv_sr[0]   <= cur_pv;
                        addr_sr[0] <= cur_waddr;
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
        .lut_page(lut_page),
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
    // 1-cycle registered LUT output (breaks BRAM -> byte-mux -> skid_data LUTRAM & cross-chip Vec!)
    logic [511:0] ext_lut_values_q;
    always_ff @(posedge clk)
        ext_lut_values_q <= lut_out_vec;
    assign ext_lut_values = ext_lut_values_q;

    // 2-cycle metadata delay matching ACT_LUT (1-cyc) + ext_lut_values_q (1-cyc)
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

    // 16-entry Output Skid FIFO (handles downstream writeback backpressure cleanly)
    localparam int SKID_DEPTH = 16;
    localparam int SKID_AW    = 4;

    logic [511:0]     skid_data [0:SKID_DEPTH-1];
    logic [3:0]       skid_pv   [0:SKID_DEPTH-1];
    logic [SB_AW-1:0] skid_addr [0:SKID_DEPTH-1];
    logic [SKID_AW:0] s_wr_ptr, s_rd_ptr;

    // 1-stage registered output slice (breaks 16:1 skid mux -> cross-chip URAM DIN_B!)
    logic             wb_v_r;
    logic [3:0]       wb_pv_r;
    logic [SB_AW-1:0] wb_addr_r;
    logic [511:0]     wb_data_r;

    wire [SKID_AW:0] s_cnt  = s_wr_ptr - s_rd_ptr;
    wire             s_full = (s_cnt == (SKID_AW+1)'(SKID_DEPTH));
    wire             out_take = (!wb_v_r) || wb_ready;
    wire             s_pop  = (s_cnt != '0) && out_take;
    wire             s_push = post_v_q;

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
