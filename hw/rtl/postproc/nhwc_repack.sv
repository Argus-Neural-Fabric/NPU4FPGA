// =============================================================================
// nhwc_repack.sv - Native 4-SubBank NHWC16 Slice/Concat, Nearest Resize,
//                     and DCR DepthToSpace Engine
//
// Modes:
//   - mode == 9 (OP_G_SLICE / OP_G_CONCAT, scale=1x1):
//       4-pixel parallel (64 bytes/cycle across all 4 SubBanks simultaneously!)
//   - mode == 8 (OP_G_RESIZE_NEAREST, arbitrary scale_y/scale_x):
//       1 pixel x 16 channels (128b) per cycle, native 4-SubBank addressing
//   - mode == 11 (OP_G_DEPTH2SPACE, DCR block=2 or 4):
//       1 pixel x 16 channels (128b) per cycle, sequential output (oy, ox)
//       with zero multipliers in steady state -> 300+ MHz!
// =============================================================================
`default_nettype none

module nhwc_repack
    import anf_rtl_types_pkg::*;
#(
    parameter int SB_AW = 13
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  anf_repack_cmd_t   cmd,

    // 4-SubBank ACT_URAM Port A Read (2-cycle latency)
    anf_act_rd_if.master      act_rd,

    // 4-SubBank ACT_URAM Port B Write
    anf_act_wr_if.master      act_wr,

    output logic              busy,
    output logic              done
);
    typedef enum logic [2:0] {
        RP_IDLE   = 3'd0,
        RP_SETUP1 = 3'd1,
        RP_SETUP2 = 3'd2,
        RP_SETUP3 = 3'd3,
        RP_RUN_4P = 3'd4, // 4-pixel parallel fast copy/slice/concat
        RP_RUN_1P = 3'd5, // 1-pixel Depth2Space / Resize
        RP_DRAIN  = 3'd6,
        RP_DONE   = 3'd7
    } rp_state_t;

    rp_state_t st;

    logic [3:0]       r_mode;
    logic             r_src_bank, r_dst_bank;
    logic [SB_AW-1:0] r_src_sbase, r_dst_sbase;
    logic [7:0]       r_src_cb_off, r_dst_cb_off;
    logic [15:0]      r_h, r_w, r_out_w;
    logic [13:0]      r_in_wq, r_out_wq;
    logic [7:0]       r_sy, r_sx, r_src_step, r_dst_step, r_groups;
    logic [7:0]       r_row_phase_step; // sx * groups (for D2S)
    logic [SB_AW-1:0] r_in_row_stride;  // in_wq * src_step
    logic [SB_AW-1:0] r_out_row_stride; // out_wq * dst_step
    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Setup Split, Precomputed Bound & Busy Flop
    // -------------------------------------------------------------------------
    /**
     * @brief  Break setup DSP-to-DSP cascade (`RP_SETUP2 -> RP_SETUP3`),
     *         precompute `r_last_grp = r_total_grps - 1` to replace a 32-bit
     *         increment+compare in `RP_RUN_4P`, and drive `busy` from a
     *         dedicated `dont_touch` flip-flop (`busy_r`).
     * @warning Do NOT fold `r_out_row_stride` back into `RP_SETUP2` (causes
     *          DSP->DSP violation at >260 MHz) or remove `busy_r` `dont_touch`.
     */
    // =========================================================================
    logic [31:0]      r_total_grps;     // h * in_wq (for 4-pix fast copy)
    logic [31:0]      r_last_grp;       // r_total_grps - 1 (cuts 32b add+cmp!)
    logic [7:0]       r_g_last, r_sx_last, r_sy_last;
    logic [15:0]      r_w_last, r_h_last;
    (* dont_touch = "yes" *) logic busy_r;

    // 4-pixel fast loop counters
    logic [31:0]      fp_grp_idx;
    logic [7:0]       fp_g;
    logic [SB_AW-1:0] fp_src_base, fp_dst_base;

    // 1-pixel D2S / Resize loop counters (output-sequential: y -> ry -> x -> rx -> g)
    logic [15:0]      p_y, p_x;
    logic [7:0]       p_ry, p_rx, p_g;
    logic [7:0]       p_row_phase, p_cur_phase;
    logic [1:0]       p_dst_sb;
    logic [SB_AW-1:0] p_src_row_base, p_src_grp_base;
    logic [SB_AW-1:0] p_dst_row_base, p_dst_grp_base;

    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] 4-Cycle URAM Read Pipe (`d0..d3`, `drain=5`)
    // -------------------------------------------------------------------------
    /**
     * @brief  Matches `1-cyc req reg + 2-cyc URAM OREG + 1-cyc top bank demux`
     *         read latency (`anf_npu_top.comp_act_dout_r`).
     * @warning LATENCY CONTRACT: Keep `d0..d3` depth and `drain_cnt <= 3'd5`
     *          locked to `anf_npu_top.comp_act_dout_r`.
     */
    // =========================================================================
    logic             d0_v, d1_v, d2_v, d3_v;
    logic             d0_4p, d1_4p, d2_4p, d3_4p;
    logic [1:0]       d0_src_sb, d1_src_sb, d2_src_sb, d3_src_sb;
    logic [1:0]       d0_dst_sb, d1_dst_sb, d2_dst_sb, d3_dst_sb;
    logic [SB_AW-1:0] d0_dst_addr, d1_dst_addr, d2_dst_addr, d3_dst_addr;
    logic [2:0]       drain_cnt;

    assign busy        = busy_r;
    assign done        = (st == RP_DONE);
    assign act_rd.bank = r_src_bank;
    assign act_wr.bank = r_dst_bank;

    // Combinational URAM Read next-cycle values (registered onto rd_en/rd_addr!)
    wire [SB_AW-1:0] cur_src_addr_4p = fp_src_base + SB_AW'(r_src_cb_off) + SB_AW'(fp_g);
    wire [SB_AW-1:0] cur_dst_addr_4p = fp_dst_base + SB_AW'(r_dst_cb_off) + SB_AW'(fp_g);

    wire [7:0]       cur_src_cb_1p   = (r_mode == 4'd11) ? (p_cur_phase + p_g) : (r_src_cb_off + p_g);
    wire [SB_AW-1:0] cur_src_addr_1p = p_src_grp_base + SB_AW'(cur_src_cb_1p);
    wire [SB_AW-1:0] cur_dst_addr_1p = p_dst_grp_base + SB_AW'(r_dst_cb_off) + SB_AW'(p_g);

    logic [3:0]       n_rd_en;
    logic [SB_AW-1:0] n_rd_addr [0:3];
    always_comb begin
        n_rd_en = 4'b0000;
        for (int sb = 0; sb < 4; sb++)
            n_rd_addr[sb] = '0;

        if (st == RP_RUN_4P) begin
            n_rd_en = 4'b1111;
            for (int sb = 0; sb < 4; sb++)
                n_rd_addr[sb] = cur_src_addr_4p;
        end else if (st == RP_RUN_1P) begin
            n_rd_en[p_x[1:0]]   = 1'b1;
            n_rd_addr[p_x[1:0]] = cur_src_addr_1p;
        end
    end

    logic [3:0]            wr_en_r;
    logic [3:0][SB_AW-1:0] wr_addr_r;
    logic [3:0][127:0]     wr_data_r;
    logic [3:0]            rd_en_r;
    logic [3:0][SB_AW-1:0] rd_addr_r;

    assign act_rd.en    = rd_en_r;
    assign act_rd.addr  = rd_addr_r;
    assign act_wr.en    = wr_en_r;
    assign act_wr.addr  = wr_addr_r;
    assign act_wr.data  = wr_data_r;
    assign act_wr.wstrb = {4{16'hFFFF}};

    // Register read data and aligned destination before the shared ACT
    // write mux. Drain includes this additional cycle, keeping Port B
    // ownership through the last write.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_en_r <= 0;
        end else begin
            wr_en_r <= d3_v ? (d3_4p ? 4'b1111 : (4'b0001 << d3_dst_sb)) : 0;
        end
        for (int sb = 0; sb < 4; sb++) begin
            wr_addr_r[sb] <= d3_dst_addr;
            wr_data_r[sb] <= d3_4p ? act_rd.data[sb] : act_rd.data[d3_src_sb];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st               <= RP_IDLE;
            busy_r           <= 1'b0;
            r_last_grp       <= '0;
            r_g_last         <= '0;
            r_sx_last        <= '0;
            r_sy_last        <= '0;
            r_w_last         <= '0;
            r_h_last         <= '0;
            r_mode           <= '0;
            r_src_bank       <= 1'b0; r_dst_bank <= 1'b0;
            r_src_sbase      <= '0;   r_dst_sbase <= '0;
            r_src_cb_off     <= '0;   r_dst_cb_off <= '0;
            r_h              <= '0;   r_w <= '0; r_out_w <= '0;
            r_in_wq          <= '0;   r_out_wq <= '0;
            r_sy             <= 8'd1; r_sx <= 8'd1;
            r_src_step       <= 8'd1; r_dst_step <= 8'd1; r_groups <= 8'd1;
            r_row_phase_step <= '0;
            r_in_row_stride  <= '0;   r_out_row_stride <= '0;
            r_total_grps     <= '0;
            fp_grp_idx       <= '0;   fp_g <= '0;
            fp_src_base      <= '0;   fp_dst_base <= '0;
            p_y              <= '0;   p_x <= '0;
            p_ry             <= '0;   p_rx <= '0; p_g <= '0;
            p_row_phase      <= '0;   p_cur_phase <= '0;
            p_dst_sb         <= '0;
            p_src_row_base   <= '0;   p_src_grp_base <= '0;
            p_dst_row_base   <= '0;   p_dst_grp_base <= '0;
            rd_en_r          <= 4'b0000;
            rd_addr_r        <= '0;
            d0_v             <= 1'b0; d1_v <= 1'b0; d2_v <= 1'b0; d3_v <= 1'b0;
            d0_4p            <= 1'b0; d1_4p <= 1'b0; d2_4p <= 1'b0; d3_4p <= 1'b0;
            d0_src_sb        <= '0;   d1_src_sb <= '0; d2_src_sb <= '0; d3_src_sb <= '0;
            d0_dst_sb        <= '0;   d1_dst_sb <= '0; d2_dst_sb <= '0; d3_dst_sb <= '0;
            d0_dst_addr      <= '0;   d1_dst_addr <= '0; d2_dst_addr <= '0; d3_dst_addr <= '0;
            drain_cnt        <= '0;
        end else begin
            // Stage 0: registered URAM read request (0 LUTs before top mux!)
            rd_en_r <= n_rd_en;
            for (int sb = 0; sb < 4; sb++) rd_addr_r[sb] <= n_rd_addr[sb];

            // Advance 4-cycle pipe (1 req reg + 2 URAM latency + 1 bank demux reg)
            d0_v        <= (st == RP_RUN_4P) || (st == RP_RUN_1P);
            d0_4p       <= (st == RP_RUN_4P);
            d0_src_sb   <= p_x[1:0];
            d0_dst_sb   <= p_dst_sb;
            d0_dst_addr <= (st == RP_RUN_4P) ? cur_dst_addr_4p : cur_dst_addr_1p;

            d1_v        <= d0_v;
            d1_4p       <= d0_4p;
            d1_src_sb   <= d0_src_sb;
            d1_dst_sb   <= d0_dst_sb;
            d1_dst_addr <= d0_dst_addr;

            d2_v        <= d1_v;
            d2_4p       <= d1_4p;
            d2_src_sb   <= d1_src_sb;
            d2_dst_sb   <= d1_dst_sb;
            d2_dst_addr <= d1_dst_addr;

            d3_v        <= d2_v;
            d3_4p       <= d2_4p;
            d3_src_sb   <= d2_src_sb;
            d3_dst_sb   <= d2_dst_sb;
            d3_dst_addr <= d2_dst_addr;

            case (st)
                RP_IDLE: begin
                    if (start) begin
                        automatic logic [15:0] in_wq_t = (cmd.width + 16'd3) >> 2;
                        r_mode       <= cmd.mode;
                        r_src_bank   <= cmd.src_bank;
                        r_dst_bank   <= cmd.dst_bank;
                        r_src_sbase  <= cmd.src_sbase;
                        r_dst_sbase  <= cmd.dst_sbase;
                        r_src_cb_off <= cmd.src_cb_off;
                        r_dst_cb_off <= cmd.dst_cb_off;
                        r_h          <= cmd.height;
                        r_w          <= cmd.width;
                        r_in_wq      <= in_wq_t[13:0];
                        r_sy         <= (cmd.scale_y == 8'd0) ? 8'd1 : cmd.scale_y;
                        r_sx         <= (cmd.scale_x == 8'd0) ? 8'd1 : cmd.scale_x;
                        r_src_step   <= (cmd.src_step == 8'd0) ? 8'd1 : cmd.src_step;
                        r_dst_step   <= (cmd.dst_step == 8'd0) ? 8'd1 : cmd.dst_step;
                        r_groups     <= (cmd.groups == 8'd0) ? 8'd1 : cmd.groups;
                        busy_r       <= 1'b1;
                        st           <= RP_SETUP1;
                    end
                end

                RP_SETUP1: begin
                    r_out_w          <= r_w * {8'd0, r_sx};
                    r_in_row_stride  <= SB_AW'(r_in_wq) * SB_AW'(r_src_step);
                    r_total_grps     <= {16'd0, r_h} * {18'd0, r_in_wq};
                    r_row_phase_step <= r_sx * r_groups;
                    st               <= RP_SETUP2;
                end

                RP_SETUP2: begin
                    automatic logic [15:0] out_wq_t = (r_out_w + 16'd3) >> 2;
                    r_out_wq <= out_wq_t[13:0];
                    st       <= RP_SETUP3;
                end

                RP_SETUP3: begin
                    r_out_row_stride <= SB_AW'(r_out_wq) * SB_AW'(r_dst_step);
                    r_last_grp       <= r_total_grps - 32'd1;
                    r_g_last         <= r_groups - 8'd1;
                    r_sx_last        <= r_sx - 8'd1;
                    r_sy_last        <= r_sy - 8'd1;
                    r_w_last         <= r_w - 16'd1;
                    r_h_last         <= r_h - 16'd1;

                    fp_grp_idx     <= 32'd0;
                    fp_g           <= 8'd0;
                    fp_src_base    <= r_src_sbase;
                    fp_dst_base    <= r_dst_sbase;

                    p_y            <= 16'd0; p_x <= 16'd0;
                    p_ry           <= 8'd0;  p_rx <= 8'd0; p_g <= 8'd0;
                    p_row_phase    <= 8'd0;  p_cur_phase <= 8'd0;
                    p_dst_sb       <= 2'd0;
                    p_src_row_base <= r_src_sbase;
                    p_src_grp_base <= r_src_sbase;
                    p_dst_row_base <= r_dst_sbase;
                    p_dst_grp_base <= r_dst_sbase;

                    if (r_h == 16'd0 || r_w == 16'd0 || r_groups == 8'd0)
                        st <= RP_DONE;
                    else if ((r_mode == 4'd9) && (r_sy == 8'd1) && (r_sx == 8'd1))
                        st <= RP_RUN_4P;
                    else
                        st <= RP_RUN_1P;
                end

                RP_RUN_4P: begin
                    if (fp_g != r_g_last) begin
                        fp_g <= fp_g + 8'd1;
                    end else begin
                        fp_g <= 8'd0;
                        if (fp_grp_idx != r_last_grp) begin
                            fp_grp_idx  <= fp_grp_idx + 32'd1;
                            fp_src_base <= fp_src_base + SB_AW'(r_src_step);
                            fp_dst_base <= fp_dst_base + SB_AW'(r_dst_step);
                        end else begin
                            drain_cnt <= 3'd5;
                            st        <= RP_DRAIN;
                        end
                    end
                end

                RP_RUN_1P: begin
                    if (p_g != r_g_last) begin
                        p_g <= p_g + 8'd1;
                    end else begin
                        p_g <= 8'd0;
                        // Advance sequential output pixel ox
                        p_dst_sb <= p_dst_sb + 2'd1;
                        if (p_dst_sb == 2'd3)
                            p_dst_grp_base <= p_dst_grp_base + SB_AW'(r_dst_step);

                        if (p_rx != r_sx_last) begin
                            p_rx        <= p_rx + 8'd1;
                            p_cur_phase <= p_cur_phase + r_groups;
                        end else begin
                            p_rx        <= 8'd0;
                            p_cur_phase <= p_row_phase;
                            if (p_x != r_w_last) begin
                                p_x <= p_x + 16'd1;
                                if (p_x[1:0] == 2'd3)
                                    p_src_grp_base <= p_src_grp_base + SB_AW'(r_src_step);
                            end else begin
                                // End of output row!
                                p_x            <= 16'd0;
                                p_dst_sb       <= 2'd0;
                                p_dst_row_base <= p_dst_row_base + r_out_row_stride;
                                p_dst_grp_base <= p_dst_row_base + r_out_row_stride;

                                if (p_ry != r_sy_last) begin
                                    p_ry           <= p_ry + 8'd1;
                                    p_row_phase    <= p_row_phase + r_row_phase_step;
                                    p_cur_phase    <= p_row_phase + r_row_phase_step;
                                    p_src_grp_base <= p_src_row_base;
                                end else begin
                                    p_ry           <= 8'd0;
                                    p_row_phase    <= 8'd0;
                                    p_cur_phase    <= 8'd0;
                                    p_src_row_base <= p_src_row_base + r_in_row_stride;
                                    p_src_grp_base <= p_src_row_base + r_in_row_stride;
                                    if (p_y != r_h_last) begin
                                        p_y <= p_y + 16'd1;
                                    end else begin
                                        drain_cnt <= 3'd5;
                                        st        <= RP_DRAIN;
                                    end
                                end
                            end
                        end
                    end
                end

                RP_DRAIN: begin
                    if (drain_cnt == 3'd0)
                        st <= RP_DONE;
                    else
                        drain_cnt <= drain_cnt - 3'd1;
                end

                RP_DONE: begin
                    busy_r <= 1'b0;
                    st     <= RP_IDLE;
                end
                default: st <= RP_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
