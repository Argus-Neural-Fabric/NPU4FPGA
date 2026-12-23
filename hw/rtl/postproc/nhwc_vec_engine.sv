// =============================================================================
// nhwc_vec_engine.sv - 4-SubBank NHWC16 Vector & Pooling Engine
//
// Accelerates all non-conv ops natively in 4-SubBank ACT_URAM (0 DSPs!):
//   - Elementwise Ops (64-byte / 4-pixel x 16-ch parallel across all 4 SubBanks!):
//       MODE_EW_ADD (2), MODE_RELU (3), MODE_EW_SUB (4), MODE_EW_MUL (5, +broadcast),
//       MODE_EW_MIN (6), MODE_EW_MAX (7), MODE_ACT_LUT (10, via shared 64-lane LUT)
//       + optional fused ReLU (flags[3]) or fused ACT_LUT (flags[4])!
//   - Pooling Ops (16-ch parallel with native 4-SubBank addressing):
//       MODE_MAXPOOL (0): arbitrary kh, kw, sh, sw, pad_top, pad_left, odd W
//       MODE_AVGPOOL (1): exact 24-bit shift-subtractor divider (zero comb div)
// =============================================================================
`default_nettype none

module nhwc_vec_engine
    import anf_rtl_types_pkg::*;
#(
    parameter int SB_AW = 13
)(
    input  wire               clk,
    input  wire               rst_n,

    input  wire               cmd_valid,
    input  anf_vec_cmd_t      cmd,

    // 4-SubBank ACT_URAM Port A Read (2-cycle latency)
    anf_act_rd_if.master      act_rd,

    // 4-SubBank ACT_URAM Port B Write
    anf_act_wr_if.master      act_wr,

    // Shared 64-lane ACT_LUT lookup port (1-cycle latency)
    anf_ext_lut_if.master     ext_lut,

    output logic              busy,
    output logic              done
);
    localparam logic [3:0] MODE_MAXPOOL = 4'd0;
    localparam logic [3:0] MODE_AVGPOOL = 4'd1;
    localparam logic [3:0] MODE_EW_ADD  = 4'd2;
    localparam logic [3:0] MODE_RELU    = 4'd3;
    localparam logic [3:0] MODE_EW_SUB  = 4'd4;
    localparam logic [3:0] MODE_EW_MUL  = 4'd5;
    localparam logic [3:0] MODE_EW_MIN  = 4'd6;
    localparam logic [3:0] MODE_EW_MAX  = 4'd7;
    localparam logic [3:0] MODE_ACT_LUT = 4'd10;

    typedef enum logic [4:0] {
        ST_IDLE        = 5'd0,
        ST_POOL_SETUP1 = 5'd1,
        ST_POOL_SETUP2 = 5'd2,
        ST_POOL_INIT1  = 5'd3,
        ST_POOL_INIT2  = 5'd4,
        ST_POOL_INIT3  = 5'd5,
        ST_POOL_TAP    = 5'd6,
        ST_POOL_D0     = 5'd28,
        ST_POOL_D1     = 5'd7,
        ST_POOL_D2     = 5'd8,
        ST_AVG_DIV_LD  = 5'd9,
        ST_AVG_DIV_IT  = 5'd10,
        ST_DIV_ROUND   = 5'd11,
        ST_DIV_STORE   = 5'd12,
        ST_POOL_WR     = 5'd13,
        ST_EW_RD_A     = 5'd14,
        ST_EW_RD_B     = 5'd15,
        ST_EW_WAIT     = 5'd29,
        ST_EW_WAIT2    = 5'd30,
        ST_EW_CAP_A    = 5'd16,
        ST_EW_CAP_B    = 5'd17,
        ST_EW_EXEC     = 5'd18,
        ST_MUL_ADD     = 5'd19,
        ST_MUL_SHIFT   = 5'd20,
        ST_MUL_SAT     = 5'd31,
        ST_EW_LUT_REQ  = 5'd21,
        ST_EW_LUT_WAIT = 5'd22,
        ST_EW_LUT_CAP  = 5'd23,
        ST_EW_WR       = 5'd24,
        ST_DONE        = 5'd25,
        ST_POOL_D3     = 5'd26,
        ST_EW_RELU     = 5'd27
    } state_t;

    state_t state;
    (* dont_touch = "yes" *) logic busy_r;

    logic [3:0]       r_mode;
    logic             r_src0_bank, r_src1_bank, r_dst_bank;
    logic [SB_AW-1:0] r_src0_sbase, r_src1_sbase, r_dst_sbase;
    logic [7:0]       r_c_blks;
    logic [15:0]      r_in_h, r_in_w, r_out_h, r_out_w;
    logic [13:0]      r_in_wq, r_out_wq;
    logic [7:0]       r_kh, r_kw, r_sh, r_sw, r_pad_top, r_pad_left;
    logic [15:0]      r_num_words;
    logic             r_relu_en, r_lut_en, r_bcast;
    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Replicated 64-Lane Controls & Pool Accumulators
    // -------------------------------------------------------------------------
    /**
     * @brief  1) Replicate high-fanout 64-lane controls with `dont_touch`:
     *            `r_bcast_sb[0:3]` (16 B/copy), `r_mode_g[0:3]` (16 lanes/copy),
     *            `r_kw_g[0:7]` & `mul_round_g[0:7]` (8 lanes/copy).
     *         2) Track running `win_y_base`/`win_x_base` (`+= r_sh`/`r_sw`)
     *            instead of `oh * r_sh` / `ow * r_sw` in `ST_POOL_INIT1`,
     *            eliminating 2 DSP48E2 multiplies and their setup path.
     *         3) Omit async reset on wide data arrays (`ew_vec_a/b`, `ew_wr_buf`,
     *            `pool_wr_buf`, `tap_data_r`, `products`, `prod_rnd`) to free
     *            >3,600 async CLR pins from `rst_vec_n`.
     * @warning Do NOT strip `dont_touch` or merge replicated control arrays:
     *          `r_bcast` and `mul_round` were the #1/#3 worst routed paths on
     *          the 250 MHz baseline (`+0.033 ns` / `+0.054 ns`).
     */
    // =========================================================================
    (* dont_touch = "yes" *) logic               r_bcast_sb  [0:3];
    (* dont_touch = "yes" *) logic [3:0]         r_mode_g    [0:3];
    (* dont_touch = "yes" *) logic [3:0]         r_kw_g      [0:7];
    (* dont_touch = "yes" *) logic signed [16:0] mul_round_g [0:7];
    logic [SB_AW-1:0] r_in_row_sb, r_out_row_sb;
    logic [15:0]      r_pool_div;

    wire binary_ew = (r_mode == MODE_EW_ADD) || ((r_mode >= 4'd4) && (r_mode <= 4'd7));

    // Pool iteration indices (win_y_base / win_x_base replace oh*r_sh / ow*r_sw DSPs)
    logic [15:0]      oh, ow;
    logic signed [16:0] win_y_base, win_x_base;
    logic [7:0]       c_blk, ky, kx;
    logic [SB_AW-1:0] dst_row_base, dst_grp_base;
    logic [1:0]       dst_sb;
    logic signed [16:0] tap_y, tap_x, win_x0;
    logic [SB_AW-1:0] tap_row_base; // precomputed ih * r_in_row_sb (updated on ky step)
    logic [SB_AW-1:0] tap_grp_off, win_grp_off0; // precomputed floor(tap_x/4) * r_c_blks
    logic [SB_AW-1:0] tap_addr_row, tap_addr; // 0-LUT registered URAM addr!
    logic             tap_inb_r;

    wire p_inb = !tap_y[16] && (tap_y[15:0] < r_in_h) &&
                 !tap_x[16] && (tap_x[15:0] < r_in_w);

    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Registered ACT Read & 5-Stage Pool Latency Pipe
    // -------------------------------------------------------------------------
    /**
     * @brief  1) Register `act_rd_{bank,en,addr}_r` to break `state -> URAM
     *            ADDR_B` (0 LUTs before top mux).
     *         2) Match total 4-cycle read latency (`1 req reg + 2 URAM OREG +
     *            1 top bank demux reg`) plus 1-cycle `tap_data_r` capture via
     *            `pd0..pd4`, `ST_POOL_D0..D3 -> ST_EW_WAIT2` (Pool) and
     *            `ST_EW_RD_A/B -> ST_EW_WAIT -> ST_EW_WAIT2 -> ST_EW_CAP_A` (EW).
     * @warning LATENCY CONTRACT: Keep `pd0..pd4` and `ST_POOL_D0`/`ST_EW_WAIT`/
     *          `ST_EW_WAIT2` locked to `anf_npu_top.comp_act_dout_r`.
     */
    // =========================================================================
    logic         pd0_v, pd1_v, pd2_v, pd3_v, pd4_v;
    logic         pd0_inb, pd1_inb, pd2_inb, pd3_inb, pd4_inb;
    logic [1:0]   pd0_sb, pd1_sb, pd2_sb, pd3_sb;
    logic [127:0] tap_data_r;
    logic         p_more_c, p_more_w, p_more_h;

    // 16-channel pool accumulators
    logic signed [7:0]  max_vec [0:15];
    logic signed [23:0] sum_vec [0:15];
    logic [127:0]       pool_wr_buf;

    // 24-bit shift-subtractor divider for AvgPool
    logic [3:0]  div_ch;
    logic [4:0]  div_bit;
    logic        div_neg;
    logic [23:0] div_rem, div_quot, div_num, div_q_rnd;

    // 64-byte (4 x 128b) Elementwise buffers
    logic [15:0]  ew_idx;
    // Running word addresses avoid an address adder in the ACT port mux.
    logic [SB_AW-1:0] ew_src0_addr, ew_src1_addr, ew_dst_addr;
    logic [511:0] ew_vec_a, ew_vec_b, ew_wr_buf;
    (* use_dsp = "no" *) logic signed [15:0] products [0:63];
    logic signed [16:0] prod_rnd [0:63];

    assign busy = busy_r;
    assign done = (state == ST_DONE);

    function automatic logic signed [7:0] sat_add_i8(input logic signed [7:0] a, input logic signed [7:0] b);
        logic signed [8:0] s = 9'(a) + 9'(b);
        if (s > 9'sd127)       return 8'sd127;
        else if (s < -9'sd128) return -8'sd128;
        else                   return s[7:0];
    endfunction

    function automatic logic signed [7:0] sat_sub_i8(input logic signed [7:0] a, input logic signed [7:0] b);
        logic signed [8:0] s = 9'(a) - 9'(b);
        if (s > 9'sd127)       return 8'sd127;
        else if (s < -9'sd128) return -8'sd128;
        else                   return s[7:0];
    endfunction

    // 1-cycle registered ACT_URAM Port A read request (0 LUTs before top mux!)
    logic                  act_rd_bank_r;
    logic [3:0]            act_rd_en_r;
    logic [3:0][SB_AW-1:0] act_rd_addr_r;
    assign act_rd.bank = act_rd_bank_r;
    assign act_rd.en   = act_rd_en_r;
    assign act_rd.addr = act_rd_addr_r;

    logic                  n_act_rd_bank;
    logic [3:0]            n_act_rd_en;
    logic [3:0][SB_AW-1:0] n_act_rd_addr;

    // Combinational URAM & shared ACT_LUT port drives
    always_comb begin
        n_act_rd_bank = r_src0_bank;
        n_act_rd_en   = 4'b0000;
        n_act_rd_addr = '0;

        act_wr.bank  = r_dst_bank;
        act_wr.en    = 4'b0000;
        act_wr.wstrb = {4{16'hFFFF}};
        act_wr.addr  = '0;
        for (int sb = 0; sb < 4; sb++) begin
            act_wr.data[sb] = ew_wr_buf[sb*128 +: 128];
        end

        ext_lut.en      = (state == ST_EW_LUT_REQ);
        ext_lut.indices = ew_wr_buf;

        case (state)
            ST_POOL_TAP: begin
                n_act_rd_bank             = r_src0_bank;
                n_act_rd_en[tap_x[1:0]]   = tap_inb_r;
                n_act_rd_addr[tap_x[1:0]] = tap_addr;
            end
            ST_POOL_WR: begin
                act_wr.bank         = r_dst_bank;
                act_wr.en[dst_sb]   = 1'b1;
                act_wr.addr[dst_sb] = dst_grp_base + SB_AW'(c_blk);
                if (r_mode == MODE_MAXPOOL) begin
                    for (int i = 0; i < 16; i++)
                        act_wr.data[dst_sb][i*8 +: 8] = max_vec[i];
                end else begin
                    act_wr.data[dst_sb] = pool_wr_buf;
                end
            end
            ST_EW_RD_A: begin
                n_act_rd_bank = r_src0_bank;
                n_act_rd_en   = 4'b1111;
                for (int sb = 0; sb < 4; sb++)
                    n_act_rd_addr[sb] = ew_src0_addr;
            end
            ST_EW_RD_B: begin
                if (binary_ew) begin
                    n_act_rd_bank = r_src1_bank;
                    if (r_bcast) begin
                        n_act_rd_en      = 4'b0001;
                        n_act_rd_addr[0] = ew_src1_addr;
                    end else begin
                        n_act_rd_en = 4'b1111;
                        for (int sb = 0; sb < 4; sb++)
                            n_act_rd_addr[sb] = ew_src1_addr;
                    end
                end
            end
            ST_EW_WR: begin
                act_wr.bank = r_dst_bank;
                act_wr.en   = 4'b1111;
                for (int sb = 0; sb < 4; sb++) begin
                    act_wr.addr[sb] = ew_dst_addr;
                    act_wr.data[sb] = ew_wr_buf[sb*128 +: 128];
                end
            end
            default: ;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= ST_IDLE;
            busy_r       <= 1'b0;
            r_mode       <= '0;
            r_src0_bank  <= 1'b0; r_src1_bank <= 1'b0; r_dst_bank <= 1'b0;
            r_src0_sbase <= '0;   r_src1_sbase <= '0;  r_dst_sbase <= '0;
            r_c_blks     <= 8'd1;
            r_in_h       <= '0;   r_in_w <= '0; r_out_h <= '0; r_out_w <= '0;
            r_in_wq      <= '0;   r_out_wq <= '0;
            r_kh         <= 8'd1; r_kw <= 8'd1; r_sh <= 8'd1; r_sw <= 8'd1;
            r_pad_top    <= '0;   r_pad_left <= '0;
            r_num_words  <= '0;
            r_relu_en    <= 1'b0; r_lut_en <= 1'b0; r_bcast <= 1'b0;
            for (int g = 0; g < 4; g++) begin
                r_bcast_sb[g]  <= 1'b0;
                r_mode_g[g]    <= '0;
            end
            for (int g = 0; g < 8; g++) begin
                r_kw_g[g]      <= '0;
                mul_round_g[g] <= '0;
            end
            r_in_row_sb  <= '0;   r_out_row_sb <= '0; r_pool_div <= 16'd1;
            oh <= '0; ow <= '0; win_y_base <= '0; win_x_base <= '0; c_blk <= '0; ky <= '0; kx <= '0;
            dst_row_base <= '0; dst_grp_base <= '0; dst_sb <= '0;
            tap_y <= '0; tap_x <= '0; win_x0 <= '0;
            tap_row_base <= '0; tap_grp_off <= '0; win_grp_off0 <= '0;
            tap_addr_row <= '0; tap_addr <= '0; tap_inb_r <= 1'b0;
            act_rd_bank_r <= 1'b0;
            act_rd_en_r   <= 4'b0000;
            act_rd_addr_r <= '0;
            pd0_v <= 1'b0; pd1_v <= 1'b0; pd2_v <= 1'b0; pd3_v <= 1'b0; pd4_v <= 1'b0;
            pd0_inb <= 1'b0; pd1_inb <= 1'b0; pd2_inb <= 1'b0; pd3_inb <= 1'b0; pd4_inb <= 1'b0;
            pd0_sb <= '0; pd1_sb <= '0; pd2_sb <= '0; pd3_sb <= '0;
            p_more_c <= 1'b0; p_more_w <= 1'b0; p_more_h <= 1'b0;
            div_ch <= '0; div_bit <= '0; div_neg <= 1'b0;
            div_rem <= '0; div_quot <= '0; div_num <= '0; div_q_rnd <= '0;
            ew_src0_addr <= '0; ew_src1_addr <= '0; ew_dst_addr <= '0;
            ew_idx <= '0;
            for (int i = 0; i < 16; i++) begin
                max_vec[i] <= -8'sd128;
                sum_vec[i] <= 24'sd0;
            end
        end else begin
            // Stage 0: registered ACT_URAM Port A read request
            act_rd_bank_r <= n_act_rd_bank;
            act_rd_en_r   <= n_act_rd_en;
            act_rd_addr_r <= n_act_rd_addr;

            // Pool 1-cyc req reg + 2-cycle URAM + 1-cycle bank demux reg + 1-cycle capture reg
            pd0_v   <= (state == ST_POOL_TAP);
            pd0_inb <= tap_inb_r;
            pd0_sb  <= tap_x[1:0];
            pd1_v   <= pd0_v;
            pd1_inb <= pd0_inb;
            pd1_sb  <= pd0_sb;
            pd2_v   <= pd1_v;
            pd2_inb <= pd1_inb;
            pd2_sb  <= pd1_sb;
            pd3_v   <= pd2_v;
            pd3_inb <= pd2_inb;
            pd3_sb  <= pd2_sb;
            pd4_v   <= pd3_v;
            pd4_inb <= pd3_inb;
            if (pd3_v && pd3_inb)
                tap_data_r <= act_rd.data[pd3_sb];

            if (pd4_v && pd4_inb) begin
                for (int i = 0; i < 16; i++) begin
                    automatic logic signed [7:0] v = signed'(tap_data_r[i*8 +: 8]);
                    if (r_mode == MODE_MAXPOOL) begin
                        if (v > max_vec[i]) max_vec[i] <= v;
                    end else begin
                        sum_vec[i] <= sum_vec[i] + {{16{v[7]}}, v};
                    end
                end
            end

            case (state)
                ST_IDLE: begin
                    if (cmd_valid) begin
                        automatic logic [15:0] in_wq_t  = (cmd.in_w  + 16'd3) >> 2;
                        automatic logic [15:0] out_wq_t = (cmd.out_w + 16'd3) >> 2;
                        r_mode       <= cmd.mode;
                        r_src0_bank  <= cmd.src0_bank;
                        r_src1_bank  <= cmd.src1_bank;
                        r_dst_bank   <= cmd.dst_bank;
                        r_src0_sbase <= cmd.src0_sbase;
                        r_src1_sbase <= cmd.src1_sbase;
                        r_dst_sbase  <= cmd.dst_sbase;
                        r_c_blks     <= (cmd.c_blks == 8'd0) ? 8'd1 : cmd.c_blks;
                        r_in_h       <= cmd.in_h;
                        r_in_w       <= cmd.in_w;
                        r_out_h      <= cmd.out_h;
                        r_out_w      <= cmd.out_w;
                        r_in_wq      <= in_wq_t[13:0];
                        r_out_wq     <= out_wq_t[13:0];
                        r_kh         <= cmd.kh;
                        r_kw         <= cmd.kw;
                        r_sh         <= cmd.sh;
                        r_sw         <= cmd.sw;
                        r_pad_top    <= cmd.pad_top;
                        r_pad_left   <= cmd.pad_left;
                        r_num_words  <= cmd.num_sb_words;
                        r_bcast      <= cmd.flags[0] && (cmd.mode == MODE_EW_MUL);
                        r_relu_en    <= cmd.flags[3];
                        r_lut_en     <= cmd.flags[4] || (cmd.mode == MODE_ACT_LUT);
                        for (int g = 0; g < 4; g++) begin
                            r_bcast_sb[g]  <= cmd.flags[0] && (cmd.mode == MODE_EW_MUL);
                            r_mode_g[g]    <= cmd.mode;
                        end
                        for (int g = 0; g < 8; g++) begin
                            r_kw_g[g]      <= cmd.kw[3:0];
                            mul_round_g[g] <= (cmd.kw == 8'd0) ? 17'sd0 : (17'sd1 <<< (cmd.kw[3:0] - 4'd1));
                        end
                        ew_src0_addr <= cmd.src0_sbase;
                        ew_src1_addr <= cmd.src1_sbase;
                        ew_dst_addr  <= cmd.dst_sbase;
                        ew_idx       <= 16'd0;
                        c_blk        <= 8'd0;
                        busy_r       <= 1'b1;

                        if ((cmd.mode == MODE_MAXPOOL) || (cmd.mode == MODE_AVGPOOL))
                            state <= ST_POOL_SETUP1;
                        else if (cmd.num_sb_words == 16'd0)
                            state <= ST_DONE;
                        else
                            state <= ST_EW_RD_A;
                    end
                end

                // =============================================================
                // Pooling FSM (MaxPool2D / AvgPool2D)
                // =============================================================
                ST_POOL_SETUP1: begin
                    r_in_row_sb  <= SB_AW'(r_in_wq)  * SB_AW'(r_c_blks);
                    r_out_row_sb <= SB_AW'(r_out_wq) * SB_AW'(r_c_blks);
                    r_pool_div   <= {8'd0, r_kh} * {8'd0, r_kw};
                    state        <= ST_POOL_SETUP2;
                end

                ST_POOL_SETUP2: begin
                    oh <= 16'd0; ow <= 16'd0; c_blk <= 8'd0;
                    win_y_base   <= 17'sd0;
                    win_x_base   <= 17'sd0;
                    dst_row_base <= r_dst_sbase;
                    dst_grp_base <= r_dst_sbase;
                    dst_sb       <= 2'd0;
                    if (r_out_h == 16'd0 || r_out_w == 16'd0 || r_pool_div == 16'd0)
                        state <= ST_DONE;
                    else
                        state <= ST_POOL_INIT1;
                end

                ST_POOL_INIT1: begin
                    automatic logic signed [16:0] ty0 = win_y_base - $signed({9'd0, r_pad_top});
                    automatic logic signed [16:0] tx0 = win_x_base - $signed({9'd0, r_pad_left});
                    for (int i = 0; i < 16; i++) begin
                        max_vec[i] <= -8'sd128;
                        sum_vec[i] <= 24'sd0;
                    end
                    ky     <= 8'd0;
                    kx     <= 8'd0;
                    tap_y  <= ty0;
                    tap_x  <= tx0;
                    win_x0 <= tx0;
                    state  <= ST_POOL_INIT2;
                end

                ST_POOL_INIT2: begin
                    automatic logic signed [16:0] gx0 = tap_x >>> 2;
                    automatic logic [SB_AW-1:0]   go0 = SB_AW'(gx0 * $signed({9'd0, r_c_blks}));
                    tap_grp_off  <= go0;
                    win_grp_off0 <= go0;
                    tap_row_base <= SB_AW'(tap_y * $signed({1'b0, r_in_row_sb}));
                    p_more_c     <= (c_blk + 8'd1 < r_c_blks);
                    p_more_w     <= (ow + 16'd1 < r_out_w);
                    p_more_h     <= (oh + 16'd1 < r_out_h);
                    state        <= ST_POOL_INIT3;
                end

                ST_POOL_INIT3: begin
                    automatic logic [SB_AW-1:0] a0 = r_src0_sbase + tap_row_base + tap_grp_off + SB_AW'(c_blk);
                    tap_addr_row <= a0;
                    tap_addr     <= a0;
                    tap_inb_r    <= p_inb;
                    state        <= ST_POOL_TAP;
                end

                ST_POOL_TAP: begin
                    if (kx + 8'd1 < r_kw) begin
                        automatic logic signed [16:0] nx = tap_x + 17'sd1;
                        kx       <= kx + 8'd1;
                        tap_x    <= nx;
                        if (tap_x[1:0] == 2'd3)
                            tap_addr <= tap_addr + SB_AW'(r_c_blks);
                        tap_inb_r <= !tap_y[16] && (tap_y[15:0] < r_in_h) &&
                                     !nx[16] && (nx[15:0] < r_in_w);
                    end else begin
                        kx    <= 8'd0;
                        tap_x <= win_x0;
                        if (ky + 8'd1 < r_kh) begin
                            automatic logic signed [16:0] ny = tap_y + 17'sd1;
                            automatic logic [SB_AW-1:0]   nr = tap_addr_row + r_in_row_sb;
                            ky           <= ky + 8'd1;
                            tap_y        <= ny;
                            tap_addr_row <= nr;
                            tap_addr     <= nr;
                            tap_inb_r    <= !ny[16] && (ny[15:0] < r_in_h) &&
                                            !win_x0[16] && (win_x0[15:0] < r_in_w);
                        end else begin
                            state <= ST_POOL_D0;
                        end
                    end
                end

                ST_POOL_D0: state <= ST_POOL_D1;
                ST_POOL_D1: state <= ST_POOL_D2;
                ST_POOL_D2: state <= ST_POOL_D3;

                ST_POOL_D3: begin
                    // Wait 1 extra cycle for pd4_v accumulation before write/div
                    state <= ST_EW_WAIT2;
                end

                ST_EW_WAIT2: begin
                    if ((r_mode == MODE_MAXPOOL) || (r_mode == MODE_AVGPOOL)) begin
                        if (r_mode == MODE_MAXPOOL) begin
                            state <= ST_POOL_WR;
                        end else begin
                            div_ch <= 4'd0;
                            state  <= ST_AVG_DIV_LD;
                        end
                    end else begin
                        state <= ST_EW_CAP_A;
                    end
                end

                ST_AVG_DIV_LD: begin
                    automatic logic signed [23:0] sv = sum_vec[div_ch];
                    div_neg  <= sv[23];
                    div_num  <= sv[23] ? (-sv) : sv;
                    div_rem  <= 24'd0;
                    div_quot <= 24'd0;
                    div_bit  <= 5'd23;
                    state    <= ST_AVG_DIV_IT;
                end

                ST_AVG_DIV_IT: begin
                    automatic logic [23:0] rem_n = {div_rem[22:0], div_num[div_bit]};
                    if (rem_n >= {8'd0, r_pool_div}) begin
                        div_rem  <= rem_n - {8'd0, r_pool_div};
                        div_quot <= {div_quot[22:0], 1'b1};
                    end else begin
                        div_rem  <= rem_n;
                        div_quot <= {div_quot[22:0], 1'b0};
                    end
                    if (div_bit == 5'd0)
                        state <= ST_DIV_ROUND;
                    else
                        div_bit <= div_bit - 5'd1;
                end

                ST_DIV_ROUND: begin
                    div_q_rnd <= div_quot + (((div_rem << 1) >= {8'd0, r_pool_div}) ? 24'd1 : 24'd0);
                    state     <= ST_DIV_STORE;
                end

                ST_DIV_STORE: begin
                    automatic logic signed [7:0] q8;
                    if (div_neg) begin
                        if (div_q_rnd >= 24'd128) q8 = -8'sd128;
                        else                      q8 = -signed'(div_q_rnd[7:0]);
                    end else begin
                        if (div_q_rnd >= 24'd127) q8 = 8'sd127;
                        else                      q8 = signed'(div_q_rnd[7:0]);
                    end
                    pool_wr_buf[div_ch*8 +: 8] <= q8;
                    if (div_ch == 4'd15)
                        state <= ST_POOL_WR;
                    else begin
                        div_ch <= div_ch + 4'd1;
                        state  <= ST_AVG_DIV_LD;
                    end
                end

                ST_POOL_WR: begin
                    if (p_more_c) begin
                        c_blk <= c_blk + 8'd1;
                        state <= ST_POOL_INIT1;
                    end else begin
                        c_blk <= 8'd0;
                        if (p_more_w) begin
                            ow         <= ow + 16'd1;
                            win_x_base <= win_x_base + $signed({9'd0, r_sw});
                            dst_sb     <= dst_sb + 2'd1;
                            if (dst_sb == 2'd3)
                                dst_grp_base <= dst_grp_base + SB_AW'(r_c_blks);
                            state <= ST_POOL_INIT1;
                        end else begin
                            ow         <= 16'd0;
                            win_x_base <= 17'sd0;
                            dst_sb     <= 2'd0;
                            dst_row_base <= dst_row_base + r_out_row_sb;
                            dst_grp_base <= dst_row_base + r_out_row_sb;
                            if (p_more_h) begin
                                oh         <= oh + 16'd1;
                                win_y_base <= win_y_base + $signed({9'd0, r_sh});
                                state      <= ST_POOL_INIT1;
                            end else begin
                                state <= ST_DONE;
                            end
                        end
                    end
                end

                // =============================================================
                // 64-Byte (4-SubBank Parallel) Elementwise FSM
                // =============================================================
                ST_EW_RD_A: state <= ST_EW_RD_B;
                ST_EW_RD_B: state <= ST_EW_WAIT;
                ST_EW_WAIT: state <= ST_EW_WAIT2;

                ST_EW_CAP_A: begin
                    automatic logic [511:0] va = {act_rd.data[3], act_rd.data[2], act_rd.data[1], act_rd.data[0]};
                    ew_vec_a <= va;
                    if (!binary_ew) begin
                        // Capture URAM data without an arithmetic mux;
                        // unary ReLU uses the existing registered RELU stage.
                        ew_wr_buf <= va;
                        state <= (r_mode == MODE_RELU) ? ST_EW_RELU :
                                 (r_lut_en ? ST_EW_LUT_REQ : ST_EW_WR);
                    end else begin
                        state <= ST_EW_CAP_B;
                    end
                end

                ST_EW_CAP_B: begin
                    for (int sb = 0; sb < 4; sb++) begin
                        ew_vec_b[sb*128 +: 128] <= r_bcast_sb[sb] ? act_rd.data[0] : act_rd.data[sb];
                    end
                    state <= ST_EW_EXEC;
                end

                ST_EW_EXEC: begin
                    if (r_mode == MODE_EW_MUL) begin
                        for (int i = 0; i < 64; i++)
                            products[i] <= signed'(ew_vec_a[i*8 +: 8]) * signed'(ew_vec_b[i*8 +: 8]);
                        state <= ST_MUL_ADD;
                    end else begin
                        for (int g = 0; g < 4; g++) begin
                            for (int l = 0; l < 16; l++) begin
                                automatic int i = g * 16 + l;
                                automatic logic signed [7:0] a = signed'(ew_vec_a[i*8 +: 8]);
                                automatic logic signed [7:0] b = signed'(ew_vec_b[i*8 +: 8]);
                                automatic logic signed [7:0] r;
                                case (r_mode_g[g])
                                    MODE_EW_ADD: r = sat_add_i8(a, b);
                                    MODE_EW_SUB: r = sat_sub_i8(a, b);
                                    MODE_EW_MIN: r = (a < b) ? a : b;
                                    MODE_EW_MAX: r = (a > b) ? a : b;
                                    default:     r = a;
                                endcase
                                ew_wr_buf[i*8 +: 8] <= r;
                            end
                        end
                        state <= r_relu_en ? ST_EW_RELU : (r_lut_en ? ST_EW_LUT_REQ : ST_EW_WR);
                    end
                end

                ST_MUL_ADD: begin
                    for (int g = 0; g < 8; g++) begin
                        for (int l = 0; l < 8; l++) begin
                            automatic int i = g * 8 + l;
                            prod_rnd[i] <= 17'(products[i]) + mul_round_g[g];
                        end
                    end
                    state <= ST_MUL_SHIFT;
                end

                // =============================================================
                // [TIMING-CRITICAL @ 300 MHz] Split Shift & Saturate Pipeline
                // -------------------------------------------------------------
                /**
                 * @brief  Separate 64-lane arithmetic right shift (`ST_MUL_SHIFT`)
                 *         from INT8 saturation (`ST_MUL_SAT`) across a register
                 *         boundary, using bit-slice overflow checks instead of
                 *         17-bit signed comparators.
                 * @warning Re-merging shift + saturate into one state produces
                 *          an 8-level LUT chain across all 64 lanes (~3.6 ns)
                 *          that fails 280-300 MHz.
                 */
                // =============================================================
                ST_MUL_SHIFT: begin
                    for (int g = 0; g < 8; g++) begin
                        for (int l = 0; l < 8; l++) begin
                            automatic int i = g * 8 + l;
                            prod_rnd[i] <= prod_rnd[i] >>> r_kw_g[g];
                        end
                    end
                    state <= ST_MUL_SAT;
                end

                ST_MUL_SAT: begin
                    for (int i = 0; i < 64; i++) begin
                        automatic logic signed [16:0] v = prod_rnd[i];
                        automatic logic signed [7:0]  q;
                        if (!v[16] && |v[15:7])       q = 8'sd127;
                        else if (v[16] && !(&v[15:7])) q = -8'sd128;
                        else                           q = v[7:0];
                        ew_wr_buf[i*8 +: 8] <= q;
                    end
                    state <= r_relu_en ? ST_EW_RELU : (r_lut_en ? ST_EW_LUT_REQ : ST_EW_WR);
                end

                ST_EW_RELU: begin
                    for (int i = 0; i < 64; i++) begin
                        if (ew_wr_buf[i*8 + 7])
                            ew_wr_buf[i*8 +: 8] <= 8'd0;
                    end
                    state <= r_lut_en ? ST_EW_LUT_REQ : ST_EW_WR;
                end

                ST_EW_LUT_REQ:  state <= ST_EW_LUT_WAIT;
                ST_EW_LUT_WAIT: state <= ST_EW_LUT_CAP;

                ST_EW_LUT_CAP: begin
                    ew_wr_buf <= ext_lut.values;
                    state     <= ST_EW_WR;
                end

                ST_EW_WR: begin
                    if (ew_idx + 16'd1 < r_num_words) begin
                        ew_idx <= ew_idx + 16'd1;
                        ew_src0_addr <= ew_src0_addr + SB_AW'(1);
                        ew_dst_addr  <= ew_dst_addr + SB_AW'(1);
                        if (r_bcast && c_blk + 8'd1 == r_c_blks)
                            ew_src1_addr <= r_src1_sbase;
                        else
                            ew_src1_addr <= ew_src1_addr + SB_AW'(1);
                        c_blk  <= (c_blk + 8'd1 == r_c_blks) ? 8'd0 : (c_blk + 8'd1);
                        state  <= ST_EW_RD_A;
                    end else begin
                        state <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    busy_r <= 1'b0;
                    state  <= ST_IDLE;
                end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
