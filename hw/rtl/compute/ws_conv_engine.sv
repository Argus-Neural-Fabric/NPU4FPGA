// =============================================================================
// ws_conv_engine.sv - DPU-Class 3D Parallel (PP=4, ICP=16, OCP=16)
//                        WP486 Dual-MAC NHWC16 Conv2D / GEMM Engine
//
// Compute pipeline:
//   - ws_systolic_pp4_16x16 (512 DSP48E2 = 1,024 MACs/cyc, dual-seg 8-stage)
//   - act_4pix_fetcher (stride=1 1-cyc, stride=2 1-cyc TDP on read-only Bank,
//          plus automatic 2-cyc Port-A fallback when src0_bank == dst_bank)
//   - ws_epilogue_64lane (32xRAMB36 Acc BRAM w/ DOA_REG=1, 64-lane 33x9
//          bit-exact Requant, fused 64-lane ACT_LUT, direct 4-SubBank WB)
// =============================================================================
`default_nettype none

module ws_conv_engine
    import anf_rtl_types_pkg::*;
#(
    parameter int SB_AW          = 13,   // 8192 x 128b per SubBank -> 512 KiB/ACT Bank
    parameter int WGT_AW         = 14,   // 16384 x 256b = 512 KiB WGT_URAM
    parameter int MAX_M_TILE_GRP = 512   // 512 groups x 4 pixels = 2,048 pixels/Tile
)(
    input  wire                  clk,
    input  wire                  rst_n,

    // Command interface
    input  wire                  cmd_valid,
    input  anf_conv_cmd_t        cmd,

    // 4-SubBank ACT_URAM Port A Read (primary) + Port B Secondary Read (TDP stride=2)
    anf_act_rd_if.master         act_rd0,
    anf_act_rd_if.master         act_rd1,

    // WGT_URAM Port A Read (256-bit, 2-cycle latency)
    anf_wgt_rd_if.master         wgt_rd,

    // 4-SubBank ACT_URAM Port B Write (4 x 128-bit with per-pixel mask)
    anf_act_wr_if.master         act_wr,

    // Shared 64-lane ACT_LUT table load & Vec engine lookup share
    input  wire [2:0]            lut_page,
    input  wire                  lut_load_start,
    input  wire [WGT_AW-1:0]     lut_load_base,
    output wire                  lut_wgt_rd_en,
    output wire [WGT_AW-1:0]     lut_wgt_rd_addr,
    output wire                  lut_load_done,
    anf_ext_lut_if.slave         ext_lut,

    // Status & illegal weight (-128) error
    output logic                 busy,
    output logic                 done,
    output logic                 w_illegal_err
);
    localparam int COLS  = 16;
    localparam int IDX_W = $clog2(MAX_M_TILE_GRP);       // 9
    localparam int CNT_W = $clog2(MAX_M_TILE_GRP * 2 + 1); // 11 (supports 2*512=1024 in s2 fallback)

    typedef enum logic [4:0] {
        ST_IDLE         = 5'd0,
        ST_SETUP        = 5'd1,
        ST_GEOMETRY     = 5'd2,
        ST_OC_BIAS_RD   = 5'd3,
        ST_OC_BIAS_W1   = 5'd4,
        ST_OC_BIAS_W2   = 5'd5,
        ST_OC_BIAS_CAP  = 5'd6,
        ST_TILE_INIT    = 5'd7,
        ST_TILE_OFFSETS = 5'd8,
        ST_TILE_BASE    = 5'd9,
        ST_TILE_COMMIT  = 5'd10,
        ST_PRE_W0       = 5'd11,
        ST_PRE_W1       = 5'd12,
        ST_RUN          = 5'd13,
        ST_DRAIN        = 5'd14,
        ST_TILE_NEXT    = 5'd15,
        ST_DONE         = 5'd16
    } state_t;

    state_t state;

    // Registered command parameters
    logic                r_src0_bank, r_dst_bank, r_dp_rd_avail;
    logic [SB_AW-1:0]    r_src0_sbase, r_dst_sbase;
    logic [WGT_AW-1:0]   r_wgt_wbase, r_bias_wbase;
    logic [7:0]          r_cin_blks, r_cout_blks, r_dst_c_blks;
    logic [15:0]         r_in_h, r_in_w, r_out_h, r_out_w;
    logic [13:0]         r_in_wq, r_out_wq;
    logic [7:0]          r_kh, r_kw, r_sh, r_sw, r_pad_top, r_pad_left;
    logic                r_bias_en, r_relu_en, r_lut_en, r_per_ch;
    logic [7:0]          r_scale, r_shift;
    logic                r_sw_is2, r_s2_fallback;

    // Per-column quantization parameters (16 output channels)
    logic [1:0]          param_word;
    logic signed [31:0]  ch_bias  [0:COLS-1];
    logic [7:0]          ch_scale [0:COLS-1];
    logic signed [7:0]   r_bias   [0:COLS-1];

    // Precomputed strides & geometry
    logic [15:0]         kernel_area;
    logic [15:0]         r_in_row_sb;     // in_wq * cin_blks
    logic [15:0]         r_in_sh_sb;      // sh * in_wq * cin_blks
    logic [SB_AW-1:0]    r_in_step_g0;    // sw_is2 ? (2 * cin_blks) : cin_blks
    logic [15:0]         r_dst_row_sb;    // out_wq * dst_c_blks
    (* use_dsp = "no" *) logic [15:0] r_k_blks; // cin_blks * kh * kw
    logic [15:0]         r_tile_max_h;
    logic [15:0]         r_wgt_oc_stride; // k_blks * 8 (8 x 256b words per K-block)
    logic [WGT_AW-1:0]   bias_rd_ptr;

    // Tile setup pipeline registers
    logic [16:0]         tile_y;
    logic signed [16:0]  tile_ih, tile_iw;
    logic [SB_AW-1:0]    tile_row, tile_col, tile_src, tile_dst, tile_offset;
    logic [15:0]         tile_grp_cnt;

    // Outer loop state
    logic [7:0]          oc_blk;
    logic [15:0]         oh_start, h_tile;
    logic [IDX_W:0]      m_tile_grp;      // 1 .. 512 pixel groups
    logic [CNT_W-1:0]    eff_m_cyc;       // m_tile_grp (or 2*m_tile_grp in s2 fallback)
    logic [CNT_W-1:0]    k_stride_cyc;    // max(eff_m_cyc, 16)
    logic [WGT_AW-1:0]   oc_wgt_base;

    // Weight streaming counters (2 cycles ahead of activation issue)
    logic [15:0]         w_k_idx;
    logic [CNT_W-1:0]    w_cyc;
    logic [WGT_AW-1:0]   wgt_ptr;

    // 3-cycle WGT_URAM latency pipe (1-cyc output reg + 2-cyc URAM) -> drives ws_systolic_pp4_16x16
    logic                wd1_en,   wd2_en,   wd3_en;
    logic [2:0]          wd1_pair, wd2_pair, wd3_pair;
    logic                wd1_bank, wd2_bank, wd3_bank;
    logic                has_more_tiles, has_more_oc;

    // Next K-block precomputation registers (zero comb multiply on critical path)
    logic [7:0]          nxt_ic, nxt_ky, nxt_kx;
    logic signed [16:0]  next_ih, next_iw;
    logic [SB_AW-1:0]    next_row, next_col, next_base, next_pix;

    // Activation streaming counters
    logic [15:0]         a_k_idx;
    logic [CNT_W-1:0]    a_cyc;
    logic                a_s2_phase;
    logic [IDX_W-1:0]    a_pidx;
    logic [7:0]          a_ic, a_ky, a_kx;
    logic [15:0]         a_oh;
    logic [13:0]         a_ow_grp;
    logic [15:0]         a_ow_pix;        // a_ow_grp * 4
    logic signed [16:0]  a_ih, a_iw;
    logic [SB_AW-1:0]    a_row_g0_base;
    logic [SB_AW-1:0]    a_pix_g0;
    logic [SB_AW-1:0]    a_dst_row_base;
    logic [SB_AW-1:0]    a_dst_addr;

    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Registered Engine Busy (`busy_r`)
    // -------------------------------------------------------------------------
    /**
     * @brief  Drive top-level URAM arbitration mux select directly from a
     *         dedicated `dont_touch` flip-flop instead of `(state != ST_IDLE)`.
     * @warning Removing `busy_r` or `dont_touch` adds FSM decode LUTs in front
     *          of the high-fanout ACT URAM Port A/B muxes.
     */
    // =========================================================================
    logic [IDX_W:0]      wb_cnt;
    (* dont_touch = "yes" *) logic busy_r;

    assign busy = busy_r;
    assign done = (state == ST_DONE);

    function automatic logic signed [16:0] calc_iw0(input logic [7:0] kx, input logic [7:0] pl);
        return $signed({9'd0, kx}) - $signed({9'd0, pl});
    endfunction

    // Compute 4-pixel valid mask for current output group a_ow_pix .. a_ow_pix+3
    logic [3:0] a_pix_valid;
    always_comb begin
        for (int p = 0; p < 4; p++)
            a_pix_valid[p] = (a_ow_pix + 16'(p)) < r_out_w;
    end

    wire act_issue_now = (state == ST_RUN) && (a_cyc < eff_m_cyc);
    wire act_y_inb     = (a_ih >= 17'sd0) && (a_ih < $signed({1'b0, r_in_h}));

    wire wgt_issue_now = ((state == ST_PRE_W0) || (state == ST_PRE_W1) || (state == ST_RUN)) &&
                         (w_k_idx < r_k_blks) && (w_cyc < CNT_W'(8));

    // =========================================================================
    // 4-Pixel NHWC16 SubBank Fetcher (3-cycle total latency to out_pix)
    // =========================================================================
    logic             fetch_out_valid;
    logic [127:0]     fetch_out_pix [0:3];
    logic [3:0]       fetch_rd0_en, fetch_rd1_en;
    logic [SB_AW-1:0] fetch_rd0_addr [0:3], fetch_rd1_addr [0:3];
    logic [127:0]     fetch_rd0_data [0:3], fetch_rd1_data [0:3];

    always_comb begin
        act_rd0.bank = r_src0_bank;
        act_rd1.bank = r_src0_bank;
        act_rd0.en   = fetch_rd0_en;
        act_rd1.en   = fetch_rd1_en;
        for (int sb = 0; sb < 4; sb++) begin
            act_rd0.addr[sb]   = fetch_rd0_addr[sb];
            act_rd1.addr[sb]   = fetch_rd1_addr[sb];
            fetch_rd0_data[sb] = act_rd0.data[sb];
            fetch_rd1_data[sb] = act_rd1.data[sb];
        end
    end

    act_4pix_fetcher #(.SB_AW(SB_AW)) u_fetcher (
        .clk         (clk),
        .rst_n       (rst_n),
        .issue_en    (act_issue_now),
        .sw_is2      (r_sw_is2),
        .dp_rd_avail (r_dp_rd_avail),
        .s2_phase    (a_s2_phase),
        .y_inb       (act_y_inb),
        .x0          (a_iw),
        .in_w        (r_in_w),
        .addr_g0     (a_pix_g0),
        .cb          (r_cin_blks),
        .rd0_en      (fetch_rd0_en),
        .rd0_addr    (fetch_rd0_addr),
        .rd0_data    (fetch_rd0_data),
        .rd1_en      (fetch_rd1_en),
        .rd1_addr    (fetch_rd1_addr),
        .rd1_data    (fetch_rd1_data),
        .out_valid   (fetch_out_valid),
        .out_pix     (fetch_out_pix)
    );

    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] 5-Cycle Activation Metadata Pipe (`ad1..ad5`)
    // -------------------------------------------------------------------------
    /**
     * @brief  Matches the 5-cycle total `act_4pix_fetcher` latency (`1 req reg`
     *         + `2 URAM OREG` + `1 top bank demux reg` + `1 fetcher out_pix`).
     * @warning MUST stay synchronized with `act_4pix_fetcher.d0..d3`,
     *          `anf_npu_top.comp_act_dout_r`, and `ST_PRE_W0` weight pre-issue.
     *          Also note `ch_bias`/`ch_scale`/`r_bias` intentionally omit async
     *          reset (always overwritten during `ST_LOAD_PARAM`) to reduce
     *          `rst_conv_n` fanout.
     */
    // =========================================================================
    logic             ad1_emit,  ad2_emit,  ad3_emit,  ad4_emit,  ad5_emit;
    logic             ad1_bank,  ad2_bank,  ad3_bank,  ad4_bank,  ad5_bank;
    logic             ad1_first, ad2_first, ad3_first, ad4_first, ad5_first;
    logic             ad1_last,  ad2_last,  ad3_last,  ad4_last,  ad5_last;
    logic [3:0]       ad1_pv,    ad2_pv,    ad3_pv,    ad4_pv,    ad5_pv;
    logic [SB_AW-1:0] ad1_waddr, ad2_waddr, ad3_waddr, ad4_waddr, ad5_waddr;
    logic [IDX_W-1:0] ad1_pidx,  ad2_pidx,  ad3_pidx,  ad4_pidx,  ad5_pidx;

    // =========================================================================
    // Quad-Pixel 16x16 WP486 Systolic Array (512 DSP48E2, 1,024 MACs/cyc)
    // =========================================================================
    logic               sa_ill_pulse, sa_ill_sticky;
    logic signed [31:0] sa_p0 [0:COLS-1];
    logic signed [31:0] sa_p1 [0:COLS-1];
    logic signed [31:0] sa_p2 [0:COLS-1];
    logic signed [31:0] sa_p3 [0:COLS-1];

    wire [127:0] sa_act0 = ad5_emit ? fetch_out_pix[0] : 128'd0;
    wire [127:0] sa_act1 = ad5_emit ? fetch_out_pix[1] : 128'd0;
    wire [127:0] sa_act2 = ad5_emit ? fetch_out_pix[2] : 128'd0;
    wire [127:0] sa_act3 = ad5_emit ? fetch_out_pix[3] : 128'd0;

    ws_systolic_pp4_16x16 u_systolic (
        .clk              (clk),
        .rst_n            (rst_n),
        .err_clr          (cmd_valid),
        .w_we             (wd3_en),
        .w_pair           (wd3_pair),
        .w_wr_bank        (wd3_bank),
        .w_wr_data        (wgt_rd.data),
        .act0_vec_in      (sa_act0),
        .act1_vec_in      (sa_act1),
        .act2_vec_in      (sa_act2),
        .act3_vec_in      (sa_act3),
        .act_bank_in      (ad5_bank),
        .w_illegal_pulse  (sa_ill_pulse),
        .w_illegal_sticky (sa_ill_sticky),
        .p0_out           (sa_p0),
        .p1_out           (sa_p1),
        .p2_out           (sa_p2),
        .p3_out           (sa_p3)
    );
    assign w_illegal_err = sa_ill_sticky;

    // =========================================================================
    // 12-Cycle Tag SRL (aligns pre2_tag_col0 exactly 2 cyc before sa_p*[0]@+14)
    // =========================================================================
    localparam int TAG_W   = 3 + 4 + SB_AW + IDX_W;
    localparam int TAG_DLY = 12;

    wire [TAG_W-1:0] tag_in = {
        ad5_emit, ad5_first, ad5_last,
        ad5_pv, ad5_waddr, ad5_pidx
    };
    logic [TAG_W-1:0] tag_sr [0:TAG_DLY-1];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            for (int s = 0; s < TAG_DLY; s++)
                tag_sr[s] <= '0;
        end else begin
            tag_sr[0] <= tag_in;
            for (int s = 1; s < TAG_DLY; s++)
                tag_sr[s] <= tag_sr[s-1];
        end
    end

    wire [TAG_W-1:0] tag_out = tag_sr[TAG_DLY-1];

    // =========================================================================
    // 64-Lane Accumulator BRAM + Bit-Exact Requant + 64-Lane ACT_LUT + WB
    // =========================================================================
    logic             wb_valid;
    logic [3:0]       wb_pix_valid;
    logic [SB_AW-1:0] wb_addr;
    logic [127:0]     wb_data [0:3];
    wire [17:0]       ep_ctrl = {r_shift[5:0], r_scale, r_per_ch, r_bias_en, r_relu_en, r_lut_en};

    ws_epilogue_64lane #(
        .COLS           (COLS),
        .MAX_M_TILE_GRP (MAX_M_TILE_GRP),
        .SB_AW          (SB_AW),
        .WGT_AW         (WGT_AW)
    ) u_epilogue (
        .clk                (clk),
        .rst_n              (rst_n),
        .ch_bias            (ch_bias),
        .ch_scale           (ch_scale),
        .r_bias             (r_bias),
        .ctrl_in            (ep_ctrl),
        .pre_valid_col0     (tag_out[TAG_W-1]),
        .pre_first_col0     (tag_out[TAG_W-2]),
        .pre_last_col0      (tag_out[TAG_W-3]),
        .pre_pix_valid_col0 (tag_out[IDX_W+SB_AW +: 4]),
        .pre_wr_addr_col0   (tag_out[IDX_W +: SB_AW]),
        .pre_pidx_col0      (tag_out[IDX_W-1:0]),
        .sa_p0              (sa_p0),
        .sa_p1              (sa_p1),
        .sa_p2              (sa_p2),
        .sa_p3              (sa_p3),
        .lut_page(lut_page),
        .lut_load_start     (lut_load_start),
        .lut_load_base      (lut_load_base),
        .lut_wgt_rd_en      (lut_wgt_rd_en),
        .lut_wgt_rd_addr    (lut_wgt_rd_addr),
        .lut_wgt_rd_data    (wgt_rd.data),
        .lut_load_done      (lut_load_done),
        .ext_lut_en         (ext_lut.en),
        .ext_lut_indices    (ext_lut.indices),
        .ext_lut_values     (ext_lut.values),
        .wb_valid           (wb_valid),
        .wb_ready           (1'b1),
        .wb_pix_valid       (wb_pix_valid),
        .wb_addr            (wb_addr),
        .wb_data            (wb_data),
        .skid_level         (),
        .skid_overflow      ()
    );

    // Direct 4-SubBank ACT_URAM Port B Writeback (masked by wb_pix_valid[sb])
    wire wb_fire = ((state == ST_RUN) || (state == ST_DRAIN)) && wb_valid;
    always_comb begin
        act_wr.bank = r_dst_bank;
        for (int sb = 0; sb < 4; sb++) begin
            act_wr.en[sb]    = wb_fire && wb_pix_valid[sb];
            act_wr.wstrb[sb] = 16'hFFFF;
            act_wr.addr[sb]  = wb_addr;
            act_wr.data[sb]  = wb_data[sb];
        end
    end

    // Combinational next-cycle WGT_URAM Port A drive (registered below -> 0 LUTs to URAM EN_A/ADDR_A!)
    logic              wgt_rd_en_r;
    logic [WGT_AW-1:0] wgt_rd_waddr_r;
    assign wgt_rd.en    = wgt_rd_en_r;
    assign wgt_rd.waddr = wgt_rd_waddr_r;

    logic              n_wgt_rd_en;
    logic [WGT_AW-1:0] n_wgt_rd_waddr;
    always_comb begin
        n_wgt_rd_en    = 1'b0;
        n_wgt_rd_waddr = wgt_ptr;
        if (state == ST_OC_BIAS_RD) begin
            n_wgt_rd_en    = 1'b1;
            n_wgt_rd_waddr = bias_rd_ptr;
        end else if (wgt_issue_now) begin
            n_wgt_rd_en    = 1'b1;
            n_wgt_rd_waddr = wgt_ptr;
        end
    end

    // =========================================================================
    // Main Sequential Control FSM
    // =========================================================================
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= ST_IDLE;
            busy_r          <= 1'b0;
            r_src0_bank     <= 1'b0;
            r_dst_bank      <= 1'b0;
            r_dp_rd_avail   <= 1'b0;
            r_src0_sbase    <= '0;
            r_wgt_wbase     <= '0;
            r_dst_sbase     <= '0;
            r_bias_wbase    <= '0;
            r_cin_blks      <= 8'd1;
            r_cout_blks     <= 8'd1;
            r_dst_c_blks    <= 8'd1;
            r_in_h          <= '0;
            r_in_w          <= '0;
            r_out_h         <= '0;
            r_out_w         <= '0;
            r_in_wq         <= '0;
            r_out_wq        <= '0;
            r_kh            <= 8'd1;
            r_kw            <= 8'd1;
            r_sh            <= 8'd1;
            r_sw            <= 8'd1;
            r_pad_top       <= '0;
            r_pad_left      <= '0;
            r_bias_en       <= 1'b0;
            r_relu_en       <= 1'b0;
            r_lut_en        <= 1'b0;
            r_per_ch        <= 1'b0;
            r_scale         <= 8'd1;
            r_shift         <= 8'd0;
            r_sw_is2        <= 1'b0;
            r_s2_fallback   <= 1'b0;
            param_word      <= '0;
            kernel_area     <= '0;
            r_in_row_sb     <= '0;
            r_in_sh_sb      <= '0;
            r_in_step_g0    <= '0;
            r_dst_row_sb    <= '0;
            r_k_blks        <= '0;
            r_tile_max_h    <= 16'd1;
            r_wgt_oc_stride <= '0;
            bias_rd_ptr     <= '0;
            tile_y          <= '0;
            tile_ih         <= '0;
            tile_iw         <= '0;
            tile_row        <= '0;
            tile_col        <= '0;
            tile_src        <= '0;
            tile_dst        <= '0;
            tile_offset     <= '0;
            tile_grp_cnt    <= '0;
            oc_blk          <= '0;
            oh_start        <= '0;
            h_tile          <= 16'd1;
            m_tile_grp      <= '0;
            eff_m_cyc       <= '0;
            k_stride_cyc    <= CNT_W'(16);
            oc_wgt_base     <= '0;
            w_k_idx         <= '0;
            w_cyc           <= '0;
            wgt_ptr         <= '0;
            wgt_rd_en_r     <= 1'b0;
            wgt_rd_waddr_r  <= '0;
            wd1_en          <= 1'b0; wd2_en   <= 1'b0; wd3_en   <= 1'b0;
            wd1_pair        <= '0;   wd2_pair <= '0;   wd3_pair <= '0;
            wd1_bank        <= 1'b0; wd2_bank <= 1'b0; wd3_bank <= 1'b0;
            has_more_tiles  <= 1'b0;
            has_more_oc     <= 1'b0;
            nxt_ic          <= '0; nxt_ky <= '0; nxt_kx <= '0;
            next_ih         <= '0; next_iw <= '0;
            next_row        <= '0; next_col <= '0; next_base <= '0; next_pix <= '0;
            a_k_idx         <= '0;
            a_cyc           <= '0;
            a_s2_phase      <= 1'b0;
            a_pidx          <= '0;
            a_ic            <= '0; a_ky <= '0; a_kx <= '0;
            a_oh            <= '0; a_ow_grp <= '0; a_ow_pix <= '0;
            a_ih            <= '0; a_iw <= '0;
            a_row_g0_base   <= '0; a_pix_g0 <= '0;
            a_dst_row_base  <= '0; a_dst_addr <= '0;
            ad1_emit        <= 1'b0; ad2_emit  <= 1'b0; ad3_emit  <= 1'b0; ad4_emit  <= 1'b0; ad5_emit  <= 1'b0;
            ad1_bank        <= 1'b0; ad2_bank  <= 1'b0; ad3_bank  <= 1'b0; ad4_bank  <= 1'b0; ad5_bank  <= 1'b0;
            ad1_first       <= 1'b0; ad2_first <= 1'b0; ad3_first <= 1'b0; ad4_first <= 1'b0; ad5_first <= 1'b0;
            ad1_last        <= 1'b0; ad2_last  <= 1'b0; ad3_last  <= 1'b0; ad4_last  <= 1'b0; ad5_last  <= 1'b0;
            ad1_pv          <= '0;   ad2_pv    <= '0;   ad3_pv    <= '0;   ad4_pv    <= '0;   ad5_pv    <= '0;
            ad1_waddr       <= '0;   ad2_waddr <= '0;   ad3_waddr <= '0;   ad4_waddr <= '0;   ad5_waddr <= '0;
            ad1_pidx        <= '0;   ad2_pidx  <= '0;   ad3_pidx  <= '0;   ad4_pidx  <= '0;   ad5_pidx  <= '0;
            wb_cnt          <= '0;
        end else begin
            // Registered WGT_URAM Port A request + 3-cycle WGT & 4-cycle ACT latency pipes
            wgt_rd_en_r    <= n_wgt_rd_en;
            wgt_rd_waddr_r <= n_wgt_rd_waddr;
            wd1_en   <= wgt_issue_now;
            wd1_pair <= w_cyc[2:0];
            wd1_bank <= w_k_idx[0];
            wd2_en   <= wd1_en;   wd3_en   <= wd2_en;
            wd2_pair <= wd1_pair; wd3_pair <= wd2_pair;
            wd2_bank <= wd1_bank; wd3_bank <= wd2_bank;

            ad1_emit  <= act_issue_now && (!r_s2_fallback || a_s2_phase);
            ad1_bank  <= a_k_idx[0];
            ad1_first <= (a_k_idx == 16'd0);
            ad1_last  <= (a_k_idx + 16'd1 == r_k_blks);
            ad1_pv    <= a_pix_valid;
            ad1_waddr <= a_dst_addr;
            ad1_pidx  <= a_pidx;

            ad2_emit  <= ad1_emit;  ad3_emit  <= ad2_emit;  ad4_emit  <= ad3_emit;  ad5_emit  <= ad4_emit;
            ad2_bank  <= ad1_bank;  ad3_bank  <= ad2_bank;  ad4_bank  <= ad3_bank;  ad5_bank  <= ad4_bank;
            ad2_first <= ad1_first; ad3_first <= ad2_first; ad4_first <= ad3_first; ad5_first <= ad4_first;
            ad2_last  <= ad1_last;  ad3_last  <= ad2_last;  ad4_last  <= ad3_last;  ad5_last  <= ad4_last;
            ad2_pv    <= ad1_pv;    ad3_pv    <= ad2_pv;    ad4_pv    <= ad3_pv;    ad5_pv    <= ad4_pv;
            ad2_waddr <= ad1_waddr; ad3_waddr <= ad2_waddr; ad4_waddr <= ad3_waddr; ad5_waddr <= ad4_waddr;
            ad2_pidx  <= ad1_pidx;  ad3_pidx  <= ad2_pidx;  ad4_pidx  <= ad3_pidx;  ad5_pidx  <= ad4_pidx;

            if (wb_fire)
                wb_cnt <= wb_cnt + (IDX_W+1)'(1);

            case (state)
                ST_IDLE: begin
                    if (cmd_valid) begin
                        automatic logic [15:0] in_wq_t  = (cmd.in_w  + 16'd3) >> 2;
                        automatic logic [15:0] out_wq_t = (cmd.out_w + 16'd3) >> 2;
                        r_src0_bank   <= cmd.src0_bank;
                        r_dst_bank    <= cmd.dst_bank;
                        r_dp_rd_avail <= cmd.dp_rd_avail;
                        r_src0_sbase  <= cmd.src0_sbase;
                        r_wgt_wbase   <= cmd.wgt_wbase;
                        r_dst_sbase   <= cmd.dst_sbase;
                        r_bias_wbase  <= cmd.bias_wbase;
                        r_cin_blks    <= (cmd.cin_blks == 8'd0) ? 8'd1 : cmd.cin_blks;
                        r_cout_blks   <= (cmd.cout_blks == 8'd0) ? 8'd1 : cmd.cout_blks;
                        r_dst_c_blks  <= (cmd.dst_c_blks == 8'd0)
                                         ? ((cmd.cout_blks == 8'd0) ? 8'd1 : cmd.cout_blks)
                                         : cmd.dst_c_blks;
                        r_in_h        <= cmd.in_h;
                        r_in_w        <= cmd.in_w;
                        r_out_h       <= cmd.out_h;
                        r_out_w       <= cmd.out_w;
                        r_in_wq       <= in_wq_t[13:0];
                        r_out_wq      <= out_wq_t[13:0];
                        r_kh          <= cmd.kh;
                        r_kw          <= cmd.kw;
                        r_sh          <= cmd.sh;
                        r_sw          <= cmd.sw;
                        r_sw_is2      <= (cmd.sw == 8'd2);
                        r_s2_fallback <= (cmd.sw == 8'd2) && !cmd.dp_rd_avail;
                        r_pad_top     <= cmd.pad_top;
                        r_pad_left    <= cmd.pad_left;
                        r_bias_en     <= cmd.flags[1];
                        r_relu_en     <= cmd.flags[3];
                        r_lut_en      <= cmd.flags[4];
                        r_per_ch      <= cmd.flags[5] && cmd.flags[1] && cmd.flags[2];
                        param_word    <= 2'd0;
                        r_scale       <= cmd.flags[2] ? cmd.imm[7:0] : 8'd1;
                        r_shift       <= cmd.flags[2] ? cmd.imm[15:8] : 8'd0;
                        busy_r        <= 1'b1;
                        state         <= ST_SETUP;
                    end
                end

                ST_SETUP: begin
                    kernel_area  <= {8'd0, r_kh} * {8'd0, r_kw};
                    r_in_row_sb  <= {2'd0, r_in_wq}  * {8'd0, r_cin_blks};
                    r_dst_row_sb <= {2'd0, r_out_wq} * {8'd0, r_dst_c_blks};
                    r_in_step_g0 <= r_sw_is2 ? (SB_AW'(r_cin_blks) << 1) : SB_AW'(r_cin_blks);
                    state        <= ST_GEOMETRY;
                end

                ST_GEOMETRY: begin
                    (* use_dsp = "no" *) automatic logic [15:0] kblks = kernel_area * {8'd0, r_cin_blks};
                    automatic logic [15:0] max_h = 16'd1;
                    // Constant divisor buckets on out_wq (<= 512) -> h_tile * out_wq <= MAX_M_TILE_GRP
                    if (r_out_wq <= 14'd512) max_h = 16'(MAX_M_TILE_GRP / 512);
                    if (r_out_wq <= 14'd256) max_h = 16'(MAX_M_TILE_GRP / 256);
                    if (r_out_wq <= 14'd170) max_h = 16'(MAX_M_TILE_GRP / 170);
                    if (r_out_wq <= 14'd128) max_h = 16'(MAX_M_TILE_GRP / 128);
                    if (r_out_wq <= 14'd108) max_h = 16'(MAX_M_TILE_GRP / 108);
                    if (r_out_wq <= 14'd85)  max_h = 16'(MAX_M_TILE_GRP / 85);
                    if (r_out_wq <= 14'd64)  max_h = 16'(MAX_M_TILE_GRP / 64);
                    if (r_out_wq <= 14'd54)  max_h = 16'(MAX_M_TILE_GRP / 54);
                    if (r_out_wq <= 14'd42)  max_h = 16'(MAX_M_TILE_GRP / 42);
                    if (r_out_wq <= 14'd32)  max_h = 16'(MAX_M_TILE_GRP / 32);
                    if (r_out_wq <= 14'd28)  max_h = 16'(MAX_M_TILE_GRP / 28);
                    if (r_out_wq <= 14'd27)  max_h = 16'(MAX_M_TILE_GRP / 27);
                    if (r_out_wq <= 14'd20)  max_h = 16'(MAX_M_TILE_GRP / 20);
                    if (r_out_wq <= 14'd16)  max_h = 16'(MAX_M_TILE_GRP / 16);
                    if (r_out_wq <= 14'd14)  max_h = 16'(MAX_M_TILE_GRP / 14);
                    if (r_out_wq <= 14'd10)  max_h = 16'(MAX_M_TILE_GRP / 10);
                    if (r_out_wq <= 14'd8)   max_h = 16'(MAX_M_TILE_GRP / 8);
                    if (r_out_wq <= 14'd7)   max_h = 16'(MAX_M_TILE_GRP / 7);
                    if (r_out_wq <= 14'd4)   max_h = 16'(MAX_M_TILE_GRP / 4);
                    if (r_out_wq <= 14'd2)   max_h = 16'(MAX_M_TILE_GRP / 2);
                    if (r_out_wq <= 14'd1)   max_h = 16'(MAX_M_TILE_GRP / 1);

                    r_in_sh_sb      <= r_in_row_sb * {8'd0, r_sh};
                    r_k_blks        <= kblks;
                    r_tile_max_h    <= max_h;
                    r_wgt_oc_stride <= kblks << 3; // 8 x 256-bit words per K-block!
                    bias_rd_ptr     <= r_bias_wbase;
                    oc_blk          <= 8'd0;
                    oc_wgt_base     <= r_wgt_wbase;
                    oh_start        <= 16'd0;

                    if (r_out_h == 16'd0 || r_out_w == 16'd0 || kernel_area == 16'd0)
                        state <= ST_DONE;
                    else if (r_bias_en)
                        state <= ST_OC_BIAS_RD;
                    else
                        state <= ST_TILE_INIT;
                end

                // -------------------------------------------------------------
                // Load 16-ch Per-Channel Bias (2 words) + Scale (1 word) = 3 words
                // (or 1 word INT8 bias)
                // -------------------------------------------------------------
                ST_OC_BIAS_RD: begin
                    bias_rd_ptr <= bias_rd_ptr + WGT_AW'(1);
                    state       <= ST_OC_BIAS_W1;
                end

                ST_OC_BIAS_W1: state <= ST_OC_BIAS_W2;
                ST_OC_BIAS_W2: state <= ST_OC_BIAS_CAP;

                ST_OC_BIAS_CAP: begin
                    if (r_per_ch && param_word < 2'd2) begin
                        for (int i = 0; i < 8; i++)
                            ch_bias[{param_word[0], i[2:0]}] <= wgt_rd.data[i*32 +: 32];
                        param_word <= param_word + 2'd1;
                        state      <= ST_OC_BIAS_RD;
                    end else begin
                        for (int i = 0; i < COLS; i++) begin
                            r_bias[i]   <= signed'(wgt_rd.data[i*8 +: 8]);
                            ch_scale[i] <= wgt_rd.data[i*8 +: 8];
                        end
                        param_word <= 2'd0;
                        state      <= ST_TILE_INIT;
                    end
                end

                // -------------------------------------------------------------
                // Spatial Strip Tile Setup (4 pipelined cycles -> 300+ MHz)
                // -------------------------------------------------------------
                ST_TILE_INIT: begin
                    automatic logic [15:0] rem_h = r_out_h - oh_start;
                    automatic logic [15:0] ht    = (rem_h > r_tile_max_h) ? r_tile_max_h : rem_h;
                    tile_y      <= {1'b0, oh_start} * {9'd0, r_sh};
                    tile_iw     <= calc_iw0(8'd0, r_pad_left);
                    tile_offset <= SB_AW'(oh_start * r_dst_row_sb);
                    h_tile      <= ht;
                    state       <= ST_TILE_OFFSETS;
                end

                ST_TILE_OFFSETS: begin
                    automatic logic signed [16:0] g0_t = tile_iw >>> 2;
                    tile_ih      <= $signed(tile_y) - $signed({9'd0, r_pad_top});
                    tile_col     <= SB_AW'(g0_t * $signed({9'd0, r_cin_blks}));
                    tile_grp_cnt <= h_tile * {2'd0, r_out_wq};
                    tile_dst     <= r_dst_sbase + tile_offset + SB_AW'(oc_blk);
                    state        <= ST_TILE_BASE;
                end

                ST_TILE_BASE: begin
                    tile_row <= SB_AW'(tile_ih * $signed({1'b0, r_in_row_sb}));
                    tile_src <= r_src0_sbase + tile_col;
                    state    <= ST_TILE_COMMIT;
                end

                ST_TILE_COMMIT: begin
                    automatic logic [CNT_W-1:0] em = r_s2_fallback
                        ? {tile_grp_cnt[IDX_W:0], 1'b0}
                        : {1'b0, tile_grp_cnt[IDX_W:0]};
                    m_tile_grp     <= tile_grp_cnt[IDX_W:0];
                    eff_m_cyc      <= em;
                    k_stride_cyc   <= (em < CNT_W'(16)) ? CNT_W'(16) : em;

                    w_k_idx        <= 16'd0;
                    w_cyc          <= '0;
                    wgt_ptr        <= oc_wgt_base;

                    a_k_idx        <= 16'd0;
                    a_cyc          <= '0;
                    a_s2_phase     <= 1'b0;
                    a_pidx         <= '0;
                    a_ic           <= 8'd0;
                    a_ky           <= 8'd0;
                    a_kx           <= 8'd0;
                    a_oh           <= 16'd0;
                    a_ow_grp       <= 14'd0;
                    a_ow_pix       <= 16'd0;
                    a_ih           <= tile_ih;
                    a_iw           <= tile_iw;
                    a_row_g0_base  <= tile_src + tile_row;
                    a_pix_g0       <= tile_src + tile_row;
                    a_dst_row_base <= tile_dst;
                    a_dst_addr     <= tile_dst;

                    wb_cnt         <= '0;
                    state          <= ST_PRE_W0;
                end

                // =============================================================
                // [TIMING-CRITICAL @ 300 MHz] 1-Cycle Weight Pre-Issue Alignment
                // -------------------------------------------------------------
                /**
                 * @brief  Align shadow-weight arrival with activation arrival
                 *         at the systolic array:
                 *         `WGT path (3-cyc WGT_URAM + 3-cyc PP4 load = 6 cyc)`
                 *         `== ACT path (5-cyc fetcher + 1-cyc ST_PRE_W0 = 6 cyc)`.
                 * @warning Do NOT restore the v1.0.0 2-cycle (`ST_PRE_W0 ->
                 *          ST_PRE_W1`) pre-issue unless the top-level ACT bank
                 *          demux register (`comp_act_dout_r`) is also removed.
                 */
                // =============================================================
                ST_PRE_W0: begin
                    wgt_ptr <= wgt_ptr + WGT_AW'(1);
                    w_cyc   <= CNT_W'(1);
                    state   <= ST_RUN;
                end

                ST_PRE_W1: state <= ST_RUN;

                // -------------------------------------------------------------
                // Continuous K-Block & 4-Pixel Spatial Streaming
                // -------------------------------------------------------------
                ST_RUN: begin
                    // 1. Advance Weight Issuer (8 cycles per K-block)
                    if (w_k_idx < r_k_blks) begin
                        if (w_cyc < CNT_W'(8))
                            wgt_ptr <= wgt_ptr + WGT_AW'(1);
                        if (w_cyc + CNT_W'(1) == k_stride_cyc) begin
                            w_cyc   <= '0;
                            w_k_idx <= w_k_idx + 16'd1;
                        end else begin
                            w_cyc   <= w_cyc + CNT_W'(1);
                        end
                    end

                    // 2. Multi-cycle Next K-Block Base Precomputation (cycles 0..3)
                    if (a_cyc == CNT_W'(0)) begin
                        if (a_ic + 8'd1 < r_cin_blks) begin
                            nxt_ic <= a_ic + 8'd1; nxt_kx <= a_kx; nxt_ky <= a_ky;
                        end else if (a_kx + 8'd1 < r_kw) begin
                            nxt_ic <= 8'd0; nxt_kx <= a_kx + 8'd1; nxt_ky <= a_ky;
                        end else begin
                            nxt_ic <= 8'd0; nxt_kx <= 8'd0; nxt_ky <= a_ky + 8'd1;
                        end
                    end
                    if (a_cyc == CNT_W'(1)) begin
                        next_ih <= tile_ih + $signed({9'd0, nxt_ky});
                        next_iw <= calc_iw0(nxt_kx, r_pad_left);
                    end
                    if (a_cyc == CNT_W'(2)) begin
                        automatic logic signed [16:0] ng0 = next_iw >>> 2;
                        next_row  <= SB_AW'(next_ih * $signed({1'b0, r_in_row_sb}));
                        next_col  <= SB_AW'(ng0 * $signed({9'd0, r_cin_blks})) + SB_AW'(nxt_ic);
                        next_base <= r_src0_sbase;
                    end
                    if (a_cyc == CNT_W'(3)) begin
                        next_pix <= next_base + next_row + next_col;
                    end

                    // 3. Advance Activation Issuer
                    if (a_cyc < eff_m_cyc) begin
                        if (r_s2_fallback && !a_s2_phase) begin
                            // Stay on same spatial group for Phase 1
                            a_s2_phase <= 1'b1;
                        end else begin
                            a_s2_phase <= 1'b0;
                            a_pidx     <= a_pidx + IDX_W'(1);
                            if (a_ow_grp + 14'd1 < r_out_wq) begin
                                a_ow_grp   <= a_ow_grp + 14'd1;
                                a_ow_pix   <= a_ow_pix + 16'd4;
                                a_iw       <= a_iw + (r_sw_is2 ? 17'sd8 : 17'sd4);
                                a_pix_g0   <= a_pix_g0 + r_in_step_g0;
                                a_dst_addr <= a_dst_addr + SB_AW'(r_dst_c_blks);
                            end else begin
                                a_ow_grp       <= 14'd0;
                                a_ow_pix       <= 16'd0;
                                a_oh           <= a_oh + 16'd1;
                                a_ih           <= a_ih + $signed({9'd0, r_sh});
                                a_iw           <= calc_iw0(a_kx, r_pad_left);
                                a_row_g0_base  <= a_row_g0_base + SB_AW'(r_in_sh_sb);
                                a_pix_g0       <= a_row_g0_base + SB_AW'(r_in_sh_sb);
                                a_dst_row_base <= a_dst_row_base + SB_AW'(r_dst_row_sb);
                                a_dst_addr     <= a_dst_row_base + SB_AW'(r_dst_row_sb);
                            end
                        end
                    end

                    // 4. End of K-Block or End of Tile (ensure all 8 weight pairs of final K-block issued!)
                    if ((a_k_idx + 16'd1 == r_k_blks) && (a_cyc + CNT_W'(1) >= eff_m_cyc) &&
                        ((w_k_idx >= r_k_blks) || ((w_k_idx + 16'd1 == r_k_blks) && (w_cyc >= CNT_W'(7))))) begin
                        state <= ST_DRAIN;
                    end else if (a_cyc + CNT_W'(1) == k_stride_cyc) begin
                        a_cyc          <= '0;
                        a_s2_phase     <= 1'b0;
                        a_pidx         <= '0;
                        a_k_idx        <= a_k_idx + 16'd1;
                        a_ic           <= nxt_ic;
                        a_kx           <= nxt_kx;
                        a_ky           <= nxt_ky;
                        a_oh           <= 16'd0;
                        a_ow_grp       <= 14'd0;
                        a_ow_pix       <= 16'd0;
                        a_ih           <= next_ih;
                        a_iw           <= next_iw;
                        a_row_g0_base  <= next_pix;
                        a_pix_g0       <= next_pix;
                        a_dst_row_base <= tile_dst;
                        a_dst_addr     <= tile_dst;
                    end else begin
                        a_cyc <= a_cyc + CNT_W'(1);
                    end
                end

                ST_DRAIN: begin
                    has_more_tiles <= (oh_start + h_tile < r_out_h);
                    has_more_oc    <= (oc_blk + 8'd1 < r_cout_blks);
                    if (wb_cnt >= m_tile_grp)
                        state <= ST_TILE_NEXT;
                end

                ST_TILE_NEXT: begin
                    if (has_more_tiles) begin
                        oh_start <= oh_start + h_tile;
                        state    <= ST_TILE_INIT;
                    end else if (has_more_oc) begin
                        oc_blk      <= oc_blk + 8'd1;
                        oc_wgt_base <= oc_wgt_base + WGT_AW'(r_wgt_oc_stride);
                        oh_start    <= 16'd0;
                        if (r_bias_en)
                            state <= ST_OC_BIAS_RD;
                        else
                            state <= ST_TILE_INIT;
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
