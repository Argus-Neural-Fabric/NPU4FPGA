// ACT and WGT transport. Only the compute data path uses this bridge.
//       addr[20:19] == 2'b00 -> ACT_BANK0 (512 KiB = 4 SubBanks x 8192 x 128b)
//       addr[20:19] == 2'b01 -> WGT_URAM  (512 KiB = 16384 x 256b, Ping/Pong)
//       addr[20:19] == 2'b10 -> ACT_BANK1 (512 KiB = 4 SubBanks x 8192 x 128b)
// =============================================================================
`default_nettype none

module npu_data_bridge #(
    parameter int AXI_ADDR_W = 40,
    parameter int AXI_DATA_W = 128,
    parameter int SB_AW      = 13,
    parameter int WGT_AW     = 14
)(
    input  wire                   clk,
    input  wire                   rst_n,

    input  wire                   host_start_pulse,
    input  wire [AXI_ADDR_W-1:0]  ddr_base,
    output logic                  dma_error,
    // Independent RD DMA command interface (DDR -> URAM)
    input  wire                   gp_rd_cmd_valid,
    input  wire [31:0]            gp_rd_ddr_addr,
    input  wire [23:0]            gp_rd_sram_addr,
    input  wire [23:0]            gp_rd_length,
    input  wire                   gp_rd_strided,
    input  wire [31:0]            gp_rd_stride,
    input  wire [15:0]            gp_rd_count,
    input  wire [23:0]            gp_rd_block_len,
    // 2D NHWC16 SubBank metadata (used when targeting ACT_BANK0/1)
    input  wire [15:0]            gp_rd_w,
    input  wire [7:0]             gp_rd_cb,
    input  wire [15:0]            gp_rd_x0,
    input  wire [15:0]            gp_rd_y0,
    input  wire [7:0]             gp_rd_cb0,
    input  wire [7:0]             gp_rd_cb_start,
    input  wire [7:0]             gp_rd_cb_end,
    output logic                  gp_rd_done,

    // Independent WR DMA command interface (ACT_BANK -> DDR)
    input  wire                   gp_wr_cmd_valid,
    input  wire [31:0]            gp_wr_ddr_addr,
    input  wire [23:0]            gp_wr_sram_addr,
    input  wire [23:0]            gp_wr_length,
    input  wire                   gp_wr_strided,
    input  wire [31:0]            gp_wr_stride,
    input  wire [15:0]            gp_wr_count,
    input  wire [23:0]            gp_wr_block_len,
    // 2D NHWC16 SubBank metadata
    input  wire [15:0]            gp_wr_w,
    input  wire [7:0]             gp_wr_cb,
    input  wire [15:0]            gp_wr_x0,
    input  wire [15:0]            gp_wr_y0,
    input  wire [7:0]             gp_wr_cb0,
    input  wire [7:0]             gp_wr_cb_start,
    input  wire [7:0]             gp_wr_cb_end,
    output logic                  gp_wr_done,

    // ACT_BANK0/1 4-SubBank Port A Read (WR Bridge -> DDR)
    output logic                  act_rd_bank,
    output logic [3:0]            act_rd_en,
    output logic [SB_AW-1:0]      act_rd_addr [0:3],
    input  wire  [127:0]          act_rd_data [0:3],
    input  wire                   act_rd_grant,

    // ACT_BANK0/1 4-SubBank Port B Write (RD Bridge <- DDR)
    output logic                  act_wr_bank,
    output logic [3:0]            act_wr_en,
    output logic [15:0]           act_wr_wstrb [0:3],
    output logic [SB_AW-1:0]      act_wr_addr  [0:3],
    output logic [127:0]          act_wr_data  [0:3],
    input  wire                   act_wr_grant,

    // WGT_URAM Port B Write (RD Bridge <- DDR, always granted)
    output logic                  wgt_wr_en,
    output logic [WGT_AW-1:0]     wgt_wr_waddr,
    output logic [31:0]           wgt_wr_wstrb,
    output logic [255:0]          wgt_wr_data,

    // axi_dma_rd interface (HP0)
    output logic                  rd_cmd_valid,
    input  wire                   rd_cmd_ready,
    output logic [AXI_ADDR_W-1:0] rd_cmd_addr,
    output logic [23:0]           rd_cmd_len,
    output logic [3:0]            rd_cmd_tag,
    input  wire                   rd_data_valid,
    output logic                  rd_data_ready,
    input  wire [AXI_DATA_W-1:0]  rd_data_out,
    input  wire                   rd_data_last,
    input  wire                   rd_done,
    input  wire                   rd_error,

    // axi_dma_wr interface (HP1)
    output logic                  wr_cmd_valid,
    input  wire                   wr_cmd_ready,
    output logic [AXI_ADDR_W-1:0] wr_cmd_addr,
    output logic [23:0]           wr_cmd_len,
    output logic [3:0]            wr_cmd_tag,
    output logic                  wr_data_valid,
    input  wire                   wr_data_ready,
    output logic [AXI_DATA_W-1:0] wr_data_in,
    output logic                  wr_data_last,
    input  wire                   wr_done,
    input  wire                   wr_error
);
    // =========================================================================
    typedef enum logic [3:0] {
        RD_RUN_IDLE        = 4'd6,
        RD_LD_SETUP        = 4'd7,
        RD_LD_CMD          = 4'd8,
        RD_LD_ACT          = 4'd9,
        RD_LD_WGT_FAST     = 4'd10,
        RD_LD_WGT_WAIT     = 4'd11,
        RD_LD_WGT_UNPACK   = 4'd12,
        RD_LD_WAIT_DONE    = 4'd13,
        RD_LD_SETUP2       = 4'd14
    } rd_state_t;

    rd_state_t rd_state;


    logic [AXI_ADDR_W-1:0] rd_phys_addr;
    logic [23:0]           rd_sram_addr;
    logic [23:0]           rd_block_len;
    logic [31:0]           rd_stride;
    logic [15:0]           rd_blocks_left;
    logic [127:0]          rd_beat_buf;
    logic [3:0]            rd_lane_idx;
    logic [23:0]           rd_bytes_left;
    logic                  rd_done_seen;
    logic                  rd_err_r;

    // 2D SubBank params latched on gp_rd_cmd_valid
    logic [15:0]           rd_w, rd_x0, rd_y0;
    logic [13:0]           rd_wq;
    logic [7:0]            rd_cb, rd_cb0, rd_cb_start, rd_cb_end;
    logic [19:0]           rd_bwords;
    logic [31:0]           rd_total_words;
    logic                  ag_rd_start;

    logic                  ag_rd_ready, ag_rd_active;
    logic [1:0]            ag_rd_bank;
    logic [SB_AW-1:0]      ag_rd_addr;

    wire rd_is_wgt   = rd_sram_addr[19];
    wire fast_wgt_ok = (rd_phys_addr[3:0] == 4'd0) && (rd_sram_addr[3:0] == 4'd0);
    wire ag_rd_step  = (rd_state == RD_LD_ACT) && rd_data_valid && ag_rd_active && act_wr_grant;

    nhwc16_subbank_addrgen #(.SB_AW(SB_AW)) u_ag_rd (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (ag_rd_start),
        .cfg_base_addr (rd_sram_addr[18:6]),
        .cfg_w         (rd_w),
        .cfg_wq        (rd_wq),
        .cfg_cb        (rd_cb),
        .cfg_x0        (rd_x0),
        .cfg_y0        (rd_y0),
        .cfg_cb0       (rd_cb0),
        .cfg_cb_start  (rd_cb_start),
        .cfg_cb_end    (rd_cb_end),
        .cfg_num_words (rd_total_words),
        .step          (ag_rd_step),
        .ready         (ag_rd_ready),
        .active        (ag_rd_active),
        .out_bank      (ag_rd_bank),
        .out_addr      (ag_rd_addr)
    );


    // Combinational next-cycle ACT_BANK write signals (registered onto act_wr_*!)
    logic             n_act_wr_bank;
    logic [3:0]       n_act_wr_en;
    logic [15:0]      n_act_wr_wstrb [0:3];
    logic [SB_AW-1:0] n_act_wr_addr  [0:3];
    logic [127:0]     n_act_wr_data  [0:3];

    always_comb begin
        rd_cmd_valid  = 1'b0;
        rd_cmd_addr   = '0;
        rd_cmd_len    = 24'd0;
        rd_cmd_tag    = 4'd0;
        rd_data_ready = 1'b0;

        n_act_wr_bank = rd_sram_addr[20];
        n_act_wr_en   = 4'b0000;
        for (int sb = 0; sb < 4; sb++) begin
            n_act_wr_wstrb[sb] = 16'h0000;
            n_act_wr_addr[sb]  = ag_rd_addr;
            n_act_wr_data[sb]  = rd_data_out;
        end

        wgt_wr_en     = 1'b0;
        wgt_wr_waddr  = rd_sram_addr[18:5];
        wgt_wr_wstrb  = 32'h0000_0000;
        wgt_wr_data   = 256'd0;

        case (rd_state)
            RD_LD_CMD: begin
                if (rd_block_len != 24'd0) begin
                    rd_cmd_valid = 1'b1;
                    rd_cmd_addr  = {rd_phys_addr[AXI_ADDR_W-1:4], 4'b0000};
                    rd_cmd_len   = rd_block_len + {20'd0, rd_phys_addr[3:0]};
                    rd_cmd_tag   = 4'd3;
                end
            end

            RD_LD_ACT: begin
                automatic logic [15:0] bmask = (rd_bytes_left >= 24'd16)
                    ? 16'hFFFF
                    : ((16'h0001 << rd_bytes_left[3:0]) - 16'd1);
                rd_data_ready = ag_rd_active && act_wr_grant;
                if (rd_data_valid && ag_rd_active && act_wr_grant) begin
                    n_act_wr_en[ag_rd_bank]    = 1'b1;
                    n_act_wr_wstrb[ag_rd_bank] = bmask;
                    n_act_wr_addr[ag_rd_bank]  = ag_rd_addr;
                    n_act_wr_data[ag_rd_bank]  = rd_data_out;
                end
            end

            RD_LD_WGT_FAST: begin
                automatic logic [15:0] bmask = (rd_bytes_left >= 24'd16)
                    ? 16'hFFFF
                    : ((16'h0001 << rd_bytes_left[3:0]) - 16'd1);
                rd_data_ready = 1'b1;
                wgt_wr_en     = rd_data_valid;
                wgt_wr_waddr  = rd_sram_addr[18:5];
                if (rd_sram_addr[4]) begin
                    wgt_wr_wstrb = {bmask, 16'h0000};
                    wgt_wr_data  = {rd_data_out, 128'd0};
                end else begin
                    wgt_wr_wstrb = {16'h0000, bmask};
                    wgt_wr_data  = {128'd0, rd_data_out};
                end
            end

            RD_LD_WGT_WAIT: rd_data_ready = 1'b1;

            RD_LD_WGT_UNPACK: begin
                wgt_wr_en    = 1'b1;
                wgt_wr_waddr = rd_sram_addr[18:5];
                wgt_wr_wstrb = 32'h0000_0001 << rd_sram_addr[4:0];
                wgt_wr_data  = {32{rd_beat_buf[rd_lane_idx*8 +: 8]}};
            end

            default: ;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_state          <= RD_RUN_IDLE;
            gp_rd_done        <= 1'b0;
            rd_phys_addr      <= '0;
            rd_sram_addr      <= 24'd0;
            rd_block_len      <= 24'd0;
            rd_stride         <= 32'd0;
            rd_blocks_left    <= 16'd0;
            rd_beat_buf       <= 128'd0;
            rd_lane_idx       <= 4'd0;
            rd_bytes_left     <= 24'd0;
            rd_done_seen      <= 1'b0;
            rd_err_r          <= 1'b0;
            rd_w              <= 16'd1;
            rd_wq             <= 14'd1;
            rd_cb             <= 8'd1;
            rd_x0             <= 16'd0;
            rd_y0             <= 16'd0;
            rd_cb0            <= 8'd0;
            rd_cb_start       <= 8'd0;
            rd_cb_end         <= 8'd0;
            rd_bwords         <= 20'd0;
            rd_total_words    <= 32'd0;
            ag_rd_start       <= 1'b0;
            act_wr_bank       <= 1'b0;
            act_wr_en         <= 4'b0000;
            for (int sb = 0; sb < 4; sb++) begin
                act_wr_wstrb[sb] <= 16'h0000;
                act_wr_addr[sb]  <= '0;
                act_wr_data[sb]  <= 128'd0;
            end
        end else begin
            // 1-cycle registered ACT_BANK write port (breaks AXI/AG -> URAM RDB_WR_B!)
            act_wr_bank <= n_act_wr_bank;
            act_wr_en   <= n_act_wr_en;
            for (int sb = 0; sb < 4; sb++) begin
                act_wr_wstrb[sb] <= n_act_wr_wstrb[sb];
                act_wr_addr[sb]  <= n_act_wr_addr[sb];
                act_wr_data[sb]  <= n_act_wr_data[sb];
            end

            gp_rd_done        <= 1'b0;
            ag_rd_start       <= 1'b0;

            if (rd_error)
                rd_err_r <= 1'b1;

            if (host_start_pulse) begin
                rd_err_r    <= 1'b0;
                rd_state <= RD_RUN_IDLE;
            end else begin
                case (rd_state)
                    RD_RUN_IDLE: begin
                        if (gp_rd_cmd_valid) begin
                            automatic logic [15:0] w_eff  = (gp_rd_w == 16'd0) ? 16'd1 : gp_rd_w;
                            automatic logic [15:0] wq_eff = (w_eff + 16'd3) >> 2;
                            automatic logic [23:0] blen   = gp_rd_strided ? gp_rd_block_len : gp_rd_length;
                            automatic logic [15:0] cnt    = gp_rd_strided ? ((gp_rd_count == 16'd0) ? 16'd1 : gp_rd_count) : 16'd1;

                            rd_phys_addr   <= ddr_base + {{(AXI_ADDR_W-32){1'b0}}, gp_rd_ddr_addr};
                            rd_sram_addr   <= gp_rd_sram_addr;
                            rd_block_len   <= blen;
                            rd_stride      <= gp_rd_strided ? gp_rd_stride : {8'd0, gp_rd_length};
                            rd_blocks_left <= cnt;
                            rd_w           <= w_eff;
                            rd_wq          <= wq_eff[13:0];
                            rd_cb          <= (gp_rd_cb == 8'd0) ? 8'd1 : gp_rd_cb;
                            rd_x0          <= gp_rd_x0;
                            rd_y0          <= gp_rd_y0;
                            rd_cb0         <= gp_rd_cb0;
                            rd_cb_start    <= gp_rd_cb_start;
                            rd_cb_end      <= gp_rd_cb_end;

                            if (blen == 24'd0) begin
                                gp_rd_done <= 1'b1;
                                rd_state   <= RD_RUN_IDLE;
                            end else if (gp_rd_sram_addr[19]) begin
                                rd_state <= RD_LD_CMD;
                            end else begin
                                automatic logic [23:0] bwords = (blen + 24'd15) >> 4;
                                rd_bwords <= bwords[19:0];
                                rd_state  <= RD_LD_SETUP;
                            end
                        end
                    end

                    RD_LD_SETUP: begin
                        rd_total_words <= {16'd0, rd_blocks_left} * {12'd0, rd_bwords};
                        rd_state       <= RD_LD_SETUP2;
                    end

                    RD_LD_SETUP2: begin
                        ag_rd_start <= 1'b1;
                        rd_state    <= RD_LD_CMD;
                    end

                    RD_LD_CMD: begin
                        if (rd_cmd_ready) begin
                            rd_bytes_left <= rd_block_len;
                            rd_lane_idx   <= rd_phys_addr[3:0];
                            rd_done_seen  <= 1'b0;
                            if (!rd_is_wgt)
                                rd_state <= RD_LD_ACT;
                            else if (fast_wgt_ok)
                                rd_state <= RD_LD_WGT_FAST;
                            else
                                rd_state <= RD_LD_WGT_WAIT;
                        end
                    end

                    RD_LD_ACT: begin
                        if (rd_done)
                            rd_done_seen <= 1'b1;
                        if (rd_data_valid && ag_rd_active && act_wr_grant) begin
                            if (rd_bytes_left <= 24'd16) begin
                                rd_bytes_left <= 24'd0;
                                if (rd_done || rd_done_seen) begin
                                    if (rd_blocks_left <= 16'd1) begin
                                        gp_rd_done <= 1'b1;
                                        rd_state   <= RD_RUN_IDLE;
                                    end else begin
                                        rd_blocks_left <= rd_blocks_left - 16'd1;
                                        rd_phys_addr   <= rd_phys_addr + {{(AXI_ADDR_W-32){1'b0}}, rd_stride};
                                        rd_state       <= RD_LD_CMD;
                                    end
                                end else begin
                                    rd_state <= RD_LD_WAIT_DONE;
                                end
                            end else begin
                                rd_bytes_left <= rd_bytes_left - 24'd16;
                            end
                        end
                    end

                    RD_LD_WGT_FAST: begin
                        if (rd_done)
                            rd_done_seen <= 1'b1;
                        if (rd_data_valid) begin
                            if (rd_bytes_left <= 24'd16) begin
                                rd_sram_addr  <= rd_sram_addr + rd_bytes_left;
                                rd_bytes_left <= 24'd0;
                                if (rd_done || rd_done_seen) begin
                                    if (rd_blocks_left <= 16'd1) begin
                                        gp_rd_done <= 1'b1;
                                        rd_state   <= RD_RUN_IDLE;
                                    end else begin
                                        rd_blocks_left <= rd_blocks_left - 16'd1;
                                        rd_phys_addr   <= rd_phys_addr + {{(AXI_ADDR_W-32){1'b0}}, rd_stride};
                                        rd_state       <= RD_LD_CMD;
                                    end
                                end else begin
                                    rd_state <= RD_LD_WAIT_DONE;
                                end
                            end else begin
                                rd_sram_addr  <= rd_sram_addr + 24'd16;
                                rd_bytes_left <= rd_bytes_left - 24'd16;
                            end
                        end
                    end

                    RD_LD_WGT_WAIT: begin
                        if (rd_done)
                            rd_done_seen <= 1'b1;
                        if (rd_data_valid) begin
                            rd_beat_buf <= rd_data_out;
                            rd_state    <= RD_LD_WGT_UNPACK;
                        end
                    end

                    RD_LD_WGT_UNPACK: begin
                        if (rd_done)
                            rd_done_seen <= 1'b1;
                        rd_sram_addr <= rd_sram_addr + 24'd1;
                        if (rd_bytes_left <= 24'd1) begin
                            rd_bytes_left <= 24'd0;
                            if (rd_done || rd_done_seen) begin
                                if (rd_blocks_left <= 16'd1) begin
                                    gp_rd_done <= 1'b1;
                                    rd_state   <= RD_RUN_IDLE;
                                end else begin
                                    rd_blocks_left <= rd_blocks_left - 16'd1;
                                    rd_phys_addr   <= rd_phys_addr + {{(AXI_ADDR_W-32){1'b0}}, rd_stride};
                                    rd_state       <= RD_LD_CMD;
                                end
                            end else begin
                                rd_state <= RD_LD_WAIT_DONE;
                            end
                        end else begin
                            rd_bytes_left <= rd_bytes_left - 24'd1;
                            if (rd_lane_idx == 4'd15) begin
                                rd_lane_idx <= 4'd0;
                                rd_state    <= RD_LD_WGT_WAIT;
                            end else begin
                                rd_lane_idx <= rd_lane_idx + 4'd1;
                            end
                        end
                    end

                    RD_LD_WAIT_DONE: begin
                        if (rd_done || rd_done_seen) begin
                            if (rd_blocks_left <= 16'd1) begin
                                gp_rd_done <= 1'b1;
                                rd_state   <= RD_RUN_IDLE;
                            end else begin
                                rd_blocks_left <= rd_blocks_left - 16'd1;
                                rd_phys_addr   <= rd_phys_addr + {{(AXI_ADDR_W-32){1'b0}}, rd_stride};
                                rd_state       <= RD_LD_CMD;
                            end
                        end
                    end

                    default: rd_state <= RD_RUN_IDLE;
                endcase
            end
        end
    end

    // =========================================================================
    // 2. Independent WR Bridge FSM (DMA_STORE: ACT_BANK0/1 4-SubBank -> DDR)
    // =========================================================================
    typedef enum logic [2:0] {
        WR_IDLE    = 3'd0,
        WR_SETUP   = 3'd1,
        WR_SETUP2  = 3'd2,
        WR_ST_CMD  = 3'd3,
        WR_ST_FAST = 3'd4,
        WR_ST_DONE = 3'd5
    } wr_state_t;

    wr_state_t wr_state;

    logic [AXI_ADDR_W-1:0] wr_phys_addr;
    logic [23:0]           wr_sram_addr;
    logic [23:0]           wr_block_len;
    logic [19:0]           wr_block_words;
    logic [31:0]           wr_stride;
    logic [15:0]           wr_blocks_left;
    logic                  wr_done_seen;
    logic                  wr_err_r;

    // 2D SubBank params latched on gp_wr_cmd_valid
    logic [15:0]           wr_w, wr_x0, wr_y0;
    logic [13:0]           wr_wq;
    logic [7:0]            wr_cb, wr_cb0, wr_cb_start, wr_cb_end;
    logic [31:0]           wr_total_words;
    logic                  ag_wr_start;

    logic                  ag_wr_ready, ag_wr_active;
    logic [1:0]            ag_wr_bank;
    logic [SB_AW-1:0]      ag_wr_addr;

    // 8-entry ring skid FIFO matching 1-cyc req reg + 2-cyc URAM read latency + AXI backpressure
    logic [127:0]          st_fifo [0:7];
    logic [2:0]            st_rd_ptr, st_wr_ptr;
    logic [3:0]            st_cnt;
    logic                  st_pipe0_v, st_pipe1_v, st_pipe2_v;
    logic [1:0]            st_pipe0_sb, st_pipe1_sb, st_pipe2_sb;
    logic [19:0]           st_rd_words_left, st_tx_words_left;

    wire [3:0] st_occupancy = st_cnt + {3'd0, st_pipe0_v} + {3'd0, st_pipe1_v} + {3'd0, st_pipe2_v};
    wire       st_can_issue = (wr_state == WR_ST_FAST) &&
                              (st_rd_words_left != 20'd0) &&
                              ag_wr_active &&
                              (st_occupancy < 4'd8);
    wire       ag_wr_step   = st_can_issue && act_rd_grant;

    nhwc16_subbank_addrgen #(.SB_AW(SB_AW)) u_ag_wr (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (ag_wr_start),
        .cfg_base_addr (wr_sram_addr[18:6]),
        .cfg_w         (wr_w),
        .cfg_wq        (wr_wq),
        .cfg_cb        (wr_cb),
        .cfg_x0        (wr_x0),
        .cfg_y0        (wr_y0),
        .cfg_cb0       (wr_cb0),
        .cfg_cb_start  (wr_cb_start),
        .cfg_cb_end    (wr_cb_end),
        .cfg_num_words (wr_total_words),
        .step          (ag_wr_step),
        .ready         (ag_wr_ready),
        .active        (ag_wr_active),
        .out_bank      (ag_wr_bank),
        .out_addr      (ag_wr_addr)
    );

    // Combinational next-cycle ACT_BANK read request (registered onto act_rd_* below!)
    logic             n_act_rd_bank;
    logic [3:0]       n_act_rd_en;
    logic [SB_AW-1:0] n_act_rd_addr [0:3];

    always_comb begin
        wr_cmd_valid  = 1'b0;
        wr_cmd_addr   = '0;
        wr_cmd_len    = 24'd0;
        wr_cmd_tag    = 4'd0;
        wr_data_valid = 1'b0;
        wr_data_in    = st_fifo[st_rd_ptr];
        wr_data_last  = (st_tx_words_left == 20'd1);

        n_act_rd_bank = wr_sram_addr[20];
        n_act_rd_en   = 4'b0000;
        for (int sb = 0; sb < 4; sb++)
            n_act_rd_addr[sb] = ag_wr_addr;

        case (wr_state)
            WR_ST_CMD: begin
                if (wr_block_len != 24'd0) begin
                    wr_cmd_valid = 1'b1;
                    wr_cmd_addr  = wr_phys_addr;
                    wr_cmd_len   = wr_block_len;
                    wr_cmd_tag   = 4'd4;
                end
            end

            WR_ST_FAST: begin
                if (ag_wr_step) begin
                    n_act_rd_en[ag_wr_bank]   = 1'b1;
                    n_act_rd_addr[ag_wr_bank] = ag_wr_addr;
                end
                wr_data_valid = (st_cnt != 4'd0);
                wr_data_in    = st_fifo[st_rd_ptr];
                wr_data_last  = (st_tx_words_left == 20'd1);
            end

            default: ;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state         <= WR_IDLE;
            gp_wr_done       <= 1'b0;
            wr_phys_addr     <= '0;
            wr_sram_addr     <= 24'd0;
            wr_block_len     <= 24'd0;
            wr_block_words   <= 20'd0;
            wr_stride        <= 32'd0;
            wr_blocks_left   <= 16'd0;
            wr_done_seen     <= 1'b0;
            wr_err_r         <= 1'b0;
            wr_w             <= 16'd1;
            wr_wq            <= 14'd1;
            wr_cb            <= 8'd1;
            wr_x0            <= 16'd0;
            wr_y0            <= 16'd0;
            wr_cb0           <= 8'd0;
            wr_cb_start      <= 8'd0;
            wr_cb_end        <= 8'd0;
            wr_total_words   <= 32'd0;
            ag_wr_start      <= 1'b0;
            st_rd_ptr        <= 3'd0;
            st_wr_ptr        <= 3'd0;
            st_cnt           <= 4'd0;
            st_pipe0_v       <= 1'b0;
            st_pipe1_v       <= 1'b0;
            st_pipe2_v       <= 1'b0;
            st_pipe0_sb      <= 2'd0;
            st_pipe1_sb      <= 2'd0;
            st_pipe2_sb      <= 2'd0;
            st_rd_words_left <= 20'd0;
            st_tx_words_left <= 20'd0;
            act_rd_bank      <= 1'b0;
            act_rd_en        <= 4'b0000;
            for (int sb = 0; sb < 4; sb++) act_rd_addr[sb] <= '0;
            for (int i = 0; i < 8; i++) st_fifo[i] <= 128'd0;
        end else begin
            // 1-cycle registered ACT_BANK read port (breaks AG -> URAM ADDR_A!)
            act_rd_bank <= n_act_rd_bank;
            act_rd_en   <= n_act_rd_en;
            for (int sb = 0; sb < 4; sb++)
                act_rd_addr[sb] <= n_act_rd_addr[sb];

            gp_wr_done  <= 1'b0;
            ag_wr_start <= 1'b0;

            if (wr_error)
                wr_err_r <= 1'b1;

            if (host_start_pulse) begin
                wr_err_r   <= 1'b0;
                st_pipe0_v <= 1'b0;
                st_pipe1_v <= 1'b0;
                st_pipe2_v <= 1'b0;
                st_cnt     <= 4'd0;
                st_rd_ptr  <= 3'd0;
                st_wr_ptr  <= 3'd0;
                wr_state   <= WR_IDLE;
            end else begin
                case (wr_state)
                    WR_IDLE: begin
                        if (gp_wr_cmd_valid) begin
                            automatic logic [15:0] w_eff  = (gp_wr_w == 16'd0) ? 16'd1 : gp_wr_w;
                            automatic logic [15:0] wq_eff = (w_eff + 16'd3) >> 2;
                            automatic logic [23:0] blen   = gp_wr_strided ? gp_wr_block_len : gp_wr_length;
                            automatic logic [15:0] cnt    = gp_wr_strided ? ((gp_wr_count == 16'd0) ? 16'd1 : gp_wr_count) : 16'd1;
                            automatic logic [23:0] bwords = (blen + 24'd15) >> 4;

                            wr_phys_addr   <= ddr_base + {{(AXI_ADDR_W-32){1'b0}}, gp_wr_ddr_addr};
                            wr_sram_addr   <= gp_wr_sram_addr;
                            wr_block_len   <= blen;
                            wr_block_words <= bwords[19:0];
                            wr_stride      <= gp_wr_strided ? gp_wr_stride : {8'd0, gp_wr_length};
                            wr_blocks_left <= cnt;
                            wr_w           <= w_eff;
                            wr_wq          <= wq_eff[13:0];
                            wr_cb          <= (gp_wr_cb == 8'd0) ? 8'd1 : gp_wr_cb;
                            wr_x0          <= gp_wr_x0;
                            wr_y0          <= gp_wr_y0;
                            wr_cb0         <= gp_wr_cb0;
                            wr_cb_start    <= gp_wr_cb_start;
                            wr_cb_end      <= gp_wr_cb_end;

                            if (blen == 24'd0) begin
                                gp_wr_done <= 1'b1;
                                wr_state   <= WR_IDLE;
                            end else begin
                                wr_state       <= WR_SETUP;
                            end
                        end
                    end

                    WR_SETUP: begin
                        wr_total_words <= {16'd0, wr_blocks_left} * {12'd0, wr_block_words};
                        wr_state       <= WR_SETUP2;
                    end

                    WR_SETUP2: begin
                        ag_wr_start <= 1'b1;
                        wr_state    <= WR_ST_CMD;
                    end

                    WR_ST_CMD: begin
                        if (wr_cmd_ready) begin
                            wr_done_seen     <= 1'b0;
                            st_rd_words_left <= wr_block_words;
                            st_tx_words_left <= wr_block_words;
                            st_rd_ptr        <= 3'd0;
                            st_wr_ptr        <= 3'd0;
                            st_cnt           <= 4'd0;
                            st_pipe0_v       <= 1'b0;
                            st_pipe1_v       <= 1'b0;
                            st_pipe2_v       <= 1'b0;
                            wr_state         <= WR_ST_FAST;
                        end
                    end

                    WR_ST_FAST: begin
                        automatic logic do_issue = ag_wr_step;
                        automatic logic do_push  = st_pipe2_v;
                        automatic logic do_pop   = (st_cnt != 4'd0) && wr_data_ready;

                        if (wr_done)
                            wr_done_seen <= 1'b1;

                        st_pipe0_v  <= do_issue;
                        st_pipe0_sb <= ag_wr_bank;
                        st_pipe1_v  <= st_pipe0_v;
                        st_pipe1_sb <= st_pipe0_sb;
                        st_pipe2_v  <= st_pipe1_v;
                        st_pipe2_sb <= st_pipe1_sb;

                        if (do_issue)
                            st_rd_words_left <= st_rd_words_left - 20'd1;

                        if (do_push) begin
                            st_fifo[st_wr_ptr] <= act_rd_data[st_pipe2_sb];
                            st_wr_ptr          <= st_wr_ptr + 3'd1;
                        end

                        if (do_pop) begin
                            st_rd_ptr        <= st_rd_ptr + 3'd1;
                            st_tx_words_left <= st_tx_words_left - 20'd1;
                        end

                        case ({do_push, do_pop})
                            2'b10:   st_cnt <= st_cnt + 4'd1;
                            2'b01:   st_cnt <= st_cnt - 4'd1;
                            default: st_cnt <= st_cnt;
                        endcase

                        if (do_pop && (st_tx_words_left == 20'd1)) begin
                            if (wr_done || wr_done_seen) begin
                                if (wr_blocks_left <= 16'd1) begin
                                    gp_wr_done <= 1'b1;
                                    wr_state   <= WR_IDLE;
                                end else begin
                                    wr_blocks_left <= wr_blocks_left - 16'd1;
                                    wr_phys_addr   <= wr_phys_addr + {{(AXI_ADDR_W-32){1'b0}}, wr_stride};
                                    wr_state       <= WR_ST_CMD;
                                end
                            end else begin
                                wr_state <= WR_ST_DONE;
                            end
                        end
                    end

                    WR_ST_DONE: begin
                        if (wr_done || wr_done_seen) begin
                            if (wr_blocks_left <= 16'd1) begin
                                gp_wr_done <= 1'b1;
                                wr_state   <= WR_IDLE;
                            end else begin
                                wr_blocks_left <= wr_blocks_left - 16'd1;
                                wr_phys_addr   <= wr_phys_addr + {{(AXI_ADDR_W-32){1'b0}}, wr_stride};
                                wr_state       <= WR_ST_CMD;
                            end
                        end
                    end

                    default: wr_state <= WR_IDLE;
                endcase
            end
        end
    end

    assign dma_error = rd_err_r || wr_err_r;
endmodule

`default_nettype wire
