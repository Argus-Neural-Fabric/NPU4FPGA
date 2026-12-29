// =============================================================================
// nhwc16_dma_subbank_bridge.sv - 2D NHWC16 <-> 4-SubBank DMA Address Bridge
//
// DDR Layout: Standard linear NHWC16 ([H, W, Cb, 16B]) -> 1 AXI 128b beat = 1 word!
// On-chip 4-SubBank Mapping (16B word units, identical local base across 4 SBs):
//   Bank = x % 4
//   Addr = base_addr + (y * Wq + floor(x / 4)) * Cb + cb
//   where Wq = ceil(W / 4), Cb = ceil(C / 16).
//
// Features:
//   - Zero multipliers in steady state (1 beat/cycle full 128-bit throughput).
//   - Supports arbitrary W (including W % 4 != 0, e.g. W=7, 13, 54, 108, 216, 432).
//   - Supports arbitrary C (Cb = 1..255: C=16, 32, 48, 64, 72, 144, etc.).
//   - Supports non-aligned starting coordinates (x0, y0, cb0) and partial channel
//     slices (cb_len <= Cb) for cross-strip and zero-copy Concat transfers.
//   - Write-back path (SubBank -> DDR) includes 2-cycle URAM latency matching
//     and skid FIFO for full AXI backpressure (tready stalls).
// =============================================================================
`default_nettype none

module nhwc16_subbank_addrgen #(
    parameter int SB_AW = 13
)(
    input  wire               clk,
    input  wire               rst_n,

    input  wire               start,
    input  wire [SB_AW-1:0]   cfg_base_addr,   // Tensor local base addr in each SubBank
    input  wire [15:0]        cfg_w,           // Physical width W (pixels)
    input  wire [13:0]        cfg_wq,          // ceil(W / 4)
    input  wire [7:0]         cfg_cb,          // Total channel blocks Cb = ceil(C / 16)
    input  wire [15:0]        cfg_x0,          // Starting pixel x0 (0..W-1)
    input  wire [15:0]        cfg_y0,          // Starting row y0
    input  wire [7:0]         cfg_cb0,         // Starting channel block cb0 (0..Cb-1)
    input  wire [7:0]         cfg_cb_start,    // Wrap-around channel block start (0 for full-C; slice start for Concat)
    input  wire [7:0]         cfg_cb_end,      // Exclusive end cb (0 -> cfg_cb)
    input  wire [31:0]        cfg_num_words,   // Total 128b words to transfer

    input  wire               step,            // Advance 1 word when ready && active
    output logic              ready,           // Setup finished, addresses valid
    output logic              active,          // Words remaining > 0
    output logic [1:0]        out_bank,
    output logic [SB_AW-1:0]  out_addr
);
    typedef enum logic [1:0] {
        AG_IDLE   = 2'd0,
        AG_SETUP1 = 2'd1,
        AG_SETUP2 = 2'd2,
        AG_RUN    = 2'd3
    } ag_state_t;

    ag_state_t st;

    logic [15:0]       r_w;
    logic [7:0]        r_cb, r_cb_start, r_cb_end;
    logic [SB_AW-1:0]  r_row_stride; // Wq * Cb
    logic [31:0]       rem_words;
    logic              rem_eq1;
    (* dont_touch = "yes" *) logic active_r;

    logic [15:0]       cur_x;
    logic [7:0]        cur_cb;
    logic [1:0]        cur_bank;
    logic [SB_AW-1:0]  cur_row_base;
    logic [SB_AW-1:0]  cur_grp_addr;
    logic [SB_AW-1:0]  cur_addr;

    // Setup intermediate registers (2-stage pipelined multiply for 300+ MHz)
    logic [SB_AW-1:0]  s_base;
    logic [15:0]       s_x0, s_y0;
    logic [13:0]       s_wq;
    logic [7:0]        s_cb, s_cb0, s_cb_start, s_cb_end;
    logic [31:0]       s_num;
    logic [SB_AW-1:0]  s_row_stride_w;
    logic [SB_AW-1:0]  s_y0_wq;
    logic [SB_AW-1:0]  s_x0_grp;
    logic [SB_AW-1:0]  s_y0_off;

    // Registered active flag eliminates 32-bit rem_words != 0 comparator on AXI rready path
    assign ready    = active_r;
    assign active   = active_r;
    assign out_bank = cur_bank;
    assign out_addr = cur_addr;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st           <= AG_IDLE;
            r_w          <= '0;
            r_cb         <= '0;
            r_cb_start   <= '0;
            r_cb_end     <= '0;
            r_row_stride <= '0;
            rem_words    <= '0;
            rem_eq1      <= 1'b0;
            active_r     <= 1'b0;
            cur_x        <= '0;
            cur_cb       <= '0;
            cur_bank     <= '0;
            cur_row_base <= '0;
            cur_grp_addr <= '0;
            cur_addr     <= '0;
            s_base       <= '0;
            s_x0         <= '0;
            s_y0         <= '0;
            s_wq         <= '0;
            s_cb         <= '0;
            s_cb0        <= '0;
            s_cb_start   <= '0;
            s_cb_end     <= '0;
            s_num        <= '0;
            s_row_stride_w <= '0;
            s_y0_wq      <= '0;
            s_x0_grp     <= '0;
            s_y0_off     <= '0;
        end else begin
            case (st)
                AG_IDLE: begin
                    if (start && cfg_num_words != 32'd0) begin
                        s_base         <= cfg_base_addr;
                        r_w            <= cfg_w;
                        s_wq           <= cfg_wq;
                        s_cb           <= cfg_cb;
                        s_x0           <= cfg_x0;
                        s_y0           <= cfg_y0;
                        s_cb0          <= cfg_cb0;
                        s_cb_start     <= cfg_cb_start;
                        s_cb_end       <= (cfg_cb_end == 8'd0) ? cfg_cb : cfg_cb_end;
                        s_num          <= cfg_num_words;
                        s_row_stride_w <= SB_AW'(cfg_wq) * SB_AW'(cfg_cb);
                        s_y0_wq        <= SB_AW'(cfg_y0) * SB_AW'(cfg_wq);
                        s_x0_grp       <= SB_AW'(cfg_x0[15:2]) * SB_AW'(cfg_cb);
                        st             <= AG_SETUP1;
                    end
                end

                AG_SETUP1: begin
                    s_y0_off <= s_y0_wq * SB_AW'(s_cb);
                    st       <= AG_SETUP2;
                end

                AG_SETUP2: begin
                    automatic logic [SB_AW-1:0] rb = s_base + s_y0_off;
                    automatic logic [SB_AW-1:0] ga = rb + s_x0_grp;
                    r_cb         <= s_cb;
                    r_cb_start   <= s_cb_start;
                    r_cb_end     <= s_cb_end;
                    r_row_stride <= s_row_stride_w;
                    rem_words    <= s_num;
                    rem_eq1      <= (s_num == 32'd1);
                    active_r     <= 1'b1;
                    cur_x        <= s_x0;
                    cur_cb       <= s_cb0;
                    cur_bank     <= s_x0[1:0];
                    cur_row_base <= rb;
                    cur_grp_addr <= ga;
                    cur_addr     <= ga + SB_AW'(s_cb0);
                    st           <= AG_RUN;
                end

                AG_RUN: begin
                    if (step) begin
                        if (rem_eq1) begin
                            rem_words <= 32'd0;
                            rem_eq1   <= 1'b0;
                            active_r  <= 1'b0;
                            st        <= AG_IDLE;
                        end else begin
                            rem_words <= rem_words - 32'd1;
                            rem_eq1   <= (rem_words == 32'd2);
                            if (cur_cb + 8'd1 < r_cb_end) begin
                                cur_cb   <= cur_cb + 8'd1;
                                cur_addr <= cur_addr + SB_AW'(1);
                            end else begin
                                cur_cb <= r_cb_start;
                                if (cur_x + 16'd1 < r_w) begin
                                    cur_x    <= cur_x + 16'd1;
                                    cur_bank <= cur_bank + 2'd1;
                                    if (cur_bank == 2'd3) begin
                                        cur_grp_addr <= cur_grp_addr + SB_AW'(r_cb);
                                        cur_addr     <= cur_grp_addr + SB_AW'(r_cb) + SB_AW'(r_cb_start);
                                    end else begin
                                        cur_addr     <= cur_grp_addr + SB_AW'(r_cb_start);
                                    end
                                end else begin
                                    // End of physical row -> jump cleanly to (y+1, x=0)
                                    cur_x        <= 16'd0;
                                    cur_bank     <= 2'd0;
                                    cur_row_base <= cur_row_base + r_row_stride;
                                    cur_grp_addr <= cur_row_base + r_row_stride;
                                    cur_addr     <= cur_row_base + r_row_stride + SB_AW'(r_cb_start);
                                end
                            end
                        end
                    end
                end

                default: st <= AG_IDLE;
            endcase
        end
    end
endmodule


// =============================================================================
// DMA_RD Bridge: 128-bit AXI-Stream (DDR NHWC16) -> 4-SubBank URAM Write Port
// =============================================================================
module nhwc16_dma_rd_bridge #(
    parameter int SB_AW = 13
)(
    input  wire               clk,
    input  wire               rst_n,

    // 2D Transfer Descriptor
    input  wire               cmd_start,
    input  wire [SB_AW-1:0]   cmd_base_addr,
    input  wire [15:0]        cmd_w,
    input  wire [13:0]        cmd_wq,
    input  wire [7:0]         cmd_cb,
    input  wire [15:0]        cmd_x0,
    input  wire [15:0]        cmd_y0,
    input  wire [7:0]         cmd_cb0,
    input  wire [7:0]         cmd_cb_start,
    input  wire [7:0]         cmd_cb_end,
    input  wire [31:0]        cmd_num_words,
    output logic              busy,
    output logic              done,

    // 128-bit AXI-Stream input from DMA_RD
    input  wire               s_tvalid,
    output logic              s_tready,
    input  wire [127:0]       s_tdata,

    // 4-SubBank URAM Write Interface (1 subbank active per beat)
    output logic [3:0]        sb_wr_en,
    output logic [15:0]       sb_wr_wstrb [0:3],
    output logic [SB_AW-1:0]  sb_wr_addr  [0:3],
    output logic [127:0]      sb_wr_data  [0:3]
);
    logic             ag_ready, ag_active;
    logic [1:0]       ag_bank;
    logic [SB_AW-1:0] ag_addr;

    wire fire = ag_active && s_tvalid;

    nhwc16_subbank_addrgen #(.SB_AW(SB_AW)) u_ag (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (cmd_start),
        .cfg_base_addr (cmd_base_addr),
        .cfg_w         (cmd_w),
        .cfg_wq        (cmd_wq),
        .cfg_cb        (cmd_cb),
        .cfg_x0        (cmd_x0),
        .cfg_y0        (cmd_y0),
        .cfg_cb0       (cmd_cb0),
        .cfg_cb_start  (cmd_cb_start),
        .cfg_cb_end    (cmd_cb_end),
        .cfg_num_words (cmd_num_words),
        .step          (fire),
        .ready         (ag_ready),
        .active        (ag_active),
        .out_bank      (ag_bank),
        .out_addr      (ag_addr)
    );

    assign s_tready = ag_active;

    // Clean falling-edge done pulse after the 1-cycle write pipeline commits
    logic ag_active_q;
    logic in_prog;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ag_active_q <= 1'b0;
            in_prog     <= 1'b0;
            done        <= 1'b0;
            sb_wr_en    <= 4'b0000;
            for (int sb = 0; sb < 4; sb++) begin
                sb_wr_wstrb[sb] <= 16'h0000;
                sb_wr_addr[sb]  <= '0;
                sb_wr_data[sb]  <= '0;
            end
        end else begin
            ag_active_q <= ag_active;
            done        <= ag_active_q && !ag_active;

            if (cmd_start && cmd_num_words != 32'd0)
                in_prog <= 1'b1;
            else if (ag_active_q && !ag_active)
                in_prog <= 1'b0;

            sb_wr_en <= 4'b0000;
            for (int sb = 0; sb < 4; sb++)
                sb_wr_wstrb[sb] <= 16'h0000;
            if (fire) begin
                sb_wr_en[ag_bank]    <= 1'b1;
                sb_wr_wstrb[ag_bank] <= 16'hFFFF;
                sb_wr_addr[ag_bank]  <= ag_addr;
                sb_wr_data[ag_bank]  <= s_tdata;
            end
        end
    end

    assign busy = in_prog;
endmodule


// =============================================================================
// DMA_WR Bridge: 4-SubBank URAM Read Port (2-cyc lat) -> 128-bit AXI-Stream
// =============================================================================
module nhwc16_dma_wr_bridge #(
    parameter int SB_AW = 13
)(
    input  wire               clk,
    input  wire               rst_n,

    // 2D Transfer Descriptor
    input  wire               cmd_start,
    input  wire [SB_AW-1:0]   cmd_base_addr,
    input  wire [15:0]        cmd_w,
    input  wire [13:0]        cmd_wq,
    input  wire [7:0]         cmd_cb,
    input  wire [15:0]        cmd_x0,
    input  wire [15:0]        cmd_y0,
    input  wire [7:0]         cmd_cb0,
    input  wire [7:0]         cmd_cb_start,
    input  wire [7:0]         cmd_cb_end,
    input  wire [31:0]        cmd_num_words,
    output logic              busy,
    output logic              done,

    // 4-SubBank URAM Port A Read Interface (2-cycle latency)
    output logic [3:0]        sb_rd_en,
    output logic [SB_AW-1:0]  sb_rd_addr [0:3],
    input  wire  [127:0]      sb_rd_data [0:3],

    // 128-bit AXI-Stream output to DMA_WR (supports full tready backpressure)
    output logic              m_tvalid,
    input  wire               m_tready,
    output logic [127:0]      m_tdata
);
    // 8-entry skid FIFO absorbs 2-cycle URAM read latency + backpressure
    localparam int FIFO_DEPTH = 8;
    localparam int FIFO_AW    = 3;

    logic [127:0] fifo_mem [0:FIFO_DEPTH-1];
    logic [FIFO_AW:0] rd_ptr, wr_ptr;
    wire  [FIFO_AW:0] fifo_cnt = wr_ptr - rd_ptr;

    logic             ag_ready, ag_active;
    logic [1:0]       ag_bank;
    logic [SB_AW-1:0] ag_addr;

    // 2-cycle delay pipe matching URAM read latency
    logic       rd_v1, rd_v2;
    logic [1:0] rd_b1, rd_b2;

    wire [FIFO_AW:0] inflight = fifo_cnt + {3'd0, rd_v1} + {3'd0, rd_v2};
    wire             can_issue = ag_active && (inflight < 4'(FIFO_DEPTH - 1));

    nhwc16_subbank_addrgen #(.SB_AW(SB_AW)) u_ag (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (cmd_start),
        .cfg_base_addr (cmd_base_addr),
        .cfg_w         (cmd_w),
        .cfg_wq        (cmd_wq),
        .cfg_cb        (cmd_cb),
        .cfg_x0        (cmd_x0),
        .cfg_y0        (cmd_y0),
        .cfg_cb0       (cmd_cb0),
        .cfg_cb_start  (cmd_cb_start),
        .cfg_cb_end    (cmd_cb_end),
        .cfg_num_words (cmd_num_words),
        .step          (can_issue),
        .ready         (ag_ready),
        .active        (ag_active),
        .out_bank      (ag_bank),
        .out_addr      (ag_addr)
    );

    always_comb begin
        sb_rd_en = 4'b0000;
        for (int sb = 0; sb < 4; sb++)
            sb_rd_addr[sb] = ag_addr;
        if (can_issue)
            sb_rd_en[ag_bank] = 1'b1;
    end

    wire fifo_push = rd_v2;
    wire fifo_pop  = (fifo_cnt != '0) && m_tready;

    assign m_tvalid = (fifo_cnt != '0);
    assign m_tdata  = fifo_mem[rd_ptr[FIFO_AW-1:0]];

    logic in_prog;
    logic seen_run;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_v1    <= 1'b0;
            rd_v2    <= 1'b0;
            rd_b1    <= 2'd0;
            rd_b2    <= 2'd0;
            rd_ptr   <= '0;
            wr_ptr   <= '0;
            in_prog  <= 1'b0;
            seen_run <= 1'b0;
            done     <= 1'b0;
        end else begin
            done <= 1'b0;

            rd_v1 <= can_issue;
            rd_b1 <= ag_bank;
            rd_v2 <= rd_v1;
            rd_b2 <= rd_b1;

            if (fifo_push) begin
                fifo_mem[wr_ptr[FIFO_AW-1:0]] <= sb_rd_data[rd_b2];
                wr_ptr <= wr_ptr + 1'b1;
            end
            if (fifo_pop) begin
                rd_ptr <= rd_ptr + 1'b1;
            end

            if (cmd_start && cmd_num_words != 32'd0) begin
                in_prog  <= 1'b1;
                seen_run <= 1'b0;
            end else if (in_prog) begin
                if (ag_active)
                    seen_run <= 1'b1;
                else if (seen_run && !rd_v1 && !rd_v2 && (fifo_cnt == '0)) begin
                    in_prog  <= 1'b0;
                    seen_run <= 1'b0;
                    done     <= 1'b1;
                end
            end
        end
    end

    assign busy = in_prog;
endmodule

`default_nettype wire
