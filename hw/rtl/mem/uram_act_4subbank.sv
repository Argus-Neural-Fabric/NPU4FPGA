// =============================================================================
// uram_act_4subbank.sv - 512 KiB 4-SubBank Activation UltraRAM
//                        with True Dual-Port (TDP) Secondary Read for stride=2
//
// Physical Mapping on xck26 (KV260):
//   - 4 SubBanks x 128 KiB = 512 KiB per ACT Bank (16 x URAM288 total).
//   - Each SubBank = 8192 x 128-bit:
//       * 2 parallel 64-bit lanes x 2 independent native 4096x64 URAM288 blocks
//       * cascade_height = 1 (eliminates URAM cascade critical path, only 2:1 mux!)
//   - Port A (rd0): 4 x 128-bit independent reads per cycle (2-cycle latency).
//   - Port B (wr / rd1):
//       * In Write mode (wr_en[sb]=1): 128-bit byte-masked write.
//       * In TDP Read mode (wr_en[sb]=0, rd1_en[sb]=1): 4 x 128-bit secondary
//         independent reads per cycle (2-cycle latency) -> enables 1-cycle
//         4-pixel stride=2 fetching on any read-only ACT Bank with 0 extra URAM!
// =============================================================================
`default_nettype none

module uram_lane_64b_tdp #(
    parameter int DEPTH  = 8192,
    parameter int ADDR_W = $clog2(DEPTH)
)(
    input  wire               clk,

    // Port A: 64-bit Read (2-cycle latency)
    input  wire               en_a,
    input  wire [ADDR_W-1:0]  addr_a,
    output logic [63:0]       dout_a,

    // Port B: 64-bit Byte-Masked Write OR Secondary Read (2-cycle latency, NO_CHANGE TDP)
    input  wire               en_b,
    input  wire               wr_b,     // 1 => byte-masked write; 0 => secondary read
    input  wire [7:0]         we_b,
    input  wire [ADDR_W-1:0]  addr_b,
    input  wire [63:0]        din_b,
    output logic [63:0]       dout_b
);
    localparam int SUB_DEPTH = 4096;
    localparam int SUB_AW    = 12;
    localparam int NUM_SUB   = (DEPTH + SUB_DEPTH - 1) / SUB_DEPTH; // 2
    localparam int SEL_W     = (NUM_SUB > 1) ? $clog2(NUM_SUB) : 1;

    logic [63:0]      sub_dout_a [0:NUM_SUB-1];
    logic [63:0]      sub_dout_b [0:NUM_SUB-1];
    (* max_fanout = 32 *) logic [SEL_W-1:0] sel_a_r0 = '0, sel_a_r1 = '0;
    (* max_fanout = 32 *) logic [SEL_W-1:0] sel_b_r0 = '0, sel_b_r1 = '0;

    wire [SUB_AW-1:0] sub_addr_a = addr_a[SUB_AW-1:0];
    wire [SUB_AW-1:0] sub_addr_b = addr_b[SUB_AW-1:0];
    wire [SEL_W-1:0]  sel_a      = (NUM_SUB > 1) ? addr_a[ADDR_W-1:SUB_AW] : '0;
    wire [SEL_W-1:0]  sel_b      = (NUM_SUB > 1) ? addr_b[ADDR_W-1:SUB_AW] : '0;

    genvar s;
    generate
        for (s = 0; s < NUM_SUB; s++) begin : g_sub
            logic [63:0] q_a;
            logic [63:0] q_b;

            wire       sub_en_b = en_b && (sel_b == SEL_W'(s));
            wire [7:0] sub_we_b = wr_b ? we_b : 8'h00;

`ifdef SYNTHESIS
            // Xilinx UltraScale+ native 4096x64 URAM288 (cascade_height=1, TDP NO_CHANGE)
            // Guarantees exact 16 x URAM288 per 512 KiB ACT Bank, 0 RAMB36!
            xpm_memory_tdpram #(
                .ADDR_WIDTH_A            (SUB_AW),
                .ADDR_WIDTH_B            (SUB_AW),
                .AUTO_SLEEP_TIME         (0),
                .BYTE_WRITE_WIDTH_A      (64),
                .BYTE_WRITE_WIDTH_B      (8),
                .CASCADE_HEIGHT          (1),
                .CLOCKING_MODE           ("common_clock"),
                .ECC_MODE                ("no_ecc"),
                .MEMORY_INIT_FILE        ("none"),
                .MEMORY_INIT_PARAM       ("0"),
                .MEMORY_OPTIMIZATION     ("true"),
                .MEMORY_PRIMITIVE        ("ultra"),
                .MEMORY_SIZE             (SUB_DEPTH * 64),
                .MESSAGE_CONTROL         (0),
                .READ_DATA_WIDTH_A       (64),
                .READ_DATA_WIDTH_B       (64),
                .READ_LATENCY_A          (2),
                .READ_LATENCY_B          (2),
                .READ_RESET_VALUE_A      ("0"),
                .READ_RESET_VALUE_B      ("0"),
                .RST_MODE_A              ("SYNC"),
                .RST_MODE_B              ("SYNC"),
                .SIM_ASSERT_CHK          (0),
                .USE_EMBEDDED_CONSTRAINT (0),
                .USE_MEM_INIT            (0),
                .USE_MEM_INIT_MMI        (0),
                .WAKEUP_TIME             ("disable_sleep"),
                .WRITE_DATA_WIDTH_A      (64),
                .WRITE_DATA_WIDTH_B      (64),
                .WRITE_MODE_A            ("no_change"),
                .WRITE_MODE_B            ("no_change")
            ) u_uram288 (
                .clka           (clk),
                .clkb           (clk),
                .ena            (en_a),
                .enb            (sub_en_b),
                .wea            (1'b0),
                .web            (sub_we_b),
                .addra          (sub_addr_a),
                .addrb          (sub_addr_b),
                .dina           (64'd0),
                .dinb           (din_b),
                .douta          (q_a),
                .doutb          (q_b),
                .regcea         (1'b1),
                .regceb         (1'b1),
                .rsta           (1'b0),
                .rstb           (1'b0),
                .sleep          (1'b0),
                .injectdbiterra (1'b0),
                .injectdbiterrb (1'b0),
                .injectsbiterra (1'b0),
                .injectsbiterrb (1'b0),
                .dbiterra       (),
                .dbiterrb       (),
                .sbiterra       (),
                .sbiterrb       ()
            );
`else
            // Cycle-exact 2-cycle (array + URAM OREG) behavioral model for Verilator / xsim
            logic [63:0] mem [0:SUB_DEPTH-1];
            logic [63:0] q_a0, q_b0;
            always_ff @(posedge clk) begin
                if (en_a)
                    q_a0 <= mem[sub_addr_a];
                q_a <= q_a0;

                if (sub_en_b) begin
                    if (wr_b) begin
                        for (int b = 0; b < 8; b++) begin
                            if (we_b[b])
                                mem[sub_addr_b][b*8 +: 8] <= din_b[b*8 +: 8];
                        end
                    end else begin
                        q_b0 <= mem[sub_addr_b];
                    end
                end
                q_b <= q_b0;
            end
`endif

            assign sub_dout_a[s] = q_a;
            assign sub_dout_b[s] = q_b;
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (en_a)
            sel_a_r0 <= sel_a;
        sel_a_r1 <= sel_a_r0;

        if (en_b && !wr_b)
            sel_b_r0 <= sel_b;
        sel_b_r1 <= sel_b_r0;
    end

    assign dout_a = sub_dout_a[sel_a_r1];
    assign dout_b = sub_dout_b[sel_b_r1];
endmodule


module uram_act_4subbank #(
    parameter int SB_DEPTH = 8192,
    parameter int SB_AW    = $clog2(SB_DEPTH) // 13 bits -> 128 KiB/subbank, 512 KiB/bank
)(
    input  wire                clk,

    // Port A: 4 independent 128-bit primary reads (2-cycle latency)
    input  wire  [3:0]         rd0_en,
    input  wire  [SB_AW-1:0]   rd0_addr [0:3],
    output logic [127:0]       rd0_data [0:3],

    // Port B (Write): 4 independent 128-bit byte-masked writes (1-cycle registered)
    input  wire  [3:0]         wr_en,
    input  wire  [15:0]        wr_wstrb [0:3],
    input  wire  [SB_AW-1:0]   wr_addr  [0:3],
    input  wire  [127:0]       wr_data  [0:3],

    // Port B (Secondary Read for stride=2 TDP): valid only when wr_en[sb]==0
    input  wire  [3:0]         rd1_en,
    input  wire  [SB_AW-1:0]   rd1_addr [0:3],
    output logic [127:0]       rd1_data [0:3]
);
    // 1-cycle registered Port B Write stage (breaks cross-chip 5-way write mux -> URAM BWE/RDB_WR/DIN_B!)
    logic [3:0]        wr_en_q    = 4'b0000;
    logic [15:0]       wr_wstrb_q [0:3];
    (* keep = "true" *) logic [SB_AW-1:0] wr_addr_q [0:3][0:1];
    logic [127:0]      wr_data_q  [0:3];

    always_ff @(posedge clk) begin
        wr_en_q <= wr_en;
        for (int s = 0; s < 4; s++) begin
            wr_wstrb_q[s]   <= wr_wstrb[s];
            wr_addr_q[s][0] <= wr_addr[s];
            wr_addr_q[s][1] <= wr_addr[s];
            wr_data_q[s]    <= wr_data[s];
        end
    end

    genvar sb, lane;
    generate
        for (sb = 0; sb < 4; sb++) begin : g_sb
            for (lane = 0; lane < 2; lane++) begin : g_lane
                wire              pb_en   = wr_en_q[sb] | rd1_en[sb];
                wire              pb_wr   = wr_en_q[sb];
                wire [7:0]        pb_we   = wr_wstrb_q[sb][lane*8 +: 8];
                wire [SB_AW-1:0]  pb_addr = wr_en_q[sb] ? wr_addr_q[sb][lane] : rd1_addr[sb];

                uram_lane_64b_tdp #(
                    .DEPTH  (SB_DEPTH),
                    .ADDR_W (SB_AW)
                ) u_lane (
                    .clk    (clk),
                    .en_a   (rd0_en[sb]),
                    .addr_a (rd0_addr[sb]),
                    .dout_a (rd0_data[sb][lane*64 +: 64]),
                    .en_b   (pb_en),
                    .wr_b   (pb_wr),
                    .we_b   (pb_we),
                    .addr_b (pb_addr),
                    .din_b  (wr_data_q[sb][lane*64 +: 64]),
                    .dout_b (rd1_data[sb][lane*64 +: 64])
                );
            end
        end
    endgenerate
endmodule

`default_nettype wire
