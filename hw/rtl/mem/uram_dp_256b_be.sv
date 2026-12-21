// =============================================================================
// uram_dp_256b_be.sv - 512KB (16384 x 256-bit) UltraRAM Dual-Port Memory
//                      with 32-bit Byte Write Enables & 2-Cycle Pipelined Read
//
// Maps cleanly to 16 x URAM288 on Zynq UltraScale+ (xck26):
//   - 4 parallel 64-bit URAM lanes x 4 deep (4 x 4096 = 16384 words)
//   - Port A: 256-bit Read (2-cycle latency via internal URAM OREG for 200+ MHz)
//   - Port B: 256-bit Byte-Masked Write (32-bit byte write enable)
//   - Zero BRAM usage, zero reset on data path for clean URAM288 inference.
// =============================================================================
`default_nettype none

module uram_lane_64b_be #(
    parameter int DEPTH  = 16384,
    parameter int ADDR_W = $clog2(DEPTH)
)(
    input  wire               clk,
    input  wire               en_a,
    input  wire [ADDR_W-1:0]  addr_a,
    output logic [63:0]       dout_a,

    input  wire               en_b,
    input  wire [7:0]         we_b,
    input  wire [ADDR_W-1:0]  addr_b,
    input  wire [63:0]        din_b
);
    // Split 16384x64 into 4 independent native 4096x64 URAM288 sub-banks
    // (cascade_height = 1) to eliminate the 4-deep URAM cascade critical path
    // while keeping the exact same 48-URAM footprint and 2-cycle read latency.
    localparam int SUB_DEPTH = 4096;
    localparam int SUB_AW    = 12;
    localparam int NUM_SUB   = (DEPTH + SUB_DEPTH - 1) / SUB_DEPTH;
    localparam int SEL_W     = (NUM_SUB > 1) ? $clog2(NUM_SUB) : 1;

    logic [63:0]                          sub_dout [0:NUM_SUB-1];
    (* keep = "true", max_fanout = 32 *) logic [SEL_W-1:0] sel_r0 = '0, sel_r1 = '0;

    wire [SUB_AW-1:0] sub_addr_a = addr_a[SUB_AW-1:0];
    wire [SUB_AW-1:0] sub_addr_b = addr_b[SUB_AW-1:0];
    wire [SEL_W-1:0]  sel_a      = (NUM_SUB > 1) ? addr_a[ADDR_W-1:SUB_AW] : '0;
    wire [SEL_W-1:0]  sel_b      = (NUM_SUB > 1) ? addr_b[ADDR_W-1:SUB_AW] : '0;

    genvar s;
    generate
        for (s = 0; s < NUM_SUB; s++) begin : g_sub
            (* ram_style = "ultra", cascade_height = 1 *)
            logic [63:0] mem [0:SUB_DEPTH-1];
            logic [63:0] q_a, q_a_r1;

            always_ff @(posedge clk) begin
                // Absorbs q_a_r1 into URAM288 built-in OREG_A for 300+ MHz CLK->Q!
                if (en_a)
                    q_a <= mem[sub_addr_a];
                q_a_r1 <= q_a;

                if (en_b && (sel_b == SEL_W'(s))) begin
                    for (int b = 0; b < 8; b++) begin
                        if (we_b[b])
                            mem[sub_addr_b][b*8 +: 8] <= din_b[b*8 +: 8];
                    end
                end
            end

            assign sub_dout[s] = q_a_r1;
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (en_a)
            sel_r0 <= sel_a;
        sel_r1 <= sel_r0;
    end

    assign dout_a = sub_dout[sel_r1];
endmodule


module uram_dp_256b_be #(
    parameter int DEPTH  = 16384,
    parameter int ADDR_W = $clog2(DEPTH)
)(
    input  wire                clk,
    // Port A: 256-bit Read (2-cycle latency)
    input  wire                en_a,
    input  wire [ADDR_W-1:0]   addr_a,
    output logic [255:0]       dout_a,

    // Port B: 256-bit Byte-Masked Write
    input  wire                en_b,
    input  wire [31:0]         we_b,
    input  wire [ADDR_W-1:0]   addr_b,
    input  wire [255:0]        din_b
);
    // Per-lane replicated Port B pipeline stage (eliminates cross-column ADDR_B fanout)
    logic [31:0]       write_mask = '0;
    (* keep = "true" *) logic [ADDR_W-1:0] write_addr [0:3];
    logic [255:0]      write_data;
    always_ff @(posedge clk) begin
        write_mask <= en_b ? we_b : '0;
        for (int l = 0; l < 4; l++)
            write_addr[l] <= addr_b;
        write_data <= din_b;
    end

    genvar lane;
    generate
        for (lane = 0; lane < 4; lane++) begin : g_lane
            uram_lane_64b_be #(
                .DEPTH  (DEPTH),
                .ADDR_W (ADDR_W)
            ) u_lane (
                .clk    (clk),
                .en_a   (en_a),
                .addr_a (addr_a),
                .dout_a (dout_a[lane*64 +: 64]),
                .en_b   (1'b1),
                .we_b   (write_mask[lane*8 +: 8]),
                .addr_b (write_addr[lane]),
                .din_b  (write_data[lane*64 +: 64])
            );
        end
    endgenerate
endmodule

`default_nettype wire
