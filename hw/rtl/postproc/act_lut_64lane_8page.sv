// =============================================================================
// act_lut_64lane_8page.sv - 64-Lane Programmable INT8 Activation LUT
//
// Maps cleanly to 32 x RAMB18E2 (= 16 BRAM36 equivalent, 11.1% of KV260):
//   - 32 identical copies of 1024 x 16-bit True Dual-Port BRAM.
//   - Write mode: Port A writes 2 bytes/cycle (128 cycles total from 8 x 256-bit
//     WGT_URAM words).
//   - Lookup mode: Port A and Port B each serve 1 byte lane -> 2 lanes/copy x 32
//     copies = 64 lanes/cycle (4 pixels x 16 channels, 1-cycle read latency!).
// =============================================================================
`default_nettype none

module act_lut_64lane_8page #(
    parameter int AW = 14
)(
    input  wire            clk,
    input  wire            rst_n,

    input wire [2:0] lut_page,
    // Table load interface from WGT_URAM (8 x 256-bit words -> 256 bytes)
    input  wire            start,
    input  wire [AW-1:0]   base,
    output wire            rd_en,
    output wire [AW-1:0]   rd_addr,
    input  wire [255:0]    rd_data,
    output wire            done,

    // 64-lane lookup interface (1-cycle latency; bypass_en=1 passes indices through)
    input  wire            bypass_en,
    input  wire [511:0]    indices,
    output logic [511:0]   values
);
    typedef enum logic [2:0] {IDLE, REQUEST, WAIT_RD, CAPTURE, WRITE, FINISH} state_t;
    state_t state;
    logic [6:0]    ptr;
    logic [AW-1:0] r_base;
    logic [255:0]  data;

    assign rd_en   = (state == REQUEST);
    assign rd_addr = r_base + AW'(ptr[6:4]);
    assign done    = (state == FINISH);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state  <= IDLE;
            ptr    <= '0;
            r_base <= '0;
            data   <= '0;
        end else case (state)
            IDLE: if (start) begin
                ptr    <= '0;
                r_base <= base;
                state  <= REQUEST;
            end
            REQUEST: state <= WAIT_RD;
            WAIT_RD: state <= CAPTURE;
            CAPTURE: begin
                data  <= rd_data;
                state <= WRITE;
            end
            WRITE: begin
                data <= data >> 16;
                ptr  <= ptr + 7'd1;
                if (&ptr)           state <= FINISH;
                else if (&ptr[3:0]) state <= REQUEST;
            end
            default: state <= IDLE;
        endcase
    end

    logic [511:0] lut_out;
    logic [511:0] bypass_r;
    logic         bypass_en_r;

    always_ff @(posedge clk) begin
        bypass_r    <= indices;
        bypass_en_r <= bypass_en;
    end

    genvar k;
    generate
        for (k = 0; k < 32; k++) begin : g_lut
            (* ram_style = "block" *) logic [15:0] entries [0:1023];
            logic [15:0] a, b;
            logic        la, lb;
            wire  [7:0]  ia     = indices[16*k +: 8];
            wire  [7:0]  ib     = indices[16*k+8 +: 8];
            // Explicitly mux Port A address (2 addresses total -> packs cleanly into 1 RAMB18E2!)
            wire  [6:0]  addr_a = (state == WRITE) ? ptr : ia[7:1];
            wire  [6:0]  addr_b = ib[7:1];

            always_ff @(posedge clk) begin
                if (state == WRITE)
                    entries[{lut_page,addr_a}] <= data[15:0];
                else
                    a <= entries[{lut_page,addr_a}];
                if (state != WRITE)
                    b <= entries[{lut_page,addr_b}];
                la <= ia[0];
                lb <= ib[0];
            end

            assign lut_out[16*k +: 8]   = la ? a[15:8] : a[7:0];
            assign lut_out[16*k+8 +: 8] = lb ? b[15:8] : b[7:0];
        end
    endgenerate

    assign values = bypass_en_r ? bypass_r : lut_out;
endmodule

`default_nettype wire
