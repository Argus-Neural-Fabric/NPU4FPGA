// =============================================================================
// act_lut_64lane_8page.sv - 64-Lane Programmable INT8 Activation LUT
//
// Maps cleanly to 32 x RAMB18E2 (= 16 BRAM36 equivalent, 11.1% of KV260):
//   - 32 identical copies of 1024 x 16-bit True Dual-Port BRAM.
//   - Write mode: 8-cluster replicated write pipeline breaks 32-BRAM fanout
//     for 275-300+ MHz timing closure (129 cycles total).
//   - Lookup mode: Port A and Port B each serve 1 byte lane -> 2 lanes/copy x 32
//     copies = 64 lanes/cycle (4 pixels x 16 channels, 1-cycle read latency!).
// =============================================================================
`default_nettype none

module act_lut_64lane_8page #(
    parameter int AW = 14
)(
    input  wire            clk,
    input  wire            rst_n,

    input  wire [2:0]      lut_page,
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
    typedef enum logic [2:0] {IDLE, REQUEST, WAIT_RD, CAPTURE, WRITE, WRITE_DRAIN, FINISH} state_t;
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
                if (&ptr)           state <= WRITE_DRAIN;
                else if (&ptr[3:0]) state <= REQUEST;
            end
            WRITE_DRAIN: state <= FINISH;
            default: state <= IDLE;
        endcase
    end

    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] 8-Cluster BRAM Write & Bypass Mux Replication
    // -------------------------------------------------------------------------
    /**
     * @brief  Fan out LUT write control/address/data/page and bypass select
     *         across 8 `dont_touch` register clusters (each serving 4 of the
     *         32 RAMB18E2 primitives or 64 of the 512 output bypass bits).
     * @details Because write control is now pipelined by 1 cycle, the FSM
     *          MUST pass through `WRITE_DRAIN` before `FINISH` so the final
     *          word (`ptr == 7'd127`) commits to all 32 BRAMs before `done`.
     * @warning Do NOT remove `dont_touch`, merge clusters, or delete
     *          `WRITE_DRAIN`: removing clusters restores the 1->32 RAMB18E2
     *          route bottleneck; removing `WRITE_DRAIN` drops the last 2 bytes
     *          of every LUT page load!
     */
    // =========================================================================
    (* dont_touch = "yes" *) logic        wr_en_g   [0:7];
    (* dont_touch = "yes" *) logic [6:0]  wr_addr_g [0:7];
    (* dont_touch = "yes" *) logic [15:0] wr_data_g [0:7];
    (* dont_touch = "yes" *) logic [2:0]  page_g    [0:7];

    always_ff @(posedge clk) begin
        for (int g = 0; g < 8; g++) begin
            wr_en_g[g]   <= rst_n && (state == WRITE);
            wr_addr_g[g] <= ptr;
            wr_data_g[g] <= data[15:0];
            page_g[g]    <= lut_page;
        end
    end

    logic [511:0] lut_out;
    logic [511:0] bypass_r;
    (* dont_touch = "yes" *) logic bypass_en_g [0:7];

    always_ff @(posedge clk) begin
        bypass_r <= indices;
        for (int g = 0; g < 8; g++)
            bypass_en_g[g] <= bypass_en;
    end

    genvar k;
    generate
        for (k = 0; k < 32; k++) begin : g_lut
            localparam int G = k / 4;
            (* ram_style = "block" *) logic [15:0] entries [0:1023];
            logic [15:0] a, b;
            logic        la, lb;
            wire  [7:0]  ia     = indices[16*k +: 8];
            wire  [7:0]  ib     = indices[16*k+8 +: 8];
            // Explicitly mux Port A address (2 addresses total -> packs cleanly into 1 RAMB18E2!)
            wire  [6:0]  addr_a = wr_en_g[G] ? wr_addr_g[G] : ia[7:1];
            wire  [6:0]  addr_b = ib[7:1];

            always_ff @(posedge clk) begin
                if (wr_en_g[G])
                    entries[{page_g[G], addr_a}] <= wr_data_g[G];
                else
                    a <= entries[{page_g[G], addr_a}];
                if (!wr_en_g[G])
                    b <= entries[{page_g[G], addr_b}];
                la <= ia[0];
                lb <= ib[0];
            end

            assign lut_out[16*k +: 8]   = la ? a[15:8] : a[7:0];
            assign lut_out[16*k+8 +: 8] = lb ? b[15:8] : b[7:0];
        end
    endgenerate

    genvar bg;
    generate
        for (bg = 0; bg < 8; bg++) begin : g_byp_mux
            assign values[bg*64 +: 64] = bypass_en_g[bg] ? bypass_r[bg*64 +: 64] : lut_out[bg*64 +: 64];
        end
    endgenerate
endmodule

`default_nettype wire
