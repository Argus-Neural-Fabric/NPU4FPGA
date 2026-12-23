module npu_ifetch_ring (
    input logic clk, rst_n, start, abort_i,
    input logic [39:0] base,
    input logic [31:0] count,
    output logic [39:0] addr,
    output logic [7:0] len,
    output logic request,
    input logic grant,
    input logic beat, last,
    input logic [127:0] data,
    output logic valid, idle, error,
    output logic [255:0] word_o,
    input logic consume
);
    logic [9:0] head, tail, reserved;
    logic [31:0] remaining;
    logic [6:0] inflight;
    logic [127:0] lower;
    logic second;
    // =========================================================================
    // [TIMING-CRITICAL @ 300 MHz] Pre-Registered Burst Length (`n_q`, `len_q`)
    // -------------------------------------------------------------------------
    /**
     * @brief  Latch burst instruction count `n_q` and AXI `arlen` (`len_q`) at
     *         the cycle `request` rises, and use bit-OR clamp for `batch`.
     * @details In v1.0.0, `remaining -> batch -> n -> len/addr/reserved` ran
     *          combinationally on `take` (14 logic levels, worst post-synth
     *          path at 250 MHz). Pre-registering `n_q`/`len_q` when `!request`
     *          cuts the grant-to-update path cleanly and requires `!request`
     *          guard so `n_q`/`len_q` remain stable until `grant`.
     * @warning Do NOT remove the `!request` guard or compute `len`/`remaining`
     *          directly from combinational `n` on `take`.
     */
    // =========================================================================
    logic [5:0] n_q;
    logic [7:0] len_q;
    wire [7:0] room = 8'd128-{1'b0,addr[11:5]};
    wire [5:0] batch = (|remaining[31:6] || remaining[5]) ? 6'd32 : remaining[5:0];
    wire [5:0] n = room < {2'b0,batch} ? room[5:0] : batch;
    wire [9:0] occupancy = reserved-head;
    wire take = request && grant;
    wire put = beat && second;
    wire pop = (head != tail) && (!valid || consume);
    assign idle = inflight == 0 && !request;
    assign len = len_q;

    always_ff @(posedge clk) begin
        if (!rst_n || start) begin
            addr <= base;
            remaining <= start ? count : 0;
            head <= 0;
            tail <= 0;
            reserved <= 0;
            inflight <= 0;
            second <= 0;
            request <= 0;
            n_q <= 0;
            len_q <= 0;
            valid <= 0;
            error <= 0;
        end else begin
            if (abort_i) remaining <= request && !grant ? remaining : 0;
            if (take) begin
                remaining <= abort_i ? 0 : remaining-{26'b0,n_q};
                addr <= addr+{29'b0,n_q,5'b0};
                reserved <= reserved+{4'b0,n_q};
                request <= 0;
            end else if (!abort_i && !request && occupancy <= 480 && remaining != 0 && inflight < 8) begin
                request <= 1;
                n_q <= n;
                len_q <= {1'b0,n,1'b0}-1'b1;
            end
            case ({take,beat && last})
                2'b10: inflight <= inflight+1'b1;
                2'b01: inflight <= inflight-1'b1;
                default: ;
            endcase
            if (beat) begin
                second <= !second;
                lower <= data;
                if (last && !second) error <= 1;
            end
            if (put) tail <= tail+1'b1;
            if (pop) head <= head+1'b1;
            if (!valid || consume) valid <= pop;
        end
    end

`ifdef VERILATOR
    logic [255:0] buffer [0:511];
    always_ff @(posedge clk) begin
        if (put) buffer[tail[8:0]] <= {data,lower};
        if (pop) word_o <= buffer[head[8:0]];
    end
`else
    xpm_memory_sdpram #(
        .MEMORY_SIZE(131072), .MEMORY_PRIMITIVE("block"), .CLOCKING_MODE("common_clock"),
        .ADDR_WIDTH_A(9), .ADDR_WIDTH_B(9), .WRITE_DATA_WIDTH_A(256),
        .BYTE_WRITE_WIDTH_A(256), .READ_DATA_WIDTH_B(256), .READ_LATENCY_B(1),
        .WRITE_MODE_B("read_first"), .USE_MEM_INIT(0)
    ) ring (
        .clka(clk), .clkb(clk), .ena(put), .wea(put), .addra(tail[8:0]), .dina({data,lower}),
        .enb(pop), .addrb(head[8:0]), .doutb(word_o), .rstb(1'b0), .regceb(1'b1),
        .sleep(1'b0), .injectsbiterra(1'b0), .injectdbiterra(1'b0),
        .sbiterrb(), .dbiterrb()
    );
`endif
endmodule
