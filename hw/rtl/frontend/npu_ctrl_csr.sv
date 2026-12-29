// One outstanding read and write. AW and W may arrive in either order.
module npu_ctrl_csr
    import anf_version_pkg::*;
#(
    parameter int BUILD_GIT_HI   = 0,
    parameter int BUILD_GIT_LO   = 0,
    parameter int BUILD_FREQ_MHZ = 250,
    parameter int BUILD_BOARD_ID  = 1,
    parameter int BUILD_DUAL_HP   = 1,
    parameter int BUILD_USE_MMCM  = 0,
    parameter int BUILD_ENABLE_2X = 0
)(
    input logic clk, rst_n,
    input logic [31:0] s_axil_awaddr, s_axil_wdata, s_axil_araddr,
    input logic [3:0] s_axil_wstrb,
    input logic s_axil_awvalid, s_axil_wvalid, s_axil_arvalid, s_axil_bready, s_axil_rready,
    output logic s_axil_awready, s_axil_wready, s_axil_arready, s_axil_bvalid, s_axil_rvalid,
    output logic [1:0] s_axil_bresp, s_axil_rresp,
    output logic [31:0] s_axil_rdata,
    input logic [31:0] status,
    input logic [31:0] perf [0:15],
    input logic [31:0] perf_2x [0:3],
    input logic [31:0] compact_status,
    output logic [31:0] compact_threshold,
    output logic start, cancel, overlap,
    output logic [39:0] reg_ddr_base,
    output logic [31:0] stream_off, count, ddr_limit
);
    // Compile-time read-only hardware fingerprint CSRs (zero timing impact)
    localparam logic [31:0] REG_ABI_CAPS_VAL =
        ANF_BASE_ABI_CAPS |
        ((BUILD_DUAL_HP   != 0) ? ANF_CAP_DUAL_HP     : 32'd0) |
        ((BUILD_USE_MMCM  != 0) ? ANF_CAP_MMCM_CLK    : 32'd0) |
        ((BUILD_ENABLE_2X != 0) ? ANF_CAP_DUAL_CLK_2X : 32'd0);
    localparam logic [31:0] REG_BUILD_GIT_VAL = {16'(BUILD_GIT_HI), 16'(BUILD_GIT_LO)};
    localparam logic [31:0] REG_BUILD_META_VAL = {
        16'(BUILD_FREQ_MHZ),
        8'(BUILD_BOARD_ID),
        5'd0,
        (BUILD_ENABLE_2X != 0) ? 1'b1 : 1'b0,
        (BUILD_USE_MMCM  != 0) ? 1'b1 : 1'b0,
        (BUILD_DUAL_HP   != 0) ? 1'b1 : 1'b0
    };
    logic have_addr, have_data;
    logic [7:0] offset;
    logic [31:0] payload, mask;
    wire writable = !status[1] && !start;
    assign s_axil_awready = !have_addr && !s_axil_bvalid;
    assign s_axil_wready = !have_data && !s_axil_bvalid;
    assign s_axil_arready = !s_axil_rvalid;
    assign s_axil_bresp = 0;
    assign s_axil_rresp = 0;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            start <= 0;
            cancel <= 0;
            have_addr <= 0;
            have_data <= 0;
            s_axil_bvalid <= 0;
            s_axil_rvalid <= 0;
            compact_threshold <= 0;
            reg_ddr_base <= 0;
            stream_off <= 32'h00100000;
            ddr_limit <= 0;
            count <= 0;
            overlap <= 1;
        end else begin
            start <= 0;
            cancel <= 0;
            if (s_axil_bready) s_axil_bvalid <= 0;
            if (s_axil_rready) s_axil_rvalid <= 0;
            if (s_axil_awready && s_axil_awvalid) begin
                offset <= s_axil_awaddr[7:0];
                have_addr <= 1;
            end
            if (s_axil_wready && s_axil_wvalid) begin
                payload <= s_axil_wdata;
                for (int i=0; i<4; i++) mask[8*i+:8] <= {8{s_axil_wstrb[i]}};
                have_data <= 1;
            end
            if (have_addr && have_data) begin
                have_addr <= 0;
                have_data <= 0;
                s_axil_bvalid <= 1;
                if (offset == 0 && mask[0]) begin
                    start <= writable && payload[0];
                    cancel <= status[1] && payload[1];
                end
                if (writable) case (offset)
                    8'h08: reg_ddr_base[31:0] <= (reg_ddr_base[31:0] & ~mask) | (payload & mask);
                    8'h0c: if (mask[0]) reg_ddr_base[39:32] <= payload[7:0];
                    8'h10: count <= (count & ~mask) | (payload & mask);
                    8'h14: stream_off <= (stream_off & ~mask) | (payload & mask);
                    8'h18: if (mask[0]) overlap <= payload[0];
                    8'h38: compact_threshold <= (compact_threshold & ~mask) | (payload & mask);
                    8'h20: ddr_limit <= (ddr_limit & ~mask) | (payload & mask);
                    default: ;
                endcase
            end
            if (s_axil_arvalid && s_axil_arready) begin
                s_axil_rvalid <= 1;
                case (s_axil_araddr[7:0])
                    8'h04: s_axil_rdata <= status;
                    8'h08: s_axil_rdata <= reg_ddr_base[31:0];
                    8'h0c: s_axil_rdata <= {24'd0,reg_ddr_base[39:32]};
                    8'h10: s_axil_rdata <= count;
                    8'h14: s_axil_rdata <= stream_off;
                    8'h18: s_axil_rdata <= {31'b0,overlap};
                    8'h1c: s_axil_rdata <= ANF_HW_SIGNATURE;
                    8'h20: s_axil_rdata <= ddr_limit;
                    8'h24: s_axil_rdata <= ANF_HW_VERSION;
                    8'h28: s_axil_rdata <= REG_ABI_CAPS_VAL;
                    8'h2c: s_axil_rdata <= ANF_ISA_COMPAT;
                    8'h30: s_axil_rdata <= REG_BUILD_GIT_VAL;
                    8'h38: s_axil_rdata <= compact_threshold;
                    8'h3c: s_axil_rdata <= compact_status;
                    8'h34: s_axil_rdata <= REG_BUILD_META_VAL;
                    8'h80: s_axil_rdata <= perf_2x[0];
                    8'h84: s_axil_rdata <= perf_2x[1];
                    8'h88: s_axil_rdata <= perf_2x[2];
                    8'h8c: s_axil_rdata <= perf_2x[3];
                    default: s_axil_rdata <= s_axil_araddr[7:6] == 1 ? perf[s_axil_araddr[5:2]] : 0;
                endcase
            end
        end
    end
endmodule
