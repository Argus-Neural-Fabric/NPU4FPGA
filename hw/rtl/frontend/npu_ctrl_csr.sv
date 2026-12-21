// One outstanding read and write. AW and W may arrive in either order.
module npu_ctrl_csr (
    input logic clk, rst_n,
    input logic [31:0] s_axil_awaddr, s_axil_wdata, s_axil_araddr,
    input logic [3:0] s_axil_wstrb,
    input logic s_axil_awvalid, s_axil_wvalid, s_axil_arvalid, s_axil_bready, s_axil_rready,
    output logic s_axil_awready, s_axil_wready, s_axil_arready, s_axil_bvalid, s_axil_rvalid,
    output logic [1:0] s_axil_bresp, s_axil_rresp,
    output logic [31:0] s_axil_rdata,
    input logic [31:0] status,
    input logic [31:0] perf [0:15],
    output logic start, cancel, overlap,
    output logic [39:0] reg_ddr_base,
    output logic [31:0] stream_off, count, ddr_limit
);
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
                    8'h1c: s_axil_rdata <= 32'h414e4631;
                    8'h20: s_axil_rdata <= ddr_limit;
                    8'h24: s_axil_rdata <= 32'h00010000;
                    default: s_axil_rdata <= s_axil_araddr[7:6] == 1 ? perf[s_axil_araddr[5:2]] : 0;
                endcase
            end
        end
    end
endmodule
