`timescale 1ns / 1ps

module tb_anf_npu_top;
    import uvm_pkg::*;
    `include "uvm_macros.svh"
    import anf_uvm_pkg::*;

    `ifndef ANF_ENABLE_2X
        `define ANF_ENABLE_2X 0
    `endif
    localparam int TB_ENABLE_2X = `ANF_ENABLE_2X;

    // Coincident MMCM-style 1x (250 MHz, 4 ns) & 2x (500 MHz, 2 ns) clocks
    logic clk    = 1'b0;
    logic clk_2x = 1'b0;
    int   clk_tick = 0;
    always begin
        #1.0;
        clk_tick++;
        case (clk_tick & 3)
            0: begin clk = 1'b0; clk_2x = 1'b0; end
            1: begin clk = 1'b1; clk_2x = 1'b1; end
            2: begin clk = 1'b1; clk_2x = 1'b0; end
            3: begin clk = 1'b0; clk_2x = 1'b1; end
        endcase
    end

    anf_ctrl_if   ctrl_if (.clk(clk));
    anf_axil_if   axil_if (.clk(clk), .rst_n(ctrl_if.rst_n));
    anf_axi_rd_if #(.ADDR_W(40), .DATA_W(128), .ID_W(4)) rd_if (.clk(clk), .rst_n(ctrl_if.rst_n));
    anf_axi_wr_if #(.ADDR_W(40), .DATA_W(128), .ID_W(4)) wr_if (.clk(clk), .rst_n(ctrl_if.rst_n));

    anf_npu_top #(
        .AXI_ADDR_W      (40),
        .AXI_DATA_W      (128),
        .AXI_ID_W        (4),
        .SB_DEPTH        (8192),
        .WGT_DEPTH       (16384),
        .MAX_OUTSTANDING (8),
        .BUILD_ENABLE_2X (TB_ENABLE_2X)
    ) dut (
        .clk             (clk),
        .clk_2x          (clk_2x),
        .rst_n           (ctrl_if.rst_n),

        // AXI4-Lite Slave
        .s_axil_awaddr   (axil_if.awaddr),
        .s_axil_awvalid  (axil_if.awvalid),
        .s_axil_awready  (axil_if.awready),
        .s_axil_wdata    (axil_if.wdata),
        .s_axil_wstrb    (axil_if.wstrb),
        .s_axil_wvalid   (axil_if.wvalid),
        .s_axil_wready   (axil_if.wready),
        .s_axil_bresp    (axil_if.bresp),
        .s_axil_bvalid   (axil_if.bvalid),
        .s_axil_bready   (axil_if.bready),
        .s_axil_araddr   (axil_if.araddr),
        .s_axil_arvalid  (axil_if.arvalid),
        .s_axil_arready  (axil_if.arready),
        .s_axil_rdata    (axil_if.rdata),
        .s_axil_rresp    (axil_if.rresp),
        .s_axil_rvalid   (axil_if.rvalid),
        .s_axil_rready   (axil_if.rready),

        // AXI4 Read Master (HP0)
        .m_axi_arid      (rd_if.arid),
        .m_axi_araddr    (rd_if.araddr),
        .m_axi_arlen     (rd_if.arlen),
        .m_axi_arsize    (rd_if.arsize),
        .m_axi_arburst   (rd_if.arburst),
        .m_axi_arlock    (rd_if.arlock),
        .m_axi_arcache   (rd_if.arcache),
        .m_axi_arprot    (rd_if.arprot),
        .m_axi_arqos     (rd_if.arqos),
        .m_axi_arvalid   (rd_if.arvalid),
        .m_axi_arready   (rd_if.arready),
        .m_axi_rid       (rd_if.rid),
        .m_axi_rdata     (rd_if.rdata),
        .m_axi_rresp     (rd_if.rresp),
        .m_axi_rlast     (rd_if.rlast),
        .m_axi_rvalid    (rd_if.rvalid),
        .m_axi_rready    (rd_if.rready),

        // AXI4 Write Master (HP1)
        .m_axi_awid      (wr_if.awid),
        .m_axi_awaddr    (wr_if.awaddr),
        .m_axi_awlen     (wr_if.awlen),
        .m_axi_awsize    (wr_if.awsize),
        .m_axi_awburst   (wr_if.awburst),
        .m_axi_awlock    (wr_if.awlock),
        .m_axi_awcache   (wr_if.awcache),
        .m_axi_awprot    (wr_if.awprot),
        .m_axi_awqos     (wr_if.awqos),
        .m_axi_awvalid   (wr_if.awvalid),
        .m_axi_awready   (wr_if.awready),
        .m_axi_wdata     (wr_if.wdata),
        .m_axi_wstrb     (wr_if.wstrb),
        .m_axi_wlast     (wr_if.wlast),
        .m_axi_wvalid    (wr_if.wvalid),
        .m_axi_wready    (wr_if.wready),
        .m_axi_bid       (wr_if.bid),
        .m_axi_bresp     (wr_if.bresp),
        .m_axi_bvalid    (wr_if.bvalid),
        .m_axi_bready    (wr_if.bready),

        .irq_done        (ctrl_if.irq_done)
    );

    initial begin
        ctrl_if.rst_n = 1'b0;
        uvm_config_db#(virtual anf_ctrl_if)::set(null, "*", "ctrl_vif", ctrl_if);
        uvm_config_db#(virtual anf_axil_if)::set(null, "uvm_test_top.env.axil_agent*", "vif", axil_if);
        uvm_config_db#(virtual anf_axi_rd_if)::set(null, "uvm_test_top.env.rd_slave", "vif", rd_if);
        uvm_config_db#(virtual anf_axi_wr_if)::set(null, "uvm_test_top.env.wr_slave", "vif", wr_if);
        run_test("anf_smoke_test");
    end
endmodule
