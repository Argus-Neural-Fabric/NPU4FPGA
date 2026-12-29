// =============================================================================
// anf_npu_wrapper.v - Verilog-2001 Wrapper for Vivado IP Integrator
// Instantiates SystemVerilog anf_npu_top (PP=4x16x16 WP486 Dual-MAC +
// 48-URAM 4-SubBank TDP + Dual Multi-Outstanding 128-bit AXI4 Read/Write Masters).
// =============================================================================
`timescale 1ns / 1ps

module anf_npu_wrapper #(
    parameter integer AXI_ADDR_W      = 40,
    parameter integer AXI_DATA_W      = 128,
    parameter integer AXI_ID_W        = 4,
    parameter integer MAX_OUTSTANDING = 8,
    parameter integer BUILD_GIT_HI    = 0,
    parameter integer BUILD_GIT_LO    = 0,
    parameter integer BUILD_FREQ_MHZ  = 250,
    parameter integer BUILD_BOARD_ID  = 1,
    parameter integer BUILD_DUAL_HP   = 1,
    parameter integer BUILD_USE_MMCM  = 0,
    parameter integer BUILD_ENABLE_2X = 0
)(
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axil:m_axi_rd:m_axi_wr, ASSOCIATED_RESET rst_n" *)
    input  wire                     clk,

    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk_2x CLK" *)
    input  wire                     clk_2x,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                     rst_n,

    // AXI4-Lite Slave (Control Plane)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWADDR" *)  input  wire [31:0]              s_axil_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWVALID" *) input  wire                     s_axil_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWREADY" *) output wire                     s_axil_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WDATA" *)   input  wire [31:0]              s_axil_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WSTRB" *)   input  wire [3:0]               s_axil_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WVALID" *)  input  wire                     s_axil_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WREADY" *)  output wire                     s_axil_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BRESP" *)   output wire [1:0]               s_axil_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BVALID" *)  output wire                     s_axil_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BREADY" *)  input  wire                     s_axil_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARADDR" *)  input  wire [31:0]              s_axil_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARVALID" *) input  wire                     s_axil_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARREADY" *) output wire                     s_axil_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RDATA" *)   output wire [31:0]              s_axil_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RRESP" *)   output wire [1:0]               s_axil_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RVALID" *)  output wire                     s_axil_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RREADY" *)  input  wire                     s_axil_rready,

    // AXI4 Read-Only Master (Data Read Plane -> S_AXI_HP0_FPD)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARID" *)    output wire [AXI_ID_W-1:0]    m_axi_rd_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARADDR" *)  output wire [AXI_ADDR_W-1:0]  m_axi_rd_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARLEN" *)   output wire [7:0]             m_axi_rd_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARSIZE" *)  output wire [2:0]             m_axi_rd_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARBURST" *) output wire [1:0]             m_axi_rd_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARLOCK" *)  output wire                   m_axi_rd_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARCACHE" *) output wire [3:0]             m_axi_rd_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARPROT" *)  output wire [2:0]             m_axi_rd_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARQOS" *)   output wire [3:0]             m_axi_rd_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARVALID" *) output wire                   m_axi_rd_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd ARREADY" *) input  wire                   m_axi_rd_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd RID" *)     input  wire [AXI_ID_W-1:0]    m_axi_rd_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd RDATA" *)   input  wire [AXI_DATA_W-1:0]  m_axi_rd_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd RRESP" *)   input  wire [1:0]             m_axi_rd_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd RLAST" *)   input  wire                   m_axi_rd_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd RVALID" *)  input  wire                   m_axi_rd_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_rd RREADY" *)  output wire                   m_axi_rd_rready,

    // AXI4 Write-Only Master (Data Write Plane -> S_AXI_HP1_FPD)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWID" *)    output wire [AXI_ID_W-1:0]    m_axi_wr_awid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWADDR" *)  output wire [AXI_ADDR_W-1:0]  m_axi_wr_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWLEN" *)   output wire [7:0]             m_axi_wr_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWSIZE" *)  output wire [2:0]             m_axi_wr_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWBURST" *) output wire [1:0]             m_axi_wr_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWLOCK" *)  output wire                   m_axi_wr_awlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWCACHE" *) output wire [3:0]             m_axi_wr_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWPROT" *)  output wire [2:0]             m_axi_wr_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWQOS" *)   output wire [3:0]             m_axi_wr_awqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWVALID" *) output wire                   m_axi_wr_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr AWREADY" *) input  wire                   m_axi_wr_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr WDATA" *)   output wire [AXI_DATA_W-1:0]  m_axi_wr_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr WSTRB" *)   output wire [AXI_DATA_W/8-1:0] m_axi_wr_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr WLAST" *)   output wire                   m_axi_wr_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr WVALID" *)  output wire                   m_axi_wr_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr WREADY" *)  input  wire                   m_axi_wr_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr BID" *)     input  wire [AXI_ID_W-1:0]    m_axi_wr_bid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr BRESP" *)   input  wire [1:0]             m_axi_wr_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr BVALID" *)  input  wire                   m_axi_wr_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_wr BREADY" *)  output wire                   m_axi_wr_bready,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq_done INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire                     irq_done
);

    anf_npu_top #(
        .AXI_ADDR_W      (AXI_ADDR_W),
        .AXI_DATA_W      (AXI_DATA_W),
        .AXI_ID_W        (AXI_ID_W),
        .MAX_OUTSTANDING (MAX_OUTSTANDING),
        .BUILD_GIT_HI    (BUILD_GIT_HI),
        .BUILD_GIT_LO    (BUILD_GIT_LO),
        .BUILD_FREQ_MHZ  (BUILD_FREQ_MHZ),
        .BUILD_BOARD_ID  (BUILD_BOARD_ID),
        .BUILD_DUAL_HP   (BUILD_DUAL_HP),
        .BUILD_USE_MMCM  (BUILD_USE_MMCM),
        .BUILD_ENABLE_2X (BUILD_ENABLE_2X)
    ) u_npu (
        .clk            (clk),
        .clk_2x         (clk_2x),
        .rst_n          (rst_n),
        .s_axil_awaddr  (s_axil_awaddr),
        .s_axil_awvalid (s_axil_awvalid),
        .s_axil_awready (s_axil_awready),
        .s_axil_wdata   (s_axil_wdata),
        .s_axil_wstrb   (s_axil_wstrb),
        .s_axil_wvalid  (s_axil_wvalid),
        .s_axil_wready  (s_axil_wready),
        .s_axil_bresp   (s_axil_bresp),
        .s_axil_bvalid  (s_axil_bvalid),
        .s_axil_bready  (s_axil_bready),
        .s_axil_araddr  (s_axil_araddr),
        .s_axil_arvalid (s_axil_arvalid),
        .s_axil_arready (s_axil_arready),
        .s_axil_rdata   (s_axil_rdata),
        .s_axil_rresp   (s_axil_rresp),
        .s_axil_rvalid  (s_axil_rvalid),
        .s_axil_rready  (s_axil_rready),
        .m_axi_arid     (m_axi_rd_arid),
        .m_axi_araddr   (m_axi_rd_araddr),
        .m_axi_arlen    (m_axi_rd_arlen),
        .m_axi_arsize   (m_axi_rd_arsize),
        .m_axi_arburst  (m_axi_rd_arburst),
        .m_axi_arlock   (m_axi_rd_arlock),
        .m_axi_arcache  (m_axi_rd_arcache),
        .m_axi_arprot   (m_axi_rd_arprot),
        .m_axi_arqos    (m_axi_rd_arqos),
        .m_axi_arvalid  (m_axi_rd_arvalid),
        .m_axi_arready  (m_axi_rd_arready),
        .m_axi_rid      (m_axi_rd_rid),
        .m_axi_rdata    (m_axi_rd_rdata),
        .m_axi_rresp    (m_axi_rd_rresp),
        .m_axi_rlast    (m_axi_rd_rlast),
        .m_axi_rvalid   (m_axi_rd_rvalid),
        .m_axi_rready   (m_axi_rd_rready),
        .m_axi_awid     (m_axi_wr_awid),
        .m_axi_awaddr   (m_axi_wr_awaddr),
        .m_axi_awlen    (m_axi_wr_awlen),
        .m_axi_awsize   (m_axi_wr_awsize),
        .m_axi_awburst  (m_axi_wr_awburst),
        .m_axi_awlock   (m_axi_wr_awlock),
        .m_axi_awcache  (m_axi_wr_awcache),
        .m_axi_awprot   (m_axi_wr_awprot),
        .m_axi_awqos    (m_axi_wr_awqos),
        .m_axi_awvalid  (m_axi_wr_awvalid),
        .m_axi_awready  (m_axi_wr_awready),
        .m_axi_wdata    (m_axi_wr_wdata),
        .m_axi_wstrb    (m_axi_wr_wstrb),
        .m_axi_wlast    (m_axi_wr_wlast),
        .m_axi_wvalid   (m_axi_wr_wvalid),
        .m_axi_wready   (m_axi_wr_wready),
        .m_axi_bid      (m_axi_wr_bid),
        .m_axi_bresp    (m_axi_wr_bresp),
        .m_axi_bvalid   (m_axi_wr_bvalid),
        .m_axi_bready   (m_axi_wr_bready),
        .irq_done       (irq_done)
    );
endmodule
