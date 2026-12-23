`timescale 1ns / 1ps

interface anf_axi_rd_if #(
    parameter int ADDR_W = 40,
    parameter int DATA_W = 128,
    parameter int ID_W   = 4
)(
    input logic clk,
    input logic rst_n
);
    logic [ID_W-1:0]   arid;
    logic [ADDR_W-1:0] araddr;
    logic [7:0]        arlen;
    logic [2:0]        arsize;
    logic [1:0]        arburst;
    logic              arlock;
    logic [3:0]        arcache;
    logic [2:0]        arprot;
    logic [3:0]        arqos;
    logic              arvalid;
    logic              arready;

    logic [ID_W-1:0]   rid;
    logic [DATA_W-1:0] rdata;
    logic [1:0]        rresp;
    logic              rlast;
    logic              rvalid;
    logic              rready;
endinterface
