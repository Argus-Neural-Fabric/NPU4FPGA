// =============================================================================
// anf_mem_if.sv - Single-Instance Synthesizable Interfaces (Vivado 2023.2 Safe)
// -----------------------------------------------------------------------------
/**
 * @file   anf_mem_if.sv
 * @brief  Internal SystemVerilog memory/DMA interfaces for `anf_npu_top` and
 *         its submodules, strictly adhering to the Vivado 2023.2 safe subset.
 * @warning [VIVADO-2023.2-SYNTH]
 *          1. NEVER instantiate arrays of interfaces passed across module
 *             boundaries via `modport` (triggers `[Synth 8-6038] cannot resolve
 *             hierarchical name` in Vivado 2023.2). Always use single named
 *             instances with packed 2D subbank arrays inside each interface.
 *          2. NEVER expose these `interface` ports on `anf_npu_wrapper.v` or
 *             directly to Vivado IP Integrator / Block Design (triggers
 *             `[IP_Flow 19-4824]` / `[IP_Flow 19-4837]`). Keep external top
 *             ports flat Verilog-2001 at `anf_npu_wrapper.v`.
 */
// =============================================================================
`default_nettype none

interface anf_act_rd_if #(
    parameter int SB_AW = 13
);
    logic                  bank;
    logic [3:0]            en;
    logic [3:0][SB_AW-1:0] addr;
    logic [3:0][127:0]     data;

    modport master (
        output bank, en, addr,
        input  data
    );
    modport slave (
        input  bank, en, addr,
        output data
    );
    modport bank_slave (
        input  en, addr,
        output data
    );
endinterface

interface anf_act_wr_if #(
    parameter int SB_AW = 13
);
    logic                  bank;
    logic [3:0]            en;
    logic [3:0][15:0]      wstrb;
    logic [3:0][SB_AW-1:0] addr;
    logic [3:0][127:0]     data;

    modport master (
        output bank, en, wstrb, addr, data
    );
    modport slave (
        input  bank, en, wstrb, addr, data
    );
    modport bank_slave (
        input  en, wstrb, addr, data
    );
endinterface

interface anf_wgt_rd_if #(
    parameter int WGT_AW = 14
);
    logic              en;
    logic [WGT_AW-1:0] waddr;
    logic [255:0]      data;

    modport master (
        output en, waddr,
        input  data
    );
    modport slave (
        input  en, waddr,
        output data
    );
endinterface

interface anf_wgt_wr_if #(
    parameter int WGT_AW = 14
);
    logic              en;
    logic [WGT_AW-1:0] waddr;
    logic [31:0]       wstrb;
    logic [255:0]      data;

    modport master (
        output en, waddr, wstrb, data
    );
    modport slave (
        input  en, waddr, wstrb, data
    );
endinterface

interface anf_ext_lut_if;
    logic         en;
    logic [511:0] indices;
    logic [511:0] values;

    modport master (
        output en, indices,
        input  values
    );
    modport slave (
        input  en, indices,
        output values
    );
endinterface

interface anf_dma_rd_if #(
    parameter int AXI_ADDR_W = 40,
    parameter int AXI_DATA_W = 128
);
    logic                  cmd_valid;
    logic                  cmd_ready;
    logic [AXI_ADDR_W-1:0] cmd_addr;
    logic [23:0]           cmd_len;
    logic [3:0]            cmd_tag;
    logic                  data_valid;
    logic                  data_ready;
    logic [AXI_DATA_W-1:0] data_out;
    logic                  data_last;
    logic                  done;
    logic                  error;

    modport bridge (
        output cmd_valid, cmd_addr, cmd_len, cmd_tag, data_ready,
        input  cmd_ready, data_valid, data_out, data_last, done, error
    );
    modport master (
        input  cmd_valid, cmd_addr, cmd_len, cmd_tag, data_ready,
        output cmd_ready, data_valid, data_out, data_last, done, error
    );
endinterface

interface anf_dma_wr_if #(
    parameter int AXI_ADDR_W = 40,
    parameter int AXI_DATA_W = 128
);
    logic                  cmd_valid;
    logic                  cmd_ready;
    logic [AXI_ADDR_W-1:0] cmd_addr;
    logic [23:0]           cmd_len;
    logic [3:0]            cmd_tag;
    logic                  data_valid;
    logic                  data_ready;
    logic [AXI_DATA_W-1:0] data_in;
    logic                  data_last;
    logic                  done;
    logic                  error;

    modport bridge (
        output cmd_valid, cmd_addr, cmd_len, cmd_tag, data_valid, data_in, data_last,
        input  cmd_ready, data_ready, done, error
    );
    modport master (
        input  cmd_valid, cmd_addr, cmd_len, cmd_tag, data_valid, data_in, data_last,
        output cmd_ready, data_ready, done, error
    );
endinterface

`default_nettype wire
