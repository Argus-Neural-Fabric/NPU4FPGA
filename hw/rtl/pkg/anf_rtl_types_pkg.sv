// =============================================================================
// anf_rtl_types_pkg.sv - Synthesizable Packed Command Types (Vivado 2023.2 Safe)
// -----------------------------------------------------------------------------
/**
 * @file   anf_rtl_types_pkg.sv
 * @brief  Packed command structs shared between `anf_npu_top` and the Conv,
 *         Vec, Repack, and DMA engines.
 * @warning [VIVADO-2023.2-SYNTH] Keep this package compiled BEFORE any module
 *          that imports it in `hw/fpga/kv260/tcl/rtl.tcl` and `verif/scripts/`.
 *          Do NOT expose `typedef struct packed` ports directly to Vivado Block
 *          Design; keep them strictly internal below `anf_npu_wrapper.v`.
 */
// =============================================================================
`default_nettype none

package anf_rtl_types_pkg;
    localparam int ANF_SB_AW  = 13;
    localparam int ANF_WGT_AW = 14;

    typedef struct packed {
        logic                  src0_bank;
        logic                  dst_bank;
        logic                  dp_rd_avail;
        logic [ANF_SB_AW-1:0]  src0_sbase;
        logic [ANF_WGT_AW-1:0] wgt_wbase;
        logic [ANF_SB_AW-1:0]  dst_sbase;
        logic [ANF_WGT_AW-1:0] bias_wbase;
        logic [7:0]            cin_blks;
        logic [7:0]            cout_blks;
        logic [7:0]            dst_c_blks;
        logic [15:0]           in_h;
        logic [15:0]           in_w;
        logic [15:0]           out_h;
        logic [15:0]           out_w;
        logic [7:0]            kh;
        logic [7:0]            kw;
        logic [7:0]            sh;
        logic [7:0]            sw;
        logic [7:0]            pad_top;
        logic [7:0]            pad_left;
        logic [7:0]            flags;
        logic [15:0]           imm;
    } anf_conv_cmd_t;

    typedef struct packed {
        logic [3:0]            mode;
        logic                  src0_bank;
        logic                  src1_bank;
        logic                  dst_bank;
        logic [ANF_SB_AW-1:0]  src0_sbase;
        logic [ANF_SB_AW-1:0]  src1_sbase;
        logic [ANF_SB_AW-1:0]  dst_sbase;
        logic [7:0]            c_blks;
        logic [15:0]           in_h;
        logic [15:0]           in_w;
        logic [15:0]           out_h;
        logic [15:0]           out_w;
        logic [7:0]            kh;
        logic [7:0]            kw;
        logic [7:0]            sh;
        logic [7:0]            sw;
        logic [7:0]            pad_top;
        logic [7:0]            pad_left;
        logic [15:0]           num_sb_words;
        logic [7:0]            flags;
    } anf_vec_cmd_t;

    typedef struct packed {
        logic [3:0]            mode;
        logic                  src_bank;
        logic                  dst_bank;
        logic [ANF_SB_AW-1:0]  src_sbase;
        logic [ANF_SB_AW-1:0]  dst_sbase;
        logic [7:0]            src_cb_off;
        logic [7:0]            dst_cb_off;
        logic [15:0]           height;
        logic [15:0]           width;
        logic [7:0]            scale_y;
        logic [7:0]            scale_x;
        logic [7:0]            src_step;
        logic [7:0]            dst_step;
        logic [7:0]            groups;
    } anf_repack_cmd_t;

    typedef struct packed {
        logic [31:0]           ddr_addr;
        logic [23:0]           sram_addr;
        logic [23:0]           length;
        logic                  strided;
        logic [31:0]           stride;
        logic [15:0]           count;
        logic [23:0]           block_len;
        logic [15:0]           w;
        logic [7:0]            cb;
        logic [15:0]           x0;
        logic [15:0]           y0;
        logic [7:0]            cb0;
        logic [7:0]            cb_start;
        logic [7:0]            cb_end;
        logic [5:0]            sub_op;
        logic [5:0]            op_flags;
        logic [2:0]            head_id;
    } anf_dma_cmd_t;
endpackage

`default_nettype wire
