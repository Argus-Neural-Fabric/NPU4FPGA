set rtl_dir [file normalize [file join [file dirname [info script]] ../../../rtl]]
set sv_files {}
foreach name {
    pkg/anf_version_pkg.sv
    pkg/anf_isa_pkg.sv
    pkg/anf_rtl_types_pkg.sv
    if/anf_mem_if.sv
    mem/act_4pix_fetcher.sv
    postproc/act_lut_64lane_8page.sv
    axi/nhwc16_dma_subbank_bridge.sv
    postproc/nhwc_repack.sv
    postproc/nhwc_vec_engine.sv
    axi/npu_axi_rd_arb.sv
    axi/npu_axi_rd_master.sv
    axi/npu_axi_wr_master.sv
    frontend/npu_ctrl_csr.sv
    frontend/npu_dae_decode.sv
    frontend/npu_dae_sched.sv
    axi/nhwc_anchor_compactor.sv
    axi/npu_data_bridge.sv
    frontend/npu_ifetch_ring.sv
    top/anf_npu_top.sv
    mem/uram_act_4subbank.sv
    mem/uram_dp_256b_be.sv
    compute/ws_conv_engine.sv
    compute/ws_conv_engine_2x.sv
    compute/ws_dsp_dual_mac.sv
    compute/ws_dsp_dual_mac_2x.sv
    postproc/ws_epilogue_64lane.sv
    postproc/ws_epilogue_64lane_2x.sv
    compute/ws_systolic_pp2_16x16.sv
    compute/ws_systolic_pp2_16x16_2x.sv
    compute/ws_systolic_pp4_16x16.sv
    compute/ws_systolic_pp4_16x16_2x.sv
} {
    set path [file join $rtl_dir $name]
    if {![file isfile $path]} { error "Missing RTL source: $path" }
    lappend sv_files $path
}
