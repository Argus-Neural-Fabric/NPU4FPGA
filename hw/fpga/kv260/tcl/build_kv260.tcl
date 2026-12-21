# ==============================================================================
# build_kv260.tcl - Automated Vivado 2023.2 Build for NPU4FPGA (KV260)
#   PP=4 x ICP=16 x OCP=16 WP486 Dual-MAC (512 DSP48E2) + 64-Lane
#   Epilogue + 48-URAM 4-SubBank TDP + Dual Multi-Outstanding AXI (HP0 + HP1)
# Usage:
#   vivado -mode batch -source hw/fpga/kv260/tcl/build_kv260.tcl -tclargs [FREQ_MHZ] [DUAL_HP]
# ==============================================================================
set freq_mhz 250
set dual_hp  1
if { $argc >= 1 } { set freq_mhz [lindex $argv 0] }
if { $argc >= 2 } { set dual_hp  [lindex $argv 1] }
set attempt ""
if { $argc >= 3 } {
    set attempt "_[lindex $argv 2]"
    if {![regexp {^_[A-Za-z0-9_]+$} $attempt]} { error "Invalid attempt label" }
}
set hp_tag [expr {$dual_hp ? "dualhp" : "singlehp"}]
puts "=== Building NPU4FPGA (WP486 PP4x16x16 + 48-URAM TDP, ${hp_tag}) @ ${freq_mhz} MHz ==="

set script_dir [file dirname [file normalize [info script]]]
set root_dir   [file normalize "${script_dir}/../../../.."]
set build_dir  [file normalize [file join $root_dir build kv260]]
set proj_dir   [file join $build_dir "project_${hp_tag}_${freq_mhz}mhz${attempt}"]
set out_dir    [file join $build_dir "export${attempt}"]
file mkdir $out_dir
cd $build_dir

create_project -force anf_kv260 $proj_dir -part xck26-sfvc784-2LV-c
set_property board_part xilinx.com:kv260_som:part0:1.4 [current_project]
set_property XPM_LIBRARIES {XPM_MEMORY XPM_CDC XPM_FIFO} [current_project]

source [file join $script_dir rtl.tcl]
add_files -norecurse $sv_files
set_property file_type SystemVerilog [get_files $sv_files]
add_files -norecurse "${script_dir}/../wrapper/anf_npu_wrapper.v"
update_compile_order -fileset sources_1

create_bd_design "anf_kv260_bd"

create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} [get_bd_cells zynq_ultra_ps_e_0]

set use_mmcm [expr {$freq_mhz != 100 && $freq_mhz != 125 && $freq_mhz != 200 && $freq_mhz != 250}]
set ps_freq  [expr {$use_mmcm ? 100 : $freq_mhz}]
set ps_cfg [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__USE__IRQ0 {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $ps_freq \
]
if { $dual_hp } {
    lappend ps_cfg CONFIG.PSU__USE__S_AXI_GP3 {1} CONFIG.PSU__SAXIGP3__DATA_WIDTH {128}
}
set_property -dict $ps_cfg [get_bd_cells zynq_ultra_ps_e_0]

create_bd_cell -type module -reference anf_npu_wrapper npu_0

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps8_0
if { $use_mmcm } {
    puts "=== Using MMCM clk_wiz_0: pl_clk0 (99.999 MHz) -> ${freq_mhz} MHz ==="
    set pl0_hz [get_property CONFIG.FREQ_HZ [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]]
    set pl0_mhz [format "%.6f" [expr {$pl0_hz / 1.0e6}]]
    create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 clk_wiz_0
    set_property -dict [list \
        CONFIG.PRIMITIVE {MMCM} \
        CONFIG.PRIM_SOURCE {No_buffer} \
        CONFIG.PRIM_IN_FREQ $pl0_mhz \
        CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $freq_mhz \
        CONFIG.USE_RESET {false} \
        CONFIG.USE_LOCKED {true} \
    ] [get_bd_cells clk_wiz_0]
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins clk_wiz_0/clk_in1]
    connect_bd_net [get_bd_pins clk_wiz_0/locked] [get_bd_pins rst_ps8_0/dcm_locked]
    set sys_clk [get_bd_pins clk_wiz_0/clk_out1]
} else {
    set sys_clk [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]
}

connect_bd_net $sys_clk \
    [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
    [get_bd_pins rst_ps8_0/slowest_sync_clk] \
    [get_bd_pins npu_0/clk]
if { $dual_hp } {
    connect_bd_net $sys_clk [get_bd_pins zynq_ultra_ps_e_0/saxihp1_fpd_aclk]
}
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins rst_ps8_0/ext_reset_in]
connect_bd_net [get_bd_pins rst_ps8_0/peripheral_aresetn] [get_bd_pins npu_0/rst_n]
connect_bd_net [get_bd_pins npu_0/irq_done] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

# Control Plane (AXI4-Lite)
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_ctrl
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells smc_ctrl]
connect_bd_net $sys_clk [get_bd_pins smc_ctrl/aclk]
connect_bd_net [get_bd_pins rst_ps8_0/peripheral_aresetn] [get_bd_pins smc_ctrl/aresetn]
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] [get_bd_intf_pins smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI] [get_bd_intf_pins npu_0/s_axil]

# Data Plane Register Slices (decouples NPU DMA timing from PS HP ports)
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_register_slice:2.1 dma_slice_rd
set_property -dict [list CONFIG.REG_AR {1} CONFIG.REG_R {1}] [get_bd_cells dma_slice_rd]
connect_bd_net $sys_clk [get_bd_pins dma_slice_rd/aclk]
connect_bd_net [get_bd_pins rst_ps8_0/peripheral_aresetn] [get_bd_pins dma_slice_rd/aresetn]
connect_bd_intf_net [get_bd_intf_pins npu_0/m_axi_rd] [get_bd_intf_pins dma_slice_rd/S_AXI]

create_bd_cell -type ip -vlnv xilinx.com:ip:axi_register_slice:2.1 dma_slice_wr
set_property -dict [list CONFIG.REG_AW {1} CONFIG.REG_W {1} CONFIG.REG_B {1}] [get_bd_cells dma_slice_wr]
connect_bd_net $sys_clk [get_bd_pins dma_slice_wr/aclk]
connect_bd_net [get_bd_pins rst_ps8_0/peripheral_aresetn] [get_bd_pins dma_slice_wr/aresetn]
connect_bd_intf_net [get_bd_intf_pins npu_0/m_axi_wr] [get_bd_intf_pins dma_slice_wr/S_AXI]

if { $dual_hp } {
    create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_rd
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells smc_rd]
    connect_bd_net $sys_clk [get_bd_pins smc_rd/aclk]
    connect_bd_net [get_bd_pins rst_ps8_0/peripheral_aresetn] [get_bd_pins smc_rd/aresetn]
    connect_bd_intf_net [get_bd_intf_pins dma_slice_rd/M_AXI] [get_bd_intf_pins smc_rd/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_rd/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

    create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_wr
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells smc_wr]
    connect_bd_net $sys_clk [get_bd_pins smc_wr/aclk]
    connect_bd_net [get_bd_pins rst_ps8_0/peripheral_aresetn] [get_bd_pins smc_wr/aresetn]
    connect_bd_intf_net [get_bd_intf_pins dma_slice_wr/M_AXI] [get_bd_intf_pins smc_wr/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_wr/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP1_FPD]
} else {
    create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_data
    set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] [get_bd_cells smc_data]
    connect_bd_net $sys_clk [get_bd_pins smc_data/aclk]
    connect_bd_net [get_bd_pins rst_ps8_0/peripheral_aresetn] [get_bd_pins smc_data/aresetn]
    connect_bd_intf_net [get_bd_intf_pins dma_slice_rd/M_AXI] [get_bd_intf_pins smc_data/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins dma_slice_wr/M_AXI] [get_bd_intf_pins smc_data/S01_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_data/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]
}

assign_bd_address
set npu_seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] *npu_0*]
if { [llength $npu_seg] > 0 } {
    set_property offset 0x00A0000000 [lindex $npu_seg 0]
    set_property range  64K          [lindex $npu_seg 0]
}

validate_bd_design
save_bd_design

set bd_file [get_files anf_kv260_bd.bd]
make_wrapper -files $bd_file -top
add_files -norecurse "${proj_dir}/anf_kv260.gen/sources_1/bd/anf_kv260_bd/hdl/anf_kv260_bd_wrapper.v"
set_property top anf_kv260_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

set_param general.maxThreads 1
set pre_tcl [file join $script_dir synth_pre.tcl]
if { [file exists $pre_tcl] } {
    set_property STEPS.SYNTH_DESIGN.TCL.PRE $pre_tcl [get_runs synth_1]
    foreach r [get_runs *_synth_1] {
        catch { set_property STEPS.SYNTH_DESIGN.TCL.PRE $pre_tcl $r }
    }
}

launch_runs synth_1 -jobs 1
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    error "ERROR: Synthesis failed!"
}

set_param general.maxThreads 2
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 1
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    error "ERROR: Implementation / write_bitstream failed!"
}

open_run impl_1
set tag "${hp_tag}_${freq_mhz}mhz"
report_utilization -hierarchical -file "${out_dir}/hier_${tag}.rpt"
report_route_status -file "${out_dir}/route_${tag}.rpt"
report_timing -max_paths 100 -file "${out_dir}/paths_${tag}.rpt"
report_utilization -file "${out_dir}/utilization_${tag}.rpt"
report_timing_summary -file "${out_dir}/timing_summary_${tag}.rpt"
report_drc -file "${out_dir}/drc_${tag}.rpt"

file copy -force "${proj_dir}/anf_kv260.runs/impl_1/anf_kv260_bd_wrapper.bit" "${out_dir}/anf_npu_${tag}.bit"
file copy -force "${proj_dir}/anf_kv260.gen/sources_1/bd/anf_kv260_bd/hw_handoff/anf_kv260_bd.hwh" "${out_dir}/anf_npu_${tag}.hwh"

puts "=== KV260 BUILD COMPLETE (${tag}) ==="
exit
