# ==============================================================================
# build_kv260.tcl - Automated Vivado 2023.2 Build for NPU4FPGA (KV260)
#   PP=4 x ICP=16 x OCP=16 WP486 Dual-MAC (512 DSP48E2) + 64-Lane
#   Epilogue + 48-URAM 4-SubBank TDP + Dual Multi-Outstanding AXI (HP0 + HP1)
# Usage:
#   vivado -mode batch -source hw/fpga/kv260/tcl/build_kv260.tcl -tclargs [FREQ_MHZ] [DUAL_HP] [ATTEMPT] [ENABLE_2X]
# ==============================================================================
set freq_mhz  250
set dual_hp   1
set enable_2x 0
if { $argc >= 1 } { set freq_mhz  [lindex $argv 0] }
if { $argc >= 2 } { set dual_hp   [lindex $argv 1] }
set attempt ""
if { $argc >= 3 && [lindex $argv 2] ne "" && [lindex $argv 2] ne "-" } {
    set attempt "_[lindex $argv 2]"
    if {![regexp {^_[A-Za-z0-9_]+$} $attempt]} { error "Invalid attempt label" }
}
if { $argc >= 4 } { set enable_2x [lindex $argv 3] }
set hp_tag [expr {$dual_hp ? "dualhp" : "singlehp"}]
set mode_tag [expr {$enable_2x ? "2x_" : ""}]
set dsp_freq_mhz [expr {$enable_2x ? (2 * $freq_mhz) : $freq_mhz}]
puts "=== Building NPU4FPGA (WP486 PP4x16x[expr {$enable_2x ? 32 : 16}] + 48-URAM TDP, ${hp_tag}, 2x=${enable_2x}) @ ${freq_mhz}/${dsp_freq_mhz} MHz ==="

set script_dir [file dirname [file normalize [info script]]]
set root_dir   [file normalize "${script_dir}/../../../.."]
set build_dir  [file normalize [file join $root_dir build kv260]]
set proj_dir   [file join $build_dir "project_${mode_tag}${hp_tag}_${freq_mhz}mhz${attempt}"]
set out_dir    [file join $build_dir "export${attempt}"]
file mkdir $out_dir

# Read version & capability contract from Single Source of Truth (compat.json)
set compat_path [file join $root_dir compat.json]
if {![file isfile $compat_path]} {
    error "ERROR: Missing compat.json at $compat_path (required for hardware fingerprint injection)"
}
set cfh [open $compat_path r]
set compat_raw [read $cfh]
close $cfh

set re_hw   {"hw_abi"\s*:\s*\x7b[^\x7d]*"current"\s*:\s*"([0-9]+)\.([0-9]+)\.([0-9]+)"}
set re_isa  {"isa"\s*:\s*\x7b[^\x7d]*"name"\s*:\s*"([^"]+)"[^\x7d]*"major"\s*:\s*([0-9]+)[^\x7d]*"minor"\s*:\s*([0-9]+)[^\x7d]*"min_sw_minor"\s*:\s*([0-9]+)}
set re_caps {"hw_capabilities"\s*:\s*\x7b([^\x7d]*)\x7d}
if {![regexp $re_hw $compat_raw _ hw_maj hw_min hw_pat]} {
    error "ERROR: Cannot parse contracts.hw_abi.current from compat.json"
}
if {![regexp $re_isa $compat_raw _ isa_name isa_maj isa_min isa_min_sw]} {
    error "ERROR: Cannot parse contracts.isa from compat.json"
}
if {![regexp $re_caps $compat_raw _ cap_block]} {
    error "ERROR: Cannot parse hw_capabilities from compat.json"
}
array set cap_bits {}
foreach {_ cname cbit} [regexp -all -inline {"([A-Za-z0-9_]+)"\s*:\s*([0-9]+)} $cap_block] {
    set cap_bits($cname) $cbit
}

# Capture Git short SHA (8 hex chars) and dirty flag for hardware fingerprint
set git_sha "00000000"
set git_dirty 0
if {![catch {exec git -C $root_dir rev-parse --short=8 HEAD} gsha_out]} {
    set gsha_trim [string trim $gsha_out]
    if {[regexp {^[0-9a-fA-F]+$} $gsha_trim]} {
        set git_sha [string tolower [format "%08s" $gsha_trim]]
        set git_sha [string map {" " "0"} $git_sha]
    }
}
if {![catch {exec git -C $root_dir status --porcelain} gstat_out]} {
    if {[string length [string trim $gstat_out]] > 0} { set git_dirty 1 }
}
scan [string range $git_sha 0 3] %x git_hi
scan [string range $git_sha 4 7] %x git_lo
set board_id 1
set use_mmcm [expr {$enable_2x || ($freq_mhz != 100 && $freq_mhz != 125 && $freq_mhz != 200 && $freq_mhz != 250) ? 1 : 0}]
set hw_ver_u32 [expr {($hw_maj << 16) | ($hw_min << 8) | $hw_pat}]
set isa_compat_u32 [expr {($isa_maj << 16) | ($isa_min << 8) | $isa_min_sw}]
set build_meta_u32 [expr {($freq_mhz << 16) | ($board_id << 8) | ($enable_2x ? 4 : 0) | ($use_mmcm ? 2 : 0) | ($dual_hp ? 1 : 0)}]
set abi_caps_u32 0
set active_caps {}
foreach cname {CAPS_VALID DUAL_ACT_BANK DYN_LUT_8PAGE TIMING_300MHZ_ARCH ST_COMPACT} {
    if {[info exists cap_bits($cname)]} {
        set abi_caps_u32 [expr {$abi_caps_u32 | (1 << $cap_bits($cname))}]
        lappend active_caps $cname
    }
}
if {$dual_hp && [info exists cap_bits(DUAL_HP)]} {
    set abi_caps_u32 [expr {$abi_caps_u32 | (1 << $cap_bits(DUAL_HP))}]
    lappend active_caps "DUAL_HP"
}
if {$use_mmcm && [info exists cap_bits(MMCM_CLK)]} {
    set abi_caps_u32 [expr {$abi_caps_u32 | (1 << $cap_bits(MMCM_CLK))}]
    lappend active_caps "MMCM_CLK"
}
if {$enable_2x && [info exists cap_bits(DUAL_CLK_2X)]} {
    set abi_caps_u32 [expr {$abi_caps_u32 | (1 << $cap_bits(DUAL_CLK_2X))}]
    lappend active_caps "DUAL_CLK_2X"
}
puts "=== HW Fingerprint: ABI=${hw_maj}.${hw_min}.${hw_pat} ISA=${isa_name} GIT=${git_sha} (dirty=${git_dirty}) CAPS=[format 0x%08x $abi_caps_u32] META=[format 0x%08x $build_meta_u32] ==="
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
set_property -dict [list \
    CONFIG.BUILD_GIT_HI    $git_hi \
    CONFIG.BUILD_GIT_LO    $git_lo \
    CONFIG.BUILD_FREQ_MHZ  $freq_mhz \
    CONFIG.BUILD_BOARD_ID  $board_id \
    CONFIG.BUILD_DUAL_HP   $dual_hp \
    CONFIG.BUILD_USE_MMCM  $use_mmcm \
    CONFIG.BUILD_ENABLE_2X $enable_2x \
] [get_bd_cells npu_0]

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps8_0
if { $use_mmcm } {
    puts "=== Using MMCM clk_wiz_0: pl_clk0 (99.999 MHz) -> ${freq_mhz} MHz (2x=${enable_2x}: ${dsp_freq_mhz} MHz) ==="
    set pl0_hz [get_property CONFIG.FREQ_HZ [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]]
    set pl0_mhz [format "%.6f" [expr {$pl0_hz / 1.0e6}]]
    create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 clk_wiz_0
    if { $enable_2x } {
        # Drive matched BUFGCE_DIV(1) + BUFGCE_DIV(2) from a single MMCM CLKOUT0 (No_buffer)
        # per UG949 to eliminate MMCM inter-output Phase Error (PE=0) and buffer skew.
        set cw_cfg [list \
            CONFIG.PRIMITIVE {MMCM} \
            CONFIG.PRIM_SOURCE {No_buffer} \
            CONFIG.PRIM_IN_FREQ $pl0_mhz \
            CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $dsp_freq_mhz \
            CONFIG.CLKOUT1_REQUESTED_PHASE {0.000} \
            CONFIG.CLKOUT1_DRIVES {No_buffer} \
            CONFIG.JITTER_SEL {Min_O_Jitter} \
            CONFIG.USE_RESET {false} \
            CONFIG.USE_LOCKED {true} \
        ]
        set_property -dict $cw_cfg [get_bd_cells clk_wiz_0]
        connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins clk_wiz_0/clk_in1]
        connect_bd_net [get_bd_pins clk_wiz_0/locked] [get_bd_pins rst_ps8_0/dcm_locked]

        set clk2x_hz [get_property CONFIG.FREQ_HZ [get_bd_pins clk_wiz_0/clk_out1]]
        set clk1x_hz [expr {int($clk2x_hz / 2)}]
        set div_v [file join $proj_dir "anf_clk_div2.v"]
        set dfh [open $div_v w]
        puts $dfh "`timescale 1ns / 1ps"
        puts $dfh "module anf_clk_div2 ("
        puts $dfh "    (* X_INTERFACE_INFO = \"xilinx.com:signal:clock:1.0 clk_in CLK\" *)"
        puts $dfh "    (* X_INTERFACE_PARAMETER = \"FREQ_HZ ${clk2x_hz}\" *)"
        puts $dfh "    input  wire clk_in,"
        puts $dfh "    (* X_INTERFACE_INFO = \"xilinx.com:signal:clock:1.0 clk_1x CLK\" *)"
        puts $dfh "    (* X_INTERFACE_PARAMETER = \"FREQ_HZ ${clk1x_hz}\" *)"
        puts $dfh "    output wire clk_1x,"
        puts $dfh "    (* X_INTERFACE_INFO = \"xilinx.com:signal:clock:1.0 clk_2x CLK\" *)"
        puts $dfh "    (* X_INTERFACE_PARAMETER = \"FREQ_HZ ${clk2x_hz}\" *)"
        puts $dfh "    output wire clk_2x"
        puts $dfh ");"
        puts $dfh "    BUFGCE_DIV #(.BUFGCE_DIVIDE(1), .CE_TYPE(\"SYNC\")) u_bufg_2x ("
        puts $dfh "        .I(clk_in), .CE(1'b1), .CLR(1'b0), .O(clk_2x)"
        puts $dfh "    );"
        puts $dfh "    BUFGCE_DIV #(.BUFGCE_DIVIDE(2), .CE_TYPE(\"SYNC\")) u_bufg_1x ("
        puts $dfh "        .I(clk_in), .CE(1'b1), .CLR(1'b0), .O(clk_1x)"
        puts $dfh "    );"
        puts $dfh "endmodule"
        close $dfh
        add_files -norecurse $div_v
        update_compile_order -fileset sources_1

        create_bd_cell -type module -reference anf_clk_div2 clk_div2_0
        connect_bd_net [get_bd_pins clk_wiz_0/clk_out1] [get_bd_pins clk_div2_0/clk_in]
        set sys_clk [get_bd_pins clk_div2_0/clk_1x]
        set dsp_clk [get_bd_pins clk_div2_0/clk_2x]
    } else {
        set cw_cfg [list \
            CONFIG.PRIMITIVE {MMCM} \
            CONFIG.PRIM_SOURCE {No_buffer} \
            CONFIG.PRIM_IN_FREQ $pl0_mhz \
            CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $freq_mhz \
            CONFIG.CLKOUT1_REQUESTED_PHASE {0.000} \
            CONFIG.JITTER_SEL {Min_O_Jitter} \
            CONFIG.USE_RESET {false} \
            CONFIG.USE_LOCKED {true} \
        ]
        set_property -dict $cw_cfg [get_bd_cells clk_wiz_0]
        connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins clk_wiz_0/clk_in1]
        connect_bd_net [get_bd_pins clk_wiz_0/locked] [get_bd_pins rst_ps8_0/dcm_locked]
        set sys_clk [get_bd_pins clk_wiz_0/clk_out1]
        set dsp_clk $sys_clk
    }
} else {
    set sys_clk [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]
    set dsp_clk $sys_clk
}

connect_bd_net $sys_clk \
    [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
    [get_bd_pins rst_ps8_0/slowest_sync_clk] \
    [get_bd_pins npu_0/clk]
connect_bd_net $dsp_clk [get_bd_pins npu_0/clk_2x]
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

# Generate BD targets and IP runs up front so Flow_PerfOptimized_high + retiming
# applies to both synth_1 and the OOC npu_0 synthesis run.
generate_target all $bd_file
catch { create_ip_run [get_files -of_objects [get_fileset sources_1] anf_kv260_bd.bd] }

if { $enable_2x } {
    # Match 1x and 2x clock tree roots/delays via CLOCK_DELAY_GROUP (pure XDC, no Tcl if!)
    set cdg_xdc [file join $proj_dir "npu_2x_clocks.xdc"]
    set xfh [open $cdg_xdc w]
    puts $xfh {set_property CLOCK_DELAY_GROUP npu_2x_clk_grp [get_nets -of_objects [get_pins -hierarchical -filter {NAME =~ *clk_div2_0/inst/u_bufg_1x/O || NAME =~ *clk_div2_0/inst/u_bufg_2x/O}]]}
    close $xfh
    add_files -fileset constrs_1 -norecurse $cdg_xdc
}

set_param general.maxThreads 1
set_property strategy Flow_PerfOptimized_high [get_runs synth_1]
catch { set_property STEPS.SYNTH_DESIGN.ARGS.RETIMING true [get_runs synth_1] }
set pre_tcl [file join $script_dir synth_pre.tcl]
if { [file exists $pre_tcl] } {
    set_property STEPS.SYNTH_DESIGN.TCL.PRE $pre_tcl [get_runs synth_1]
}
foreach r [get_runs *_synth_1] {
    if { [file exists $pre_tcl] } {
        catch { set_property STEPS.SYNTH_DESIGN.TCL.PRE $pre_tcl $r }
    }
    if { [string match "*npu_0*" $r] } {
        catch { set_property strategy Flow_PerfOptimized_high $r }
        catch { set_property STEPS.SYNTH_DESIGN.ARGS.RETIMING true $r }
        catch { set_property STEPS.SYNTH_DESIGN.ARGS.FANOUT_LIMIT 100 $r }
    }
}

launch_runs synth_1 -jobs 1
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    error "ERROR: Synthesis failed!"
}

set_param general.maxThreads 2
set_property strategy Performance_ExtraTimingOpt [get_runs impl_1]
catch { set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1] }
catch { set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1] }
catch { set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1] }
launch_runs impl_1 -jobs 1
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    error "ERROR: Implementation failed!"
}

open_run impl_1
set_param general.maxThreads 2
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
puts "=== Post-impl_1 timing: WNS=${wns} ns, WHS=${whs} ns ==="
set cl_iter 1
while {($wns < 0.0 || $whs < 0.0) && $cl_iter <= 2} {
    puts "=== Post-route closure pass ${cl_iter} (WNS=${wns}, WHS=${whs}) ==="
    if {$whs < 0.0} {
        phys_opt_design -directive ExploreWithHoldFix
    }
    route_design -tns_cleanup
    if {$cl_iter == 1} {
        phys_opt_design -directive AggressiveExplore
    } else {
        phys_opt_design -directive AggressiveFanoutOpt
    }
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
    set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
    puts "=== After closure pass ${cl_iter}: WNS=${wns} ns, WHS=${whs} ns ==="
    incr cl_iter
}

set tag "${mode_tag}${hp_tag}_${freq_mhz}mhz"
write_bitstream -force "${out_dir}/anf_npu_${tag}.bit"
report_utilization -hierarchical -file "${out_dir}/hier_${tag}.rpt"
report_route_status -file "${out_dir}/route_${tag}.rpt"
report_timing -max_paths 100 -file "${out_dir}/paths_${tag}.rpt"
report_utilization -file "${out_dir}/utilization_${tag}.rpt"
report_timing_summary -file "${out_dir}/timing_summary_${tag}.rpt"
report_pulse_width -all_violators -file "${out_dir}/pulse_width_${tag}.rpt"
check_timing -verbose -file "${out_dir}/check_timing_${tag}.rpt"
report_drc -file "${out_dir}/drc_${tag}.rpt"
if { $enable_2x } {
    set clk1 [get_clocks -quiet -of_objects [get_pins -quiet -hierarchical -filter {NAME =~ *clk_div2_0/inst/u_bufg_1x/O}]]
    set clk2 [get_clocks -quiet -of_objects [get_pins -quiet -hierarchical -filter {NAME =~ *clk_div2_0/inst/u_bufg_2x/O}]]
    if {[llength $clk1] > 0 && [llength $clk2] > 0} {
        report_timing -from $clk1 -to $clk1 -max_paths 20 -file "${out_dir}/paths_1x_1x_${tag}.rpt"
        report_timing -from $clk2 -to $clk2 -max_paths 20 -file "${out_dir}/paths_2x_2x_${tag}.rpt"
        report_timing -from $clk1 -to $clk2 -max_paths 20 -file "${out_dir}/paths_1x_2x_${tag}.rpt"
        report_timing -from $clk2 -to $clk1 -max_paths 20 -file "${out_dir}/paths_2x_1x_${tag}.rpt"
    }
}

file copy -force "${proj_dir}/anf_kv260.gen/sources_1/bd/anf_kv260_bd/hw_handoff/anf_kv260_bd.hwh" "${out_dir}/anf_npu_${tag}.hwh"

# Compute SHA-256 checksums and export companion hardware fingerprint manifest
set bit_sha ""
set hwh_sha ""
catch { set bit_sha [lindex [exec sha256sum "${out_dir}/anf_npu_${tag}.bit"] 0] }
catch { set hwh_sha [lindex [exec sha256sum "${out_dir}/anf_npu_${tag}.hwh"] 0] }
set vivado_ver [version -short]
set caps_json_items {}
foreach c $active_caps { lappend caps_json_items "\"$c\"" }
set caps_json [join $caps_json_items ", "]
set hm_path "${out_dir}/anf_npu_${tag}.hw_manifest.json"
set hmf [open $hm_path w]
puts $hmf "\{"
puts $hmf "  \"manifest_schema\": 1,"
puts $hmf "  \"hw_version\": \"${hw_maj}.${hw_min}.${hw_pat}\","
puts $hmf "  \"hw_version_hex\": \"[format 0x%08x $hw_ver_u32]\","
puts $hmf "  \"signature_hex\": \"0x414e4631\","
puts $hmf "  \"abi_caps_hex\": \"[format 0x%08x $abi_caps_u32]\","
puts $hmf "  \"capabilities\": \[${caps_json}\],"
puts $hmf "  \"isa\": \"${isa_name}\","
puts $hmf "  \"isa_major\": ${isa_maj},"
puts $hmf "  \"isa_minor\": ${isa_min},"
puts $hmf "  \"isa_min_sw_minor\": ${isa_min_sw},"
puts $hmf "  \"isa_compat_hex\": \"[format 0x%08x $isa_compat_u32]\","
puts $hmf "  \"git_sha\": \"${git_sha}\","
puts $hmf "  \"git_dirty\": [expr {$git_dirty ? "true" : "false"}],"
puts $hmf "  \"build_meta_hex\": \"[format 0x%08x $build_meta_u32]\","
puts $hmf "  \"board\": \"kv260\","
puts $hmf "  \"board_id\": ${board_id},"
puts $hmf "  \"target_freq_mhz\": ${freq_mhz},"
puts $hmf "  \"target_dsp_freq_mhz\": ${dsp_freq_mhz},"
puts $hmf "  \"enable_2x\": [expr {$enable_2x ? "true" : "false"}],"
puts $hmf "  \"dual_hp\": [expr {$dual_hp ? "true" : "false"}],"
puts $hmf "  \"use_mmcm\": [expr {$use_mmcm ? "true" : "false"}],"
puts $hmf "  \"vivado_version\": \"${vivado_ver}\","
puts $hmf "  \"bitstream\": \"anf_npu_${tag}.bit\","
puts $hmf "  \"bitstream_sha256\": \"${bit_sha}\","
puts $hmf "  \"hwh\": \"anf_npu_${tag}.hwh\","
puts $hmf "  \"hwh_sha256\": \"${hwh_sha}\""
puts $hmf "\}"
close $hmf
puts "=== Exported hardware fingerprint manifest: ${hm_path} ==="

puts "=== KV260 BUILD COMPLETE (${tag}) ==="
exit
