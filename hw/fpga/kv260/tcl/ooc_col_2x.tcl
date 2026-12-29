# ==============================================================================
# ooc_col_2x.tcl - V1 Single-Column PP4 2x Dual-Clock OOC Synth & Route
#
# Usage:
#   vivado -mode batch -source hw/fpga/kv260/tcl/ooc_col_2x.tcl -tclargs [FREQ_1X_MHZ] [OUT_DIR]
#   Example:
#     vivado -mode batch -source hw/fpga/kv260/tcl/ooc_col_2x.tcl -tclargs 250 build/verify_2x/v1_ooc_250
#     vivado -mode batch -source hw/fpga/kv260/tcl/ooc_col_2x.tcl -tclargs 300 build/verify_2x/v1_ooc_300
# ==============================================================================
set freq_1x 300.0
if { $argc >= 1 } { set freq_1x [expr {double([lindex $argv 0])}] }
set script_dir [file dirname [file normalize [info script]]]
set root_dir   [file normalize "${script_dir}/../../../.."]
set out_dir    [file join $root_dir build verify_2x "v1_ooc_[expr {int($freq_1x)}]mhz"]
if { $argc >= 2 } { set out_dir [file normalize [lindex $argv 1]] }
file mkdir $out_dir

# Guarantee exact 2:1 period ratio to avoid 1-ps rounding artifacts in STA!
set period_2x_num [expr {floor(1000000.0 / (2.0 * $freq_1x)) / 1000.0}]
set period_1x_num [expr {2.0 * $period_2x_num}]
set period_2x [format "%.3f" $period_2x_num]
set period_1x [format "%.3f" $period_1x_num]
puts "=== V1 OOC Column 2x: 1x=${freq_1x} MHz (${period_1x} ns), 2x=[expr {2.0*$freq_1x}] MHz (${period_2x} ns) ==="

set_param general.maxThreads 2
create_project -in_memory -part xck26-sfvc784-2LV-c
set_property XPM_LIBRARIES {XPM_MEMORY XPM_CDC XPM_FIFO} [current_project]

read_verilog -sv [file join $root_dir hw rtl compute ws_dsp_dual_mac_2x.sv]
read_verilog -sv [file join $root_dir hw rtl compute ws_col_2x_ooc_proto.sv]

set xdc_path [file join $out_dir clocks.xdc]
set fh [open $xdc_path w]
puts $fh "create_clock -name clk_1x -period ${period_1x} \[get_ports clk\]"
puts $fh "create_clock -name clk_2x -period ${period_2x} \[get_ports clk_2x\]"
# Model realistic MMCM + CLOCK_DELAY_GROUP residual inter-clock uncertainty
puts $fh "set_clock_uncertainty 0.080 -from \[get_clocks clk_1x\] -to \[get_clocks clk_2x\]"
puts $fh "set_clock_uncertainty 0.080 -from \[get_clocks clk_2x\] -to \[get_clocks clk_1x\]"
close $fh
read_xdc $xdc_path

synth_design -top ws_col_2x_ooc_proto -mode out_of_context -flatten_hierarchy rebuilt
report_utilization -hierarchical -file [file join $out_dir synth_util.rpt]
report_timing_summary -file [file join $out_dir synth_timing.rpt]

opt_design
place_design -directive Explore
phys_opt_design -directive AggressiveExplore
route_design -directive Explore
phys_opt_design -directive AggressiveExplore
route_design -tns_cleanup

report_utilization -hierarchical -file [file join $out_dir route_util.rpt]
report_timing_summary -file [file join $out_dir route_timing.rpt]
report_timing -from [get_clocks clk_1x] -to [get_clocks clk_1x] -max_paths 10 -file [file join $out_dir paths_1x_1x.rpt]
report_timing -from [get_clocks clk_2x] -to [get_clocks clk_2x] -max_paths 10 -file [file join $out_dir paths_2x_2x.rpt]
report_timing -from [get_clocks clk_1x] -to [get_clocks clk_2x] -max_paths 10 -file [file join $out_dir paths_1x_2x.rpt]
report_timing -from [get_clocks clk_2x] -to [get_clocks clk_1x] -max_paths 10 -file [file join $out_dir paths_2x_1x.rpt]
report_pulse_width -all_violators -file [file join $out_dir pulse_width.rpt]
report_route_status -file [file join $out_dir route_status.rpt]
report_drc -file [file join $out_dir drc.rpt]
check_timing -verbose -file [file join $out_dir check_timing.rpt]
write_checkpoint -force [file join $out_dir ooc_col_2x.dcp]

puts "=== V1 OOC COMPLETE (${freq_1x} / [expr {2.0*$freq_1x}] MHz) ==="
exit
