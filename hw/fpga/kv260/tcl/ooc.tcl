# Stand-alone core timing, including all AXI and queue logic.
set_param general.maxThreads 1
source [file join [file dirname [info script]] rtl.tcl]
create_project -in_memory -part xck26-sfvc784-2LV-c
set_property XPM_LIBRARIES XPM_MEMORY [current_project]
read_verilog -sv $sv_files
set xdc [open clock.xdc w]
puts $xdc {create_clock -period 4.000 [get_ports clk]}
close $xdc
read_xdc clock.xdc
synth_design -top anf_npu_top -mode out_of_context -flatten_hierarchy rebuilt
report_utilization -hierarchical -file synth_util.rpt
report_timing_summary -file synth_timing.rpt
report_timing -max_paths 100 -nworst 1 -file synth_paths.rpt
opt_design
place_design
phys_opt_design
route_design
report_utilization -hierarchical -file route_util.rpt
report_timing_summary -file route_timing.rpt
report_timing -max_paths 100 -file route_paths.rpt
write_checkpoint -force ooc.dcp
exit
