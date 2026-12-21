# Timing-only refinement of an existing routed 250 MHz design.
# Arguments: input checkpoint, matching HWH, separate output directory.
if {$argc != 3} { error "Usage: close_timing.tcl routed.dcp matching.hwh output_dir" }
set dcp [file normalize [lindex $argv 0]]
set hwh [file normalize [lindex $argv 1]]
set output [file normalize [lindex $argv 2]]
file mkdir $output
set_param general.maxThreads 2
open_checkpoint $dcp

proc worst_slack {kind} {
    set paths [get_timing_paths -quiet -delay_type $kind -max_paths 1 -nworst 1]
    if {![llength $paths]} { error "No timing paths for $kind" }
    return [get_property SLACK [lindex $paths 0]]
}
proc timing_met {} {
    set setup [worst_slack max]
    set hold [worst_slack min]
    puts "closure STA: WNS=$setup WHS=$hold"
    return [expr {$setup >= 0 && $hold >= 0}]
}

# The input is fully routed. Try timing cleanup, retaining each report.
for {set pass 1} {$pass <= 2} {incr pass} {
    if {[timing_met]} { break }
    phys_opt_design -directive AggressiveExplore
    report_timing_summary -file [file join $output physopt_$pass.rpt]
    if {[timing_met]} { break }
    route_design -tns_cleanup
    report_timing_summary -file [file join $output route_cleanup_$pass.rpt]
}
set tag dualhp_250mhz
report_timing_summary -report_unconstrained -file [file join $output timing_summary_$tag.rpt]
report_timing -max_paths 100 -file [file join $output paths_$tag.rpt]
report_route_status -file [file join $output route_$tag.rpt]
report_drc -file [file join $output drc_$tag.rpt]
report_utilization -file [file join $output utilization_$tag.rpt]
report_utilization -hierarchical -file [file join $output hier_$tag.rpt]
write_checkpoint -force [file join $output refined.dcp]
if {![timing_met]} { error "250 MHz timing still requires closure" }
write_bitstream -force [file join $output anf_npu_$tag.bit]
file copy -force $hwh [file join $output anf_npu_$tag.hwh]
puts "TIMING REFINEMENT COMPLETE"
exit
