`timescale 1ns / 1ps

package anf_uvm_pkg;
    import uvm_pkg::*;
    `include "uvm_macros.svh"
    import anf_isa_pkg::*;
    import anf_version_pkg::*;

    `include "anf_mem_model.svh"
    `include "anf_axil_agent.svh"
    `include "anf_axi_slave_agent.svh"
    `include "anf_scoreboard.svh"
    `include "anf_cov_subscriber.svh"
    `include "anf_env.svh"
    `include "anf_base_seq.svh"
    `include "anf_tests.svh"
endpackage
