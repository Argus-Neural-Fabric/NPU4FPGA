`ifndef ANF_COV_SUBSCRIBER_SVH
`define ANF_COV_SUBSCRIBER_SVH

// Keep covergroup inside a non-parameterized uvm_subscriber with explicit .sample()
// per Vivado 2023.2 XSim compatibility rules.
class anf_axi_cov_sub extends uvm_subscriber #(anf_axi_txn);
    `uvm_component_utils(anf_axi_cov_sub)

    bit       c_is_write;
    bit [3:0] c_id;
    bit [7:0] c_len;
    bit [1:0] c_resp;

    covergroup cg_axi;
        cp_dir: coverpoint c_is_write {
            bins rd = {0};
            bins wr = {1};
        }
        cp_id: coverpoint c_id {
            bins data_id   = {4'd0};
            bins ifetch_id = {4'd8};
            bins other_id  = default;
        }
        cp_len: coverpoint c_len {
            bins single = {8'd0};
            bins short_b = {[8'd1:8'd15]};
            bins med_b   = {[8'd16:8'd63]};
            bins long_b  = {[8'd64:8'd255]};
        }
        cp_resp: coverpoint c_resp {
            bins okay   = {2'b00};
            bins slverr = {2'b10};
            bins decerr = {2'b11};
        }
        cx_dir_len: cross cp_dir, cp_len;
    endgroup

    function new(string name, uvm_component parent);
        super.new(name, parent);
        cg_axi = new();
    endfunction

    function void write(anf_axi_txn t);
        c_is_write = t.is_write;
        c_id       = t.id;
        c_len      = t.len;
        c_resp     = t.resp;
        cg_axi.sample();
    endfunction
endclass

`endif
