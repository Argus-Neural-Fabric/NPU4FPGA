`ifndef ANF_BASE_SEQ_SVH
`define ANF_BASE_SEQ_SVH

class anf_csr_wr_seq extends uvm_sequence #(anf_axil_item);
    `uvm_object_utils(anf_csr_wr_seq)

    bit [31:0]   addr;
    bit [31:0]   data;
    bit [3:0]    strb;
    int unsigned skew;

    function new(string name = "anf_csr_wr_seq");
        super.new(name);
        strb = 4'hF;
        skew = 0;
    endfunction

    task body();
        anf_axil_item req = anf_axil_item::type_id::create("req");
        start_item(req);
        req.is_write  = 1'b1;
        req.addr      = addr;
        req.wdata     = data;
        req.wstrb     = strb;
        req.aw_w_skew = skew;
        finish_item(req);
    endtask
endclass

class anf_csr_rd_seq extends uvm_sequence #(anf_axil_item);
    `uvm_object_utils(anf_csr_rd_seq)

    bit [31:0] addr;
    bit [31:0] rdata;

    function new(string name = "anf_csr_rd_seq");
        super.new(name);
    endfunction

    task body();
        anf_axil_item req = anf_axil_item::type_id::create("req");
        start_item(req);
        req.is_write = 1'b0;
        req.addr     = addr;
        finish_item(req);
        rdata = req.rdata;
    endtask
endclass

`endif
