`ifndef ANF_AXIL_AGENT_SVH
`define ANF_AXIL_AGENT_SVH

class anf_axil_item extends uvm_sequence_item;
    rand bit          is_write;
    rand bit [31:0]   addr;
    rand bit [31:0]   wdata;
    rand bit [3:0]    wstrb;
    rand int unsigned aw_w_skew; // 0=same cycle, 1=AW first, 2=W first
    bit [31:0]        rdata;
    bit [1:0]         resp;

    constraint c_default {
        addr[1:0] == 2'b00;
        wstrb     inside {[4'h1:4'hF]};
        aw_w_skew inside {[0:2]};
    }

    `uvm_object_utils_begin(anf_axil_item)
        `uvm_field_int(is_write,  UVM_ALL_ON)
        `uvm_field_int(addr,      UVM_ALL_ON)
        `uvm_field_int(wdata,     UVM_ALL_ON)
        `uvm_field_int(wstrb,     UVM_ALL_ON)
        `uvm_field_int(aw_w_skew, UVM_ALL_ON)
        `uvm_field_int(rdata,     UVM_ALL_ON)
        `uvm_field_int(resp,      UVM_ALL_ON)
    `uvm_object_utils_end

    function new(string name = "anf_axil_item");
        super.new(name);
        wstrb     = 4'hF;
        aw_w_skew = 0;
    endfunction
endclass

class anf_axil_driver extends uvm_driver #(anf_axil_item);
    `uvm_component_utils(anf_axil_driver)

    virtual anf_axil_if vif;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db#(virtual anf_axil_if)::get(this, "", "vif", vif)) begin
            `uvm_fatal("NO_VIF", "Failed to get anf_axil_if for anf_axil_driver")
        end
    endfunction

    task reset_signals();
        vif.awaddr  <= 32'h0;
        vif.awvalid <= 1'b0;
        vif.wdata   <= 32'h0;
        vif.wstrb   <= 4'h0;
        vif.wvalid  <= 1'b0;
        vif.bready  <= 1'b0;
        vif.araddr  <= 32'h0;
        vif.arvalid <= 1'b0;
        vif.rready  <= 1'b0;
    endtask

    task do_write(anf_axil_item req);
        bit aw_done;
        bit w_done;
        aw_done = 0;
        w_done  = 0;

        @(posedge vif.clk);
        if (req.aw_w_skew == 1) begin
            // AW arrives before W
            vif.awaddr  <= req.addr;
            vif.awvalid <= 1'b1;
            do begin
                @(posedge vif.clk);
            end while (!vif.awready);
            vif.awvalid <= 1'b0;
            vif.wdata   <= req.wdata;
            vif.wstrb   <= req.wstrb;
            vif.wvalid  <= 1'b1;
            do begin
                @(posedge vif.clk);
            end while (!vif.wready);
            vif.wvalid  <= 1'b0;
        end else if (req.aw_w_skew == 2) begin
            // W arrives before AW
            vif.wdata   <= req.wdata;
            vif.wstrb   <= req.wstrb;
            vif.wvalid  <= 1'b1;
            do begin
                @(posedge vif.clk);
            end while (!vif.wready);
            vif.wvalid  <= 1'b0;
            vif.awaddr  <= req.addr;
            vif.awvalid <= 1'b1;
            do begin
                @(posedge vif.clk);
            end while (!vif.awready);
            vif.awvalid <= 1'b0;
        end else begin
            // AW and W asserted together
            vif.awaddr  <= req.addr;
            vif.awvalid <= 1'b1;
            vif.wdata   <= req.wdata;
            vif.wstrb   <= req.wstrb;
            vif.wvalid  <= 1'b1;
            while (!aw_done || !w_done) begin
                @(posedge vif.clk);
                if (!aw_done && vif.awready) begin
                    aw_done = 1;
                    vif.awvalid <= 1'b0;
                end
                if (!w_done && vif.wready) begin
                    w_done = 1;
                    vif.wvalid <= 1'b0;
                end
            end
        end

        vif.bready <= 1'b1;
        do begin
            @(posedge vif.clk);
        end while (!vif.bvalid);
        req.resp   = vif.bresp;
        vif.bready <= 1'b0;
    endtask

    task do_read(anf_axil_item req);
        @(posedge vif.clk);
        vif.araddr  <= req.addr;
        vif.arvalid <= 1'b1;
        do begin
            @(posedge vif.clk);
        end while (!vif.arready);
        vif.arvalid <= 1'b0;

        vif.rready <= 1'b1;
        do begin
            @(posedge vif.clk);
        end while (!vif.rvalid);
        req.rdata  = vif.rdata;
        req.resp   = vif.rresp;
        vif.rready <= 1'b0;
    endtask

    task run_phase(uvm_phase phase);
        anf_axil_item req;
        reset_signals();
        forever begin
            wait (vif.rst_n === 1'b1);
            seq_item_port.get_next_item(req);
            if (req.is_write) begin
                do_write(req);
            end else begin
                do_read(req);
            end
            seq_item_port.item_done();
        end
    endtask
endclass

class anf_axil_monitor extends uvm_monitor;
    `uvm_component_utils(anf_axil_monitor)

    virtual anf_axil_if vif;
    uvm_analysis_port #(anf_axil_item) ap;

    function new(string name, uvm_component parent);
        super.new(name, parent);
        ap = new("ap", this);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db#(virtual anf_axil_if)::get(this, "", "vif", vif)) begin
            `uvm_fatal("NO_VIF", "Failed to get anf_axil_if for anf_axil_monitor")
        end
    endfunction

    task run_phase(uvm_phase phase);
        bit [31:0] wr_addr;
        bit [31:0] wr_data;
        bit [3:0]  wr_strb;
        bit [31:0] rd_addr;
        forever begin
            @(posedge vif.clk);
            if (!vif.rst_n) continue;
            if (vif.awvalid && vif.awready) begin
                wr_addr = vif.awaddr;
            end
            if (vif.wvalid && vif.wready) begin
                wr_data = vif.wdata;
                wr_strb = vif.wstrb;
            end
            if (vif.bvalid && vif.bready) begin
                anf_axil_item tr = anf_axil_item::type_id::create("wr_tr");
                tr.is_write = 1'b1;
                tr.addr     = wr_addr;
                tr.wdata    = wr_data;
                tr.wstrb    = wr_strb;
                tr.resp     = vif.bresp;
                ap.write(tr);
            end
            if (vif.arvalid && vif.arready) begin
                rd_addr = vif.araddr;
            end
            if (vif.rvalid && vif.rready) begin
                anf_axil_item tr = anf_axil_item::type_id::create("rd_tr");
                tr.is_write = 1'b0;
                tr.addr     = rd_addr;
                tr.rdata    = vif.rdata;
                tr.resp     = vif.rresp;
                ap.write(tr);
            end
        end
    endtask
endclass

class anf_axil_agent extends uvm_agent;
    `uvm_component_utils(anf_axil_agent)

    uvm_sequencer #(anf_axil_item) sqr;
    anf_axil_driver                drv;
    anf_axil_monitor               mon;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        sqr = uvm_sequencer#(anf_axil_item)::type_id::create("sqr", this);
        drv = anf_axil_driver::type_id::create("drv", this);
        mon = anf_axil_monitor::type_id::create("mon", this);
    endfunction

    function void connect_phase(uvm_phase phase);
        super.connect_phase(phase);
        drv.seq_item_port.connect(sqr.seq_item_export);
    endfunction
endclass

`endif
