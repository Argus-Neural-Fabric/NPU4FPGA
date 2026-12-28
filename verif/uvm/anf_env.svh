`ifndef ANF_ENV_SVH
`define ANF_ENV_SVH

class anf_env extends uvm_env;
    `uvm_component_utils(anf_env)

    anf_mem_model      mem;
    anf_axi_rd_cfg     rd_cfg;
    anf_axi_wr_cfg     wr_cfg;
    anf_axil_agent     axil_agent;
    anf_axi_rd_slave   rd_slave;
    anf_axi_wr_slave   wr_slave;
    anf_scoreboard     scb;
    anf_axi_cov_sub    axi_cov;
    virtual anf_ctrl_if ctrl_vif;

    function new(string name, uvm_component parent);
        super.new(name, parent);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db#(virtual anf_ctrl_if)::get(this, "", "ctrl_vif", ctrl_vif)) begin
            `uvm_fatal("NO_VIF", "Failed to get anf_ctrl_if")
        end

        mem    = anf_mem_model::type_id::create("mem");
        rd_cfg = anf_axi_rd_cfg::type_id::create("rd_cfg");
        wr_cfg = anf_axi_wr_cfg::type_id::create("wr_cfg");

        uvm_config_db#(anf_mem_model)::set(this, "*", "mem", mem);
        uvm_config_db#(anf_axi_rd_cfg)::set(this, "rd_slave", "cfg", rd_cfg);
        uvm_config_db#(anf_axi_wr_cfg)::set(this, "wr_slave", "cfg", wr_cfg);

        axil_agent = anf_axil_agent::type_id::create("axil_agent", this);
        rd_slave   = anf_axi_rd_slave::type_id::create("rd_slave", this);
        wr_slave   = anf_axi_wr_slave::type_id::create("wr_slave", this);
        scb        = anf_scoreboard::type_id::create("scb", this);
        axi_cov    = anf_axi_cov_sub::type_id::create("axi_cov", this);
    endfunction

    function void connect_phase(uvm_phase phase);
        super.connect_phase(phase);
        axil_agent.mon.ap.connect(scb.axil_imp);
        rd_slave.ap.connect(scb.rd_imp);
        wr_slave.ap.connect(scb.wr_imp);
        rd_slave.ap.connect(axi_cov.analysis_export);
        wr_slave.ap.connect(axi_cov.analysis_export);
    endfunction

    task apply_reset(int cycles = 10);
        ctrl_vif.rst_n <= 1'b0;
        repeat (cycles) @(posedge ctrl_vif.clk);
        ctrl_vif.rst_n <= 1'b1;
        repeat (4) @(posedge ctrl_vif.clk);
    endtask

    task wait_irq_done(int unsigned timeout_cycles = 2000000, output bit timed_out);
        int unsigned c;
        timed_out = 1'b0;
        for (c = 0; c < timeout_cycles; c++) begin
            @(posedge ctrl_vif.clk);
            if (ctrl_vif.irq_done === 1'b1) begin
                return;
            end
        end
        timed_out = 1'b1;
    endtask
endclass

`endif
