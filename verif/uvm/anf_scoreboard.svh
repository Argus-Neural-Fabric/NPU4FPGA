`ifndef ANF_SCOREBOARD_SVH
`define ANF_SCOREBOARD_SVH

`uvm_analysis_imp_decl(_axil)
`uvm_analysis_imp_decl(_axi_rd)
`uvm_analysis_imp_decl(_axi_wr)

class anf_scoreboard extends uvm_scoreboard;
    `uvm_component_utils(anf_scoreboard)

    uvm_analysis_imp_axil   #(anf_axil_item, anf_scoreboard) axil_imp;
    uvm_analysis_imp_axi_rd #(anf_axi_txn,   anf_scoreboard) rd_imp;
    uvm_analysis_imp_axi_wr #(anf_axi_txn,   anf_scoreboard) wr_imp;

    anf_mem_model mem;

    int unsigned axil_wr_cnt;
    int unsigned axil_rd_cnt;
    int unsigned axi_rd_bursts;
    int unsigned axi_rd_ifetch_bursts;
    int unsigned axi_rd_data_bursts;
    int unsigned axi_rd_beats;
    int unsigned axi_wr_bursts;
    int unsigned axi_wr_beats;
    int unsigned axi_err_resps;

    function new(string name, uvm_component parent);
        super.new(name, parent);
        axil_imp = new("axil_imp", this);
        rd_imp   = new("rd_imp",   this);
        wr_imp   = new("wr_imp",   this);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db#(anf_mem_model)::get(this, "", "mem", mem)) begin
            `uvm_fatal("NO_MEM", "Failed to get anf_mem_model for scoreboard")
        end
    endfunction

    function void reset_counts();
        axil_wr_cnt          = 0;
        axil_rd_cnt          = 0;
        axi_rd_bursts        = 0;
        axi_rd_ifetch_bursts = 0;
        axi_rd_data_bursts   = 0;
        axi_rd_beats         = 0;
        axi_wr_bursts        = 0;
        axi_wr_beats         = 0;
        axi_err_resps        = 0;
    endfunction

    function void write_axil(anf_axil_item tr);
        if (tr.is_write) axil_wr_cnt++;
        else             axil_rd_cnt++;
    endfunction

    function void write_axi_rd(anf_axi_txn tr);
        axi_rd_bursts++;
        axi_rd_beats += tr.beats;
        if (tr.id == 4'd8)      axi_rd_ifetch_bursts++;
        else if (tr.id == 4'd0) axi_rd_data_bursts++;
        if (tr.resp != 2'b00)   axi_err_resps++;
    endfunction

    function void write_axi_wr(anf_axi_txn tr);
        axi_wr_bursts++;
        axi_wr_beats += tr.beats;
        if (tr.resp != 2'b00) axi_err_resps++;
    endfunction

    function void check_status(
        bit [31:0] status,
        bit        exp_completed,
        bit        exp_busy,
        bit        exp_err,
        bit        exp_locked,
        bit [7:0]  exp_cause,
        string     tag = "STATUS"
    );
        bit       got_completed = status[0];
        bit       got_busy      = status[1];
        bit       got_err       = status[2];
        bit       got_locked    = status[3];
        bit [7:0] got_cause     = status[15:8];

        if (got_completed !== exp_completed || got_busy !== exp_busy ||
            got_err !== exp_err || got_locked !== exp_locked ||
            got_cause !== exp_cause) begin
            `uvm_error("SCB_STATUS", $sformatf(
                "[%s] CSR status mismatch: raw=0x%08h (comp=%0b busy=%0b err=%0b lock=%0b cause=%0d), expected (comp=%0b busy=%0b err=%0b lock=%0b cause=%0d)",
                tag, status, got_completed, got_busy, got_err, got_locked, got_cause,
                exp_completed, exp_busy, exp_err, exp_locked, exp_cause))
        end else begin
            `uvm_info("SCB_STATUS", $sformatf(
                "[%s] CSR status PASS: comp=%0b busy=%0b err=%0b lock=%0b cause=%0d | AXI RD bursts=%0d (ifetch=%0d data=%0d beats=%0d), WR bursts=%0d (beats=%0d)",
                tag, got_completed, got_busy, got_err, got_locked, got_cause,
                axi_rd_bursts, axi_rd_ifetch_bursts, axi_rd_data_bursts, axi_rd_beats,
                axi_wr_bursts, axi_wr_beats), UVM_LOW)
        end
    endfunction

    function void check_ddr_range_eq(longint unsigned off_a, longint unsigned off_b, int unsigned len, string tag = "DDR_EQ");
        int mismatches;
        mismatches = 0;
        for (int unsigned i = 0; i < len; i++) begin
            byte unsigned va = mem.read_byte(mem.base_addr + off_a + i);
            byte unsigned vb = mem.read_byte(mem.base_addr + off_b + i);
            if (va !== vb) begin
                if (mismatches < 10) begin
                    `uvm_error("SCB_DDR", $sformatf("[%s] byte %0d mismatch: [0x%0h]=0x%02h vs [0x%0h]=0x%02h",
                               tag, i, off_a + i, va, off_b + i, vb))
                end
                mismatches++;
            end
        end
        if (mismatches == 0) begin
            `uvm_info("SCB_DDR", $sformatf("[%s] PASS: %0d bytes matched bit-for-bit", tag, len), UVM_LOW)
        end else begin
            `uvm_error("SCB_DDR", $sformatf("[%s] FAIL: %0d/%0d byte mismatches", tag, mismatches, len))
        end
    endfunction

    function void check_ddr_against_file(
        string           golden_path,
        longint unsigned ddr_offset,
        int unsigned     len,
        longint unsigned golden_offset = 0,
        string           tag = "DDR_GOLDEN"
    );
        int mismatches;
        mismatches = mem.compare_bin(golden_path, ddr_offset, len, golden_offset);
        if (mismatches == 0) begin
            `uvm_info("SCB_DDR", $sformatf("[%s] PASS: %0d bytes matched %s @ 0x%0h", tag, len, golden_path, ddr_offset), UVM_LOW)
        end else begin
            `uvm_error("SCB_DDR", $sformatf("[%s] FAIL: %0d/%0d mismatches vs %s", tag, mismatches, len, golden_path))
        end
    endfunction
endclass

`endif
