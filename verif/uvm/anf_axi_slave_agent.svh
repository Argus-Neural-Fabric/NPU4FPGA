`ifndef ANF_AXI_SLAVE_AGENT_SVH
`define ANF_AXI_SLAVE_AGENT_SVH

class anf_axi_txn extends uvm_sequence_item;
    bit              is_write;
    bit [3:0]        id;
    longint unsigned addr;
    bit [7:0]        len;
    bit [2:0]        size;
    bit [1:0]        burst;
    bit [1:0]        resp;
    int unsigned     beats;

    `uvm_object_utils_begin(anf_axi_txn)
        `uvm_field_int(is_write, UVM_ALL_ON)
        `uvm_field_int(id,       UVM_ALL_ON)
        `uvm_field_int(addr,     UVM_ALL_ON)
        `uvm_field_int(len,      UVM_ALL_ON)
        `uvm_field_int(size,     UVM_ALL_ON)
        `uvm_field_int(burst,    UVM_ALL_ON)
        `uvm_field_int(resp,     UVM_ALL_ON)
        `uvm_field_int(beats,    UVM_ALL_ON)
    `uvm_object_utils_end

    function new(string name = "anf_axi_txn");
        super.new(name);
    endfunction
endclass

class anf_axi_rd_cfg extends uvm_object;
    `uvm_object_utils(anf_axi_rd_cfg)

    int unsigned ar_ready_pct;
    int unsigned r_valid_pct;
    int unsigned min_lat;
    int unsigned max_lat;
    bit          interleave_ids;

    // Fault injection knobs
    bit          inject_rresp_en;
    bit [1:0]    inject_rresp_val;
    int          inject_rresp_id;      // -1=any ID, else match exact ARID
    int unsigned inject_rresp_after;   // inject on N-th matching burst (0=first)
    bit          inject_bad_id_en;
    bit [3:0]    inject_bad_id_val;
    bit          inject_early_rlast_en;
    bit          stall_forever_r;      // triggers watchdog lock during drain

    function new(string name = "anf_axi_rd_cfg");
        super.new(name);
        reset_defaults();
    endfunction

    function void reset_defaults();
        ar_ready_pct          = 100;
        r_valid_pct           = 100;
        min_lat               = 1;
        max_lat               = 1;
        interleave_ids        = 1'b0;
        inject_rresp_en       = 1'b0;
        inject_rresp_val      = 2'b10; // SLVERR
        inject_rresp_id       = -1;
        inject_rresp_after    = 0;
        inject_bad_id_en      = 1'b0;
        inject_bad_id_val     = 4'd3;
        inject_early_rlast_en = 1'b0;
        stall_forever_r       = 1'b0;
    endfunction
endclass

class anf_axi_wr_cfg extends uvm_object;
    `uvm_object_utils(anf_axi_wr_cfg)

    int unsigned aw_ready_pct;
    int unsigned w_ready_pct;
    int unsigned b_valid_pct;
    int unsigned min_b_lat;
    int unsigned max_b_lat;

    // Fault injection knobs
    bit          inject_bresp_en;
    bit [1:0]    inject_bresp_val;
    int unsigned inject_bresp_after;
    bit          stall_forever_b;

    function new(string name = "anf_axi_wr_cfg");
        super.new(name);
        reset_defaults();
    endfunction

    function void reset_defaults();
        aw_ready_pct       = 100;
        w_ready_pct        = 100;
        b_valid_pct        = 100;
        min_b_lat          = 1;
        max_b_lat          = 1;
        inject_bresp_en    = 1'b0;
        inject_bresp_val   = 2'b10; // SLVERR
        inject_bresp_after = 0;
        stall_forever_b    = 1'b0;
    endfunction
endclass

class anf_axi_rd_slave extends uvm_component;
    `uvm_component_utils(anf_axi_rd_slave)

    virtual anf_axi_rd_if              vif;
    anf_mem_model                      mem;
    anf_axi_rd_cfg                     cfg;
    uvm_analysis_port #(anf_axi_txn)   ap;

    typedef struct {
        bit [3:0]        id;
        longint unsigned addr;
        int unsigned     total_beats;
        int unsigned     sent_beats;
        int unsigned     ready_cycle;
        bit [1:0]        resp;
        bit              force_bad_id;
        bit              early_last;
    } rd_req_t;

    rd_req_t         pending_q[$];
    longint unsigned cyc;
    int unsigned     matched_burst_cnt;
    bit              r_holding;
    int              active_idx;

    function new(string name, uvm_component parent);
        super.new(name, parent);
        ap = new("ap", this);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db#(virtual anf_axi_rd_if)::get(this, "", "vif", vif)) begin
            `uvm_fatal("NO_VIF", "Failed to get anf_axi_rd_if")
        end
        if (!uvm_config_db#(anf_mem_model)::get(this, "", "mem", mem)) begin
            `uvm_fatal("NO_MEM", "Failed to get anf_mem_model for rd_slave")
        end
        if (!uvm_config_db#(anf_axi_rd_cfg)::get(this, "", "cfg", cfg)) begin
            cfg = anf_axi_rd_cfg::type_id::create("cfg");
        end
    endfunction

    function void clear_state();
        pending_q.delete();
        matched_burst_cnt = 0;
        r_holding         = 1'b0;
        active_idx        = -1;
    endfunction

    function int pick_ready_req();
        int candidates[$];
        int chosen;
        for (int i = 0; i < pending_q.size(); i++) begin
            if (pending_q[i].ready_cycle <= cyc) begin
                // Ensure per-ID ordering: only pick the earliest pending entry of each ID
                bit earlier_same_id;
                earlier_same_id = 1'b0;
                for (int j = 0; j < i; j++) begin
                    if (pending_q[j].id == pending_q[i].id) begin
                        earlier_same_id = 1'b1;
                        break;
                    end
                end
                if (!earlier_same_id) begin
                    candidates.push_back(i);
                end
            end
        end
        if (candidates.size() == 0) return -1;
        if (cfg.interleave_ids && candidates.size() > 1) begin
            chosen = candidates[$urandom_range(0, candidates.size() - 1)];
        end else begin
            chosen = candidates[0];
        end
        return chosen;
    endfunction

    task run_phase(uvm_phase phase);
        cyc               = 0;
        matched_burst_cnt = 0;
        r_holding         = 1'b0;
        active_idx        = -1;

        vif.arready <= 1'b0;
        vif.rvalid  <= 1'b0;
        vif.rid     <= 4'd0;
        vif.rdata   <= 128'd0;
        vif.rresp   <= 2'b00;
        vif.rlast   <= 1'b0;

        forever begin
            @(posedge vif.clk);
            cyc++;
            if (!vif.rst_n) begin
                clear_state();
                vif.arready <= 1'b0;
                vif.rvalid  <= 1'b0;
                vif.rid     <= 4'd0;
                vif.rdata   <= 128'd0;
                vif.rresp   <= 2'b00;
                vif.rlast   <= 1'b0;
                continue;
            end

            // 1. Sample AR handshake
            if (vif.arvalid && vif.arready) begin
                rd_req_t r;
                int unsigned lat;
                bit id_match;
                lat = (cfg.max_lat > cfg.min_lat) ?
                      $urandom_range(cfg.min_lat, cfg.max_lat) : cfg.min_lat;
                r.id           = vif.arid;
                r.addr         = vif.araddr;
                r.total_beats  = int'(vif.arlen) + 1;
                r.sent_beats   = 0;
                r.ready_cycle  = cyc + lat;
                r.resp         = 2'b00;
                r.force_bad_id = 1'b0;
                r.early_last   = 1'b0;

                id_match = (cfg.inject_rresp_id < 0) || (int'(vif.arid) == cfg.inject_rresp_id);
                if (id_match) begin
                    if (cfg.inject_rresp_en && matched_burst_cnt == cfg.inject_rresp_after) begin
                        r.resp = cfg.inject_rresp_val;
                    end
                    if (cfg.inject_bad_id_en && matched_burst_cnt == cfg.inject_rresp_after) begin
                        r.force_bad_id = 1'b1;
                    end
                    if (cfg.inject_early_rlast_en && matched_burst_cnt == cfg.inject_rresp_after) begin
                        r.early_last = 1'b1;
                    end
                    matched_burst_cnt++;
                end
                pending_q.push_back(r);
            end

            // 2. Sample R handshake completion
            if (r_holding && vif.rvalid && vif.rready) begin
                r_holding = 1'b0;
                if (active_idx >= 0 && active_idx < pending_q.size()) begin
                    pending_q[active_idx].sent_beats++;
                    if (pending_q[active_idx].sent_beats >= pending_q[active_idx].total_beats ||
                        pending_q[active_idx].early_last) begin
                        anf_axi_txn tr = anf_axi_txn::type_id::create("axi_rd_tr");
                        tr.is_write = 1'b0;
                        tr.id       = pending_q[active_idx].id;
                        tr.addr     = pending_q[active_idx].addr;
                        tr.len      = pending_q[active_idx].total_beats - 1;
                        tr.size     = 3'd4;
                        tr.burst    = 2'b01;
                        tr.resp     = pending_q[active_idx].resp;
                        tr.beats    = pending_q[active_idx].sent_beats;
                        ap.write(tr);
                        pending_q.delete(active_idx);
                    end
                end
                active_idx = -1;
            end

            // 3. Drive next ARREADY
            if (pending_q.size() < 16) begin
                vif.arready <= ($urandom_range(1, 100) <= cfg.ar_ready_pct);
            end else begin
                vif.arready <= 1'b0;
            end

            // 4. Drive next R channel beat
            if (!r_holding) begin
                int idx;
                if (!cfg.stall_forever_r && ($urandom_range(1, 100) <= cfg.r_valid_pct)) begin
                    idx = pick_ready_req();
                end else begin
                    idx = -1;
                end

                if (idx >= 0) begin
                    longint unsigned beat_addr;
                    bit              is_last;
                    beat_addr = pending_q[idx].addr + (longint'(pending_q[idx].sent_beats) * 16);
                    is_last   = ((pending_q[idx].sent_beats + 1) == pending_q[idx].total_beats) ||
                                pending_q[idx].early_last;
                    vif.rvalid <= 1'b1;
                    vif.rid    <= pending_q[idx].force_bad_id ? cfg.inject_bad_id_val : pending_q[idx].id;
                    vif.rdata  <= mem.read_word128(beat_addr);
                    vif.rresp  <= pending_q[idx].resp;
                    vif.rlast  <= is_last;
                    r_holding   = 1'b1;
                    active_idx  = idx;
                end else begin
                    vif.rvalid <= 1'b0;
                    vif.rlast  <= 1'b0;
                end
            end
        end
    endtask
endclass

class anf_axi_wr_slave extends uvm_component;
    `uvm_component_utils(anf_axi_wr_slave)

    virtual anf_axi_wr_if              vif;
    anf_mem_model                      mem;
    anf_axi_wr_cfg                     cfg;
    uvm_analysis_port #(anf_axi_txn)   ap;

    typedef struct {
        bit [3:0]        id;
        longint unsigned addr;
        int unsigned     total_beats;
        int unsigned     recv_beats;
    } aw_req_t;

    typedef struct {
        logic [127:0] data;
        logic [15:0]  strb;
        bit           last;
    } w_beat_t;

    typedef struct {
        bit [3:0]        id;
        longint unsigned addr;
        int unsigned     beats;
        bit [1:0]        resp;
        longint unsigned ready_cycle;
    } b_resp_t;

    aw_req_t         aw_q[$];
    w_beat_t         w_q[$];
    b_resp_t         b_q[$];
    longint unsigned cyc;
    int unsigned     wr_burst_cnt;
    bit              b_holding;

    function new(string name, uvm_component parent);
        super.new(name, parent);
        ap = new("ap", this);
    endfunction

    function void build_phase(uvm_phase phase);
        super.build_phase(phase);
        if (!uvm_config_db#(virtual anf_axi_wr_if)::get(this, "", "vif", vif)) begin
            `uvm_fatal("NO_VIF", "Failed to get anf_axi_wr_if")
        end
        if (!uvm_config_db#(anf_mem_model)::get(this, "", "mem", mem)) begin
            `uvm_fatal("NO_MEM", "Failed to get anf_mem_model for wr_slave")
        end
        if (!uvm_config_db#(anf_axi_wr_cfg)::get(this, "", "cfg", cfg)) begin
            cfg = anf_axi_wr_cfg::type_id::create("cfg");
        end
    endfunction

    function void clear_state();
        aw_q.delete();
        w_q.delete();
        b_q.delete();
        wr_burst_cnt = 0;
        b_holding    = 1'b0;
    endfunction

    task run_phase(uvm_phase phase);
        cyc          = 0;
        wr_burst_cnt = 0;
        b_holding    = 1'b0;

        vif.awready <= 1'b0;
        vif.wready  <= 1'b0;
        vif.bvalid  <= 1'b0;
        vif.bid     <= 4'd0;
        vif.bresp   <= 2'b00;

        forever begin
            @(posedge vif.clk);
            cyc++;
            if (!vif.rst_n) begin
                clear_state();
                vif.awready <= 1'b0;
                vif.wready  <= 1'b0;
                vif.bvalid  <= 1'b0;
                vif.bid     <= 4'd0;
                vif.bresp   <= 2'b00;
                continue;
            end

            // 1. Sample AW
            if (vif.awvalid && vif.awready) begin
                aw_req_t aw;
                aw.id          = vif.awid;
                aw.addr        = vif.awaddr;
                aw.total_beats = int'(vif.awlen) + 1;
                aw.recv_beats  = 0;
                aw_q.push_back(aw);
            end

            // 2. Sample W
            if (vif.wvalid && vif.wready) begin
                w_beat_t wb;
                wb.data = vif.wdata;
                wb.strb = vif.wstrb;
                wb.last = vif.wlast;
                w_q.push_back(wb);
            end

            // 3. Pair AW + W into DDR writes and enqueue B
            while (aw_q.size() > 0 && w_q.size() > 0) begin
                w_beat_t wb;
                longint unsigned beat_addr;
                wb = w_q.pop_front();
                beat_addr = aw_q[0].addr + (longint'(aw_q[0].recv_beats) * 16);
                mem.write_word128(beat_addr, wb.data, wb.strb);
                aw_q[0].recv_beats++;
                if (aw_q[0].recv_beats == aw_q[0].total_beats) begin
                    b_resp_t br;
                    int unsigned lat;
                    if (!wb.last) begin
                        `uvm_error("AXI_WR_PROTO", $sformatf("Missing WLAST on beat %0d of AW addr=0x%0h", aw_q[0].recv_beats, aw_q[0].addr))
                    end
                    lat = (cfg.max_b_lat > cfg.min_b_lat) ?
                          $urandom_range(cfg.min_b_lat, cfg.max_b_lat) : cfg.min_b_lat;
                    br.id          = aw_q[0].id;
                    br.addr        = aw_q[0].addr;
                    br.beats       = aw_q[0].total_beats;
                    br.ready_cycle = cyc + lat;
                    br.resp        = (cfg.inject_bresp_en && wr_burst_cnt == cfg.inject_bresp_after) ?
                                     cfg.inject_bresp_val : 2'b00;
                    wr_burst_cnt++;
                    b_q.push_back(br);
                    void'(aw_q.pop_front());
                end else if (wb.last) begin
                    `uvm_error("AXI_WR_PROTO", $sformatf("Early WLAST on beat %0d/%0d of AW addr=0x%0h",
                               aw_q[0].recv_beats, aw_q[0].total_beats, aw_q[0].addr))
                end
            end

            // 4. Complete B handshake
            if (b_holding && vif.bvalid && vif.bready) begin
                anf_axi_txn tr = anf_axi_txn::type_id::create("axi_wr_tr");
                b_resp_t done_b = b_q.pop_front();
                tr.is_write = 1'b1;
                tr.id       = done_b.id;
                tr.addr     = done_b.addr;
                tr.len      = done_b.beats - 1;
                tr.size     = 3'd4;
                tr.burst    = 2'b01;
                tr.resp     = done_b.resp;
                tr.beats    = done_b.beats;
                ap.write(tr);
                b_holding = 1'b0;
            end

            // 5. Drive next AWREADY / WREADY
            vif.awready <= (aw_q.size() < 16) && ($urandom_range(1, 100) <= cfg.aw_ready_pct);
            vif.wready  <= (w_q.size()  < 64) && ($urandom_range(1, 100) <= cfg.w_ready_pct);

            // 6. Drive next B
            if (!b_holding) begin
                if (!cfg.stall_forever_b && b_q.size() > 0 &&
                    b_q[0].ready_cycle <= cyc &&
                    ($urandom_range(1, 100) <= cfg.b_valid_pct)) begin
                    vif.bvalid <= 1'b1;
                    vif.bid    <= b_q[0].id;
                    vif.bresp  <= b_q[0].resp;
                    b_holding   = 1'b1;
                end else begin
                    vif.bvalid <= 1'b0;
                end
            end
        end
    endtask
endclass

`endif
