// In-order enqueue, one running command per FIFO. A running head stays
// allocated until the last write is visible (or the last B response).
module npu_dae_sched (
    input logic clk, rst_n, clear_i, run_i, overlap_i,
    input logic [255:0] word_i,
    input logic valid_i,
    output logic ready_o, end_o, empty_o,
    input logic [3:0] done_i,
    output logic [3:0] start_o, active_o, stalled_o,
    output logic [255:0] cmd_o [0:3]
);
    import anf_isa_pkg::*;
    typedef struct packed {
        logic [1:0] read_mask, write_mask;
        logic [12:0] lo0, lo1, low;
        logic [13:0] hi0, hi1, high;
        logic bank0, bank1, bankw, rd0, rd1, wr;
    } claim_t;

    function automatic claim_t claim(input logic [255:0] raw);
        anf_ld_t d;
        anf_vec_t v;
        anf_conv_t c;
        claim_t a;
        d = raw;
        c = raw;
        v = raw;
        a = '0;
        case (d.q_class)
            1,2: begin
                a.rd0 = d.q_class == 2 && d.xfer_bytes != 0;
                a.wr = d.q_class == 1 && d.space != 1 && d.xfer_bytes != 0;
                a.bank0 = d.space[1];
                a.bankw = d.space[1];
                a.lo0 = d.sram_addr[18:6];
                a.low = a.lo0;
                a.hi0 = {1'b0,a.lo0}+d.sram_span;
                a.high = a.hi0;
            end
            3: begin
                a.rd0 = 1;
                a.wr = 1;
                a.bank0 = c.src0_bank;
                a.bankw = c.dst_bank;
                a.lo0 = c.src0_sbase;
                a.low = c.dst_sbase;
                a.hi0 = {1'b0,a.lo0}+c.src0_span;
                a.high = {1'b0,a.low}+c.dst_span;
                if (c.sw == 2 && c.src0_bank != c.dst_bank)
                    a.write_mask[c.src0_bank] = 1;
            end
            4: begin
                a.rd0 = v.sub_op != 12;
                a.rd1 = v.src1_valid;
                a.wr = a.rd0;
                a.bank0 = v.src0_bank;
                a.bank1 = v.src1_bank;
                a.bankw = v.dst_bank;
                a.lo0 = v.src0_sbase;
                a.lo1 = v.src1_sbase;
                a.low = v.dst_sbase;
                a.hi0 = {1'b0,a.lo0}+v.src0_span;
                a.hi1 = {1'b0,a.lo1}+v.src1_span;
                a.high = {1'b0,a.low}+v.dst_span;
            end
            default: ;
        endcase
        if (a.rd0) a.read_mask[a.bank0] = 1;
        if (a.rd1) a.read_mask[a.bank1] = 1;
        if (a.wr) a.write_mask[a.bankw] = 1;
        return a;
    endfunction

    function automatic logic alias_rw(input claim_t a, input claim_t b);
        return b.wr && ((a.rd0 && a.bank0 == b.bankw && {1'b0,a.lo0} < b.high && {1'b0,b.low} < a.hi0)
                     || (a.rd1 && a.bank1 == b.bankw && {1'b0,a.lo1} < b.high && {1'b0,b.low} < a.hi1));
    endfunction

    function automatic logic conflict(input claim_t a, input claim_t b);
        return |(a.read_mask & b.read_mask) || |(a.write_mask & b.write_mask)
            || alias_rw(a,b) || alias_rw(b,a);
    endfunction

    logic [15:0] issued [0:3], retired [0:3];
    // A FIFO has only sixteen live entries. Maintain occupancy directly
    // instead of subtracting two wrapping sequence counters on ready/WE.
    logic [4:0] outstanding [0:3];
    logic [3:0] earlier [0:3];
    logic [3:0] full, present, retire, commit, push, eligible, winner;
    logic [31:0] serial_no, age [0:3];
    logic [255:0] head [0:3];
    logic [3:0] loaded, can_issue;
    logic [3:0] waiting [0:3];
    claim_t resources [0:3];
    wire [3:0] queue_id = word_i[3:0];
    wire accept = valid_i && ready_o;
    assign empty_o = !(|present);
    assign end_o = accept && word_i[9:0] == 0;
    assign retire = (commit & 4'b1101) | (done_i & active_o & 4'b0010);

    always_comb begin
        ready_o = run_i && (overlap_i || empty_o);
        case (queue_id)
            0: case (word_i[9:4])
                0: ready_o &= empty_o;
                1: ready_o &= !(|(present & word_i[35:32]));
                default: ;
            endcase
            1: ready_o &= !full[0];
            2: ready_o &= !full[1];
            3: ready_o &= !full[2];
            4: ready_o &= !full[3];
            default: ready_o = 0;
        endcase
        // The 16-entry per-queue full check enforces the 16K
        // outstanding bound before every enqueue.
    end

    for (genvar q=0; q<4; q++) begin : queues
        (* ram_style="distributed" *) logic [287:0] fifo [0:15];
        logic [3:0] pending [0:15];
        // The low four bits uniquely identify a live predecessor in a
        // depth-16 queue. A match clears pending permanently on retirement.
        logic [3:0] target [0:15][0:3];
        wire [3:0] wp = issued[q][3:0];
        wire [3:0] rp = retired[q][3:0];
        assign full[q] = outstanding[q] == 16;
        assign present[q] = outstanding[q] != 0;
        assign push[q] = accept && queue_id == q+1;
        // The asynchronous LUTRAM read terminates at the shadow slot.
        // A slot stays immutable through the visibility/commit cycle.
        always_ff @(posedge clk) begin
            if (!rst_n || clear_i || retire[q]) loaded[q] <= 0;
            else if (present[q] && !loaded[q]) begin
                {age[q],head[q]} <= fifo[rp];
                loaded[q] <= 1;
            end
            resources[q] <= claim(head[q]);
        end
        assign waiting[q] = pending[rp];

        always_ff @(posedge clk) begin
            if (push[q]) fifo[wp] <= {serial_no,word_i};
            if (!rst_n || clear_i) begin
                issued[q] <= 0;
                retired[q] <= 0;
                outstanding[q] <= 0;
            end else begin
                if (push[q]) issued[q] <= issued[q]+1'b1;
                if (retire[q]) retired[q] <= retired[q]+1'b1;
                case ({push[q],retire[q]})
                    2'b10: outstanding[q] <= outstanding[q]+1'b1;
                    2'b01: outstanding[q] <= outstanding[q]-1'b1;
                    default: ;
                endcase
            end
        end
        for (genvar p=0; p<4; p++) begin : dependency
            wire [1:0] code = word_i[16+p*2+:2];
            wire [1:0] delta = code-2'd1;
            wire [3:0] required_slot = issued[p][3:0]-{2'b0,delta}-1'b1;
            for (genvar k=0; k<16; k++) begin : entry
                always_ff @(posedge clk) begin
                    if (push[q] && wp == k) begin
                        target[k][p] <= required_slot;
                        pending[k][p] <= (p != q) && code != 0 &&
                            outstanding[p] > ({3'b0,delta}+{4'b0,retire[p]});
                    end else if (retire[p] && target[k][p] == retired[p][3:0])
                        pending[k][p] <= 0;
                end
            end
        end
    end

    logic [3:0] described;
    always_ff @(posedge clk) begin
        described <= loaded & ~retire;
        can_issue <= eligible;
        for (int i=0;i<4;i++)
            for (int j=0;j<4;j++)
                earlier[i][j] <= age[j] < age[i];
    end
    always_comb begin
        eligible = described & ~active_o;
        if (!run_i) eligible = 0;
        for (int i=0; i<4; i++) begin
            if (|waiting[i]) eligible[i] = 0;
            for (int j=0; j<4; j++)
                if (active_o[j] && ((i>=2 && j>=2) || conflict(resources[i], resources[j])))
                    eligible[i] = 0;
        end
        // Conflict results describe the previous cycle. Suppress a
        // second launch until that decision includes the new owner.
        winner = (run_i && !(|start_o)) ? (can_issue & loaded & ~active_o) : 0;
        for (int i=0; i<4; i++)
            for (int j=0; j<4; j++)
                if (can_issue[j] && earlier[i][j]) winner[i] = 0;
        stalled_o = present & ~active_o & ~winner;
    end

    always_ff @(posedge clk) begin
        if (!rst_n || clear_i) begin
            serial_no <= 0;
            active_o <= 0;
            start_o <= 0;
            commit <= 0;
        end else begin
            if (accept) serial_no <= serial_no+1'b1;
            commit <= active_o & done_i & ~retire;
            active_o <= (active_o | winner) & ~retire;
            start_o <= winner;
            for (int i=0; i<4; i++)
                if (winner[i]) cmd_o[i] <= head[i];
        end
    end
endmodule
