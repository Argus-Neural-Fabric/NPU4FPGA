// ST_COMPACT v1. Input is the existing store FIFO, in NHWC16 order.
// Only complete records enter the drain buffer. The cursor spans ST commands.
module nhwc_anchor_compactor import anf_rtl_types_pkg::*; #(
    parameter int AW=40
)(
    input logic clk, rst_n, start,
    input anf_dma_cmd_t cfg,
    input logic [AW-1:0] base,
    input logic [31:0] threshold,
    input logic valid, last,
    input logic [127:0] din,
    output logic ready, done,
    output logic [31:0] status,
    output logic cmd_valid, data_valid, data_last,
    output logic [AW-1:0] cmd_addr,
    output logic [23:0] cmd_len,
    output logic [127:0] data_out,
    input logic cmd_ready, data_ready, wr_done
);
    typedef enum logic [3:0] {IDLE, GATHER, SELECT_HIT, PUT, SEND, DRAIN, RESP, FINISH} state_t;
    state_t state;
    logic [19:0] cursor, capacity;
    logic overflow, final_pixel, closing;
    logic [9:0] x,y, xmax;
    logic [2:0] head, anchor;
    logic [1:0] mode;
    logic yolo;
    logic [7:0] scores, pay;
    logic [4:0] blocks, prefix, block_idx, part, beats;
    logic signed [7:0] cutoff;
    logic [5:0] hits, add_hits;
    logic [15:0] pass;
    logic [127:0] clean;
    logic [127:0] p0,p1,p2,p3,p4,p5;
    (* ram_style="distributed" *) logic [127:0] pixel[0:15];
    (* ram_style="distributed" *) logic [127:0] fifo[0:31];
    logic [5:0] used;
    logic [4:0] rd;
    logic [AW-1:0] next_addr;
    logic [127:0] record_word;
    wire [31:0] header = {mode,head,4'b0,anchor,x,y};
    wire [143:0] cls18 = {p1[15:0],p0};
    wire [335:0] boxes = {p4[79:0],p3,p2};
    wire [143:0] yolo_data = {p1[15:0],p0};
    wire [4:0] prev_part = part - 1'b1;
    assign status = {overflow,11'b0,cursor};
    assign ready = state == GATHER;
    assign done = state == FINISH;
    assign cmd_valid = state == SEND;
    assign cmd_addr = next_addr;
    assign cmd_len = {14'b0,used,4'b0};
    assign data_valid = state == DRAIN;
    assign data_out = fifo[rd];
    assign data_last = {1'b0,rd}+6'd1 == used;

    // Mask the final block of each section before testing signed logits.
    always_comb begin
        clean = din;
        pass = 0;
        for (int i=0; i<16; i++) begin
            pass[i] = $signed(din[i*8+:8]) >= cutoff;
            if (!yolo && mode != 2) begin
                if (block_idx < prefix) begin
                    if (int'(block_idx)*16+i >= int'(scores)) begin
                        clean[i*8+:8] = 0;
                        pass[i] = 0;
                    end
                end else begin
                    pass[i] = 0;
                    if ((int'(block_idx)-int'(prefix))*16+i >= int'(pay))
                        clean[i*8+:8] = 0;
                end
            end
        end
        add_hits = 0;
        if (yolo) begin
            if (block_idx == 0) add_hits[1:0] = {pass[10],pass[4]};
            else add_hits[2] = pass[0];
        end else if (mode == 2) begin
            if (block_idx == 0) begin
                for (int i=0;i<5;i++) add_hits[i] = |pass[3*i+:3];
                add_hits[5] = pass[15];
            end else if (block_idx == 1) add_hits[5] = |pass[1:0];
        end else add_hits[0] = |pass;
    end

    always_comb begin
        record_word = {96'd0,header};
        if (yolo)
            record_word[79:32] = yolo_data[anchor*48+:48];
        else if (mode == 2)
            record_word[127:32] = {boxes[anchor*56+:56],p5[anchor*16+:16],cls18[anchor*24+:24]};
        else if (mode == 1) begin
            if (part != 0) record_word = pixel[prev_part[3:0]];
        end else record_word[127:32] = p0[95:0] | (p1[95:0] << {scores[3:0],3'b0});
    end

    // Data arrays have no reset. No lane can be emitted until it was written.
    always_ff @(posedge clk) begin
        if (ready && valid) begin
            pixel[block_idx[3:0]] <= clean;
            case (block_idx)
                0: p0 <= clean;
                1: p1 <= clean;
                2: p2 <= clean;
                3: p3 <= clean;
                4: p4 <= clean;
                5: p5 <= clean;
                default: ;
            endcase
        end
        if (state == PUT) fifo[used[4:0]] <= record_word;
    end

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            cursor <= 0;
            overflow <= 0;
            used <= 0;
        end else case (state)
            IDLE: if (start) begin
                if (cfg.op_flags[0]) cursor <= 0;
                capacity <= cfg.length[23:4];
                next_addr <= base + AW'(cfg.ddr_addr) +
                             (cfg.op_flags[0] ? '0 : AW'({cursor,4'b0}));
                mode <= cfg.op_flags[3:2];
                yolo <= cfg.op_flags[4];
                beats <= cfg.op_flags[3:2]==1 ? cfg.cb[4:0]+1'b1 : 5'd1;
                head <= cfg.head_id;
                cutoff <= threshold[8] ? threshold[7:0] : cfg.stride[7:0];
                scores <= cfg.cb_start;
                pay <= cfg.cb_end;
                prefix <= cfg.cb0[4:0];
                blocks <= cfg.cb[4:0];
                x <= 0;
                y <= cfg.y0[9:0];
                xmax <= cfg.w[9:0]-1'b1;
                block_idx <= 0;
                hits <= 0;
                used <= 0;
                closing <= 0;
                state <= GATHER;
            end
            GATHER: if (valid) begin
                hits <= hits | add_hits;
                if (block_idx+1'b1 == blocks) begin
                    block_idx <= 0;
                    final_pixel <= last;
                    if (last || |(hits | add_hits)) state <= SELECT_HIT;
                    else begin
                        x <= x == xmax ? 0 : x+1'b1;
                        if (x == xmax) y <= y+1'b1;
                    end
                end else block_idx <= block_idx+1'b1;
            end
            SELECT_HIT: begin
                if (hits == 0) begin
                    x <= x == xmax ? 0 : x+1'b1;
                    if (x == xmax) y <= y+1'b1;
                    if (!final_pixel) state <= GATHER;
                    else begin
                        closing <= 1;
                        state <= used == 0 ? FINISH : SEND;
                    end
                end else if ({1'b0,cursor}+21'(beats) > {1'b0,capacity}) begin
                    overflow <= 1;
                    hits <= 0;
                end else if (used+6'(beats) > 32) state <= SEND;
                else begin
                    anchor <= hits[0] ? 0 : hits[1] ? 1 : hits[2] ? 2 :
                              hits[3] ? 3 : hits[4] ? 4 : 5;
                    hits <= hits & (hits-1'b1);
                    part <= 0;
                    state <= PUT;
                end
            end
            PUT: begin
                used <= used+1'b1;
                cursor <= cursor+1'b1;
                part <= part+1'b1;
                if (part+1'b1 == beats) state <= SELECT_HIT;
            end
            SEND: if (cmd_ready) begin
                rd <= 0;
                state <= DRAIN;
            end
            DRAIN: if (data_ready) begin
                rd <= rd+1'b1;
                if (data_last) state <= RESP;
            end
            RESP: if (wr_done) begin
                next_addr <= next_addr + AW'(cmd_len);
                used <= 0;
                state <= closing ? FINISH : SELECT_HIT;
            end
            FINISH: state <= IDLE;
            default: state <= IDLE;
        endcase
    end
endmodule
