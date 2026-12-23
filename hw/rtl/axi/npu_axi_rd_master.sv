// 16-byte aligned transfers. Address generation proceeds independently
// from the response stream, with up to eight 4-KiB bursts outstanding.
module npu_axi_rd_master (
    input logic clk, rst_n, abort_i, clear_i,
    anf_dma_rd_if.master dma_rd,
    output logic rd_idle,
    output logic [39:0] load_addr,
    output logic [7:0] load_len,
    output logic load_req, load_ready,
    input logic load_grant, load_valid, m_axi_rlast,
    input logic [1:0] m_axi_rresp,
    input logic [127:0] m_axi_rdata
);
    logic [20:0] todo, pending;
    logic [3:0] bursts;
    logic busy;
    logic rd_error_r, rd_done_r;
    wire [8:0] boundary = 9'd256-{1'b0,load_addr[11:4]};
    wire [8:0] size = todo < {12'd0,boundary} ? todo[8:0] : boundary;
    wire [8:0] step = {1'b0,load_len}+1'b1;
    wire take = load_valid && load_ready;
    wire rd_cmd_ready_w = !busy && !abort_i;
    assign rd_idle = !load_req && bursts == 0;
    assign dma_rd.cmd_ready = rd_cmd_ready_w;
    assign dma_rd.data_out = m_axi_rdata;
    assign dma_rd.data_last = pending == 1;
    assign dma_rd.data_valid = load_valid && !abort_i;
    assign dma_rd.done = rd_done_r;
    assign dma_rd.error = rd_error_r;
    assign load_ready = abort_i || dma_rd.data_ready;

    always_ff @(posedge clk) begin
        if (!rst_n || clear_i) begin
            todo <= 0;
            pending <= 0;
            bursts <= 0;
            busy <= 0;
            load_req <= 0;
            rd_error_r <= 0;
            rd_done_r <= 0;
        end else begin
            rd_done_r <= 0;
            if (rd_cmd_ready_w && dma_rd.cmd_valid) begin
                rd_error_r <= |dma_rd.cmd_addr[3:0] || dma_rd.cmd_len == 0;
                busy <= 1;
                load_addr <= dma_rd.cmd_addr;
                todo <= {1'b0,dma_rd.cmd_len[23:4]} + {20'b0,|dma_rd.cmd_len[3:0]};
                pending <= {1'b0,dma_rd.cmd_len[23:4]} + {20'b0,|dma_rd.cmd_len[3:0]};
            end
            if (load_grant) begin
                load_req <= 0;
                load_addr <= load_addr+{27'b0,step,4'd0};
                todo <= todo-{12'b0,step};
            end else if (!abort_i && !rd_error_r && !load_req && todo != 0 && bursts < 8) begin
                load_len <= size[7:0]-1'b1;
                load_req <= 1;
            end
            case ({load_grant,take && m_axi_rlast})
                2'b10: bursts <= bursts+1'b1;
                2'b01: bursts <= bursts-1'b1;
                default: ;
            endcase
            if (take) begin
                if (|m_axi_rresp || (pending == 1 && !m_axi_rlast)) rd_error_r <= 1;
                pending <= pending-1'b1;
                if (pending == 1) begin
                    rd_done_r <= 1;
                    busy <= 0;
                end
            end
        end
    end
endmodule
