// Committed AW lengths are retained through abort. The registered W
// payload is held under backpressure; remaining beats drain with zero strobe.
module npu_axi_wr_master (
    input logic clk, rst_n, abort_i, clear_i,
    anf_dma_wr_if.master dma_wr,
    output logic wr_idle,
    output logic [39:0] m_axi_awaddr,
    output logic [7:0] m_axi_awlen,
    output logic m_axi_awvalid,
    input logic m_axi_awready,
    output logic [127:0] m_axi_wdata,
    output logic [15:0] m_axi_wstrb,
    output logic m_axi_wvalid, m_axi_wlast,
    input logic m_axi_wready,
    input logic [1:0] m_axi_bresp,
    input logic [3:0] m_axi_bid,
    input logic m_axi_bvalid,
    output logic m_axi_bready
);
    logic [20:0] todo, pending;
    logic [15:0] final_mask;
    logic busy;
    logic wr_error_r, wr_done_r;
    logic [3:0] outstanding, queued;
    logic [2:0] wp, rp;
    logic [7:0] sizes [0:7];
    logic [7:0] beat;
    wire [8:0] boundary = 9'd256-{1'b0,m_axi_awaddr[11:4]};
    wire [8:0] size = todo < {12'd0,boundary} ? todo[8:0] : boundary;
    wire [8:0] step = {1'b0,m_axi_awlen}+1'b1;
    wire post = m_axi_awvalid && m_axi_awready;
    wire response = m_axi_bvalid && m_axi_bready;
    wire advance = !m_axi_wvalid || m_axi_wready;
    wire pack_word = advance && queued != 0 && (abort_i || dma_wr.data_valid);
    wire tail = beat == sizes[rp];
    wire wr_cmd_ready_w = !abort_i && !busy;
    assign dma_wr.cmd_ready = wr_cmd_ready_w;
    assign dma_wr.data_ready = advance && queued != 0 && !abort_i;
    assign dma_wr.done = wr_done_r;
    assign dma_wr.error = wr_error_r;
    assign wr_idle = outstanding == 0 && !m_axi_awvalid && queued == 0 && !m_axi_wvalid;
    assign m_axi_bready = 1;
    always_ff @(posedge clk) begin
        if (!rst_n || clear_i) begin
            busy <= 0;
            wr_error_r <= 0;
            wr_done_r <= 0;
            todo <= 0;
            pending <= 0;
            outstanding <= 0;
            queued <= 0;
            wp <= 0;
            rp <= 0;
            beat <= 0;
            m_axi_awvalid <= 0;
            m_axi_wvalid <= 0;
            m_axi_wlast <= 0;
        end else begin
            wr_done_r <= 0;
            if (wr_cmd_ready_w && dma_wr.cmd_valid) begin
                busy <= 1;
                wr_error_r <= |dma_wr.cmd_addr[3:0] || dma_wr.cmd_len == 0;
                m_axi_awaddr <= dma_wr.cmd_addr;
                todo <= {1'b0,dma_wr.cmd_len[23:4]} + {20'b0,|dma_wr.cmd_len[3:0]};
                pending <= {1'b0,dma_wr.cmd_len[23:4]} + {20'b0,|dma_wr.cmd_len[3:0]};
                final_mask <= dma_wr.cmd_len[3:0] == 0 ? 16'hffff :
                              (16'd1 << dma_wr.cmd_len[3:0])-1'b1;
            end
            if (post) begin
                sizes[wp] <= m_axi_awlen;
                wp <= wp+1'b1;
                m_axi_awvalid <= 0;
                m_axi_awaddr <= m_axi_awaddr+{27'b0,step,4'd0};
                todo <= todo-{12'd0,step};
            end else if (!abort_i && !wr_error_r && !m_axi_awvalid && todo != 0 && outstanding < 8) begin
                m_axi_awlen <= size[7:0]-1'b1;
                m_axi_awvalid <= 1;
            end
            case ({post,response})
                2'b10: outstanding <= outstanding+1'b1;
                2'b01: outstanding <= outstanding-1'b1;
                default: ;
            endcase
            case ({post,pack_word && tail})
                2'b10: queued <= queued+1'b1;
                2'b01: queued <= queued-1'b1;
                default: ;
            endcase
            if (advance) m_axi_wvalid <= pack_word;
            if (pack_word) begin
                m_axi_wlast <= tail;
                m_axi_wdata <= abort_i ? '0 : dma_wr.data_in;
                m_axi_wstrb <= abort_i ? 0 : (pending == 1 ? final_mask : 16'hffff);
                pending <= pending-1'b1;
                beat <= tail ? 0 : beat+1'b1;
                if (tail) rp <= rp+1'b1;
            end
            if (response) begin
                if (|m_axi_bresp || |m_axi_bid) wr_error_r <= 1;
                else if (outstanding == 1 && todo == 0 && !abort_i) begin
                    busy <= 0;
                    wr_done_r <= 1;
                end
            end
        end
    end
endmodule
