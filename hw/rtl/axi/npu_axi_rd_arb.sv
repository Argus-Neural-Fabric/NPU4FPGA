// Hold the chosen master during AR backpressure. Both sources hold their
// requests until grant. RID routes each beat independently.
module npu_axi_rd_arb (
    input logic clk, rst_n,
    input logic fetch_req, load_req,
    input logic [39:0] fetch_addr, load_addr,
    input logic [7:0] fetch_len, load_len,
    output logic fetch_grant, load_grant,
    output logic [39:0] m_axi_araddr,
    output logic [7:0] m_axi_arlen,
    output logic [3:0] m_axi_arid,
    output logic m_axi_arvalid,
    input logic m_axi_arready,
    input logic [3:0] m_axi_rid,
    input logic m_axi_rvalid, load_ready,
    output logic m_axi_rready, fetch_beat, load_valid, bad_id
);
    logic locked, saved, prefer_fetch;
    wire select_fetch = locked ? saved : fetch_req && (!load_req || prefer_fetch);
    assign m_axi_arvalid = fetch_req || load_req;
    assign m_axi_araddr = select_fetch ? fetch_addr : load_addr;
    assign m_axi_arlen = select_fetch ? fetch_len : load_len;
    assign m_axi_arid = select_fetch ? 8 : 0;
    assign fetch_grant = m_axi_arvalid && m_axi_arready && select_fetch;
    assign load_grant = m_axi_arvalid && m_axi_arready && !select_fetch;
    assign fetch_beat = m_axi_rvalid && m_axi_rid == 8;
    assign load_valid = m_axi_rvalid && m_axi_rid == 0;
    assign bad_id = m_axi_rvalid && m_axi_rid != 0 && m_axi_rid != 8;
    assign m_axi_rready = m_axi_rid != 0 || load_ready;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            locked <= 0;
            prefer_fetch <= 1;
        end else begin
            locked <= m_axi_arvalid && !m_axi_arready;
            saved <= select_fetch;
            if (fetch_grant || load_grant) prefer_fetch <= !select_fetch;
        end
    end
endmodule
