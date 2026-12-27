// ANF v1 structural checks. Range arithmetic is widened before comparison.
module npu_dae_decode (
    input logic clk, rst_n, start, available, advance,
    input logic [255:0] word_i,
    output logic checked,
    input logic [31:0] stream_off_i, limit_i,
    input logic [32:0] stream_end_i,
    input logic last_i,
    output logic [7:0] fault_o
);
    import anf_isa_pkg::*;
    anf_ld_t d;
    anf_conv_t c;
    anf_vec_t v;
    assign d = word_i;
    assign c = word_i;
    assign v = word_i;
    // STRIDED is rare. Accumulate shifted partial products while the
    // ring holds this word, avoiding a wide combinational DSP cascade.
    logic [47:0] distance, stride;
    logic [39:0] length, block_size;
    logic [15:0] multiplier;
    logic [4:0] rounds;
    logic [48:0] ddr_end;
    wire compact = d.q_class == 2 && d.sub_op == 3;
    wire [1:0] compact_mode = d.op_flags[3:2];
    wire [8:0] sc = {1'b0,d.cb_start}, pay = {1'b0,d.cb_end};
    // Check the ACT span independently of the variable DDR output length.
    // Use the existing iterative multiplier to avoid adding DSPs to decode.
    wire strided = (d.q_class == 1 || d.q_class == 2) && d.is_strided;
    wire [32:0] block_end = {1'b0,d.ddr_offset}+{9'b0,d.xfer_bytes};
    always_ff @(posedge clk) begin
        if (!rst_n || start || advance || !available) begin
            rounds <= 0;
            checked <= 0;
        end else if (!checked) begin
            if (compact) begin
                if (rounds == 0) begin
                    distance <= 0;
                    stride <= (48'(d.w)+3)>>2;
                    multiplier <= {8'b0,d.cb};
                    rounds <= 1;
                    ddr_end <= {16'd0,block_end};
                end else if (rounds == 6) begin
                    stride <= distance[47:0];
                    distance <= 0;
                    multiplier <= d.count;
                    rounds <= 7;
                end else if (rounds < 18) begin
                    if (multiplier[0]) distance <= distance+stride;
                    stride <= stride << 1;
                    multiplier <= multiplier >> 1;
                    rounds <= rounds+1'b1;
                end else checked <= 1;
            end else if (!strided) begin
                length <= {16'd0,d.xfer_bytes};
                ddr_end <= {16'd0,block_end};
                checked <= 1;
            end else if (rounds == 0) begin
                distance <= 0;
                stride <= {16'd0,d.ddr_stride};
                length <= {16'd0,d.xfer_bytes};
                block_size <= {16'd0,d.xfer_bytes};
                multiplier <= d.count-1'b1;
                rounds <= 1;
            end else if (rounds <= 16) begin
                if (multiplier[0]) begin
                    distance <= distance+stride;
                    length <= length+block_size;
                end
                multiplier <= multiplier >> 1;
                stride <= stride << 1;
                block_size <= block_size << 1;
                rounds <= rounds+1'b1;
            end else begin
                ddr_end <= {1'b0,distance}+{16'b0,block_end};
                checked <= 1;
            end
        end
    end
    wire [7:0] cb_end = d.cb_end == 0 ? d.cb : d.cb_end;

    function automatic logic bad_range(input logic [12:0] base, input logic [13:0] span);
        return span == 0 || {2'b0,base}+{1'b0,span} > 15'd8192;
    endfunction

    always_comb begin
        fault_o = 0;
        case (d.q_class)
            0: begin
                if (d.sub_op > 2) fault_o = 1;
                else if (|word_i[255:36] || (d.sub_op != 1 && |word_i[35:32])) fault_o = 2;
                else if (!last_i && d.sub_op == 0) fault_o = 3;
            end
            1,2: begin
                if (d.sub_op > 2 && !compact) fault_o = 1;
                else if (compact && (|d.hdr_rsvd || d.op_flags[5] || d.op_flags[1] || d.wgt_half ||
                         |d.ddr_offset[3:0] || |d.xfer_bytes[3:0] || d.xfer_bytes == 0 ||
                         |d.ddr_stride[31:8] || d.x0 != 0 || d.w == 0 || d.w > 1024 ||
                         d.count == 0 || ({1'b0,d.y0}+{1'b0,d.count}) > 1024 ||
                         d.cb < 2 || d.cb > 16 || distance != 48'(d.sram_span) ||
                         (d.op_flags[4] ?
                            (compact_mode != 0 || d.cb != 2 || d.cb0 != 1 || sc != 3 || pay != 6) :
                          compact_mode == 2 ?
                            (d.cb != 6 || d.cb0 != 2 || sc != 18 || pay != 4) :
                            (compact_mode == 3 || sc == 0 || sc > 128 || pay == 0 ||
                             9'(d.cb0) != ((sc+9'd15)>>4) ||
                             9'(d.cb) != 9'(d.cb0)+((pay+9'd15)>>4) ||
                             (compact_mode == 0 && sc+pay > 12))))) fault_o = 2;
                else if (|d.rsvd || d.space == 3 || (d.space == 1 && d.q_class == 2)
                         || d.is_strided != (d.sub_op == 2) || (d.is_strided && (d.count == 0))
                         || (d.space == 1 && (d.sub_op == 1 || |d.sram_span ||
                             length + {20'b0,d.sram_addr} > 40'd524288))
                         || (d.space != 1 && (|d.sram_addr[5:0] ||
                             d.sram_addr[19:6]+{1'b0,d.sram_span} > 15'd8192 ||
                             (!compact && length > {20'b0,d.sram_span,6'b0})))
                         || (d.sub_op == 1 && d.xfer_bytes != 0 && (d.x0 >= d.w ||
                             d.cb_start > d.cb0 || d.cb0 >= cb_end || cb_end > d.cb))) fault_o = 2;
                else if (d.xfer_bytes != 0 && ddr_end > {17'b0,limit_i}) fault_o = 5;
                else if (d.q_class == 2 && d.xfer_bytes != 0 && ddr_end > {17'b0,stream_off_i}
                         && {1'b0,d.ddr_offset} < stream_end_i) fault_o = 6;
            end
            3: begin
                if (c.sub_op > 1) fault_o = 1;
                else if (c.rsvd0 || |c.rsvd1 || (c.kh == 0) || (c.kw == 0) || (c.sh == 0) || (c.sw == 0) ||
                         (c.in_h == 0) || (c.in_w == 0) || (c.out_h == 0) || (c.out_w == 0) || (c.cin_blks == 0) ||
                         (c.cout_blks == 0) || c.cout_blks > c.dst_c_blks ||
                         bad_range(c.src0_sbase,c.src0_span) ||
                         bad_range(c.dst_sbase,c.dst_span)) fault_o = 2;
            end
            4: begin
                if (v.sub_op > 12) fault_o = 1;
                else if (v.rsvd) fault_o = 2;
                else if (v.sub_op == 12) begin
                    if (|v.src0_span || |v.src1_span || |v.dst_span || v.src1_valid ||
                        v.lut_wbase > 16376) fault_o = 2;
                end else if (bad_range(v.src0_sbase,v.src0_span) || bad_range(v.dst_sbase,v.dst_span)
                         || (v.src1_valid ? bad_range(v.src1_sbase,v.src1_span) : |v.src1_span)
                         || v.src1_valid != (v.sub_op == 2 || (v.sub_op >= 4 && v.sub_op <= 7))
                         || (v.c_blks == 0) || (v.in_h == 0) || (v.in_w == 0) || (v.out_h == 0) || (v.out_w == 0)
                         || v.in_h > 4096 || v.in_w > 4096 || v.out_h > 4096 || v.out_w > 4096)
                    fault_o = 2;
            end
            default: fault_o = 1;
        endcase
        if (|d.hdr_rsvd) fault_o = 2;
        if (last_i && fault_o == 0 && word_i[9:0] != 0) fault_o = 4;
    end
endmodule
