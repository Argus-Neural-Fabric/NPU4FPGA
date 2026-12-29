// =============================================================================
// tb_ws_col_2x_ooc.sv - V1 Dual-Clock Column + Dual-Accumulator XSim Testbench
//
// Verifies:
//   1. Random activations [-128,127] x random weights [-127,127] exact INT32 match
//   2. WP486 sign-borrow corner cases (-128/-127/+127 alternating & worst-case)
//   3. Long-K continuous full-rate dual-phase streaming (K=32, M=64) + last-K drain
//   4. Single-phase (odd OC, pair=0) and K=1 tail cases
//   5. Downstream wb_ready backpressure (random + burst stalls within skid capacity)
//   6. Soft reset, hard reset, and MMCM relock (phase-offset restart) -> 0 phase swap
// =============================================================================
`timescale 1ns / 1ps

module tb_ws_col_2x_ooc;
    localparam int ROWS  = 16;
    localparam int SB_AW = 13;
    localparam int IDX_W = 9;

    // Coincident MMCM-style 1x (300 MHz) & 2x (600 MHz) clock generator:
    //   tick&3 == 0: clk=0, clk_2x=0
    //   tick&3 == 1: clk=1, clk_2x=1  (COINCIDENT rising edges!)
    //   tick&3 == 2: clk=1, clk_2x=0
    //   tick&3 == 3: clk=0, clk_2x=1  (mid-cycle 2x rising edge)
    logic clk_m    = 1'b0;
    logic clk_2x_m = 1'b0;
    bit   clk_en   = 1'b1;
    int   tick_cnt = 0;
    always begin
        #0.833;
        if (clk_en) begin
            tick_cnt++;
            case (tick_cnt & 3)
                0: begin clk_m = 1'b0; clk_2x_m = 1'b0; end
                1: begin clk_m = 1'b1; clk_2x_m = 1'b1; end
                2: begin clk_m = 1'b1; clk_2x_m = 1'b0; end
                3: begin clk_m = 1'b0; clk_2x_m = 1'b1; end
            endcase
        end
    end

    logic               rst_n      = 1'b0;
    logic               soft_rst_n = 1'b0;
    logic               w_we       = 1'b0;
    logic [2:0]         w_pair     = 3'd0;
    logic               w_wr_bank  = 1'b0;
    logic               w_wr_phase = 1'b0;
    logic signed [7:0]  w_wr_data_lo = 8'sd0;
    logic signed [7:0]  w_wr_data_hi = 8'sd0;

    logic [127:0]       act0_vec_in = '0;
    logic [127:0]       act1_vec_in = '0;
    logic [127:0]       act2_vec_in = '0;
    logic [127:0]       act3_vec_in = '0;
    logic               act_bank_in = 1'b0;

    logic               in_valid     = 1'b0;
    logic               in_first_k   = 1'b0;
    logic               in_last_k    = 1'b0;
    logic               in_pair      = 1'b1;
    logic [3:0]         in_pix_valid = 4'hF;
    logic [SB_AW-1:0]   in_wr_addr   = '0;
    logic [IDX_W-1:0]   in_pidx      = '0;

    logic signed [31:0] ch_bias_a = 32'sd0, ch_bias_b = 32'sd0;
    logic [7:0]         ch_scale_a = 8'd1,  ch_scale_b = 8'd1;
    logic signed [7:0]  r_bias_a = 8'sd0,   r_bias_b = 8'sd0;
    logic [17:0]        ctrl_in = '0;

    logic               sa_out_valid;
    logic signed [31:0] sa_p0_a, sa_p1_a, sa_p2_a, sa_p3_a;
    logic signed [31:0] sa_p0_b, sa_p1_b, sa_p2_b, sa_p3_b;

    logic               wb_valid;
    logic               wb_ready = 1'b1;
    logic               wb_is_phB;
    logic [3:0]         wb_pix_valid;
    logic [SB_AW-1:0]   wb_addr;
    logic [31:0]        wb_data;
    logic [4:0]         skid_level;
    logic               skid_overflow;

    ws_col_2x_ooc_proto dut (
        .clk          (clk_m),
        .clk_2x       (clk_2x_m),
        .rst_n        (rst_n),
        .soft_rst_n   (soft_rst_n),
        .w_we         (w_we),
        .w_pair       (w_pair),
        .w_wr_bank    (w_wr_bank),
        .w_wr_phase   (w_wr_phase),
        .w_wr_data_lo (w_wr_data_lo),
        .w_wr_data_hi (w_wr_data_hi),
        .act0_vec_in  (act0_vec_in),
        .act1_vec_in  (act1_vec_in),
        .act2_vec_in  (act2_vec_in),
        .act3_vec_in  (act3_vec_in),
        .act_bank_in  (act_bank_in),
        .in_valid     (in_valid),
        .in_first_k   (in_first_k),
        .in_last_k    (in_last_k),
        .in_pair      (in_pair),
        .in_pix_valid (in_pix_valid),
        .in_wr_addr   (in_wr_addr),
        .in_pidx      (in_pidx),
        .ch_bias_a    (ch_bias_a),
        .ch_scale_a   (ch_scale_a),
        .r_bias_a     (r_bias_a),
        .ch_bias_b    (ch_bias_b),
        .ch_scale_b   (ch_scale_b),
        .r_bias_b     (r_bias_b),
        .ctrl_in      (ctrl_in),
        .sa_out_valid (sa_out_valid),
        .sa_p0_a      (sa_p0_a), .sa_p1_a (sa_p1_a), .sa_p2_a (sa_p2_a), .sa_p3_a (sa_p3_a),
        .sa_p0_b      (sa_p0_b), .sa_p1_b (sa_p1_b), .sa_p2_b (sa_p2_b), .sa_p3_b (sa_p3_b),
        .wb_valid     (wb_valid),
        .wb_ready     (wb_ready),
        .wb_is_phB    (wb_is_phB),
        .wb_pix_valid (wb_pix_valid),
        .wb_addr      (wb_addr),
        .wb_data      (wb_data),
        .skid_level   (skid_level),
        .skid_overflow(skid_overflow)
    );

    int err_cnt = 0;
    int total_mac_checks = 0;
    int total_wb_checks  = 0;

    function automatic logic signed [7:0] ref_requant(
        input logic signed [31:0] acc,
        input logic signed [31:0] cbias,
        input logic [7:0]         cscale,
        input logic signed [7:0]  rbias,
        input logic [5:0]         shift,
        input logic [7:0]         gscale,
        input logic               per_ch,
        input logic               bias_en,
        input logic               relu_en
    );
        logic signed [32:0] s33;
        logic signed [8:0]  sc9;
        logic signed [41:0] prod, rnd, sh;
        logic signed [7:0]  sat, qv;
        logic signed [8:0]  add9;
        s33  = 33'(acc) + (per_ch ? 33'(cbias) : 33'sd0);
        sc9  = $signed({1'b0, per_ch ? cscale : gscale});
        prod = 42'(s33) * 42'(sc9);
        rnd  = prod + ((shift != 0) ? (42'sd1 <<< (shift - 6'd1)) : 42'sd0);
        sh   = rnd >>> shift;
        if (sh > 42'sd127)       sat = 8'sd127;
        else if (sh < -42'sd128) sat = -8'sd128;
        else                     sat = sh[7:0];
        if (bias_en && !per_ch) begin
            add9 = 9'(sat) + 9'(rbias);
            if (add9 > 9'sd127)       qv = 8'sd127;
            else if (add9 < -9'sd128) qv = -8'sd128;
            else                      qv = add9[7:0];
        end else begin
            qv = sat;
        end
        return (relu_en && qv[7]) ? 8'sd0 : qv;
    endfunction

    task automatic do_reset(input int extra_2x_ticks);
        rst_n      = 1'b0;
        soft_rst_n = 1'b0;
        w_we       = 1'b0;
        in_valid   = 1'b0;
        wb_ready   = 1'b1;
        repeat (6) @(posedge clk_m);
        if (extra_2x_ticks > 0) begin
            // Simulate MMCM unlock / relock with arbitrary tick offset
            clk_en = 1'b0;
            #10;
            tick_cnt = tick_cnt + extra_2x_ticks;
            clk_en = 1'b1;
        end
        repeat (4) @(posedge clk_m);
        @(negedge clk_m);
        rst_n      = 1'b1;
        soft_rst_n = 1'b1;
        repeat (6) @(posedge clk_m); // let local phase recovery lock
    endtask

    task automatic load_weights(
        input logic bank,
        input logic phase,
        input logic signed [7:0] w [0:15]
    );
        for (int p = 0; p < 8; p++) begin
            @(negedge clk_m);
            w_we         = 1'b1;
            w_pair       = p[2:0];
            w_wr_bank    = bank;
            w_wr_phase   = phase;
            w_wr_data_lo = w[p];
            w_wr_data_hi = w[p + 8];
            @(posedge clk_m);
        end
        @(negedge clk_m);
        w_we = 1'b0;
        @(posedge clk_m); // 1 cycle for w_we_a/b reg -> w_bank write
    endtask

    // Reference queues for checking raw MAC outputs and quantized WB outputs
    typedef struct {
        logic signed [31:0] a0, a1, a2, a3;
        logic signed [31:0] b0, b1, b2, b3;
    } mac_exp_t;

    typedef struct {
        logic               is_phB;
        logic [3:0]         pv;
        logic [SB_AW-1:0]   addr;
        logic [31:0]        data;
    } wb_exp_t;

    mac_exp_t mac_q[$];
    wb_exp_t  wb_q[$];

    // Continuous monitors
    always @(posedge clk_m) begin
        if (soft_rst_n) begin
            if (skid_overflow) begin
                $display("ERROR @%0t: skid_overflow asserted!", $time);
                err_cnt++;
            end
            if (sa_out_valid) begin
                if (mac_q.size() == 0) begin
                    $display("ERROR @%0t: unexpected sa_out_valid!", $time);
                    err_cnt++;
                end else begin
                    automatic mac_exp_t exp = mac_q.pop_front();
                    total_mac_checks++;
                    if (sa_p0_a !== exp.a0 || sa_p1_a !== exp.a1 ||
                        sa_p2_a !== exp.a2 || sa_p3_a !== exp.a3 ||
                        sa_p0_b !== exp.b0 || sa_p1_b !== exp.b1 ||
                        sa_p2_b !== exp.b2 || sa_p3_b !== exp.b3) begin
                        $display("ERROR @%0t: MAC mismatch! A=(%0d,%0d,%0d,%0d) exp=(%0d,%0d,%0d,%0d) | B=(%0d,%0d,%0d,%0d) exp=(%0d,%0d,%0d,%0d)",
                                 $time,
                                 sa_p0_a, sa_p1_a, sa_p2_a, sa_p3_a, exp.a0, exp.a1, exp.a2, exp.a3,
                                 sa_p0_b, sa_p1_b, sa_p2_b, sa_p3_b, exp.b0, exp.b1, exp.b2, exp.b3);
                        err_cnt++;
                    end
                end
            end
            if (wb_valid && wb_ready) begin
                if (wb_q.size() == 0) begin
                    $display("ERROR @%0t: unexpected wb_valid!", $time);
                    err_cnt++;
                end else begin
                    automatic wb_exp_t exp = wb_q.pop_front();
                    total_wb_checks++;
                    if (wb_is_phB !== exp.is_phB || wb_pix_valid !== exp.pv ||
                        wb_addr !== exp.addr || wb_data !== exp.data) begin
                        $display("ERROR @%0t: WB mismatch! phB=%0b(exp %0b) pv=%h(exp %h) addr=%0d(exp %0d) data=%h(exp %h)",
                                 $time, wb_is_phB, exp.is_phB, wb_pix_valid, exp.pv,
                                 wb_addr, exp.addr, wb_data, exp.data);
                        err_cnt++;
                    end
                end
            end
        end
    end

    task automatic run_tile_test(
        input string name,
        input int    K_blks,
        input int    M_grps,
        input bit    pair_en,
        input bit    corner_mode,
        input bit    per_ch,
        input bit    bias_en,
        input bit    relu_en,
        input logic [5:0] shift,
        input logic [7:0] gscale,
        input bit    bp_enable,
        input int    seed
    );
        logic signed [7:0]  w_a [0:63][0:15];
        logic signed [7:0]  w_b [0:63][0:15];
        logic signed [31:0] acc_a [0:511][0:3];
        logic signed [31:0] acc_b [0:511][0:3];
        int rng = seed;
        int cyc_start, cyc_end;

        // Configure quantization parameters
        @(negedge clk_m);
        ch_bias_a  = (seed * 37) - 12345;
        ch_bias_b  = -(seed * 53) + 6789;
        ch_scale_a = 8'((seed * 13) % 180 + 20);
        ch_scale_b = 8'((seed * 29) % 180 + 25);
        r_bias_a   = signed'(8'((seed * 7) % 60 - 30));
        r_bias_b   = signed'(8'((seed * 11) % 60 - 30));
        ctrl_in    = {shift, gscale, per_ch, bias_en, relu_en, 1'b0};

        // Generate weights for all K_blks
        for (int k = 0; k < K_blks; k++) begin
            for (int r = 0; r < 16; r++) begin
                if (corner_mode) begin
                    case ((k + r) % 4)
                        0: begin w_a[k][r] = -8'sd127; w_b[k][r] =  8'sd127; end
                        1: begin w_a[k][r] =  8'sd127; w_b[k][r] = -8'sd127; end
                        2: begin w_a[k][r] = -8'sd127; w_b[k][r] = -8'sd127; end
                        3: begin w_a[k][r] =  8'sd127; w_b[k][r] =  8'sd127; end
                    endcase
                end else begin
                    // Valid WP486 weights in [-127, +127]
                    w_a[k][r] = signed'(8'(($urandom(rng) % 255) - 127));
                    w_b[k][r] = signed'(8'(($urandom(rng) % 255) - 127));
                end
            end
        end

        // Preload K=0 weights into bank 0 (Phase A and Phase B)
        load_weights(1'b0, 1'b0, w_a[0]);
        load_weights(1'b0, 1'b1, w_b[0]);

        for (int m = 0; m < M_grps; m++) begin
            for (int p = 0; p < 4; p++) begin
                acc_a[m][p] = 32'sd0;
                acc_b[m][p] = 32'sd0;
            end
        end

        cyc_start = 0;
        for (int k = 0; k < K_blks; k++) begin
            automatic bit is_first = (k == 0);
            automatic bit is_last  = (k == K_blks - 1);
            automatic bit bk       = k[0];
            automatic int k_stride = (M_grps < 16) ? 16 : M_grps;
            // On last K with pair_en, pace every 2 cycles so Phase B shares requant
            automatic int total_c  = (is_last && pair_en) ? (2 * M_grps) : k_stride;

            for (int c = 0; c < total_c; c++) begin
                automatic bit emit_act = (is_last && pair_en) ? ((c & 1) == 0) : (c < M_grps);
                automatic int m        = (is_last && pair_en) ? (c >> 1) : c;
                automatic bit load_nxt = (!is_last) && (c >= total_c - 16) && (c < total_c);
                automatic int w_beat   = c - (total_c - 16);

                @(negedge clk_m);
                // Shadow load next K-block during last 16 cycles of current K-block
                if (load_nxt) begin
                    w_we         = 1'b1;
                    w_pair       = w_beat[2:0];
                    w_wr_bank    = ~bk;
                    w_wr_phase   = w_beat[3];
                    w_wr_data_lo = w_beat[3] ? w_b[k+1][w_beat[2:0]]     : w_a[k+1][w_beat[2:0]];
                    w_wr_data_hi = w_beat[3] ? w_b[k+1][w_beat[2:0] + 8] : w_a[k+1][w_beat[2:0] + 8];
                end else begin
                    w_we = 1'b0;
                end

                // Bounded backpressure burst (<= 10 cycles deficit during last_k, fits 16-entry skid)
                if (bp_enable) begin
                    wb_ready = !(is_last && (c >= 4) && (c < 14));
                end else begin
                    wb_ready = 1'b1;
                end

                if (emit_act) begin
                    logic signed [7:0] a0 [0:15], a1 [0:15], a2 [0:15], a3 [0:15];
                    mac_exp_t me;
                    me.a0 = 0; me.a1 = 0; me.a2 = 0; me.a3 = 0;
                    me.b0 = 0; me.b1 = 0; me.b2 = 0; me.b3 = 0;
                    for (int r = 0; r < 16; r++) begin
                        if (corner_mode) begin
                            case ((m + r) % 4)
                                0: begin a0[r] = -8'sd128; a1[r] =  8'sd127; a2[r] = -8'sd128; a3[r] = -8'sd128; end
                                1: begin a0[r] =  8'sd127; a1[r] = -8'sd128; a2[r] =  8'sd127; a3[r] =  8'sd127; end
                                2: begin a0[r] = -8'sd128; a1[r] = -8'sd128; a2[r] =  8'sd127; a3[r] = -8'sd128; end
                                3: begin a0[r] =  8'sd127; a1[r] =  8'sd127; a2[r] = -8'sd128; a3[r] =  8'sd127; end
                            endcase
                        end else begin
                            a0[r] = signed'(8'($urandom(rng) & 8'hFF)); // full [-128, 127]
                            a1[r] = signed'(8'($urandom(rng) & 8'hFF));
                            a2[r] = signed'(8'($urandom(rng) & 8'hFF));
                            a3[r] = signed'(8'($urandom(rng) & 8'hFF));
                        end
                        act0_vec_in[r*8 +: 8] = a0[r];
                        act1_vec_in[r*8 +: 8] = a1[r];
                        act2_vec_in[r*8 +: 8] = a2[r];
                        act3_vec_in[r*8 +: 8] = a3[r];
                        me.a0 += 32'(a0[r]) * 32'(w_a[k][r]);
                        me.a1 += 32'(a1[r]) * 32'(w_a[k][r]);
                        me.a2 += 32'(a2[r]) * 32'(w_a[k][r]);
                        me.a3 += 32'(a3[r]) * 32'(w_a[k][r]);
                        me.b0 += 32'(a0[r]) * 32'(w_b[k][r]);
                        me.b1 += 32'(a1[r]) * 32'(w_b[k][r]);
                        me.b2 += 32'(a2[r]) * 32'(w_b[k][r]);
                        me.b3 += 32'(a3[r]) * 32'(w_b[k][r]);
                    end
                    mac_q.push_back(me);

                    acc_a[m][0] += me.a0; acc_a[m][1] += me.a1;
                    acc_a[m][2] += me.a2; acc_a[m][3] += me.a3;
                    acc_b[m][0] += me.b0; acc_b[m][1] += me.b1;
                    acc_b[m][2] += me.b2; acc_b[m][3] += me.b3;

                    in_valid     = 1'b1;
                    in_first_k   = is_first;
                    in_last_k    = is_last;
                    in_pair      = pair_en;
                    in_pix_valid = (m == M_grps - 1) ? 4'b0111 : 4'b1111;
                    in_wr_addr   = SB_AW'(m * 4);
                    in_pidx      = IDX_W'(m);
                    act_bank_in  = bk;

                    if (is_last) begin
                        wb_exp_t wa, wb;
                        wa.is_phB = 1'b0;
                        wa.pv     = in_pix_valid;
                        wa.addr   = in_wr_addr;
                        for (int p = 0; p < 4; p++)
                            wa.data[p*8 +: 8] = ref_requant(acc_a[m][p], ch_bias_a, ch_scale_a, r_bias_a, shift, gscale, per_ch, bias_en, relu_en);
                        wb_q.push_back(wa);

                        if (pair_en) begin
                            wb.is_phB = 1'b1;
                            wb.pv     = in_pix_valid;
                            wb.addr   = in_wr_addr + SB_AW'(1);
                            for (int p = 0; p < 4; p++)
                                wb.data[p*8 +: 8] = ref_requant(acc_b[m][p], ch_bias_b, ch_scale_b, r_bias_b, shift, gscale, per_ch, bias_en, relu_en);
                            wb_q.push_back(wb);
                        end
                    end
                end else begin
                    in_valid = 1'b0;
                end

                @(posedge clk_m);
                cyc_start++;
            end
        end

        @(negedge clk_m);
        w_we     = 1'b0;
        in_valid = 1'b0;

        // Drain with optional short backpressure burst
        for (int d = 0; d < 100; d++) begin
            @(negedge clk_m);
            wb_ready = bp_enable ? !((d >= 20) && (d < 26)) : 1'b1;
            @(posedge clk_m);
        end
        @(negedge clk_m);
        wb_ready = 1'b1;
        repeat (20) @(posedge clk_m);

        if (mac_q.size() != 0 || wb_q.size() != 0) begin
            $display("ERROR [%s]: undrained queues! mac_q=%0d wb_q=%0d", name, mac_q.size(), wb_q.size());
            err_cnt++;
        end else begin
            $display("PASS [%s]: K=%0d M=%0d pair=%0b bp=%0b cyc=%0d (mac_checks=%0d wb_checks=%0d)",
                     name, K_blks, M_grps, pair_en, bp_enable, cyc_start, total_mac_checks, total_wb_checks);
        end
    endtask

    initial begin
        do_reset(0);

        // 1. WP486 boundary / sign-borrow corner stress (K=4, M=32, paired)
        run_tile_test("CORNER_WP486", 4, 32, 1'b1, 1'b1, 1'b1, 1'b1, 1'b0, 6'd14, 8'd64, 1'b0, 101);

        // 2. Long-K continuous full-rate dual-phase streaming (K=32, M=64, per-ch + ReLU)
        run_tile_test("LONG_K_FULL_RATE", 32, 64, 1'b1, 1'b0, 1'b1, 1'b1, 1'b1, 6'd12, 8'd48, 1'b0, 202);

        // 3. Long-K with downstream wb_ready backpressure bursts
        run_tile_test("LONG_K_BACKPRESSURE", 16, 48, 1'b1, 1'b0, 1'b0, 1'b1, 1'b0, 6'd11, 8'd55, 1'b1, 303);

        // 4. Single-phase odd OC tail (pair=0, K=8, M=24)
        run_tile_test("SINGLE_PHASE_ODD_OC", 8, 24, 1'b0, 1'b0, 1'b1, 1'b1, 1'b1, 6'd10, 8'd40, 1'b0, 404);

        // 5. K=1 tail case (paired & single, short M=5)
        run_tile_test("K1_SHORT_PAIRED", 1, 5, 1'b1, 1'b0, 1'b1, 1'b1, 1'b0, 6'd9, 8'd70, 1'b1, 505);
        run_tile_test("K1_SHORT_SINGLE", 1, 5, 1'b0, 1'b0, 1'b0, 1'b1, 1'b1, 6'd9, 8'd70, 1'b0, 506);

        // 6. Soft reset mid-stream + clean recovery (must not swap Phase A/B!)
        @(negedge clk_m);
        soft_rst_n = 1'b0;
        repeat (5) @(posedge clk_m);
        @(negedge clk_m);
        soft_rst_n = 1'b1;
        repeat (3) @(posedge clk_m);
        run_tile_test("POST_SOFT_RESET", 8, 32, 1'b1, 1'b0, 1'b1, 1'b1, 1'b0, 6'd11, 8'd60, 1'b0, 606);

        // 7. Hard reset + MMCM relock with odd/even phase offsets (0, 1, 2, 3 ticks)
        for (int off = 1; off <= 3; off++) begin
            do_reset(off);
            run_tile_test($sformatf("RELOCK_OFF_%0d", off), 6, 20, 1'b1, 1'b0, 1'b1, 1'b1, 1'b1, 6'd11, 8'd50, 1'b1, 700 + off);
        end

        if (err_cnt == 0) begin
            $display("================================================================");
            $display("  V1 OOC PROTOTYPE XSIM: ALL PASSED (mac=%0d, wb=%0d, err=0)", total_mac_checks, total_wb_checks);
            $display("================================================================");
        end else begin
            $display("FAIL: V1 OOC PROTOTYPE had %0d errors!", err_cnt);
            $fatal(1, "V1 OOC test failed");
        end
        $finish;
    end
endmodule
