// snn_core.v
// Tiled SNN accelerator core, PYNQ-Z2 port of Fan & Levy, "A Robust, Open-Source
// Framework for Spiking Neural Networks on Low-End FPGAs" (arXiv 2507.07284).
//
// Data model (all produced by sw/snn/compiler.py):
//   * Neurons are grouped in blocks of 16. Block b = neurons 16b .. 16b+15.
//   * A tile is a 16x16 weight block from input block X to output block Y.
//   * Tile entry (32 bit):  [11:0]  in_blk  (0xFFF = null tile: no presynaptic input)
//                           [23:12] out_blk
//                           [24]    last    (last tile of this out_blk in this timestep)
//                           [25]    is_out  (out_blk is the output layer -> spike counters)
//   * Tiles are sorted by out_blk; all tiles of one out_blk are contiguous.
//   * Every used neuron block appears exactly once per timestep as out_blk
//     (input-layer blocks get one null tile so they still integrate their input).
//
// Per timestep t (synaptic delay of one timestep, like the reference framework):
//   for each out block Y:  syn = sum over its tiles of W_tile * spk_{t-1}[X]
//                          v   = mem[Y] + syn + ext[Y];  spk_t[Y] = v > TH;  mem[Y] = spk ? 0 : v
// Spikes are double-buffered (ping-pong), one tile enters the pipeline per clock.
//
// Pipeline (rev 2, timing-closed at 100 MHz):
//   S0 issue/read RAMs -> S1 select spikes -> S2/S2b crossbar adder tree (2 cycles)
//   -> S3 accumulate + read membrane/ext -> S4 v = mem+syn+ext -> S5 fire/reset + write-back.
//   The pipeline drains between timesteps.
`timescale 1ns / 1ps
module snn_core #(
    parameter TA     = 9,    // log2(MAX_TILES)  -> 512 tiles
    parameter BA     = 6,    // log2(MAX_BLOCKS) -> 64 blocks = 1024 neurons
    parameter MW     = 24    // membrane width
) (
    input  wire         clk,
    input  wire         rstn,
    // control
    input  wire         start,          // 1-cycle pulse
    input  wire [TA:0]  num_tiles,      // 1 .. 2^TA
    input  wire [15:0]  num_steps,      // >= 1
    input  wire [MW-1:0] thresh,        // firing threshold (e.g. 64)
    output reg          busy,
    output reg          done,           // 1-cycle pulse
    output reg  [31:0]  cycles,         // clock cycles of the last run
    // loader (from AXI-Lite); only while !busy
    input  wire         ld_we,
    input  wire [1:0]   ld_sel,         // 0 = tile, 1 = ext input, 2 = weight
    input  wire [14:0]  ld_addr,        // 32-bit word address inside the selected memory
    input  wire [31:0]  ld_data,
    // results
    output wire [16*32-1:0] out_cnt_flat
);
    localparam N  = 16;
    localparam NB = (1 << BA);
    localparam NT = (1 << TA);
    localparam SW = 12;

    // ------------------------------------------------------------------
    // FSM
    // ------------------------------------------------------------------
    localparam S_IDLE = 2'd0, S_CLEAR = 2'd1, S_RUN = 2'd2, S_DRAIN = 2'd3;
    reg [1:0]    state;
    reg [TA:0]   issue_idx;
    reg [15:0]   step;
    reg [BA:0]   clr_idx;

    wire issue = (state == S_RUN) && (issue_idx < num_tiles);
    wire [TA-1:0] rd_tile = issue_idx[TA-1:0];

    // ------------------------------------------------------------------
    // Tile index RAM (simple dual port, sync read)
    // ------------------------------------------------------------------
    reg [31:0] tile_mem [0:NT-1];
    reg [31:0] tile_q;
    always @(posedge clk) begin
        if (ld_we && ld_sel == 2'd0) tile_mem[ld_addr[TA-1:0]] <= ld_data;
        tile_q <= tile_mem[rd_tile];
    end

    // ------------------------------------------------------------------
    // Weight RAM: 64 banks x 32 bit, read all banks in parallel = 2048 bit/tile
    // word address = tile*64 + bank, bank g holds weight bytes 4g..4g+3
    // ------------------------------------------------------------------
    wire [N*N*8-1:0] w_q;
    genvar g;
    generate
        for (g = 0; g < 64; g = g + 1) begin : g_wbank
            reg [31:0] wmem [0:NT-1];
            reg [31:0] wq;
            always @(posedge clk) begin
                if (ld_we && ld_sel == 2'd2 && ld_addr[5:0] == g)
                    wmem[ld_addr[TA+5:6]] <= ld_data;
                wq <= wmem[rd_tile];
            end
            assign w_q[g*32 +: 32] = wq;
        end
    endgenerate

    // ------------------------------------------------------------------
    // External input RAM: 4 banks x 32 bit -> 16 x int8 per block
    // word address = blk*4 + bank
    // ------------------------------------------------------------------
    wire [BA-1:0] ext_raddr;   // = s3_out (data valid in S4)
    wire [N*8-1:0] ext_q;
    generate
        for (g = 0; g < 4; g = g + 1) begin : g_ebank
            reg [31:0] emem [0:NB-1];
            reg [31:0] eq;
            always @(posedge clk) begin
                if (ld_we && ld_sel == 2'd1 && ld_addr[1:0] == g)
                    emem[ld_addr[BA+1:2]] <= ld_data;
                eq <= emem[ext_raddr];
            end
            assign ext_q[g*32 +: 32] = eq;
        end
    endgenerate

    // ------------------------------------------------------------------
    // Membrane RAM: one 16 x MW word per block
    // ------------------------------------------------------------------
    reg  [N*MW-1:0] mem_ram [0:NB-1];
    reg  [N*MW-1:0] mem_q;
    wire [BA-1:0]   mem_raddr;   // = s3_out (data valid in S4)
    reg             mem_we;
    reg  [BA-1:0]   mem_waddr;
    reg  [N*MW-1:0] mem_wdata;
    always @(posedge clk) begin
        if (mem_we) mem_ram[mem_waddr] <= mem_wdata;
        mem_q <= mem_ram[mem_raddr];
    end

    // ------------------------------------------------------------------
    // Spike buffers (ping-pong, flip-flops): read buf = step[0], write buf = ~step[0]
    // ------------------------------------------------------------------
    reg [N-1:0] spk_a [0:NB-1];
    reg [N-1:0] spk_b [0:NB-1];

    // ------------------------------------------------------------------
    // Output spike counters
    // ------------------------------------------------------------------
    reg [31:0] out_cnt [0:N-1];
    generate
        for (g = 0; g < N; g = g + 1) begin : g_ocnt
            assign out_cnt_flat[g*32 +: 32] = out_cnt[g];
        end
    endgenerate

    // ------------------------------------------------------------------
    // Pipeline registers
    // ------------------------------------------------------------------
    reg            v1, v2, v2b, v3, v4, v5;
    // S2
    reg [N*N*8-1:0] s2_w;
    reg [N-1:0]     s2_spk;
    reg [BA-1:0]    s2_out;
    reg             s2_last, s2_isout;
    // S2b (crossbar cycle 2)
    reg [BA-1:0]    s2b_out;
    reg             s2b_last, s2b_isout;
    // S3
    wire [N*SW-1:0] s3_sum;          // registered inside the crossbar
    reg [BA-1:0]    s3_out;
    reg             s3_last, s3_isout;
    // S4
    reg [N*MW-1:0]  acc;
    reg             acc_clr;
    reg [N*MW-1:0]  s4_syn;
    reg [BA-1:0]    s4_out;
    reg             s4_isout;
    // S5
    reg [N*MW-1:0]  s5_v;
    reg [BA-1:0]    s5_out;
    reg             s5_isout;

    // S1 decode (tile_q valid when v1)
    wire [11:0]   t_in    = tile_q[11:0];
    wire [11:0]   t_outb  = tile_q[23:12];
    wire          t_last  = tile_q[24];
    wire          t_isout = tile_q[25];
    wire          t_null  = (t_in == 12'hFFF);
    wire [N-1:0]  spk_sel = t_null ? {N{1'b0}} :
                            (step[0] ? spk_b[t_in[BA-1:0]] : spk_a[t_in[BA-1:0]]);

    // S2/S2b crossbar (2-cycle pipelined adder tree)
    snn_synapse_array #(.N(N), .WW(8), .SW(SW)) u_xbar (
        .clk(clk), .w_flat(s2_w), .spk(s2_spk), .sum_flat(s3_sum));

    // S3 accumulate
    reg [N*MW-1:0] acc_next;
    integer j;
    always @* begin
        for (j = 0; j < N; j = j + 1)
            acc_next[j*MW +: MW] = (acc_clr ? {MW{1'b0}} : acc[j*MW +: MW])
                                 + {{(MW-SW){s3_sum[j*SW+SW-1]}}, s3_sum[j*SW +: SW]};
    end

    // S4 integrate: v = mem + syn + ext
    reg [N*MW-1:0] v_next;
    always @* begin
        for (j = 0; j < N; j = j + 1)
            v_next[j*MW +: MW] = mem_q[j*MW +: MW] + s4_syn[j*MW +: MW]
                               + {{(MW-8){ext_q[j*8+7]}}, ext_q[j*8 +: 8]};
    end

    // S5 fire / reset
    wire [N*MW-1:0] mem_next;
    wire [N-1:0]    spk_new;
    snn_neuron_array #(.N(N), .MW(MW)) u_neurons (
        .thresh(thresh), .v_flat(s5_v), .mem_next_flat(mem_next), .spk(spk_new));

    assign mem_raddr = s3_out;
    assign ext_raddr = s3_out;

    wire pipe_empty = !(v1 | v2 | v2b | v3 | v4 | v5);

    integer b;
    always @(posedge clk) begin
        if (!rstn) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; cycles <= 32'd0;
            issue_idx <= 0; step <= 16'd0; clr_idx <= 0;
            v1 <= 1'b0; v2 <= 1'b0; v2b <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; v5 <= 1'b0;
            acc_clr <= 1'b1; mem_we <= 1'b0;
            for (b = 0; b < N; b = b + 1) out_cnt[b] <= 32'd0;
        end else begin
            done   <= 1'b0;
            mem_we <= 1'b0;
            if (busy) cycles <= cycles + 32'd1;

            // ---------------- FSM ----------------
            case (state)
            S_IDLE: if (start) begin
                state <= S_CLEAR; busy <= 1'b1; cycles <= 32'd0;
                clr_idx <= 0; step <= 16'd0; issue_idx <= 0; acc_clr <= 1'b1;
                for (b = 0; b < NB; b = b + 1) begin spk_a[b] <= {N{1'b0}}; spk_b[b] <= {N{1'b0}}; end
                for (b = 0; b < N;  b = b + 1) out_cnt[b] <= 32'd0;
            end
            S_CLEAR: begin
                mem_we <= 1'b1; mem_waddr <= clr_idx[BA-1:0]; mem_wdata <= {N*MW{1'b0}};
                if (clr_idx == NB-1) state <= S_RUN;
                clr_idx <= clr_idx + 1'b1;
            end
            S_RUN: begin
                if (issue) issue_idx <= issue_idx + 1'b1;
                else       state <= S_DRAIN;
            end
            S_DRAIN: if (pipe_empty && !mem_we) begin
                if (step == num_steps - 16'd1) begin
                    state <= S_IDLE; busy <= 1'b0; done <= 1'b1;
                end else begin
                    step <= step + 16'd1; issue_idx <= 0; state <= S_RUN;
                end
            end
            endcase

            // ---------------- S0 -> S1 ----------------
            v1 <= issue;

            // ---------------- S1 -> S2 ----------------
            v2       <= v1;
            s2_w     <= w_q;
            s2_spk   <= spk_sel;
            s2_out   <= t_outb[BA-1:0];
            s2_last  <= t_last;
            s2_isout <= t_isout;

            // ---------------- S2 -> S2b -> S3 (crossbar registers sums itself) ----------------
            v2b       <= v2;
            s2b_out   <= s2_out;
            s2b_last  <= s2_last;
            s2b_isout <= s2_isout;
            v3        <= v2b;
            s3_out    <= s2b_out;
            s3_last   <= s2b_last;
            s3_isout  <= s2b_isout;

            // ---------------- S3 -> S4 ----------------
            v4 <= 1'b0;
            if (v3) begin
                if (s3_last) begin
                    s4_syn   <= acc_next;
                    s4_out   <= s3_out;
                    s4_isout <= s3_isout;
                    v4       <= 1'b1;
                    acc_clr  <= 1'b1;
                end else begin
                    acc      <= acc_next;
                    acc_clr  <= 1'b0;
                end
            end

            // ---------------- S4 -> S5: integrate ----------------
            v5       <= v4;
            s5_v     <= v_next;
            s5_out   <= s4_out;
            s5_isout <= s4_isout;

            // ---------------- S5: fire / reset / write-back ----------------
            if (v5) begin
                mem_we    <= 1'b1;
                mem_waddr <= s5_out;
                mem_wdata <= mem_next;
                if (step[0]) spk_a[s5_out] <= spk_new;
                else         spk_b[s5_out] <= spk_new;
                if (s5_isout)
                    for (b = 0; b < N; b = b + 1)
                        out_cnt[b] <= out_cnt[b] + spk_new[b];
            end
        end
    end
endmodule
