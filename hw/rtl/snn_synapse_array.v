// snn_synapse_array.v
// 16x16 synaptic crossbar (Fan & Levy 2025, Sec. 3.1 / Fig. 2a), pipelined adder tree.
//   sum[j] = sum_k ( spk[k] ? w[j][k] : 0 ),  j,k = 0..15
// Weight byte n = j*16 + k is at w_flat[8n+7 : 8n] (signed int8).
//
// Timing (rev 2): balanced tree, 2 cycles latency
//   cycle 1: masked weights -> 4 partial sums of 4 (tree depth 2), registered
//   cycle 2: 4 partial sums  -> column sum      (tree depth 2), registered
// (rev 1 used a serial accumulation loop: 37 logic levels, WNS -14.3 ns @100 MHz)
`timescale 1ns / 1ps
module snn_synapse_array #(
    parameter N   = 16,   // neurons per tile side (fixed: 4 groups of 4)
    parameter WW  = 8,    // weight width
    parameter SW  = 12    // sum width: WW + log2(N)
) (
    input  wire              clk,
    input  wire [N*N*WW-1:0] w_flat,
    input  wire [N-1:0]      spk,
    output reg  [N*SW-1:0]   sum_flat
);
    localparam PW = WW + 2;          // partial sum of 4 terms

    reg [N*4*PW-1:0] part;           // 4 partial sums per column

    genvar j, q;
    generate
        for (j = 0; j < N; j = j + 1) begin : g_col
            for (q = 0; q < 4; q = q + 1) begin : g_part
                wire        [WW-1:0] w0 = w_flat[(j*N+4*q+0)*WW +: WW];
                wire signed [PW-1:0] m0 = spk[4*q+0] ? {{(PW-WW){w0[WW-1]}}, w0} : {PW{1'b0}};
                wire        [WW-1:0] w1 = w_flat[(j*N+4*q+1)*WW +: WW];
                wire signed [PW-1:0] m1 = spk[4*q+1] ? {{(PW-WW){w1[WW-1]}}, w1} : {PW{1'b0}};
                wire        [WW-1:0] w2 = w_flat[(j*N+4*q+2)*WW +: WW];
                wire signed [PW-1:0] m2 = spk[4*q+2] ? {{(PW-WW){w2[WW-1]}}, w2} : {PW{1'b0}};
                wire        [WW-1:0] w3 = w_flat[(j*N+4*q+3)*WW +: WW];
                wire signed [PW-1:0] m3 = spk[4*q+3] ? {{(PW-WW){w3[WW-1]}}, w3} : {PW{1'b0}};
                always @(posedge clk)
                    part[(j*4+q)*PW +: PW] <= (m0 + m1) + (m2 + m3);
            end
            wire signed [SW-1:0] p0 = $signed(part[(j*4+0)*PW +: PW]);
            wire signed [SW-1:0] p1 = $signed(part[(j*4+1)*PW +: PW]);
            wire signed [SW-1:0] p2 = $signed(part[(j*4+2)*PW +: PW]);
            wire signed [SW-1:0] p3 = $signed(part[(j*4+3)*PW +: PW]);
            always @(posedge clk)
                sum_flat[j*SW +: SW] <= (p0 + p1) + (p2 + p3);
        end
    endgenerate
endmodule
