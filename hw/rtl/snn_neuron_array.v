// snn_neuron_array.v
// 16 integrate-and-fire neurons without leak (Fan & Levy 2025, Fig. 2b).
// Fire / reset half of the neuron update (the add v = mem + syn + ext is
// registered one stage earlier in snn_core, rev 2 timing fix):
//   spike  = (v > thresh)             (strict '>' to match snnTorch ATan forward)
//   mem'   = spike ? 0 : v            (reset to zero)
`timescale 1ns / 1ps
module snn_neuron_array #(
    parameter N      = 16,
    parameter MW     = 24    // membrane / accumulator width
) (
    input  wire [MW-1:0]   thresh,   // firing threshold (runtime register)
    input  wire [N*MW-1:0] v_flat,   // integrated membrane potential
    output wire [N*MW-1:0] mem_next_flat,
    output wire [N-1:0]    spk
);
    genvar j;
    generate
        for (j = 0; j < N; j = j + 1) begin : g_neuron
            wire signed [MW-1:0] v = v_flat[j*MW +: MW];
            wire fire = (v > $signed(thresh));
            assign spk[j] = fire;
            assign mem_next_flat[j*MW +: MW] = fire ? {MW{1'b0}} : v;
        end
    endgenerate
endmodule
