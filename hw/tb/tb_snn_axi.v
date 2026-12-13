// tb_snn_axi.v - loads vectors from build/sim through AXI4-Lite exactly like the
// PYNQ driver does, runs the core, and compares the output spike counts with the
// golden model (sw/snn/golden.py).
// Run:  make sim            (or see Makefile target 'sim')
`timescale 1ns / 1ps
module tb_snn_axi;
    `include "params.vh"

    reg clk = 0, rstn = 0;
    always #5 clk = ~clk;                       // 100 MHz

    reg  [17:0] awaddr = 0, araddr = 0;
    reg         awvalid = 0, wvalid = 0, bready = 1, arvalid = 0, rready = 1;
    reg  [31:0] wdata = 0;
    wire        awready, wready, bvalid, arready, rvalid, irq;
    wire [31:0] rdata;
    wire [1:0]  bresp, rresp;

    snn_axi dut (
        .s_axi_aclk(clk), .s_axi_aresetn(rstn),
        .s_axi_awaddr(awaddr), .s_axi_awprot(3'b0), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arprot(3'b0), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .irq_done(irq));

    task axi_write(input [17:0] a, input [31:0] d);
        begin
            @(negedge clk); awaddr = a; wdata = d; awvalid = 1; wvalid = 1;
            @(posedge clk); #1; while (!awready) begin @(posedge clk); #1; end
            awvalid = 0; wvalid = 0;
            while (!bvalid) begin @(posedge clk); #1; end
            @(posedge clk); #1;
        end
    endtask

    task axi_read(input [17:0] a, output [31:0] d);
        begin
            @(negedge clk); araddr = a; arvalid = 1;
            @(posedge clk); #1; while (!arready) begin @(posedge clk); #1; end
            arvalid = 0;
            while (!rvalid) begin @(posedge clk); #1; end
            d = rdata;
            @(posedge clk); #1;
        end
    endtask

    reg [31:0] tiles  [0:511];
    reg [31:0] wts    [0:32767];
    reg [31:0] inp    [0:255];
    integer    expv   [0:15];
    integer i, fd, errors, r;
    reg [31:0] d;

    initial begin
        $readmemh("tile.hex", tiles);
        $readmemh("weight.hex", wts);
        $readmemh("input.hex", inp);
        fd = $fopen("expected.txt", "r");
        for (i = 0; i < 16; i = i + 1) r = $fscanf(fd, "%d", expv[i]);
        $fclose(fd);

        repeat (5) @(posedge clk); rstn = 1; repeat (2) @(posedge clk);

        axi_read(18'h00014, d);
        $display("VERSION = %h", d);
        for (i = 0; i < NUM_TILES;  i = i + 1) axi_write(18'h01000 + 4*i, tiles[i]);
        for (i = 0; i < 256;        i = i + 1) axi_write(18'h02000 + 4*i, inp[i]);
        for (i = 0; i < NUM_WWORDS; i = i + 1) axi_write(18'h20000 + 4*i, wts[i]);
        axi_write(18'h00008, NUM_TILES);
        axi_write(18'h0000C, NUM_STEPS);
        axi_write(18'h00018, THRESH);
        $display("loaded %0d tiles, %0d weight words; start", NUM_TILES, NUM_WWORDS);

        // run twice: the second run checks that state is cleared between images
        for (r = 0; r < 2; r = r + 1) begin
            axi_write(18'h00000, 1);
            d = 0;
            while (!d[0]) axi_read(18'h00004, d);
            axi_read(18'h00010, d);
            $display("run %0d: CYCLES = %0d (model %0d) = %0.3f ms @100MHz", r, d, EXP_CYCLES, d / 1.0e5);
            errors = 0;
            for (i = 0; i < 16; i = i + 1) begin
                axi_read(18'h00040 + 4*i, d);
                if (d !== expv[i]) begin
                    errors = errors + 1;
                    $display("  MISMATCH out[%0d] hw=%0d golden=%0d", i, d, expv[i]);
                end
            end
            if (errors == 0) $display("run %0d: PASS - all 16 output counts match golden", r);
            else             $display("run %0d: FAIL - %0d mismatches", r, errors);
        end
        $finish;
    end

    initial begin
        #200_000_000 $display("TIMEOUT"); $finish;
    end
endmodule
