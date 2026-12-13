// snn_axi.v
// AXI4-Lite slave wrapper around snn_core. Replaces the MicroBlaze + UART of the
// reference design: the Zynq PS (Python/PYNQ) writes tiles, weights and inputs
// directly through M_AXI_GP0 and reads the output spike counters.
//
// Address map (byte offsets, 256 KB window):
//   0x00000  CTRL       W   bit0 = start (self-clearing)
//   0x00004  STATUS     R   bit0 = done (sticky, cleared by start), bit1 = busy
//   0x00008  NUM_TILES  RW
//   0x0000C  NUM_STEPS  RW
//   0x00010  CYCLES     R   PL clock cycles of the last run (incl. 64-cycle clear)
//   0x00014  VERSION    R   0x534E4E01
//   0x00018  THRESH     RW  firing threshold (default 64)
//   0x00040  OUT_CNT[0..15]  R  output-layer spike counts (16 x 32 bit)
//   0x01000  TILE[0..511]    W  tile entries
//   0x02000  INPUT[0..255]   W  int8 external input, 4 neurons per word, little endian
//   0x20000  WEIGHT[0..32767] W 64 words per tile, little-endian int8
// Write memories only while STATUS.busy == 0.
`timescale 1ns / 1ps
module snn_axi #(
    parameter C_S_AXI_ADDR_WIDTH = 18,
    parameter C_S_AXI_DATA_WIDTH = 32
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 s_axi_aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi, ASSOCIATED_RESET s_axi_aresetn" *)
    input  wire                              s_axi_aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 s_axi_aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                              s_axi_aresetn,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     s_axi_awaddr,
    input  wire [2:0]                        s_axi_awprot,
    input  wire                              s_axi_awvalid,
    output reg                               s_axi_awready,
    input  wire [C_S_AXI_DATA_WIDTH-1:0]     s_axi_wdata,
    input  wire [C_S_AXI_DATA_WIDTH/8-1:0]   s_axi_wstrb,
    input  wire                              s_axi_wvalid,
    output reg                               s_axi_wready,
    output wire [1:0]                        s_axi_bresp,
    output reg                               s_axi_bvalid,
    input  wire                              s_axi_bready,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     s_axi_araddr,
    input  wire [2:0]                        s_axi_arprot,
    input  wire                              s_axi_arvalid,
    output reg                               s_axi_arready,
    output reg  [C_S_AXI_DATA_WIDTH-1:0]     s_axi_rdata,
    output wire [1:0]                        s_axi_rresp,
    output reg                               s_axi_rvalid,
    input  wire                              s_axi_rready,
    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq_done INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire                              irq_done   // optional interrupt (level)
);
    assign s_axi_bresp = 2'b00;
    assign s_axi_rresp = 2'b00;

    wire clk  = s_axi_aclk;
    wire rstn = s_axi_aresetn;

    // ------------------------------------------------------------------
    // Registers
    // ------------------------------------------------------------------
    reg         start_pulse;
    reg  [9:0]  num_tiles;
    reg  [15:0] num_steps;
    reg  [23:0] thresh;
    reg         done_sticky;
    wire        core_busy, core_done;
    wire [31:0] core_cycles;
    wire [16*32-1:0] out_cnt_flat;

    // loader
    reg         ld_we;
    reg  [1:0]  ld_sel;
    reg  [14:0] ld_addr;
    reg  [31:0] ld_data;

    // ------------------------------------------------------------------
    // Write channel: accept AW and W together
    // ------------------------------------------------------------------
    wire wr_fire = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid && !s_axi_awready;
    wire [C_S_AXI_ADDR_WIDTH-1:0] wa = s_axi_awaddr;

    always @(posedge clk) begin
        if (!rstn) begin
            s_axi_awready <= 1'b0; s_axi_wready <= 1'b0; s_axi_bvalid <= 1'b0;
            start_pulse <= 1'b0; num_tiles <= 10'd0; num_steps <= 16'd1; thresh <= 24'd64;
            ld_we <= 1'b0; ld_sel <= 2'd0; ld_addr <= 15'd0; ld_data <= 32'd0;
        end else begin
            s_axi_awready <= 1'b0;
            s_axi_wready  <= 1'b0;
            start_pulse   <= 1'b0;
            ld_we         <= 1'b0;
            if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;

            if (wr_fire) begin
                s_axi_awready <= 1'b1;
                s_axi_wready  <= 1'b1;
                s_axi_bvalid  <= 1'b1;
                ld_data       <= s_axi_wdata;
                if (wa[17]) begin                         // 0x20000.. weights
                    ld_we <= 1'b1; ld_sel <= 2'd2; ld_addr <= wa[16:2];
                end else if (wa[17:12] == 6'h01) begin    // 0x01000.. tiles
                    ld_we <= 1'b1; ld_sel <= 2'd0; ld_addr <= {6'd0, wa[10:2]};
                end else if (wa[17:12] == 6'h02) begin    // 0x02000.. input
                    ld_we <= 1'b1; ld_sel <= 2'd1; ld_addr <= {7'd0, wa[9:2]};
                end else begin
                    case (wa[7:0])
                    8'h00: start_pulse <= s_axi_wdata[0];
                    8'h08: num_tiles   <= s_axi_wdata[9:0];
                    8'h0C: num_steps   <= s_axi_wdata[15:0];
                    8'h18: thresh      <= s_axi_wdata[23:0];
                    default: ;
                    endcase
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // Read channel
    // ------------------------------------------------------------------
    wire [C_S_AXI_ADDR_WIDTH-1:0] ra = s_axi_araddr;
    always @(posedge clk) begin
        if (!rstn) begin
            s_axi_arready <= 1'b0; s_axi_rvalid <= 1'b0; s_axi_rdata <= 32'd0;
        end else begin
            s_axi_arready <= 1'b0;
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
            if (s_axi_arvalid && !s_axi_rvalid && !s_axi_arready) begin
                s_axi_arready <= 1'b1;
                s_axi_rvalid  <= 1'b1;
                if (ra[17:12] != 6'h00)
                    s_axi_rdata <= 32'd0;                 // memories are write-only
                else if (ra[7:6] == 2'b01)                // 0x40..0x7C
                    s_axi_rdata <= out_cnt_flat[ra[5:2]*32 +: 32];
                else case (ra[7:0])
                    8'h04: s_axi_rdata <= {30'd0, core_busy, done_sticky};
                    8'h08: s_axi_rdata <= {22'd0, num_tiles};
                    8'h0C: s_axi_rdata <= {16'd0, num_steps};
                    8'h10: s_axi_rdata <= core_cycles;
                    8'h14: s_axi_rdata <= 32'h534E4E01;
                    8'h18: s_axi_rdata <= {8'd0, thresh};
                    default: s_axi_rdata <= 32'd0;
                endcase
            end
        end
    end

    always @(posedge clk) begin
        if (!rstn)            done_sticky <= 1'b0;
        else if (start_pulse) done_sticky <= 1'b0;
        else if (core_done)   done_sticky <= 1'b1;
    end
    assign irq_done = done_sticky;

    snn_core #(.TA(9), .BA(6), .MW(24)) u_core (
        .clk(clk), .rstn(rstn),
        .start(start_pulse), .num_tiles(num_tiles), .num_steps(num_steps), .thresh(thresh),
        .busy(core_busy), .done(core_done), .cycles(core_cycles),
        .ld_we(ld_we), .ld_sel(ld_sel), .ld_addr(ld_addr), .ld_data(ld_data),
        .out_cnt_flat(out_cnt_flat));
endmodule
