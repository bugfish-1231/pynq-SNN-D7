# hw/vivado/bd/system_bd.tcl
# Block design:  PS7 (M_AXI_GP0, FCLK0 = 100 MHz) -> AXI interconnect -> snn_axi (RTL module reference)
# snn_axi is mapped at 0x43C0_0000, 256 KB.

create_bd_design design_1

# ------------------------------------------------------------------
# Processing System 7
# ------------------------------------------------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_USE_M_AXI_GP0            {1}   \
    CONFIG.PCW_USE_FABRIC_INTERRUPT     {1}   \
    CONFIG.PCW_IRQ_F2P_INTR             {1}   \
] [get_bd_cells processing_system7_0]
# Expose DDR / FIXED_IO without apply_bd_automation (no board_part needed).
make_bd_intf_pins_external [get_bd_intf_pins processing_system7_0/DDR]
make_bd_intf_pins_external [get_bd_intf_pins processing_system7_0/FIXED_IO]

# ------------------------------------------------------------------
# Reset + interconnect
# ------------------------------------------------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_0
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_interconnect_0
set_property CONFIG.NUM_MI {1} [get_bd_cells axi_interconnect_0]

# ------------------------------------------------------------------
# SNN accelerator (RTL module reference: hw/rtl/snn_axi.v)
# ------------------------------------------------------------------
create_bd_cell -type module -reference snn_axi snn_axi_0

# ------------------------------------------------------------------
# Clocks / resets
# ------------------------------------------------------------------
set clk [get_bd_pins processing_system7_0/FCLK_CLK0]
connect_bd_net $clk \
    [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK] \
    [get_bd_pins proc_sys_reset_0/slowest_sync_clk] \
    [get_bd_pins axi_interconnect_0/ACLK] \
    [get_bd_pins axi_interconnect_0/S00_ACLK] \
    [get_bd_pins axi_interconnect_0/M00_ACLK] \
    [get_bd_pins snn_axi_0/s_axi_aclk]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] \
    [get_bd_pins proc_sys_reset_0/ext_reset_in]
connect_bd_net [get_bd_pins proc_sys_reset_0/interconnect_aresetn] \
    [get_bd_pins axi_interconnect_0/ARESETN]
connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] \
    [get_bd_pins axi_interconnect_0/S00_ARESETN] \
    [get_bd_pins axi_interconnect_0/M00_ARESETN] \
    [get_bd_pins snn_axi_0/s_axi_aresetn]

# ------------------------------------------------------------------
# AXI + interrupt
# ------------------------------------------------------------------
connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] \
    [get_bd_intf_pins axi_interconnect_0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_interconnect_0/M00_AXI] \
    [get_bd_intf_pins snn_axi_0/s_axi]
connect_bd_net [get_bd_pins snn_axi_0/irq_done] [get_bd_pins processing_system7_0/IRQ_F2P]

# ------------------------------------------------------------------
# Address map
# ------------------------------------------------------------------
assign_bd_address
set seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces processing_system7_0/Data] -filter {NAME =~ "*snn_axi_0*"}]
set_property offset 0x43C00000 $seg
set_property range  256K       $seg

validate_bd_design
save_bd_design
