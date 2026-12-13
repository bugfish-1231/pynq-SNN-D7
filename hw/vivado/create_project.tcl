# hw/vivado/create_project.tcl
# Full build: project -> RTL sources -> block design -> wrapper -> bitstream -> reports.
# Usage (from WSL repo root):  make hw
#   (= cmd.exe /c "cd /d %TEMP% && vivado.bat -mode batch -source <UNC path>/create_project.tcl")
#
# The project lives in %TEMP%\snn_hw (Windows-native path) because Vivado sub-runs
# cannot use a \\wsl.localhost UNC path as working directory. Sources are read
# from the repo (UNC) and the outputs are copied back to hw/overlays and results/.

set PART      xc7z020clg400-1
set PROJ_NAME snn_pynq
set SCRIPT_DIR [file dirname [file normalize [info script]]]
set REPO_ROOT  [file normalize ${SCRIPT_DIR}/../..]
set PROJ_DIR   [file normalize [file join $::env(TEMP) snn_hw]]
set JOBS 8

create_project ${PROJ_NAME} ${PROJ_DIR}/${PROJ_NAME} -part ${PART} -force
set_property target_language Verilog [current_project]

# RTL (copied into the project so the module reference does not depend on UNC paths)
import_files -norecurse [list \
    ${REPO_ROOT}/hw/rtl/snn_synapse_array.v \
    ${REPO_ROOT}/hw/rtl/snn_neuron_array.v  \
    ${REPO_ROOT}/hw/rtl/snn_core.v          \
    ${REPO_ROOT}/hw/rtl/snn_axi.v           ]
update_compile_order -fileset sources_1

source ${SCRIPT_DIR}/bd/system_bd.tcl

set bd_file [get_files design_1.bd]
make_wrapper -files [list $bd_file] -top
add_files -norecurse [glob ${PROJ_DIR}/${PROJ_NAME}/${PROJ_NAME}.gen/sources_1/bd/design_1/hdl/design_1_wrapper.v]
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1
generate_target all $bd_file

launch_runs synth_1 -jobs $JOBS
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} { error "synth_1 failed" }

launch_runs impl_1 -to_step write_bitstream -jobs $JOBS
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { error "impl_1 failed" }

# ------------------------------------------------------------------
# Reports -> results/utilization, results/power
# ------------------------------------------------------------------
open_run impl_1
file mkdir ${REPO_ROOT}/results/utilization ${REPO_ROOT}/results/power
report_utilization -file ${REPO_ROOT}/results/utilization/util_total.rpt
report_utilization -hierarchical -file ${REPO_ROOT}/results/utilization/util_hier.rpt
report_timing_summary -file ${REPO_ROOT}/results/utilization/timing_summary.rpt
report_power -file ${REPO_ROOT}/results/power/power_vivado.rpt

# Refuse to publish a bitstream that misses timing (it would compute garbage on the board).
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "Post-route WNS = $wns ns"
if {$wns < 0} { error "TIMING NOT MET (WNS = $wns ns): overlay NOT copied. See results/utilization/timing_summary.rpt" }

# ------------------------------------------------------------------
# Overlay files (PYNQ needs .bit and .hwh with the same base name)
# ------------------------------------------------------------------
set ov ${REPO_ROOT}/hw/overlays
file mkdir $ov
file copy -force ${PROJ_DIR}/${PROJ_NAME}/${PROJ_NAME}.runs/impl_1/design_1_wrapper.bit ${ov}/snn.bit
file copy -force ${PROJ_DIR}/${PROJ_NAME}/${PROJ_NAME}.gen/sources_1/bd/design_1/hw_handoff/design_1.hwh ${ov}/snn.hwh
puts "BUILD COMPLETE -> ${ov}/snn.bit, snn.hwh ; reports in results/utilization, results/power"
