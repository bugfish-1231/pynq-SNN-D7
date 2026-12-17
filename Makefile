# D7 Spiking NN with an open-source compiler - PYNQ-Z2
# Run every target from the WSL repo root:  cd ~/eda/Spiking_NN
PY        ?= .venv/bin/python
STEPS     ?= 25
EPOCHS    ?= 3
SCALE     ?= 64
WBITS     ?= 8
IDX       ?= 0
PYNQ_HOST ?= 192.168.2.99
PYNQ_USER ?= xilinx
PYNQ_DEST ?= /home/xilinx/snn

XILINX_ROOT ?= C:\Xilinx
VIVADO_VER  ?= 2022.2
VIVADO_BAT  := $(XILINX_ROOT)\Vivado\$(VIVADO_VER)\bin\vivado.bat
WIN = $(shell wslpath -w $(abspath $1))

RTL = hw/rtl/snn_synapse_array.v hw/rtl/snn_neuron_array.v hw/rtl/snn_core.v hw/rtl/snn_axi.v

.PHONY: help venv train compile golden vectors sim sim-random sim-parity hw deploy board-eval check-board clean demo-start demo-stop

help:
	@echo "venv        create .venv with torch(cpu) + snntorch"
	@echo "train       train 784-128-10 SNN       (EPOCHS=$(EPOCHS) STEPS=$(STEPS))"
	@echo "compile     int8 quantize + tile compile -> build/compiled (SCALE=$(SCALE) WBITS=$(WBITS))"
	@echo "golden      bit-exact integer model accuracy -> results/golden"
	@echo "sim         RTL sim (iverilog) on MNIST test image IDX=$(IDX), compare with golden"
	@echo "sim-random  RTL sim on a random 784-128-10 net (no training needed)"
	@echo "sim-parity  RTL sim on a recurrent any-to-any net (paper Sec. 4.3 style)"
	@echo "hw          Vivado 2022.2 (Windows) build -> hw/overlays/snn.bit/.hwh + reports"
	@echo "deploy      rsync overlay + sw + build/compiled to the board"
	@echo "board-eval  run sw/board/run_board_eval.py on the board over ssh"
	@echo "demo-start  live digit demo on the board -> http://$(PYNQ_HOST):8080   (demo-stop to end)"

venv:
	python3 -m venv .venv
	$(PY) -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
	$(PY) -m pip install -r requirements.txt

train:
	$(PY) sw/scripts/train.py --epochs $(EPOCHS) --steps $(STEPS) --out models/snn_784_128_10.pt

compile:
	$(PY) sw/scripts/compile_model.py --ckpt models/snn_784_128_10.pt --scale $(SCALE) --wbits $(WBITS)

golden:
	$(PY) sw/scripts/eval_golden.py --n 10000

define run_sim
	cd $(1) && iverilog -g2005 -I . -o tb.vvp $(abspath hw/tb/tb_snn_axi.v) $(abspath $(RTL)) \
	  && vvp -n tb.vvp | grep -v WARNING | tee sim.log | tail -6
	@mkdir -p results/sim && cp $(1)/sim.log results/sim/$(notdir $(1)).log
endef

vectors:
	$(PY) sw/scripts/make_test_vectors.py --idx $(IDX) --out build/sim_mnist
sim: vectors
	$(call run_sim,build/sim_mnist)
sim-random:
	$(PY) sw/scripts/make_test_vectors.py --random --out build/sim_random
	$(call run_sim,build/sim_random)
sim-parity:
	$(PY) sw/scripts/make_test_vectors.py --parity --out build/sim_parity
	$(call run_sim,build/sim_parity)

hw:
	cmd.exe /c 'cd /d %TEMP% && $(VIVADO_BAT) -mode batch -source $(call WIN,hw/vivado/create_project.tcl)'
	sha256sum hw/overlays/snn.bit | tee hw/overlays/snn.bit.sha256

deploy:
	PYNQ_HOST=$(PYNQ_HOST) PYNQ_USER=$(PYNQ_USER) PYNQ_DEST=$(PYNQ_DEST) bash scripts/deploy.sh

# PYNQ 3.x: pynq lives in /usr/local/share/pynq-venv (activated by /etc/profile.d/pynq_venv.sh).
# Overlay download needs root -> 'sudo -i' (root login shell activates the venv); -t lets you type
# the sudo password (default: xilinx).
BOARD_PY = source /etc/profile.d/pynq_venv.sh && cd /tmp && python3

board-eval:
	ssh -t $(PYNQ_USER)@$(PYNQ_HOST) 'sudo -i python3 $(PYNQ_DEST)/sw/board/run_board_eval.py --n 1000'
	scp $(PYNQ_USER)@$(PYNQ_HOST):$(PYNQ_DEST)/results/board/board_eval.json results/board/

check-board:
	ssh -o ConnectTimeout=5 $(PYNQ_USER)@$(PYNQ_HOST) 'uname -a && $(BOARD_PY) -c "import pynq, numpy; print(\"pynq\", pynq.__version__, \"numpy\", numpy.__version__)"'

clean:
	rm -rf build/sim_* build/sim/tb.vvp

# Week 3 live demo: draw a digit at http://$(PYNQ_HOST):8080 (server runs as root in the background)
demo-start:
	ssh -t $(PYNQ_USER)@$(PYNQ_HOST) "sudo -i bash -c 'nohup python3 $(PYNQ_DEST)/sw/board/demo_server.py > /tmp/snn_demo.log 2>&1 &' && sleep 8 && tail -3 /tmp/snn_demo.log"
	@echo "open http://$(PYNQ_HOST):8080"

demo-stop:
	ssh -t $(PYNQ_USER)@$(PYNQ_HOST) "sudo pkill -f demo_server.py; echo stopped"
