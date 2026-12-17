#!/usr/bin/env bash
# Week 3: sync the board clock, run the WBITS x STEPS sweep as root, fetch results.
# Asks for the board's sudo password once (typed by the user).
set -euo pipefail
PYNQ_HOST=${PYNQ_HOST:-192.168.2.99}
PYNQ_USER=${PYNQ_USER:-xilinx}
PYNQ_DEST=${PYNQ_DEST:-/home/xilinx/snn}
NOW=$(date -u +"%Y-%m-%d %H:%M:%S")
ssh -t "$PYNQ_USER@$PYNQ_HOST" \
  "sudo date -u -s '$NOW' && sudo -i python3 $PYNQ_DEST/sw/board/run_sweep.py --n ${N:-1000}"
scp "$PYNQ_USER@$PYNQ_HOST:$PYNQ_DEST/results/board/sweep*" results/board/
