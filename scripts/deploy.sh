#!/usr/bin/env bash
# Push overlay, Python sources, compiled network and notebooks to the PYNQ-Z2.
set -euo pipefail
PYNQ_HOST="${PYNQ_HOST:-192.168.2.99}"
PYNQ_USER="${PYNQ_USER:-xilinx}"
PYNQ_DEST="${PYNQ_DEST:-/home/xilinx/snn}"
SSH="ssh -o StrictHostKeyChecking=accept-new"

$SSH "$PYNQ_USER@$PYNQ_HOST" "mkdir -p $PYNQ_DEST/hw/overlays $PYNQ_DEST/sw $PYNQ_DEST/build/compiled $PYNQ_DEST/results/board"
R="rsync -av --exclude=__pycache__ --exclude=*.pyc -e \"$SSH\""
eval $R hw/overlays/snn.bit hw/overlays/snn.hwh "$PYNQ_USER@$PYNQ_HOST:$PYNQ_DEST/hw/overlays/"
eval $R sw/snn sw/board sw/scripts sw/notebooks "$PYNQ_USER@$PYNQ_HOST:$PYNQ_DEST/sw/"
eval $R build/compiled/ "$PYNQ_USER@$PYNQ_HOST:$PYNQ_DEST/build/compiled/"
echo "deployed to $PYNQ_USER@$PYNQ_HOST:$PYNQ_DEST"
