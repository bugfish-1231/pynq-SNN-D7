#!/usr/bin/env bash
# Run the RTL testbench on several MNIST test images: bash scripts/sim_many.sh 1 2 3
cd "$(dirname "$0")/.."
for i in "$@"; do
  make -s sim IDX=$i 2>&1 | grep -E "label|run 0: (PASS|FAIL)|MISMATCH" | tr "
" " "; echo
done
