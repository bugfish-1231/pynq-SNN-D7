#!/usr/bin/env bash
# Week 3: WBITS x STEPS sweep on the bit-exact golden model (10k test images).
# Compiles one net per WBITS into build/compiled_w<b>, writes results/sweep/golden_w<b>_t<T>.json
# Usage (WSL repo root):  bash scripts/sweep_golden.sh
set -euo pipefail
PY=${PY:-.venv/bin/python}
SCALE=${SCALE:-64}
mkdir -p results/sweep
for b in ${WBITS_LIST:-8 6 4}; do
  $PY sw/scripts/compile_model.py --scale "$SCALE" --wbits "$b" --out "build/compiled_w$b" | grep -v "^saved"
  for t in ${STEPS_LIST:-25 50 100}; do
    $PY sw/scripts/eval_golden.py --net "build/compiled_w$b" --n 10000 --steps "$t" \
        --out "results/sweep/golden_w${b}_t${t}.json" | grep -E "golden_acc|model_hw_ms"
    echo "  ^ wbits=$b steps=$t"
  done
done
