#!/bin/bash
# Phase 3 fairness check, part 2: regression trained LONGER on all 40 instructions (60 epochs instead of 20), so that
# both regression and flow (150 epochs, run_phase3_flow_long.sh) are compared after training to convergence.
# Waits for the long-flow LIBERO-10 evaluation to finish (RAM: a training run + 6 simulators would not fit), then
# trains alone on the GPU and evaluates on the 4 suites (same 20 starts). Resumable.
#
#   bash scripts/run_phase3_regression_long.sh      (inside WSL, conda env ita, repo root)
cd "$(dirname "$0")/.."
OUT=outputs/regression_long_all
until [ -f outputs/eval/flow_long_all_libero_10/results.json ]; do sleep 30; done
if [ ! -f $OUT/results.json ]; then
  python scripts/07_train_policy.py --policy regression --suite all --epochs 60 --eval-every 2 --patience 15 \
    --save-every 20 --out $OUT > outputs/phase3_train_regression_long.log 2>&1
fi
for s in libero_spatial libero_object libero_goal libero_10; do
  if [ ! -f outputs/eval/regression_long_all_${s}/results.json ]; then
    python scripts/08_eval_sim.py --ckpt $OUT/best.pt --suite $s --episodes-per-task 20 --workers 6 --videos 1 \
      > outputs/phase3_eval_regression_long_${s}.log 2>&1
  fi
done
echo "=== regression (long) results ==="
grep -h "\[result\]" outputs/phase3_eval_regression_long_*.log
