#!/bin/bash
# Phase 3 fairness check: flow matching trained LONGER on all 40 instructions (150 epochs instead of 40, alone on the
# GPU), to test whether the generative heads lost in Phase 3 only because 40 epochs were too short for them
# (on LIBERO-Goal, diffusion and flow peaked at epochs 265 / 290, regression at 35).
# Waits for scripts/run_phase3.sh to finish, then trains and evaluates on the 4 suites (same 20 starts). Resumable.
#
#   bash scripts/run_phase3_flow_long.sh      (inside WSL, conda env ita, repo root)
cd "$(dirname "$0")/.."
OUT=outputs/flow_long_all
until grep -q "=== Phase 3 results" outputs/phase3_run.log 2>/dev/null; do sleep 30; done
if [ ! -f $OUT/results.json ]; then
  python scripts/07_train_policy.py --policy flow --suite all --epochs 150 --eval-every 5 --patience 40 \
    --save-every 50 --out $OUT > outputs/phase3_train_flow_long.log 2>&1
fi
for s in libero_spatial libero_object libero_goal libero_10; do
  if [ ! -f outputs/eval/flow_long_all_${s}/results.json ]; then
    python scripts/08_eval_sim.py --ckpt $OUT/best.pt --suite $s --episodes-per-task 20 --workers 8 --videos 1 \
      > outputs/phase3_eval_flow_long_${s}.log 2>&1
  fi
done
echo "=== flow (long) results ==="
grep -h "\[result\]" outputs/phase3_eval_flow_long_*.log
