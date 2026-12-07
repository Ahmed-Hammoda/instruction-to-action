#!/bin/bash
# Phase 3 (Steps 17-18): train regression, diffusion and flow on ALL 40 LIBERO instructions (4 suites, 1693 demos),
# then measure the success rate on every suite (10 tasks x 20 starts = 200 episodes per suite, 800 per head).
# The three heads train in parallel on the GPU; each head starts its simulator evaluation as soon as its own training
# ends. Evaluations take turns (a lock), and the number of simulator processes is chosen from the free RAM (one
# LIBERO simulator needs ~1.5-1.9 GB; a training run ~3 GB). Resumable: finished trainings / evaluations are skipped.
#
#   bash scripts/run_phase3.sh            (inside WSL, conda env ita, repo root)
cd "$(dirname "$0")/.."
mkdir -p outputs
STARTS=${STARTS:-20}
LOCK=outputs/.phase3_eval.lock

chain() {   # $1 = head, $2.. = extra training arguments
  h=$1; shift
  if [ ! -f outputs/${h}_all/results.json ]; then
    python scripts/07_train_policy.py --policy $h --suite all "$@" > outputs/phase3_train_${h}.log 2>&1
  fi
  for s in libero_spatial libero_object libero_goal libero_10; do
    if [ ! -f outputs/eval/${h}_all_${s}/results.json ]; then
      (
        flock 9
        avail=$(free -m | awk '/Mem/{print $7}')
        w=$(( (avail - 1500) / 1800 )); [ $w -gt 10 ] && w=10; [ $w -lt 2 ] && w=2
        echo "[phase3] $h $s: $w simulators (${avail} MB free)"
        python scripts/08_eval_sim.py --ckpt outputs/${h}_all/best.pt --suite $s --episodes-per-task $STARTS \
          --workers $w --videos 1 > outputs/phase3_eval_${h}_${s}.log 2>&1
      ) 9>$LOCK
    fi
  done
}

chain regression --epochs 20 --eval-every 2 --patience 10 &
chain diffusion  --epochs 40 --eval-every 4 --patience 20 &
chain flow       --epochs 40 --eval-every 4 --patience 20 &
wait
echo "=== Phase 3 results ==="
grep -h "\[result\]" outputs/phase3_eval_*.log
