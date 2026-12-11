#!/bin/bash
# Phase 4 (Steps 20-22): one regression policy for the 40 tasks of the 4 suites + LIBERO-90 (113 instructions).
#   1. LIBERO-90 feature cache (scripts/13_cache_libero90.py, streaming; waits for a running build, then re-runs it
#      until all 3959 episodes are cached: it is resumable, so a crash or network failure only costs a restart)
#   2. train regression on all90 (alone on the GPU)
#   3. success rate on LIBERO-90 (90 tasks x 20 starts) and on the 4 suites (40 tasks x 20 starts)
# Only the regression head: Phase 3 showed it is the best head trained to convergence (84.9 % vs flow 77.5 %).
#
#   bash scripts/run_phase4.sh            (inside WSL, conda env ita, repo root)
cd "$(dirname "$0")/.."
OUT=outputs/regression_all90
export HF_HUB_DISABLE_PROGRESS_BARS=1

while pgrep -f "scripts/13_cache_libero90.py" > /dev/null; do sleep 60; done
for try in 1 2 3 4 5; do
  n=$(ls ~/ita_cache/episodes | grep -c "^ep1[0-9][0-9][0-9][0-9].npz")
  [ "$n" -ge 3959 ] && break
  echo "[phase4] $n / 3959 LIBERO-90 episodes cached, (re)starting the cache build (try $try)"
  python -u scripts/13_cache_libero90.py >> outputs/phase4_cache.log 2>&1
done
n=$(ls ~/ita_cache/episodes | grep -c "^ep1[0-9][0-9][0-9][0-9].npz")
echo "[phase4] cache: $n / 3959 LIBERO-90 episodes"
[ "$n" -ge 3959 ] || { echo "[phase4] cache incomplete, stopping"; exit 1; }

if [ ! -f $OUT/results.json ]; then
  python -u scripts/07_train_policy.py --policy regression --suite all90 --epochs 40 --eval-every 2 --patience 10 \
    --out $OUT > outputs/phase4_train.log 2>&1
fi
for s in libero_90 libero_spatial libero_object libero_goal libero_10; do
  if [ ! -f outputs/eval/regression_all90_${s}/results.json ]; then
    python -u scripts/08_eval_sim.py --ckpt $OUT/best.pt --suite $s --episodes-per-task 20 --workers 6 --videos 1 \
      --out outputs/eval/regression_all90_${s} > outputs/phase4_eval_${s}.log 2>&1
  fi
done
echo "=== Phase 4 results ==="
grep -h "\[result\]" outputs/phase4_eval_*.log
python scripts/14_phase4_report.py
