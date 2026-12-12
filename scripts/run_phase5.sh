#!/bin/bash
# Phase 5 (Steps 25-26): train ONE regression model on all 111 instructions with word-level instructions and
# rewordings/typos, then test it. Resumable: every finished part is skipped when the script is started again.
#   bash scripts/run_phase5.sh > outputs/phase5_run.log 2>&1            (about 12 h; old models are not touched)
# After a crash / restart just run the same command again: finished parts are skipped and every simulator test
# continues from its last saved episode (progress.jsonl in its output folder).
# Order: training (~3-4 h) -> 4 suites (800 episodes) -> rewording/typo tests of the new and the old best model
#        (2 x 1100) -> LIBERO-90 (1800) -> the old best model through the auto-correct front-end (1100) -> report.
set -u
cd /mnt/c/Users/hamou/Desktop/Instruction-to-Action
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ita
export PYTHONUNBUFFERED=1
OUT=outputs/regression_lang_all90
OLD=outputs/regression_long_all

[ -f ~/ita_cache/lang_bank.npz ] || python scripts/15_build_lang_bank.py

# Interrupted after epoch 20 (validation flat since epoch 18): keep its best checkpoint instead of training again.
if [ ! -f $OUT/results.json ] && [ -f $OUT/history.json ] && ! pgrep -f "07_train_policy.py.*$OUT" > /dev/null; then
  last=$(python -c "import json; print(json.load(open('$OUT/history.json'))[-1]['epoch'])")
  if [ "$last" -ge 20 ]; then
    echo "[phase5] $(date +%H:%M) training was interrupted at epoch $last: using its best checkpoint"
    echo '{"interrupted_at_epoch": '$last'}' > $OUT/results.json
  fi
fi
if [ ! -f $OUT/results.json ]; then
  echo "[phase5] $(date +%H:%M) training $OUT"
  python -u scripts/07_train_policy.py --policy regression --suite all90 --lang-tokens --lang-aug \
    --epochs 40 --eval-every 2 --patience 10 --out $OUT > outputs/phase5_train.log 2>&1
fi
[ -f $OUT/best.pt ] || { echo "[phase5] training failed, see outputs/phase5_train.log"; exit 1; }

for s in libero_spatial libero_object libero_goal libero_10; do
  if [ ! -f outputs/eval/regression_lang_all90_$s/results.json ]; then
    echo "[phase5] $(date +%H:%M) eval $s"
    python -u scripts/08_eval_sim.py --ckpt $OUT/best.pt --suite $s --episodes-per-task 20 --workers 6 \
      --videos 1 > outputs/phase5_eval_$s.log 2>&1
  fi
done

if [ ! -f outputs/eval/robust_regression_lang_all90/results.json ]; then
  echo "[phase5] $(date +%H:%M) rewordings + typos, new model"
  python -u scripts/17_robustness_sim.py --ckpt $OUT/best.pt > outputs/phase5_robust_new.log 2>&1
fi
if [ ! -f outputs/eval/robust_regression_long_all/results.json ]; then
  echo "[phase5] $(date +%H:%M) rewordings + typos, old best model (Phase 3)"
  python -u scripts/17_robustness_sim.py --ckpt $OLD/best.pt > outputs/phase5_robust_old.log 2>&1
fi
if [ ! -f outputs/eval/regression_lang_all90_libero_90/results.json ]; then
  echo "[phase5] $(date +%H:%M) eval libero_90"
  python -u scripts/08_eval_sim.py --ckpt $OUT/best.pt --suite libero_90 --episodes-per-task 20 --workers 6 \
    --videos 1 > outputs/phase5_eval_libero_90.log 2>&1
fi
if [ ! -f outputs/eval/robust_regression_long_all_matcher/results.json ]; then
  echo "[phase5] $(date +%H:%M) rewordings + typos, old best model through the auto-correct front-end"
  python -u scripts/17_robustness_sim.py --ckpt $OLD/best.pt --matcher > outputs/phase5_robust_old_matcher.log 2>&1
fi

echo "=== Phase 5 results ($(date +%H:%M)) ==="
grep -h "\[result\]" outputs/phase5_eval_*.log outputs/phase5_robust_*.log
[ -f scripts/18_phase5_report.py ] && python scripts/18_phase5_report.py
