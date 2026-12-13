#!/bin/bash
# Step 27: fine-tune the Phase 5 model with the LIBERO-Long demos shown 3x as often, guarded against overfitting.
#   bash scripts/run_step27.sh > outputs/step27_run.log 2>&1        (resumable: finished parts are skipped)
# Guards: starts from outputs/regression_lang_all90/best.pt (kept unchanged); all 129 tasks + rewordings/typos stay in
# training (nothing is forgotten on purpose); small learning rate 3e-5 (Phase 5: 1e-4); at most 8 epochs; validation
# on held-out demos every epoch (all tasks + Long separately), early stop after 3 epochs without improvement.
# Decision on simulator start states 20-39, never used by the reported results: only if Long improves there does the
# full test run (4 suites, starts 0-19, + LIBERO-90 to check that nothing else got worse).
set -u
cd /mnt/c/Users/hamou/Desktop/Instruction-to-Action
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ita
export PYTHONUNBUFFERED=1
BASE=outputs/regression_lang_all90
OUT=outputs/regression_lang_all90_ftlong

if [ ! -f $OUT/results.json ]; then
  echo "[step27] $(date +%H:%M) fine-tuning -> $OUT"
  python -u scripts/07_train_policy.py --policy regression --suite all90 --lang-tokens --lang-aug \
    --init-from $BASE/best.pt --oversample-long 3 --lr 3e-5 --warmup-steps 200 --epochs 8 --eval-every 1 \
    --patience 3 --out $OUT > outputs/step27_train.log 2>&1
fi
[ -f $OUT/best.pt ] || { echo "[step27] training failed, see outputs/step27_train.log"; exit 1; }

# Gate: Long on the unused start states 20-39 (the Phase 5 model got 59.5 % there)
if [ ! -f outputs/eval/regression_lang_all90_ftlong_init20_libero_10/results.json ]; then
  echo "[step27] $(date +%H:%M) gate: Long, start states 20-39"
  python -u scripts/08_eval_sim.py --ckpt $OUT/best.pt --suite libero_10 --episodes-per-task 20 --first-init 20 \
    --workers 6 --videos 1 > outputs/step27_gate_libero_10.log 2>&1
fi
gate=$(python -c "import json; print(json.load(open('outputs/eval/regression_lang_all90_ftlong_init20_libero_10/results.json'))['success_rate'])")
echo "[step27] gate: Long (starts 20-39) $gate vs 0.595 for the Phase 5 model"
if python -c "import sys; sys.exit(0 if $gate >= 0.645 else 1)"; then
  for s in libero_10 libero_spatial libero_object libero_goal libero_90; do
    if [ ! -f outputs/eval/regression_lang_all90_ftlong_$s/results.json ]; then
      echo "[step27] $(date +%H:%M) eval $s (starts 0-19)"
      python -u scripts/08_eval_sim.py --ckpt $OUT/best.pt --suite $s --episodes-per-task 20 --workers 6 \
        --videos 1 > outputs/step27_eval_$s.log 2>&1
    fi
  done
  echo "=== Step 27 results ($(date +%H:%M)) ==="
  grep -h "\[result\]" outputs/step27_*.log
else
  echo "=== Step 27: no clear gain on Long (needs >= 64.5 %, +5 points); the Phase 5 model stays the final model ==="
fi
