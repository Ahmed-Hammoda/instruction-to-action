#!/bin/bash
# Step 30: train ONE model on the full sentences + the skill pieces ("pick up X" / "place it <where>", Step 29),
# from scratch with the Phase 5 recipe, then test it (scripts/run_step30_eval.sh).
#   bash scripts/run_step30.sh > outputs/step30_run.log 2>&1        (resumable: finished parts are skipped)
# Guards against overfitting / forgetting: held-out demos (same split as Phase 5) scored every 2 epochs on BOTH the full
# sentences (comparable with Phase 5's 0.0959) and the skill pieces; best checkpoint = lowest mean of the two; early
# stop after 8 epochs without improvement. The Phase 5 model (outputs/regression_lang_all90) is not touched.
set -u
cd /mnt/c/Users/hamou/Desktop/Instruction-to-Action
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ita
export PYTHONUNBUFFERED=1
OUT=outputs/regression_skills_all90

[ -f ~/ita_cache/skills.json ] || python scripts/20_skill_segments.py
[ -f ~/ita_cache/lang_bank_skills.npz ] || python scripts/15_build_lang_bank.py --skills

if [ ! -f $OUT/results.json ]; then
  echo "[step30] $(date +%H:%M) training -> $OUT"
  python -u scripts/07_train_policy.py --policy regression --suite all90 --lang-tokens --lang-aug --skills \
    --epochs 28 --eval-every 2 --patience 8 --out $OUT > outputs/step30_train.log 2>&1
fi
[ -f $OUT/best.pt ] || { echo "[step30] training failed, see outputs/step30_train.log"; exit 1; }
echo "[step30] $(date +%H:%M) training done"
grep "\[result\]" outputs/step30_train.log

# The tests live in their own script so they can still be changed while the training runs.
[ -f scripts/run_step30_eval.sh ] && exec bash scripts/run_step30_eval.sh
