#!/bin/bash
# Steps 31-32: test the skill model (epoch 8: Windows Update restarted the laptop during epoch 9, the error had
# almost stopped improving, so this checkpoint is the one tested).
#   bash scripts/run_step30_eval.sh > outputs/step30_eval_run.log 2>&1      (resumable: finished parts are skipped)
# 1. Composition test (scripts/19_compose_test.py): decision set = start positions 20-39 (done 14 Dec), report set
#    0-19: skill model as 2 skills | skill model, whole sentence (the Phase 5 model's 0-19 result is Step 28).
# 2. Did the old tasks get worse? The 4 suites (40 tasks) and LIBERO-90, start positions 0-19, as in Phase 5.
set -u
cd /mnt/c/Users/hamou/Desktop/Instruction-to-Action
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ita
export PYTHONUNBUFFERED=1
NEW=outputs/regression_skills_all90_ep8/best.pt
OLD=outputs/regression_lang_all90/best.pt
NAME=regression_skills_all90_ep8
[ -f $NEW ] || { echo "[step31-eval] no $NEW"; exit 1; }

compose() {   # $1 = label, then the arguments of 19_compose_test.py
  local label=$1; shift
  echo "[step31-eval] $(date +%H:%M) composition: $label"
  python -u scripts/19_compose_test.py "$@" > outputs/step30_compose_ep8_$label.log 2>&1
  sed -n '/=== Composition/,$p' outputs/step30_compose_ep8_$label.log
}
[ -f outputs/eval/compose_${NAME}_skills_init20/results.json ] || compose skills_init20 --ckpt $NEW --skills --first-init 20
[ -f outputs/eval/compose_${NAME}_init20/results.json ] || compose whole_init20 --ckpt $NEW --first-init 20
[ -f outputs/eval/compose_regression_lang_all90_init20/results.json ] || compose phase5_init20 --ckpt $OLD --first-init 20 --videos 0
[ -f outputs/eval/compose_${NAME}_skills/results.json ] || compose skills --ckpt $NEW --skills
[ -f outputs/eval/compose_${NAME}/results.json ] || compose whole --ckpt $NEW

for s in libero_goal libero_spatial libero_object libero_10 libero_90; do
  if [ ! -f outputs/eval/${NAME}_$s/results.json ]; then
    echo "[step31-eval] $(date +%H:%M) eval $s (starts 0-19)"
    python -u scripts/08_eval_sim.py --ckpt $NEW --suite $s --episodes-per-task 20 --workers 6 \
      --videos 1 > outputs/step30_eval_$s.log 2>&1
  fi
done
echo "=== Step 31 results ($(date +%H:%M)) ==="
grep -h "\[result\]" outputs/step30_eval_*.log
echo "[step31-eval] all done"
