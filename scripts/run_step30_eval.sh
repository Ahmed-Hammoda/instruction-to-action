#!/bin/bash
# Steps 31-32: test the skill model (started by scripts/run_step30.sh after the training; can also be run alone).
#   bash scripts/run_step30_eval.sh >> outputs/step30_run.log 2>&1      (resumable: finished parts are skipped)
# 1. Composition test (scripts/19_compose_test.py), decision set = start positions 20-39, then the report set 0-19:
#      skill model, commands run as 2 skills (--skills) | skill model, whole sentence | Phase 5 model (20-39 only;
#      its 0-19 result is Step 28)
# 2. Did the old tasks get worse? The 4 suites (40 tasks) and LIBERO-90, start positions 0-19, as in Phase 5.
set -u
cd /mnt/c/Users/hamou/Desktop/Instruction-to-Action
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ita
export PYTHONUNBUFFERED=1
NEW=outputs/regression_skills_all90/best.pt
OLD=outputs/regression_lang_all90/best.pt
[ -f $NEW ] || { echo "[step30-eval] no $NEW"; exit 1; }

compose() {   # $1 = label, then the arguments of 19_compose_test.py
  local label=$1; shift
  echo "[step30-eval] $(date +%H:%M) composition: $label"
  python -u scripts/19_compose_test.py "$@" > outputs/step30_compose_$label.log 2>&1
  sed -n '/=== Composition/,$p' outputs/step30_compose_$label.log
}
[ -f outputs/eval/compose_regression_skills_all90_skills_init20/results.json ] || compose skills_init20 --ckpt $NEW --skills --first-init 20
[ -f outputs/eval/compose_regression_skills_all90_init20/results.json ] || compose whole_init20 --ckpt $NEW --first-init 20
[ -f outputs/eval/compose_regression_lang_all90_init20/results.json ] || compose phase5_init20 --ckpt $OLD --first-init 20 --videos 0
[ -f outputs/eval/compose_regression_skills_all90_skills/results.json ] || compose skills --ckpt $NEW --skills
[ -f outputs/eval/compose_regression_skills_all90/results.json ] || compose whole --ckpt $NEW

for s in libero_goal libero_spatial libero_object libero_10 libero_90; do
  if [ ! -f outputs/eval/regression_skills_all90_$s/results.json ]; then
    echo "[step30-eval] $(date +%H:%M) eval $s (starts 0-19)"
    python -u scripts/08_eval_sim.py --ckpt $NEW --suite $s --episodes-per-task 20 --workers 6 \
      --videos 1 > outputs/step30_eval_$s.log 2>&1
  fi
done
echo "=== Step 30 results ($(date +%H:%M)) ==="
grep -h "\[result\]" outputs/step30_eval_*.log
