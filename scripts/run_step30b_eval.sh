#!/bin/bash
# Step 30b tests: the skill model trained to the end on the lab server (outputs/regression_skills_all90_full, copied
# back), same tests as the epoch-8 model (scripts/run_step30_eval.sh), so the two can be compared directly.
#   bash scripts/run_step30b_eval.sh > outputs/step30b_eval_run.log 2>&1      (resumable: finished parts are skipped)
# Order: composition on the report set (0-19, as 2 skills and as the whole sentence), then the 4 suites (40 tasks) and
# LIBERO-90 (does the full training bring the old tasks back?), then composition on the decision set (20-39).
set -u
cd /mnt/c/Users/hamou/Desktop/Instruction-to-Action
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ita
export PYTHONUNBUFFERED=1
NEW=outputs/regression_skills_all90_full/best.pt
NAME=regression_skills_all90_full
[ -f $NEW ] || { echo "[step30b-eval] no $NEW"; exit 1; }

compose() {   # $1 = label, then the arguments of 19_compose_test.py
  local label=$1; shift
  echo "[step30b-eval] $(date +%H:%M) composition: $label"
  python -u scripts/19_compose_test.py "$@" > outputs/step30b_compose_$label.log 2>&1
  sed -n '/=== Composition/,$p' outputs/step30b_compose_$label.log
}
[ -f outputs/eval/compose_${NAME}_skills/results.json ] || compose skills --ckpt $NEW --skills
[ -f outputs/eval/compose_${NAME}/results.json ] || compose whole --ckpt $NEW

for s in libero_goal libero_spatial libero_object libero_10 libero_90; do
  if [ ! -f outputs/eval/${NAME}_$s/results.json ]; then
    echo "[step30b-eval] $(date +%H:%M) eval $s (starts 0-19)"
    python -u scripts/08_eval_sim.py --ckpt $NEW --suite $s --episodes-per-task 20 --workers 6 \
      --videos 1 > outputs/step30b_eval_$s.log 2>&1
    grep -h "\[result\]" outputs/step30b_eval_$s.log
  fi
done

[ -f outputs/eval/compose_${NAME}_skills_init20/results.json ] || compose skills_init20 --ckpt $NEW --skills --first-init 20
[ -f outputs/eval/compose_${NAME}_init20/results.json ] || compose whole_init20 --ckpt $NEW --first-init 20
echo "=== Step 30b results ($(date +%H:%M)) ==="
grep -h "\[result\]" outputs/step30b_eval_*.log
echo "[step30b-eval] all done"
