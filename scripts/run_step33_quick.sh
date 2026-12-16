#!/bin/bash
# Step 33 quick test: which "one model for both" candidate keeps the old tasks AND composes? Decided on the DECISION
# set (start positions 20-39, never used for reported numbers); only the winner gets the full report test (0-19).
#   bash scripts/run_step33_quick.sh <model folder> [<model folder> ...] > outputs/step33_quick_run.log 2>&1
# Per model: composition as 2 skills, LIBERO-Long and LIBERO-Spatial (where the skill model lost most).
# Reference: Phase 5 on the same starts (Long 20-39 already exists: 59.5 %; Spatial 20-39 is run once here).
# Resumable: finished parts are skipped.
set -u
cd /mnt/c/Users/hamou/Desktop/Instruction-to-Action
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ita
export PYTHONUNBUFFERED=1

suite() {   # $1 = checkpoint folder, $2 = suite
  local name=$1 s=$2
  if [ ! -f outputs/eval/${name}_init20_$s/results.json ]; then
    echo "[step33-quick] $(date +%H:%M) $name: $s (starts 20-39)"
    python -u scripts/08_eval_sim.py --ckpt outputs/$name/best.pt --suite $s --episodes-per-task 20 --workers 6 \
      --first-init 20 --videos 1 > outputs/step33_${name}_$s.log 2>&1
    grep -h "\[result\]" outputs/step33_${name}_$s.log
  fi
}

suite regression_lang_all90 libero_spatial          # Phase 5 reference on starts 20-39
for name in "$@"; do
  [ -f outputs/$name/best.pt ] || { echo "[step33-quick] no outputs/$name/best.pt"; continue; }
  if [ ! -f outputs/eval/compose_${name}_skills_init20/results.json ]; then
    echo "[step33-quick] $(date +%H:%M) $name: composition as skills (starts 20-39)"
    python -u scripts/19_compose_test.py --ckpt outputs/$name/best.pt --skills --first-init 20 \
      > outputs/step33_${name}_compose.log 2>&1
    sed -n '/=== Composition/,$p' outputs/step33_${name}_compose.log | grep -v "^\[compose\]"
  fi
  suite $name libero_10
  suite $name libero_spatial
done
echo "[step33-quick] all done"
