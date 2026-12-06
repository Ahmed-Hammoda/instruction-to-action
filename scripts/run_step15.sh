#!/usr/bin/env bash
# Step 15 language tests (instruction swap, mid-episode swap, held-out rewordings, empty instruction) for the
# three action heads. Logs: outputs/step15_<policy>.log; results: outputs/eval/language_<policy>_libero_goal/
# Resumable: a policy whose log already has all 4 results is skipped.
#   bash scripts/run_step15.sh
set -u
cd "$(dirname "$0")/.."
for p in diffusion regression flow; do
  L=outputs/step15_$p.log
  [ "$(grep -c '^\[result\]' $L 2>/dev/null)" = "4" ] && continue
  echo "== language tests: $p" && date
  python scripts/09_language_tests.py --ckpt outputs/${p}_libero_goal/best.pt --workers 8 > $L 2>&1
done
echo "== done" && date
grep -h "^\[result\]" outputs/step15_{diffusion,regression,flow}.log
