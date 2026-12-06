#!/usr/bin/env bash
# Step 13: train the flow-matching policy on LIBERO-Goal (same settings as diffusion), then measure its success
# rate in the simulator (10 tasks x 50 start states). Logs: outputs/step13_*.log
#   bash scripts/run_step13.sh
set -u
cd "$(dirname "$0")/.."

echo "== 1/2 train flow matching on LIBERO-Goal" && date
[ -f outputs/flow_libero_goal/last.pt ] || \
  python scripts/07_train_policy.py --policy flow > outputs/step13_train_flow.log 2>&1

echo "== 2/2 flow matching in the simulator" && date
python scripts/08_eval_sim.py --ckpt outputs/flow_libero_goal/best.pt --workers 8 > outputs/step13_eval_flow.log 2>&1

echo "== done" && date
grep -h "^\[result\]\|^\[time\]" outputs/step13_*.log
