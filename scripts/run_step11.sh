#!/usr/bin/env bash
# Step 11: simulator success rates on LIBERO-Goal (10 tasks x 50 initial states) for the three policies,
# one after the other. Logs go to outputs/step11_*.log, results to outputs/eval/<policy>_libero_goal/.
#   bash scripts/run_step11.sh
set -u
cd "$(dirname "$0")/.."
W=${WORKERS:-8}

echo "== 1/4 diffusion policy in the simulator" && date
python scripts/08_eval_sim.py --ckpt outputs/diffusion_libero_goal/best.pt --workers "$W" > outputs/step11_eval_diffusion.log 2>&1

echo "== 2/4 if-else baseline (replay one human demo per instruction)" && date
python scripts/08_eval_sim.py --replay --workers "$W" > outputs/step11_eval_replay.log 2>&1

echo "== 3/4 regression baseline, retrained with the same script and settings as the diffusion policy" && date
python scripts/07_train_policy.py --policy regression > outputs/step11_train_regression.log 2>&1

echo "== 4/4 regression baseline in the simulator" && date
python scripts/08_eval_sim.py --ckpt outputs/regression_libero_goal/best.pt --workers "$W" > outputs/step11_eval_regression.log 2>&1

echo "== done" && date
grep -h "^\[result\]\|^\[check\]\|^\[time\]" outputs/step11_eval_*.log
