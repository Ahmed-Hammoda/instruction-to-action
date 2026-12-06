#!/usr/bin/env bash
# Step 14 ablations on LIBERO-Goal. Logs: outputs/step14_*.log; results: outputs/eval/<variant>_libero_goal/
#   A. sampling steps (no retraining), 10 tasks x 20 start states (same 200 episodes as the diagnostics):
#      diffusion DDIM 3 and 5 steps (10/20/50 were done in the diagnostics), flow 3 and 5 Euler steps
#   B. observation history: retrain diffusion with 1 frame instead of 2, then the full test (10 x 50)
# Resumable: every part whose result already exists is skipped, so just run it again after an interruption.
#   bash scripts/run_step14.sh
set -u
cd "$(dirname "$0")/.."
N=20
done_log() { grep -q "^\[result\]" "$1" 2>/dev/null; }
H1=outputs/diffusion_hist1_libero_goal

TRAIN=""
if [ ! -f "$H1/last.pt" ]; then
  echo "== B. training diffusion with 1 observation frame (in the background)" && date
  python scripts/07_train_policy.py --obs-history 1 > outputs/step14_train_hist1.log 2>&1 &
  TRAIN=$!
fi

echo "== A. sampling steps" && date
D=outputs/diffusion_libero_goal/best.pt
F=outputs/flow_libero_goal/best.pt
for s in 3 5; do
  done_log outputs/step14_diffusion_ddim$s.log || python scripts/08_eval_sim.py --ckpt $D --episodes-per-task $N \
    --workers 6 --videos 0 --ddim-steps $s > outputs/step14_diffusion_ddim$s.log 2>&1
  done_log outputs/step14_flow_steps$s.log || python scripts/08_eval_sim.py --ckpt $F --episodes-per-task $N \
    --workers 6 --videos 0 --ddim-steps $s > outputs/step14_flow_steps$s.log 2>&1
done

if [ -n "$TRAIN" ]; then
  echo "== waiting for the 1-frame training" && date
  wait $TRAIN
fi

echo "== B. 1-frame diffusion in the simulator (10 x 50)" && date
done_log outputs/step14_eval_hist1.log || python scripts/08_eval_sim.py --ckpt $H1/best.pt --workers 8 \
  > outputs/step14_eval_hist1.log 2>&1

echo "== done" && date
grep -h "^\[result\]\|^\[time\]" outputs/step14_[dfe]*.log   # not step14_run.log (the output)
