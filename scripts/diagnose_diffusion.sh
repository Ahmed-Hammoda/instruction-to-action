#!/usr/bin/env bash
# Why does the diffusion policy (84.6 %) lose to the regression baseline (96.2 %) on LIBERO-Goal?
# Each variant is tested on 10 tasks x 20 initial states (200 episodes, the first 20 of the full test).
#   A. sampler:    DDIM 20 steps, DDIM 50 steps, deterministic start (noise scale 0)      -> best.pt
#   B. checkpoint: retrain with the same settings, keep epochs 50/100/150/200/250/300     -> DDIM 10
# Logs: outputs/diag_*.log; results: outputs/eval/<variant>_libero_goal/results.json
# Resumable: every part whose result already exists is skipped, so just run it again after an interruption.
#   bash scripts/diagnose_diffusion.sh
set -u
cd "$(dirname "$0")/.."
N=20
CK=outputs/diffusion_ckpts_libero_goal
done_log() { grep -q "^\[result\]" "$1" 2>/dev/null; }

TRAIN=""
if [ ! -f "$CK/ep250.pt" ]; then
  echo "== B. retraining with checkpoints every 50 epochs (in the background)" && date
  python scripts/07_train_policy.py --save-every 50 --patience 0 --out "$CK" > outputs/diag_train_ckpts.log 2>&1 &
  TRAIN=$!
fi

echo "== A. sampler variants on best.pt" && date
B=outputs/diffusion_libero_goal/best.pt
done_log outputs/diag_ddim20.log || python scripts/08_eval_sim.py --ckpt $B --episodes-per-task $N --workers 6 --videos 0 --ddim-steps 20 > outputs/diag_ddim20.log 2>&1
done_log outputs/diag_ddim50.log || python scripts/08_eval_sim.py --ckpt $B --episodes-per-task $N --workers 6 --videos 0 --ddim-steps 50 > outputs/diag_ddim50.log 2>&1
done_log outputs/diag_noise0.log || python scripts/08_eval_sim.py --ckpt $B --episodes-per-task $N --workers 6 --videos 0 --noise-scale 0 > outputs/diag_noise0.log 2>&1

if [ -n "$TRAIN" ]; then
  echo "== waiting for the retraining" && date
  wait $TRAIN
fi

echo "== B. checkpoints by epoch" && date
# Epoch 300 = outputs/diffusion_libero_goal/last.pt: the retraining reproduced the first run exactly (same
# numbers at every epoch), so the first run's last checkpoint is the epoch-300 one.
[ -f "$CK/ep300.pt" ] || cp outputs/diffusion_libero_goal/last.pt "$CK/ep300.pt"
for e in 050 100 150 200 250 300; do
  done_log outputs/diag_ep$e.log || \
    python scripts/08_eval_sim.py --ckpt $CK/ep$e.pt --episodes-per-task $N --workers 8 --videos 0 > outputs/diag_ep$e.log 2>&1
done

echo "== done" && date
grep -h "^\[result\]" outputs/diag_*.log
