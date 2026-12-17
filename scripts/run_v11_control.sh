#!/usr/bin/env bash
# Compare prompts while leaving the original weights fixed.
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:${PYTHONPATH:-}" MUJOCO_GL=egl PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ITA_GUIDE_W=0
v=outputs/v11
tag=original_named
ckpt=outputs/regression_avg_v4a_a70/best.pt
wording=(--name-object)
if [[ ${1:-} == B_generic ]]; then
    tag=B_generic
    ckpt="$v/B/avg70/best.pt"
    wording=()
    while tmux has-session -t ita_v11 2>/dev/null && [[ ! -f "$v/B/s0/results.json" ]]; do sleep 30; done
    [[ -f "$v/B/s0/results.json" ]]
fi
src=scripts
if [[ -f "$v/24_compose_test_v2.py" ]]; then src="$v"; fi
while tmux has-session -t ita_v11 2>/dev/null && ! grep -qs 'epoch    0' "$v/B.log"; do sleep 30; done
for start in 20 0; do
    out="$v/$tag/s$start"
    [[ -f "$out/results.json" ]] && continue
    (
        flock 9
        while [[ $(free -g | awk '/Mem:/{print $7}') -lt 32 ]] ||
              [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -lt 16000 ]]; do
            sleep 45
        done
        nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
        free -g
        python "$src/24_compose_test_v2.py" --ckpt "$ckpt" --skills \
            "${wording[@]}" --workers 8 --first-init "$start" --videos 0 --out "$out"
    ) 9>"$v/sim.lock"
done
echo "Control complete"
