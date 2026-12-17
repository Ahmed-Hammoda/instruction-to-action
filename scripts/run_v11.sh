#!/usr/bin/env bash
# From project root in the lab venv, run 30_v11_labels.py once, then this script.
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:${PYTHONPATH:-}" MUJOCO_GL=egl PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ITA_GUIDE_W=0
v=outputs/v11
src=scripts
if [[ -f "$v/07_train_policy.py" ]]; then src="$v"; fi
resources() {
    while true; do
        date -Is
        nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
        free -g
        if [[ $(free -g | awk '/Mem:/{print $7}') -ge "$1" ]] &&
            [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge "$2" ]]; then
            return
        fi
        sleep 45
    done
}
train() {
    local d="$v/$1"
    if [[ ! -f "$d/train/results.json" ]]; then
        resources 32 32000
        python "$src/07_train_policy.py" --policy regression --suite all90 --lang-tokens --lang-aug --skills --gen \
            --gen-manifest "$v/generated.json" --placement-labels "$v/$1.json" --oversample-gen 1 --oversample-long 3 \
            --init-from outputs/regression_lang_all90/best.pt --lr 3e-5 --epochs 4 --save-every 1 \
            --eval-every 1 --patience 4 --data-on-gpu --out "$d/train"
    fi
    cmp "$d/train/split.json" outputs/regression_gen_v4a/split.json
    if [[ ! -f "$d/avg70/best.pt" ]]; then
        python scripts/27_average_weights.py --ft "$d/train/ep004.pt" --alpha 0.7 --out "$d/avg70/best.pt"
    fi
    sha256sum "$d/train/last.pt" "$d/avg70/best.pt" > "$d/SHA256SUMS"
    chmod 400 "$d/train/"*.pt "$d/avg70/best.pt"
    (
        flock 9
        for start in 20 0; do
            if [[ ! -f "$d/s$start/results.json" ]]; then
                resources 26 14000
                python "$src/24_compose_test_v2.py" --ckpt "$d/avg70/best.pt" --skills --name-object \
                    --workers 12 --first-init "$start" --videos 0 --out "$d/s$start"
            fi
        done
    ) 9>"$v/sim.lock"
    echo "V11-$1 complete"
}
train A >>"$v/A.log" 2>&1 &
pid=$!
# Avoid simultaneous peak RAM while loading cached features into GPU memory.
while kill -0 "$pid" 2>/dev/null && ! grep -q 'epoch    0' "$v/A.log"; do sleep 15; done
while tmux has-session -t ita_pure10 2>/dev/null; do sleep 15; done
train B >>"$v/B.log" 2>&1 &
pid_b=$!
status=0
wait "$pid" || status=1
wait "$pid_b" || status=1
echo "V11 exit $status"
exit "$status"
