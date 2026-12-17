#!/usr/bin/env bash
# Run from project root in the lab virtualenv. Store all results separately.
set -eo pipefail
export PYTHONPATH="$PWD:${PYTHONPATH:-}" PYTHONUNBUFFERED=1 MUJOCO_GL=egl
v=outputs/v10
mkdir -p "$v"
src=scripts
if [[ -f "$v/07_train_policy.py" ]]; then src="$v"; fi
resources() {
    date -Is
    nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
    free -g
    [[ $(free -g | awk '/Mem:/{print $7}') -ge 24 ]]
    [[ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) -ge 32000 ]]
}
if [[ ! -f "$v/labels.json" ]]; then python "$src/28_v10_labels.py"; fi
if [[ ! -f "$v/train/results.json" ]]; then
    resources
    python "$src/07_train_policy.py" --policy regression --suite all90 --lang-tokens --lang-aug --skills --gen \
        --gen-manifest "$v/labels.json" --oversample-gen 1 --oversample-long 3 \
        --init-from outputs/regression_lang_all90/best.pt --lr 3e-5 --epochs 4 --save-every 1 \
        --eval-every 1 --patience 4 --data-on-gpu --out "$v/train"
fi
cmp "$v/train/split.json" outputs/regression_gen_v4a/split.json
if [[ ! -f "$v/avg70/best.pt" ]]; then
    python scripts/27_average_weights.py --ft "$v/train/ep004.pt" --alpha 0.7 --out "$v/avg70/best.pt"
fi
for start in 20 0; do
    if [[ ! -f "$v/s$start/results.json" ]]; then
        resources
        python scripts/24_compose_test_v2.py --ckpt "$v/avg70/best.pt" --skills --workers 12 \
            --first-init "$start" --videos 0 --out "$v/s$start"
    fi
done
echo "V10 complete"
