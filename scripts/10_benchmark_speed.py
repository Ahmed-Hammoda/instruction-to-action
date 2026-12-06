"""Inference time of one action chunk (batch 1) for each action head and number of sampling steps (Step 14c).
Run it when nothing else uses the GPU. No simulator: two random 256x256 camera frames x 2 history steps.

    python scripts/10_benchmark_speed.py
    python scripts/10_benchmark_speed.py --steps 1 3 5 10 20 --repeats 200

Measures the full LearnedPolicy.act() call: 4 DINOv2 images + the policy (1 forward pass for regression,
N forward passes of the decoder for diffusion / flow) + unnormalisation. Writes outputs/eval/speed.json.
"""

import argparse
import json
import time

import numpy as np
import torch

from ita.eval.rollout import LearnedPolicy
from ita.utils import PROJECT_ROOT, load_config


def bench(pol: LearnedPolicy, hist, instruction: str, repeats: int) -> tuple[float, float]:
    for _ in range(10):                                   # warm-up (CUDA kernels, cuDNN autotune)
        pol.act([hist], [instruction])
    pol.times_ms.clear()
    for _ in range(repeats):
        pol.act([hist], [instruction])
    ms = np.array([t for _, t in pol.times_ms])
    return float(ms.mean()), float(ms.std())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, nargs="*", default=[3, 5, 10, 20, 50])
    p.add_argument("--repeats", type=int, default=100)
    args = p.parse_args()
    cfg = load_config()
    rng = np.random.default_rng(0)
    frame = lambda: {"scene": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),             # noqa: E731
                     "wrist": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
                     "state": rng.standard_normal(8).astype(np.float32)}
    hist = [frame(), frame()]
    instr = "put the bowl on the plate"
    out = {"gpu": torch.cuda.get_device_name(0), "repeats": args.repeats, "results": []}
    for head in ["regression", "diffusion", "flow"]:
        ckpt = PROJECT_ROOT / "outputs" / f"{head}_libero_goal" / "best.pt"
        for s in ([None] if head == "regression" else args.steps):
            pol = LearnedPolicy(ckpt, cfg["data"]["cache_dir"], inference_steps=s)
            mean, std = bench(pol, hist, instr, args.repeats)
            out["results"].append({"head": head, "steps": s, "ms_mean": mean, "ms_std": std})
            print(f"[speed] {head:10s} steps {str(s or 1):>3s}: {mean:6.1f} ± {std:4.1f} ms per chunk "
                  f"({8 / 20 * 1000 / mean:.0f}x faster than real time for 8 actions at 20 Hz)", flush=True)
            del pol
            torch.cuda.empty_cache()
    path = PROJECT_ROOT / "outputs" / "eval" / "speed.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
