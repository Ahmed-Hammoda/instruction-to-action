"""Step 35b: weight averaging (WiSE-FT, Wortsman et al. 2022) - ONE model between Phase 5 and a fine-tuned model.

    weights = (1 - alpha) * Phase 5  +  alpha * fine-tuned

Both models must come from the same start (the fine-tuned one was initialised from Phase 5) and use the same
normalisation (checked). alpha = 0 is Phase 5 (old tasks 87 %, new combinations ~0 %), alpha = 1 the fine-tuned model
(more new combinations, old tasks lower); a value in between often keeps most of both. No training: only a new file.

    python scripts/27_average_weights.py --ft outputs/regression_gen_v4a/ep004.pt --alpha 0.5 \
        --out outputs/regression_avg_v4a_a50/best.pt
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="outputs/regression_lang_all90/best.pt", help="Phase 5 (read only)")
    ap.add_argument("--ft", required=True, help="fine-tuned checkpoint (initialised from --base)")
    ap.add_argument("--alpha", type=float, required=True, help="weight of the fine-tuned model, 0..1")
    ap.add_argument("--ft2", default=None, help="optional second fine-tuned model (a 'soup' of three)")
    ap.add_argument("--alpha2", type=float, default=0.0, help="weight of --ft2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a = torch.load(args.base, map_location="cpu", weights_only=False)
    b = torch.load(args.ft, map_location="cpu", weights_only=False)
    assert set(a["model"]) == set(b["model"]), "different layers"
    for k in ("state_norm", "action_norm"):
        assert a[k] == b[k], f"different {k}: cannot average"
    c = None
    if args.ft2:
        c = torch.load(args.ft2, map_location="cpu", weights_only=False)
        assert set(c["model"]) == set(b["model"]) and all(c[k] == b[k] for k in ("state_norm", "action_norm"))
    w0, w2 = 1 - args.alpha - args.alpha2, args.alpha2
    assert w0 >= 0, "alpha + alpha2 must be <= 1"
    out = dict(b)
    out["model"] = {k: (w0 * a["model"][k].float() + args.alpha * b["model"][k].float()
                        + (w2 * c["model"][k].float() if c is not None else 0)).to(b["model"][k].dtype)
                    if b["model"][k].is_floating_point() else b["model"][k] for k in b["model"]}
    out["averaged"] = {"base": args.base, "ft": args.ft, "alpha": args.alpha, "ft2": args.ft2, "alpha2": args.alpha2}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    assert Path(args.out).resolve() != Path(args.base).resolve(), "never overwrite Phase 5"
    torch.save(out, args.out)
    print(f"[avg] {args.out} = {w0:.2f} x {args.base} + {args.alpha:.2f} x {args.ft}"
          + (f" + {w2:.2f} x {args.ft2}" if args.ft2 else ""))
