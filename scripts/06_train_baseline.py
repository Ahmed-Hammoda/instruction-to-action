"""Train the regression baseline (Transformer encoder-decoder, L1 loss) on the cached features and
evaluate it offline on held-out episodes, next to two references that need no training.

Writes to --out (default outputs/baseline/):
    split.json     train / val episode ids (episode-level split, stratified per task)
    history.json   per-epoch train loss, val L1, val gripper accuracy, learning rate, time
    best.pt        weights with the lowest val L1, plus the config and normalisation statistics
    results.json   offline metrics of the baseline and of the references (see ita/eval/offline.py)

Run:  python scripts/06_train_baseline.py                      # LIBERO-Goal, 10 tasks, 428 episodes
      python scripts/06_train_baseline.py --epochs 2 --limit 40  # quick smoke test
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ita.data.dataset import ChunkDataset, split_episodes
from ita.data.embed import dataset_root, load_lowdim, select_episodes
from ita.eval.offline import evaluate, hold_previous_predictor, mean_action_predictor
from ita.models.baseline import RegressionPolicy
from ita.utils import PROJECT_ROOT, get_device, load_config, set_seed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--limit", type=int, default=None, help="use only the first N episodes (testing)")
    p.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "baseline"))
    args = p.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = cfg["data"]

    lowdim = load_lowdim(dataset_root(d["repo_id"]))
    episodes = select_episodes(lowdim, args.suite)[: args.limit]
    train_ids, val_ids = split_episodes(episodes, {e: lowdim[e]["task_index"] for e in episodes},
                                        d["val_fraction"], cfg["seed"])
    (out / "split.json").write_text(json.dumps({"suite": args.suite, "train": train_ids, "val": val_ids}))
    train_ds = ChunkDataset(d["cache_dir"], train_ids, d["obs_history"], d["action_horizon"], train=True)
    val_ds = ChunkDataset(d["cache_dir"], val_ids, d["obs_history"], d["action_horizon"], train=False)
    print(f"[data] {args.suite}: {len(train_ids)} train episodes ({len(train_ds)} samples), "
          f"{len(val_ids)} val episodes ({len(val_ds)} samples)", flush=True)

    model = RegressionPolicy(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] RegressionPolicy: {n_params / 1e6:.2f} M parameters (all trained from scratch)", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup_steps)
                                              * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    gen = torch.Generator().manual_seed(cfg["seed"])
    history, best, t0 = [], float("inf"), time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in train_ds.iter_batches(args.batch_size, shuffle=True, generator=gen, device=device):
            loss = model.compute_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item(); n += 1
        model.eval()
        m = evaluate(lambda b: model.predict_action_chunk(b["obs"]), val_ds, device=device)
        row = {"epoch": epoch, "train_l1": tot / n, "val_l1": m["l1_norm"], "val_l1_exec": m["l1_exec"],
               "val_grip_acc": m["grip_acc"], "lr": sched.get_last_lr()[0], "time_min": (time.time() - t0) / 60}
        history.append(row)
        if m["l1_norm"] < best:
            best = m["l1_norm"]
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch,
                        "state_norm": train_ds.state_norm.state_dict(),
                        "action_norm": train_ds.action_norm.state_dict()}, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1))
        print(f"[epoch {epoch:3d}] train L1 {row['train_l1']:.4f} | val L1 {row['val_l1']:.4f} "
              f"| val grip acc {row['val_grip_acc']:.3f} | {row['time_min']:.1f} min"
              + ("  *best" if m["l1_norm"] == best else ""), flush=True)

    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"]); model.eval()
    results = {
        "suite": args.suite, "n_train_episodes": len(train_ids), "n_val_episodes": len(val_ids),
        "n_params": n_params, "best_epoch": ckpt["epoch"], "epochs": args.epochs,
        "train_minutes": (time.time() - t0) / 60,
        "models": {
            "mean action (no training)": evaluate(mean_action_predictor(train_ds, device), val_ds, device=device),
            "hold previous action (given a_{t-1})": evaluate(hold_previous_predictor(), val_ds, device=device),
            "Transformer regression baseline (ours)": evaluate(lambda b: model.predict_action_chunk(b["obs"]),
                                                               val_ds, device=device),
        },
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    for name, r in results["models"].items():
        print(f"[result] {name:40s} val L1 {r['l1_norm']:.4f} | exec L1 {r['l1_exec']:.4f} "
              f"| pos {r['l1_pos']:.4f} | rot {r['l1_rot']:.4f} | grip acc {r['grip_acc']:.3f}")


if __name__ == "__main__":
    main()
