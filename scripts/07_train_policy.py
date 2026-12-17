"""Train a policy (diffusion by default) on the cached features, with EMA weights, and evaluate it offline.

    python scripts/07_train_policy.py --overfit 5          # Step 9 sanity check: memorise 5 demos (~5 min)
    python scripts/07_train_policy.py                      # Step 10: diffusion policy on LIBERO-Goal
    python scripts/07_train_policy.py --policy regression  # the baseline, through the same loop
    python scripts/07_train_policy.py --epochs 2 --limit 40   # quick smoke test
    python scripts/07_train_policy.py --obs-history 1      # Step 14: only the current frame (no history)
    python scripts/07_train_policy.py --policy regression --suite all     # Phase 3: the 40 tasks of the 4 suites
    python scripts/07_train_policy.py --policy regression --suite all90   # Phase 4: the 40 tasks + LIBERO-90
    python scripts/07_train_policy.py --policy regression --suite all90 --lang-tokens --lang-aug \
        --out outputs/regression_lang_all90        # Phase 5: word-level instruction + rewordings/typos (lang_bank.npz)
    python scripts/07_train_policy.py --policy regression --suite all90 --lang-tokens --lang-aug --skills \
        --out outputs/regression_skills_all90      # Step 30: + the demos cut into "pick up X" / "place it <where>"

The action head is chosen with --policy (see ita/training.py: the "action-head switch").

Training loop, per step:   loss = policy.loss(model, batch) -> AdamW step -> EMA update
Every --eval-every epochs, on the EMA weights:
    val loss       the training objective on held-out episodes (fixed random seed, so comparable over time)
    val L1 etc.    sample a full action chunk (DDIM, 10 steps) and compare it with the expert's
                   (same metrics as the baseline, ita/eval/offline.py)
best.pt = EMA weights with the lowest val L1;  last.pt = EMA weights at the end.
Training stops early when val L1 has not improved for --patience epochs.

--overfit N: train AND evaluate on the same N demos (one per task, clean images, no dropout). A correct
model + loss + sampler must drive the error close to zero. If it cannot memorise 5 demos, something is
broken, and it is much cheaper to find out here than after an hour of training. It also writes
overfit_replay.png: the actions the model produces along one demo next to the demo's own actions.

Writes to --out (default outputs/<policy>_<suite>, or outputs/overfit_<policy>):
    split.json, history.json, best.pt, last.pt, results.json, train.log is up to you (| tee)
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from ita.data.dataset import ChunkDataset, split_episodes
from ita.data.embed import dataset_root, libero90_cached, load_lowdim, select_episodes
from ita.eval.offline import evaluate, hold_previous_predictor, mean_action_predictor
from ita.training import EMA, POLICY_NAMES, build_policy, save_checkpoint, warmup_cosine
from ita.utils import PROJECT_ROOT, get_device, load_config, set_seed


@torch.no_grad()
def val_loss(policy, model, ds, batch_size, device, seed=0):
    """Mean training objective on `ds` with fixed random draws (noise and step k) -> comparable across epochs."""
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        tot, n = 0.0, 0
        for b in ds.iter_batches(batch_size, shuffle=False, device=device):
            tot += policy.loss(model, b).item() * len(b["task_index"]); n += len(b["task_index"])
    return tot / n


def sampled_metrics(policy, model, ds, device, seed=0):
    """Offline metrics of sampled chunks (fixed starting noise -> deterministic)."""
    g = torch.Generator(device=device).manual_seed(seed)
    return evaluate(lambda b: policy.predict(model, b["obs"], generator=g), ds, device=device)


@torch.no_grad()
def replay_plot(policy, model, ds, device, path, execute=8):
    """Open-loop replay along the first demo of `ds`: every `execute` frames, sample a chunk from the demo's
    own observation and keep its first `execute` actions. Plot them against the demo (raw units)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = ds.episode_ids[0]
    idx = torch.nonzero(ds.ep_of == ep).squeeze(1)
    T = len(idx)
    g = torch.Generator(device=device).manual_seed(0)
    pred = []
    for t in range(0, T, execute):
        b = {k: (v.to(device) if not isinstance(v, dict) else {kk: vv.to(device) for kk, vv in v.items()})
             for k, v in ds.batch(idx[t:t + 1]).items()}
        pred.append(policy.predict(model, b["obs"], generator=g)[0, :execute].cpu())
    pred = ds.action_norm.unnormalize(torch.cat(pred)[:T]).numpy()
    demo = ds.raw_action[idx].cpu().numpy()
    names = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
    fig, axes = plt.subplots(7, 1, figsize=(9, 12), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(demo[:, i], color="black", lw=2, label="demo (expert)")
        ax.plot(pred[:, i], color="tab:orange", lw=1.2, label="model")
        ax.set_ylabel(names[i])
        for s in range(0, T, execute):
            ax.axvline(s, color="0.9", lw=0.5, zorder=0)
    axes[0].legend(loc="upper right")
    axes[0].set_title(f"Episode {ep}: actions sampled by the {policy.name} policy vs the demo "
                      f"(new chunk every {execute} frames)")
    axes[-1].set_xlabel("frame")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="diffusion", choices=POLICY_NAMES)
    p.add_argument("--suite", default="libero_goal")
    p.add_argument("--epochs", type=int, default=None, help="default: train.epochs in the config (300)")
    p.add_argument("--batch-size", type=int, default=None, help="default: train.batch_size (256)")
    p.add_argument("--lr", type=float, default=None, help="default: train.lr (1e-4)")
    p.add_argument("--weight-decay", type=float, default=None, help="default: train.weight_decay")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=5, help="epochs between validations")
    p.add_argument("--patience", type=int, default=50, help="stop after this many epochs without a better "
                                                             "val L1 (0 = never stop early)")
    p.add_argument("--save-every", type=int, default=0, help="also keep the EMA weights every N epochs "
                                                               "(ep050.pt, ...), to test them in the simulator")
    p.add_argument("--overfit", type=int, default=0, metavar="N", help="memorise N demos (sanity check)")
    p.add_argument("--limit", type=int, default=None, help="use only the first N episodes (testing)")
    p.add_argument("--obs-history", type=int, default=None, help="past frames given to the model "
                   "(default: data.obs_history = 2). Step 14 ablation: --obs-history 1")
    p.add_argument("--lang-tokens", action="store_true", help="Phase 5: give the instruction word by word "
                   "(CLIP word-piece states from <cache>/lang_bank.npz, scripts/15_build_lang_bank.py)")
    p.add_argument("--lang-aug", action="store_true", help="Phase 5: train on the bank's rewordings and typos")
    p.add_argument("--p-orig", type=float, default=0.3, help="with --lang-aug: share of samples that keep the "
                   "original sentence")
    p.add_argument("--init-from", default=None, help="Step 27: start from this checkpoint's weights (fine-tuning) "
                   "instead of random weights; the same flags (--lang-tokens) as that model are needed")
    p.add_argument("--oversample-long", type=int, default=1, help="Step 27: frames of the LIBERO-Long (libero_10) "
                   "demos appear N times per epoch")
    p.add_argument("--skills", action="store_true", help="Step 30: also train on the skill pieces "
                   "(<cache>/skills.json, scripts/20_skill_segments.py) with their skill sentences "
                   "(<cache>/lang_bank_skills.npz, scripts/15_build_lang_bank.py --skills). Best checkpoint = lowest "
                   "mean of the full-sentence and the skill val L1")
    p.add_argument("--skill-share", type=float, default=None, help="Step 33: with --skills, skill pieces are only "
                   "this share of each epoch (a new random part every epoch; default: all pieces, ~0.41)")
    p.add_argument("--gen", action="store_true", help="Step 34: also train on the generated (scripted) demos of new "
                   "object -> place combinations (<cache>/generated.json, scripts/22_generate_demos.py), with their "
                   "sentences in lang_bank_gen.npz. They only go to TRAINING: validation stays the human demos")
    p.add_argument("--gen-manifest", type=Path, help="Optional per-run generated demo labels (V10)")
    p.add_argument("--placement-labels", type=Path, help="V11 placement text by episode/start, alongside bank.npz")
    p.add_argument("--oversample-human", type=int, default=1, help="Step 35i: ALL human demos (episode id < 20000) "
                   "appear N times per epoch, so that many generated demos do not outweigh the trained tasks")
    p.add_argument("--oversample-weak", type=int, default=1, help="Step 35h: the human demos of the tasks listed in "
                   "--weak-file (one sentence per line, the final model's weak tasks) appear N times per epoch")
    p.add_argument("--weak-file", default=None)
    p.add_argument("--oversample-contrast", type=int, default=1, help="Step 35d: frames of the contrast-pair demos "
                   "(episodes >= 26000, scripts/26_contrast_pairs.py) appear N times per epoch (on top of --oversample-gen)")
    p.add_argument("--oversample-gen", type=int, default=1, help="Step 34: frames of the generated demos appear N "
                   "times per epoch (they are few next to the human demos)")
    p.add_argument("--d-model", type=int, default=None, help="Step 34: model width (default 256 in the config)")
    p.add_argument("--layers", type=int, default=None, help="Step 34: encoder AND decoder layers (default 4 + 4)")
    p.add_argument("--amp", action="store_true", help="Step 34: bf16 mixed precision for the forward pass (faster on "
                   "the server's GPU; weights, optimizer and EMA stay fp32)")
    p.add_argument("--data-on-gpu", action="store_true", help="keep the whole feature cache on the GPU and build the "
                   "batches there (lab server, 96 GB GPU: the CPU was the bottleneck). Same samples, same results")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.placement_labels and not (args.skills and args.gen and args.lang_tokens):
        p.error("--placement-labels requires --skills --gen --lang-tokens")

    cfg = load_config()
    tc, d = cfg["train"], cfg["data"]
    if args.d_model:                                         # Step 34: a bigger model (stored in the checkpoint's cfg)
        cfg["model"]["d_model"], cfg["model"]["d_ff"] = args.d_model, 4 * args.d_model
    if args.layers:
        cfg["model"]["n_enc_layers"] = cfg["model"]["n_dec_layers"] = args.layers
    if args.obs_history:
        d["obs_history"] = args.obs_history                  # stored in the checkpoint's cfg -> used by the evaluator
    tag = "" if d["obs_history"] == 2 else f"_hist{d['obs_history']}"
    set_seed(cfg["seed"])
    device = get_device()
    torch.backends.cuda.matmul.allow_tf32 = True             # faster matmuls on RTX 30xx, accuracy is fine
    torch.backends.cudnn.allow_tf32 = True

    lowdim = load_lowdim(dataset_root(d["repo_id"]))
    if args.suite in ("all90", "libero_90"):    # Phase 4: + LIBERO-90 (cached only, scripts/13_cache_libero90.py)
        l90 = libero90_cached(d["cache_dir"])
        episodes = (select_episodes(lowdim, "all") if args.suite == "all90" else []) + sorted(l90)
        episodes = episodes[: args.limit]
        task_of = {e: (l90[e] if e in l90 else lowdim[e]["task_index"]) for e in episodes}
    else:
        episodes = select_episodes(lowdim, args.suite)[: args.limit]
        task_of = {e: lowdim[e]["task_index"] for e in episodes}
    if args.overfit:
        first = {}
        for e in episodes:
            first.setdefault(task_of[e], e)                     # first demo of each task
        train_ids = val_ids = sorted(first.values())[: args.overfit]
        cfg["model"]["dropout"] = 0.0
        epochs = args.epochs or 400
        bs = args.batch_size or 64
        wd = 0.0 if args.weight_decay is None else args.weight_decay
        lr = args.lr or 3e-4
        patience = 0
        default_out = PROJECT_ROOT / "outputs" / f"overfit_{args.policy}"
    else:
        train_ids, val_ids = split_episodes(episodes, task_of, d["val_fraction"], cfg["seed"])
        if args.gen:                                         # Step 34: generated demos, training only
            manifest = args.gen_manifest or Path(os.path.expanduser(d["cache_dir"])) / "generated.json"
            gen = json.loads(manifest.read_text())["episodes"]
            train_ids = train_ids + [g["episode"] for g in gen]
            d["generated"] = {"episodes": len(gen), "sentences": len({g["text"] for g in gen})}
            print(f"[gen] + {len(gen)} generated demos ({d['generated']['sentences']} new sentences), training only",
                  flush=True)
        epochs = args.epochs or tc["epochs"]
        bs = args.batch_size or tc["batch_size"]
        wd = tc["weight_decay"] if args.weight_decay is None else args.weight_decay
        lr = args.lr or tc["lr"]
        patience = args.patience
        default_out = PROJECT_ROOT / "outputs" / f"{args.policy}{tag}_{args.suite}"
    out = Path(args.out or default_out); out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps({"suite": args.suite, "train": train_ids, "val": val_ids}))

    bank = None
    segments, skill_rows = None, None
    if args.lang_tokens or args.lang_aug:                    # Phase 5: instruction variants from the bank
        from ita.data.language import load_bank
        bank_file = ("lang_bank_gen.npz" if args.gen else
                     "lang_bank_skills.npz" if args.skills else "lang_bank.npz")
        if args.placement_labels:
            bank_file = str(args.placement_labels.resolve().with_name("bank.npz"))
        bank = load_bank(d["cache_dir"], bank_file)
        cfg["model"]["lang_tokens"] = bool(args.lang_tokens)  # stored in the checkpoint's cfg -> used by the evaluator
        cfg["model"]["lang_max_len"] = bank["max_len"]
        d["lang_aug"] = {"p_orig": args.p_orig if args.lang_aug else 1.0, "variants": int(bank["pooled"].shape[1])}
        print(f"[lang] bank: {bank['pooled'].shape[0]} instructions x {bank['pooled'].shape[1]} variants, "
              f"{bank['max_len']} word pieces | word tokens: {args.lang_tokens} | "
              f"original sentence in {d['lang_aug']['p_orig']:.0%} of training samples", flush=True)
    if args.skills:                                          # Step 30: skill pieces with their own sentences
        from ita.data.skills import load_segments
        assert bank is not None, "--skills needs --lang-tokens (the skill sentences live in the bank)"
        segments = load_segments(d["cache_dir"])
        if args.gen:                                         # generated demos: pick = [0, lift), place = [lift, end)
            from ita.data.skills import plan
            for g in gen:
                pick, place = plan(g["text"])
                segments += [{"episode": g["episode"], "kind": "pick", "text": pick, "start": 0, "end": g["t_lift"]},
                             {"episode": g["episode"], "kind": "place", "text": place, "start": g["t_lift"],
                              "end": g["T"]}]
        if args.placement_labels:
            labels = json.loads(args.placement_labels.read_text())
            named_frames = generic_frames = 0
            training = set(train_ids)
            for seg in segments:
                if seg["kind"] != "place":
                    continue
                seg["text"] = labels.pop(f"{seg['episode']}/{seg['start']}")
                if seg["episode"] in training:
                    length = seg["end"] - seg["start"]
                    if seg["text"].startswith("place it "):
                        generic_frames += length
                    else:
                        named_frames += length
            assert not labels and named_frames
            d["placement_labels"] = args.placement_labels.stem
            print(f"[placement] training frames: {named_frames} named, {generic_frames} generic", flush=True)
        row_of = {str(t): r for r, t in enumerate(bank["text"][:, 0])}        # original sentence -> bank row
        skill_rows = {t: row_of[t] for t in {s["text"] for s in segments} if t in row_of}
        missing = {s["text"] for s in segments} - set(skill_rows)
        assert not missing, f"skill sentences not in the bank: {sorted(missing)[:5]}"
        d["skills"] = {"segments": len(segments), "sentences": len(skill_rows), "bank": Path(bank_file).name}
        print(f"[skills] {len(segments)} skill pieces, {len(skill_rows)} skill sentences (bank rows "
              f"{min(skill_rows.values())}..{max(skill_rows.values())})", flush=True)
    p_orig = d["lang_aug"]["p_orig"] if bank is not None else 1.0
    # In overfit mode the model must see exactly what it is tested on: clean images (train=False).
    train_ds = ChunkDataset(d["cache_dir"], train_ids, d["obs_history"], d["action_horizon"], train=not args.overfit,
                            lang_bank=bank, p_orig=p_orig, skills=segments, skill_rows=skill_rows)
    val_ds = ChunkDataset(d["cache_dir"], val_ids, d["obs_history"], d["action_horizon"], train=False,
                          lang_bank=bank)                    # full sentences only: comparable with Phase 5
    val_skill_ds = None
    if args.skills:                                          # held-out demos, skill pieces only
        val_skill_ds = ChunkDataset(d["cache_dir"], val_ids, d["obs_history"], d["action_horizon"], train=False,
                                    lang_bank=bank, skills=segments, skill_rows=skill_rows, full=False)
    if args.skill_share is not None:
        assert args.skills, "--skill-share needs --skills"
        train_ds.set_skill_share(args.skill_share)
        print(f"[data] skill share {args.skill_share}: {train_ds.n_skill_epoch} of {train_ds.n_skill} skill samples per "
              f"epoch (new random part each epoch)", flush=True)
    long_eps = set(select_episodes(lowdim, "libero_10"))
    val_long_ds = None
    if args.oversample_long > 1:
        train_ds.oversample(long_eps, args.oversample_long)
        print(f"[data] LIBERO-Long frames x{args.oversample_long}: epoch = {train_ds.epoch_len()} samples "
              f"(instead of {len(train_ds)})", flush=True)
    if args.gen and args.oversample_gen > 1:
        train_ds.oversample({g["episode"] for g in gen}, args.oversample_gen)
        print(f"[data] generated frames x{args.oversample_gen}: epoch = {train_ds.epoch_len()} samples", flush=True)
    if args.oversample_human > 1:
        train_ds.oversample({e for e in train_ids if int(e) < 20000}, args.oversample_human)
        print(f"[data] human frames x{args.oversample_human}: epoch = {train_ds.epoch_len()} samples", flush=True)
    if args.oversample_weak > 1 and args.weak_file:
        import numpy as np
        zb = np.load(Path(os.path.expanduser(d["cache_dir"])) / ("lang_bank_gen.npz" if args.gen else "lang_bank.npz"),
                     allow_pickle=True)
        row_of = {str(t).strip().lower(): r for r, t in enumerate(zb["text"][:, 0])}
        weak = [l.strip().lower() for l in open(args.weak_file) if l.strip()]
        missing = [t for t in weak if t not in row_of]
        assert not missing, f"weak tasks not in the bank: {missing}"
        rows = {row_of[t] for t in weak}
        weak_eps = {e for e in train_ids if e in task_of and task_of[e] in rows}
        train_ds.oversample(weak_eps, args.oversample_weak)
        d["weak"] = {"tasks": len(weak), "episodes": len(weak_eps), "factor": args.oversample_weak}
        print(f"[data] weak tasks x{args.oversample_weak}: {len(weak)} sentences, {len(weak_eps)} human episodes; "
              f"epoch = {train_ds.epoch_len()} samples", flush=True)
    if args.gen and args.oversample_contrast > 1:
        train_ds.oversample({g["episode"] for g in gen if g["episode"] >= 26000}, args.oversample_contrast)
        print(f"[data] contrast-pair frames x{args.oversample_contrast}: epoch = {train_ds.epoch_len()} samples", flush=True)
    val_long_ids = [e for e in val_ids if e in long_eps]
    if (args.init_from or args.oversample_long > 1) and val_long_ids:   # watch Long separately (held-out demos)
        val_long_ds = ChunkDataset(d["cache_dir"], val_long_ids, d["obs_history"], d["action_horizon"],
                                   train=False, lang_bank=bank)
    if args.data_on_gpu:
        for ds_ in (train_ds, val_ds, val_skill_ds, val_long_ds):
            if ds_ is not None:
                ds_.to(device)
        print(f"[data] whole cache on {device}: {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    print(f"[data] {args.suite}{' OVERFIT' if args.overfit else ''}: {len(train_ids)} train episodes "
          f"({len(train_ds)} samples{f', of which {train_ds.n_skill} skill samples' if args.skills else ''}), "
          f"{len(val_ids)} val episodes ({len(val_ds)} samples"
          f"{f' + {len(val_skill_ds)} skill samples' if val_skill_ds is not None else ''})", flush=True)

    policy = build_policy(args.policy, cfg)
    model = policy.model.to(device)
    if args.init_from:
        init = torch.load(args.init_from, map_location=device, weights_only=False)
        assert bool(init["cfg"]["model"].get("lang_tokens", False)) == bool(cfg["model"].get("lang_tokens", False)), \
            "--init-from: use the same --lang-tokens setting as the starting model"
        model.load_state_dict(init["model"])
        print(f"[init] fine-tuning from {args.init_from} (epoch {init.get('epoch')}, val L1 {init.get('val_l1')})",
              flush=True)
    n_params = sum(q.numel() for q in model.parameters())
    print(f"[model] {args.policy}: {n_params / 1e6:.2f} M parameters ({'fine-tuned' if args.init_from else 'trained from scratch'}) | "
          f"epochs {epochs}, batch {bs}, lr {lr}, wd {wd}, EMA {tc['ema_decay']}", flush=True)
    ema = EMA(model, tc["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total = epochs * math.ceil(train_ds.epoch_len() / bs)
    sched = warmup_cosine(opt, min(args.warmup_steps, total // 10 + 1), total)

    def ckpt(path, **info):
        save_checkpoint(path, policy, ema.model, cfg, train_ds.state_norm, train_ds.action_norm,
                        n_params=n_params, **info)

    gen = torch.Generator().manual_seed(cfg["seed"])
    history, best, best_epoch, t0 = [], float("inf"), 0, time.time()
    if args.init_from:   # epoch 0 = the starting model: the reference for "did fine-tuning make it worse?"
        m0 = sampled_metrics(policy, ema.model, val_ds, device)
        row0 = {"epoch": 0, "val_l1": m0["l1_norm"], "val_grip_acc": m0["grip_acc"], "time_min": 0.0}
        if val_long_ds is not None:
            row0["val_l1_long"] = sampled_metrics(policy, ema.model, val_long_ds, device)["l1_norm"]
        history.append(row0)
        print(f"[epoch    0] starting model | val L1 {m0['l1_norm']:.4f} | grip acc {m0['grip_acc']:.3f}"
              + (f" | Long val L1 {row0['val_l1_long']:.4f}" if "val_l1_long" in row0 else ""), flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in train_ds.iter_batches(bs, shuffle=True, generator=gen, device=device):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                loss = policy.loss(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); ema.update(model)
            tot += loss.item(); n += 1
        if args.save_every and epoch % args.save_every == 0:
            ckpt(out / f"ep{epoch:03d}.pt", epoch=epoch)
        if epoch % args.eval_every and epoch != epochs:
            continue
        m = sampled_metrics(policy, ema.model, val_ds, device)
        row = {"epoch": epoch, "step": ema.step, "train_loss": tot / n,
               "val_loss": val_loss(policy, ema.model, val_ds, 1024, device),
               "val_l1": m["l1_norm"], "val_l1_exec": m["l1_exec"], "val_grip_acc": m["grip_acc"],
               "lr": sched.get_last_lr()[0], "time_min": (time.time() - t0) / 60}
        if val_long_ds is not None:
            row["val_l1_long"] = sampled_metrics(policy, ema.model, val_long_ds, device)["l1_norm"]
        score = m["l1_norm"]
        if val_skill_ds is not None:                         # both must stay good: whole tasks AND skills
            ms = sampled_metrics(policy, ema.model, val_skill_ds, device)
            row["val_l1_skill"], row["val_grip_acc_skill"] = ms["l1_norm"], ms["grip_acc"]
            score = row["val_score"] = (m["l1_norm"] + ms["l1_norm"]) / 2
        history.append(row)
        improved = score < best
        if improved:
            best, best_epoch = score, epoch
            ckpt(out / "best.pt", epoch=epoch, val_l1=m["l1_norm"], val_score=score)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        print(f"[epoch {epoch:4d}] train loss {row['train_loss']:.4f} | val loss {row['val_loss']:.4f} "
              f"| val L1 {row['val_l1']:.4f} | grip acc {row['val_grip_acc']:.3f}"
              + (f" | Long val L1 {row['val_l1_long']:.4f}" if "val_l1_long" in row else "")
              + (f" | skill val L1 {row['val_l1_skill']:.4f} (grip {row['val_grip_acc_skill']:.3f}) "
                 f"| score {score:.4f}" if "val_l1_skill" in row else "")
              + f" | {row['time_min']:.1f} min"
              + ("  *best" if improved else ""), flush=True)
        if patience and epoch - best_epoch >= patience:
            print(f"[stop] no better val {'score' if val_skill_ds is not None else 'L1'} for {patience} epochs",
                  flush=True)
            break
    ckpt(out / "last.pt", epoch=epoch)

    best_ckpt = torch.load(out / "best.pt", map_location=device, weights_only=False)
    ema.model.load_state_dict(best_ckpt["model"])
    results = {
        "policy": args.policy, "suite": args.suite, "overfit": args.overfit,
        "init_from": args.init_from, "oversample_long": args.oversample_long, "skill_share": args.skill_share, "lr": lr,
        "gen": d.get("generated"), "oversample_gen": args.oversample_gen,
        "oversample_contrast": args.oversample_contrast, "weak": d.get("weak"), "oversample_human": args.oversample_human,
        "n_train_episodes": len(train_ids), "n_val_episodes": len(val_ids), "n_params": n_params,
        "best_epoch": best_epoch, "epochs_run": epoch, "train_minutes": (time.time() - t0) / 60,
        "models": {
            "mean action (no training)": evaluate(mean_action_predictor(train_ds, device), val_ds, device=device),
            "hold previous action (given a_{t-1})": evaluate(hold_previous_predictor(), val_ds, device=device),
            f"{args.policy} policy (ours, EMA)": sampled_metrics(policy, ema.model, val_ds, device),
        },
    }
    if val_skill_ds is not None:
        results["skills"] = d["skills"]
        results["models"][f"{args.policy} policy, skill pieces"] = sampled_metrics(policy, ema.model, val_skill_ds,
                                                                                    device)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    for name, r in results["models"].items():
        print(f"[result] {name:40s} val L1 {r['l1_norm']:.4f} | exec L1 {r['l1_exec']:.4f} "
              f"| pos {r['l1_pos']:.4f} | rot {r['l1_rot']:.4f} | grip acc {r['grip_acc']:.3f}", flush=True)

    if args.overfit:
        replay_plot(policy, ema.model, val_ds, device, out / "overfit_replay.png", cfg["eval"]["execute_steps"])
        r = results["models"][f"{args.policy} policy (ours, EMA)"]
        ok = r["l1_norm"] < 0.05 and r["grip_acc"] > 0.97
        print(f"[overfit] memorised {len(train_ids)} demos: L1 {r['l1_norm']:.4f} (need < 0.05), "
              f"grip acc {r['grip_acc']:.3f} (need > 0.97) -> {'PASS' if ok else 'FAIL'}", flush=True)
        print(f"[overfit] plot: {out / 'overfit_replay.png'}", flush=True)


if __name__ == "__main__":
    main()
