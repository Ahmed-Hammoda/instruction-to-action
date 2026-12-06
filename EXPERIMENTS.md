# Experiment log — From Instruction to Action

Every experiment we ran, with its setup, exact command, result, and output files, kept so the final report can
be written from this file alone. Negative and inconclusive results are included. Numbers are copied from the
`results.json` files listed in each entry.

> Last updated: 6 Dec 2026 (Phase 2 complete: Steps 13–16)

---

## Summary of findings (Phases 1–2, LIBERO-Goal, 10 instructions)

| # | Finding | Evidence |
|---|---|---|
| 1 | All three learned heads beat the "if-else" replay baseline (80.4 %); **regression is best** (96.2 %), then flow (87.2 %) and diffusion (84.6 %) | §2 |
| 2 | Flow vs diffusion at 10 steps: no clear difference (85.5 % vs 85.5 % on the same 200 episodes) | §2, §3 |
| 3 | Diffusion's gap to regression is not caused by sampler steps, randomness or training length; its validation loss is misleading for model selection | §3 |
| 4 | **Flow keeps its success with 3–5 sampling steps (87.0 / 88.5 %); diffusion drops (78.0 / 82.5 %)** → flow at 3 steps is ~2× faster than diffusion at 10 for the same success | §4a, §4c |
| 5 | A second history frame has no measurable effect (85.4 % with 1 frame vs 84.6 % with 2) | §4b |
| 6 | The policy follows the instruction, not the scene: swapping the command keeps the success rate, the old task is never done instead; with an empty instruction the right task is almost never done | §5 |
| 7 | No mid-episode re-planning (8–9 % for every head): the demonstrations never contain a change of plan | §5 |
| 8 | Held-out rewordings: 66–76 % vs 83–99 % with the original sentence; rewordings that CLIP maps closer to another task fail completely | §5 |

---

## 0. Common setup (unless an entry says otherwise)

| Item | Value |
|---|---|
| Data | `lerobot/libero`, **LIBERO-Goal** subset: 10 tasks, 428 human demos → 384 train / 44 val (split by whole demo, seed 42); 52,042 frames |
| Inputs | 2 cameras (scene, wrist) → frozen **DINOv2-small** CLS (384-d); instruction → frozen **CLIP ViT-B/32** text (512-d); 8-d robot state |
| Observation history | T_o = 2 frames |
| Output | chunk of 16 actions (7-d: Δposition, Δrotation, gripper); execute 8, then re-plan |
| Network (from scratch) | Transformer encoder–decoder, d_model 256, 8 heads, 4 + 4 layers, d_ff 1024, dropout 0.1; 8.24 M parameters (7.71 M for regression) |
| Augmentation | 4 cached views per frame (1 clean + 3 random crop + colour jitter), the same view for a whole sample |
| Training | AdamW, lr 1e-4, weight decay 1e-6, batch 256, 500 warm-up steps + cosine decay, 300 epochs, EMA (decay ≤ 0.999), TF32 |
| Model selection | `best.pt` = EMA weights with the lowest **sampled-action** validation L1 (evaluated every 5 epochs), early-stop patience 50 |
| Simulator test | LIBERO-Goal in MuJoCo, 10 tasks × **50 fixed start states** = 500 episodes, max 300 steps, success = LIBERO's BDDL goal check |
| Hardware | Laptop, RTX 3050 6 GB, WSL Ubuntu 22.04; 8 simulator processes in parallel |

Statistical noise: with 500 episodes at p ≈ 0.85, one standard error ≈ ±1.6 points; with 200 episodes ≈ ±2.5 points.
Differences smaller than about 2 standard errors are reported as "no clear difference".

Offline metrics (on the 44 held-out demos): **val L1** = mean |predicted − expert| of the whole normalised chunk;
exec L1 = first 8 actions only; pos/rot = position/rotation parts; grip acc = gripper open/close correct.

---

## 1. Offline baselines and models (Steps 7–10, 13)

| ID | Model | val L1 | exec L1 | pos | rot | grip acc | Best epoch / run | Train time | Output |
|---|---|---|---|---|---|---|---|---|---|
| B0 | Always predict the mean action | 0.3393 | 0.3379 | 0.3083 | 0.0519 | 58.9 % | — | — | `outputs/baseline/` |
| B1 | Repeat the previous action (given a_{t−1}) | 0.1841 | 0.1118 | 0.2390 | 0.0342 | 88.3 % | — | — | 〃 |
| E1 | Regression baseline, first version (Deliverable 2, `06_train_baseline.py`, 40 epochs) | 0.1085 | 0.1058 | 0.1218 | 0.0315 | 94.9 % | 29 / 40 | 11 min | `outputs/baseline/` |
| E2 | **Regression** (L1 loss), retrained with the common training script | **0.1075** | 0.1052 | 0.1217 | 0.0313 | **95.0 %** | 35 / 85 (early stop) | 19 min | `outputs/regression_libero_goal/` |
| E3 | **Diffusion** (ε-prediction, 100 train steps, cosine schedule, DDIM 10) | 0.1184 | 0.1150 | 0.1342 | 0.0348 | 94.8 % | 265 / 300 | 70 min | `outputs/diffusion_libero_goal/` |
| E4 | **Flow matching** (rectified flow, velocity target, Euler 10 steps) | 0.1154 | 0.1124 | 0.1305 | 0.0341 | 94.9 % | 290 / 300 | 78 min | `outputs/flow_libero_goal/` |

Commands: `python scripts/07_train_policy.py --policy regression|diffusion|flow`.

**Overfit sanity check (Step 9, 13):** train and test on the same 5 demos (one per task), clean images, no dropout,
400 epochs, lr 3e-4. Pass = val L1 < 0.05 and gripper > 97 %.

| ID | Head | val L1 | grip acc | Verdict | Output |
|---|---|---|---|---|---|
| S1 | Diffusion | 0.0221 | 99.0 % | PASS | `outputs/overfit_diffusion/` (+ `overfit_replay.png`) |
| S2 | Flow matching | 0.0124 | 99.97 % | PASS | `outputs/overfit_flow/` |

Command: `python scripts/07_train_policy.py --overfit 5 [--policy flow]`.

---

## 2. Simulator success rate — main comparison (Steps 11, 13)

10 tasks × 50 start states = 500 episodes each. Command: `python scripts/08_eval_sim.py --ckpt <ckpt>` or `--replay`.
Results: `outputs/eval/<name>_libero_goal/results.json`, example videos in `videos/`.

| Task (successes / 50) | Regression (E2) | Flow (E4) | Diffusion (E3) | If-else replay |
|---|---|---|---|---|
| 0 open the middle drawer of the cabinet | 50 | 31 | 25 | 50 |
| 1 put the bowl on the stove | 50 | 49 | 50 | 48 |
| 2 put the wine bottle on top of the cabinet | 47 | 47 | 45 | 31 |
| 3 open the top drawer and put the bowl inside | 46 | 43 | 43 | 23 |
| 4 put the bowl on top of the cabinet | 48 | 48 | 43 | 38 |
| 5 push the plate to the front of the stove | 50 | 48 | 39 | 48 |
| 6 put the cream cheese in the bowl | 44 | 33 | 39 | 36 |
| 7 turn on the stove | 50 | 50 | 50 | 49 |
| 8 put the bowl on the plate | 49 | 44 | 45 | 31 |
| 9 put the wine bottle on the rack | 47 | 43 | 44 | 48 |
| **Success rate** | **96.2 %** | **87.2 %** | **84.6 %** | **80.4 %** |
| Inference per chunk (batch 1, 4 DINOv2 images + policy) | 15.7 ± 0.7 ms | 73.3 ± 9.2 ms | 77.3 ± 5.0 ms | — |
| Evaluation time | 22.9 min | 47.9 min | 27.2 min | 21.4 min |

- **If-else replay baseline:** for each instruction, play back the actions of one recorded human demo, ignoring the
  camera. It also verifies our action conventions: the simulated arm follows the demo's recorded end-effector path
  within **1.79 cm** on average. It fails when objects start in different places (tasks 2, 3, 8: 46–62 %).
- **Flow vs diffusion:** +2.6 points on 500 episodes. On the 200-episode subset (first 20 starts per task) both
  score exactly 85.5 % → **no clear difference**.
- **Regression is best** on this data (LIBERO-Goal demos show essentially one way of doing each task, so the
  ability of generative heads to model several modes brings no benefit, and their sampling adds noise).

---

## 3. Diffusion diagnostics — why does diffusion lose to regression? (after Step 11)

Same 200 episodes for every variant (first 20 start states of each task). Script: `bash scripts/diagnose_diffusion.sh`.
Logs `outputs/diag_*.log`; results `outputs/eval/diffusion_*_libero_goal/`. Reference on these 200 episodes:
diffusion (DDIM 10) **85.5 %**, regression **97.0 %**, flow **85.5 %**.

| ID | Variant | Success | Per task (/20), tasks 0–9 |
|---|---|---|---|
| D0 | Diffusion, DDIM 10 (reference) | 85.5 % | 12 20 19 16 16 15 17 20 18 18 |
| D1 | DDIM 20 steps | 87.0 % | 11 18 20 17 19 18 15 20 17 19 |
| D2 | DDIM 50 steps | 81.0 % | 10 20 18 13 18 16 14 20 17 16 |
| D3 | Deterministic sampler (initial noise × 0) | 85.5 % | 7 20 18 15 20 17 14 20 20 20 |
| D4 | Checkpoint epoch 50 | 58.0 % | 13 15 15 7 16 9 6 20 7 8 |
| D5 | Checkpoint epoch 100 | 75.0 % | 10 16 16 15 19 11 13 20 16 14 |
| D6 | Checkpoint epoch 150 | 80.5 % | 10 19 19 17 19 15 12 20 17 13 |
| D7 | Checkpoint epoch 200 | 83.5 % | 12 19 18 18 19 12 14 20 17 18 |
| D8 | Checkpoint epoch 250 | 85.0 % | 10 19 19 14 19 16 16 19 18 20 |
| D9 | Checkpoint epoch 300 (last) | 82.5 % | 10 19 20 16 17 13 15 20 16 19 |
| — | Regression (E2), same episodes | 97.0 % | 20 20 20 18 20 20 17 20 20 19 |

Checkpoints D4–D9 come from a retraining with identical settings (`--save-every 50 --patience 0`) that reproduced
the original run's numbers exactly at every epoch.

Conclusions:
1. Number of sampling steps (10/20/50) and sampling randomness do **not** explain the gap.
2. Diffusion needs long training (58 % → 85 % from epoch 50 to 250), then plateaus at ≈ 83–85 %.
3. The diffusion **validation loss is misleading**: it is lowest around epoch 50, where the robot is worst
   (58 %). Selecting `best.pt` by sampled-action L1 was necessary.
4. The drawer task (0) is diffusion's consistent weak spot (7–13 / 20 in every variant; regression 20 / 20).

Note: the inference times printed in these diagnostic runs are not comparable (measured while a training job
shared the GPU); only the times in Section 2 are clean measurements.

---

## 4. Step 14 — Ablations

Script: `bash scripts/run_step14.sh` (started 6 Dec 2026). Logs `outputs/step14_*.log`.

### 4a. Number of sampling steps (no retraining; same 200 episodes as Section 3)

`python scripts/08_eval_sim.py --ckpt <ckpt> --episodes-per-task 20 --ddim-steps N` (for flow, N = Euler steps).

| Steps | 3 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| Diffusion (DDIM) | 78.0 % | 82.5 % | 85.5 % | 87.0 % | 81.0 % |
| Flow matching (Euler) | **87.0 %** | **88.5 %** | 85.5 % | — | — |

Per task (successes / 20, tasks 0–9):

| ID | Variant | 0 drawer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | Diffusion DDIM 3 | **4** | 19 | 15 | 13 | 20 | 13 | 15 | 20 | 19 | 18 |
| A2 | Diffusion DDIM 5 | 6 | 17 | 20 | 15 | 17 | 19 | 15 | 20 | 20 | 16 |
| D0 | Diffusion DDIM 10 | 12 | 20 | 19 | 16 | 16 | 15 | 17 | 20 | 18 | 18 |
| A3 | Flow 3 steps | 12 | 18 | 20 | 15 | 19 | 18 | 16 | 20 | 19 | 17 |
| A4 | Flow 5 steps | 15 | 20 | 18 | 17 | 20 | 17 | 15 | 20 | 19 | 16 |
| E4 | Flow 10 steps (first 20 starts of the 500-episode run) | 14 | 19 | 18 | 16 | 20 | 20 | 10 | 20 | 19 | 15 |

Conclusions:
1. **Diffusion degrades with fewer steps** (85.5 → 82.5 → 78.0 %); the drawer task collapses (12 → 6 → 4 / 20).
   More than 10 steps does not help either (20: 87.0 %, 50: 81.0 %, within noise of 10).
2. **Flow matching does not degrade at 3–5 steps** (87.0 %, 88.5 % vs 85.5 % at 10; all within noise). This matches
   the theory: rectified flow learns nearly straight paths from noise to actions, which few Euler steps follow well,
   while DDIM's curved denoising path needs more steps.
3. Practical consequence: flow with 3 steps does the same as 10 steps with ~3× fewer network calls (see the
   speed measurement in 4c).

### 4c. Inference speed vs number of steps

`python scripts/10_benchmark_speed.py` (nothing else running on the GPU; 100 timed calls after 10 warm-up calls;
full `act()` call = 4 DINOv2 images + policy + unnormalisation; RTX 3050 laptop). Output `outputs/eval/speed.json`.

| Head | 1 step | 3 steps | 5 steps | 10 steps | 20 steps | 50 steps |
|---|---|---|---|---|---|---|
| Regression | 20.1 ± 3.1 ms | – | – | – | – | – |
| Diffusion (DDIM) | – | 34.9 ± 7.5 | 43.5 ± 5.4 | 75.1 ± 9.6 | 131.1 ± 11.8 | 257.6 ± 10.8 |
| Flow (Euler) | – | 41.1 ± 4.0 | 51.8 ± 7.9 | 96.5 ± 7.7 | 148.7 ± 31.2 | 285.2 ± 29.3 |

Roughly 20 ms fixed cost (image encoding) + ~5–6 ms per network call. The robot executes 8 actions per chunk at
20 Hz = 400 ms, so every setting except 50 steps runs faster than real time. Flow and diffusion use the same network,
so their per-step costs are equal up to measurement noise (laptop GPU clocks vary; the flow numbers here are a bit
higher than its 73 ms measured during the Step 13 evaluation).
**Best trade-off: flow with 3 steps = 41 ms per chunk at 87.0 % success, vs diffusion with 10 steps = 75 ms at
85.5 % (same 200 episodes).**

### 4b. Observation history: 1 frame vs 2 frames (diffusion, retrained, 500 episodes)

`python scripts/07_train_policy.py --obs-history 1` → `outputs/diffusion_hist1_libero_goal/`, then the full simulator test.

| ID | History | val L1 | grip acc | Best epoch | Train time | Success (500 ep.) | First 20 starts (200 ep.) |
|---|---|---|---|---|---|---|---|
| E3 | 2 frames (default) | 0.1184 | 94.8 % | 265 / 300 | 70 min | 84.6 % | 85.5 % |
| A5 | 1 frame | 0.1183 | 94.8 % | 300 / 300 | 79 min | **85.4 %** | 85.0 % |

Per task (/50), tasks 0–9: 1 frame = 22 50 47 36 49 42 41 49 48 43; 2 frames = 25 50 45 43 43 39 39 50 45 44.
Output: `outputs/diffusion_hist1_libero_goal/`, `outputs/eval/diffusion_hist1_libero_goal/`.

Conclusion: **no measurable effect** of the second history frame (offline identical, +0.8 points in the simulator =
noise). LIBERO-Goal tasks can be solved from the current frame + robot state; the previous frame (0.4 s earlier,
because the policy re-plans every 8 steps) adds no useful motion information here. We keep T_o = 2 for consistency
with the other runs; T_o = 1 would halve the image-encoding cost.

---

## 5. Step 15 — Language tests

Script: `python scripts/09_language_tests.py --ckpt <ckpt>`; results `outputs/eval/language_<policy>_libero_goal/`.
All 10 LIBERO-Goal tasks share one kitchen, so the scene alone does not tell the robot what to do.

- **swap:** start positions of task A, command + success check of task B, all 90 ordered pairs × 3 starts = 270
  episodes. Also recorded: did the robot complete A (the start positions' own task) instead?
- **midswap:** same pairs; command A for the first 48 steps, then command B. Success = B (270 episodes).
- **para:** 3 held-out rewordings per task (never in the training data) × 10 starts = 300 episodes; compared with
  the original sentence on the same starts.
- **empty:** empty instruction "" × 10 starts per task = 100 episodes; which goals does the robot reach?

**Pilot run** (regression, 1 start per pair / per sentence, to test the script; 6 Dec):
swap 96.7 % (90 ep.), did A instead 0 %; midswap **7.8 %** (90 ep.), did A instead 43.3 %; rewordings 70 % (30 ep.;
levels 90 / 60 / 60 %) vs original sentence 100 % on the same starts; empty instruction: 0 % of the scene's own
task, but 6 / 10 episodes turned on the stove (task 7). Full runs below supersede these numbers.

**Pilot 2 — mid-episode swap check with videos** (regression, 90 ep., `outputs/eval/pilot_midswap_regression/`):
7.8 % success, did A instead 48.9 %. Frames from the videos confirm the switch happens and the behaviour is real,
not a bug: after the command changes, the robot is in a state never seen in the demonstrations (it already
turned on the stove / is holding the bowl / has opened the top drawer) and does not recover — it hovers or
keeps carrying the wrong object. Every demonstration starts from the robot's home pose, so the training data
contains no "change of plan" situations.

### Full runs (6 Dec 2026)

`bash scripts/run_step15.sh` (logs `outputs/step15_<head>.log`), tables generated by
`python scripts/11_language_report.py` (also saved to `outputs/eval/language_report.md`). Each head uses its
`best.pt` with 10 sampling steps. Start positions per test: swap / midswap = 3 per ordered pair (A, B),
para / empty = the first 10 starts of each task. Videos of 4 episodes per test in `.../videos/`.

| Test | regression | diffusion | flow |
|---|---|---|---|
| Normal evaluation (500 ep., Step 11/13) | 96.2 % | 84.6 % | 87.2 % |
| Swap at start: command B from task A's start (270 ep.) | 95.6 % | 85.2 % | 88.9 % |
| … robot did task A instead | 0.0 % | 0.0 % | 0.0 % |
| Swap mid-episode: A for 48 steps, then B (270 ep.) | 7.8 % | 8.9 % | 8.5 % |
| … robot did task A instead | 45.2 % | 43.7 % | 51.9 % |
| Original sentence, same 100 starts | 99.0 % | 83.0 % | 86.0 % |
| Held-out rewordings (300 ep.) | 76.3 % | 65.7 % | 65.7 % |
| Empty instruction: the scene's own task (100 ep.) | 2.0 % | 10.0 % | 4.0 % |
| … reached SOME task's goal | 35.0 % | 76.0 % | 58.0 % |
| Rewording level 1 (synonym verb, 100 ep.) | 92.0 % | 84.0 % | 84.0 % |
| Rewording level 2 (re-ordered / extra words, 100 ep.) | 73.0 % | 57.0 % | 63.0 % |
| Rewording level 3 (different vocabulary, 100 ep.) | 64.0 % | 56.0 % | 50.0 % |

Rewordings (successes / 10 per head); CLIP = cosine similarity to its own task's sentence, nearest = the training sentence CLIP finds closest
| Task | Level | Rewording | CLIP own | CLIP nearest task | regression | diffusion | flow |
|---|---|---|---|---|---|---|---|
| 0 | 1 | pull open the middle drawer of the cabinet | 0.975 | 0 | 8 | 7 | 4 |
| 0 | 2 | open the drawer in the middle of the cabinet | 0.956 | 0 | 9 | 2 | 6 |
| 0 | 3 | slide out the cabinet's center drawer | 0.940 | 0 | 10 | 9 | 7 |
| 1 | 1 | place the bowl on the stove | 0.983 | 1 | 10 | 10 | 10 |
| 1 | 2 | move the bowl so it sits on top of the stove | 0.884 | 4 ⚠ | 0 | 0 | 0 |
| 1 | 3 | set the bowl down on the cooktop | 0.947 | 1 | 8 | 3 | 2 |
| 2 | 1 | place the wine bottle on top of the cabinet | 0.978 | 2 | 10 | 9 | 10 |
| 2 | 2 | move the bottle of wine to the top of the cabinet | 0.943 | 2 | 9 | 7 | 9 |
| 2 | 3 | set the wine bottle up on the cupboard | 0.896 | 9 ⚠ | 0 | 0 | 1 |
| 3 | 1 | open the top drawer and place the bowl inside | 0.991 | 3 | 10 | 9 | 8 |
| 3 | 2 | pull out the top drawer, then put the bowl into it | 0.973 | 3 | 5 | 6 | 5 |
| 3 | 3 | put the bowl in the upper drawer after opening it | 0.966 | 3 | 7 | 9 | 8 |
| 4 | 1 | place the bowl on top of the cabinet | 0.976 | 4 | 10 | 10 | 9 |
| 4 | 2 | move the bowl up to the top of the cabinet | 0.972 | 4 | 8 | 8 | 8 |
| 4 | 3 | set the bowl on the cupboard | 0.918 | 4 | 7 | 8 | 8 |
| 5 | 1 | slide the plate to the front of the stove | 0.974 | 5 | 10 | 6 | 9 |
| 5 | 2 | move the plate so it is in front of the stove | 0.946 | 5 | 6 | 2 | 8 |
| 5 | 3 | shove the dish toward the front of the cooker | 0.946 | 5 | 8 | 5 | 5 |
| 6 | 1 | place the cream cheese in the bowl | 0.984 | 6 | 5 | 6 | 8 |
| 6 | 2 | move the cream cheese into the bowl | 0.988 | 6 | 7 | 8 | 6 |
| 6 | 3 | drop the cream cheese box into the bowl | 0.962 | 6 | 5 | 7 | 6 |
| 7 | 1 | switch on the stove | 0.942 | 7 | 10 | 8 | 9 |
| 7 | 2 | turn the stove on | 0.990 | 7 | 10 | 10 | 9 |
| 7 | 3 | power on the cooktop | 0.877 | 5 ⚠ | 0 | 0 | 0 |
| 8 | 1 | place the bowl on the plate | 0.986 | 8 | 9 | 9 | 10 |
| 8 | 2 | move the bowl on top of the plate | 0.968 | 8 | 9 | 6 | 6 |
| 8 | 3 | set the bowl down onto the dish | 0.954 | 8 | 9 | 6 | 7 |
| 9 | 1 | place the wine bottle on the rack | 0.985 | 9 | 10 | 10 | 7 |
| 9 | 2 | move the bottle of wine onto the rack | 0.971 | 9 | 10 | 8 | 6 |
| 9 | 3 | set the wine bottle in the wine holder | 0.882 | 9 | 10 | 9 | 6 |
regression: rewordings closest (CLIP) to their own task 84.8% (27 sentences), closest to another task 0.0% (3 sentences)
diffusion: rewordings closest (CLIP) to their own task 73.0% (27 sentences), closest to another task 0.0% (3 sentences)
flow: rewordings closest (CLIP) to their own task 72.6% (27 sentences), closest to another task 3.3% (3 sentences)

Per goal task B, success of swap / midswap
| Goal B | regression swap | regression mid | diffusion swap | diffusion mid | flow swap | flow mid |
|---|---|---|---|---|---|---|
| 0 | 92.6 % | 0.0 % | 66.7 % | 0.0 % | 74.1 % | 7.4 % |
| 1 | 100.0 % | 33.3 % | 96.3 % | 33.3 % | 96.3 % | 29.6 % |
| 2 | 96.3 % | 0.0 % | 92.6 % | 0.0 % | 96.3 % | 0.0 % |
| 3 | 96.3 % | 0.0 % | 88.9 % | 0.0 % | 92.6 % | 0.0 % |
| 4 | 92.6 % | 22.2 % | 81.5 % | 25.9 % | 88.9 % | 25.9 % |
| 5 | 100.0 % | 0.0 % | 74.1 % | 0.0 % | 92.6 % | 0.0 % |
| 6 | 88.9 % | 0.0 % | 81.5 % | 0.0 % | 81.5 % | 0.0 % |
| 7 | 100.0 % | 0.0 % | 100.0 % | 14.8 % | 96.3 % | 0.0 % |
| 8 | 88.9 % | 22.2 % | 88.9 % | 14.8 % | 81.5 % | 22.2 % |
| 9 | 100.0 % | 0.0 % | 81.5 % | 0.0 % | 88.9 % | 0.0 % |

Empty instruction: how often each task's goal was reached (out of 100 episodes)
| Head | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| regression | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 35 | 0 | 0 |
| diffusion | 0 | 7 | 0 | 0 | 0 | 0 | 3 | 67 | 0 | 0 |
| flow | 0 | 29 | 0 | 0 | 0 | 0 | 8 | 22 | 0 | 0 |

(⚠ = the rewording's CLIP embedding is closer to ANOTHER task's training sentence than to its own.)

Conclusions:
1. **The policy follows the language, not the scene.** Swapping the command at the start (task A's start
   positions, task B's command) gives the same success as the normal test for all three heads (95.6 / 85.2 /
   88.9 % vs 96.2 / 84.6 / 87.2 %), and the robot never completed A instead (0 %).
2. **No re-planning mid-episode** (7.8 / 8.9 / 8.5 %, ~45–52 % finish the old task A anyway). Same failure for all
   three heads → a property of the data, not of the action head: every demonstration starts from the home pose,
   so states such as "already holding the bowl" or "drawer already open" followed by a new command never appear
   in training. The few successes are goals compatible with what the robot was already doing (e.g. goal 1 / 4 / 8:
   the bowl tasks). Fix would need data with mid-task instruction changes or recovery behaviour.
3. **Partial generalisation to new wordings.** Rewordings reach 76 / 66 / 66 % vs 99 / 83 / 86 % with the original
   sentence on the same starts; a relative drop of ~20 %. Synonym verbs ("place" for "put") cost little
   (92 / 84 / 84 %); re-ordered sentences and new vocabulary cost more (50–73 %).
4. **The frozen CLIP text encoder decides which rewordings work.** The 3 rewordings whose CLIP embedding is closest
   to a different task fail for every head (0–1 / 10), e.g. "power on the cooktop" (closest to "push the plate to
   the front of the stove") and "move the bowl so it sits on top of the stove" (closest to "put the bowl on top of
   the cabinet"). Rewordings closest to their own task: 85 / 73 / 73 %. The policy can only be as good as the
   language embedding; with 10 training sentences it learns to separate those 10 points, not a general meaning.
5. **Without language the robot does not do the scene's task** (2 / 10 / 4 % ≈ the 10 % chance level or lower).
   It falls back to a default: mostly "turn on the stove" (regression 35 %, diffusion 67 %), flow splits between
   "bowl on the stove" (29 %) and "turn on the stove" (22 %). The instruction, not the scene, drives behaviour.


---

## 6. Live demos (Steps 12, 16)

- `scripts/run_live.py` (MuJoCo window, typed instructions, swap/continue commands). First tries with diffusion:
  "put the bowl on the stove" ✓, "turn on the stove" ✓, "put the bowl on the plate" ✓✓, rewordings "place the bowl
  onto the plate" / "put the bowl onto the plate" ✓✓ after one miss, "open the middle drawer" ✗ (known weak task);
  regression: middle drawer ✓✓. (Informal, not a measured success rate.)
- `demo/app.py` (Gradio, Step 16): task dropdown (or "auto" = closest task by CLIP meaning), free-text
  instruction, action head, start position → runs one episode, shows the video (scene | wrist camera) and
  SUCCESS / FAIL. The simulator runs in a separate process (MuJoCo EGL rendering crashed with a segfault when called
  from Gradio's worker thread). Tested end to end through the Gradio API (6 Dec): flow + "place the bowl onto the
  dish" (task 8, start 0) → FAIL after 304 steps; regression + "switch on the stove" (auto-matched to task 7,
  CLIP similarity 0.94) → SUCCESS after 92 steps. About 10–35 s per attempt.

---

## 7. Engineering measurements (simulator evaluation pipeline)

| Measurement | Value | Consequence |
|---|---|---|
| Rendering one 256×256 camera in WSL (D3D12) | ~35 ms (llvmpipe: 66 ms) | cameras off except the 2 frames the policy uses → ~3× faster evaluation; verified identical images (mean pixel diff 4.6 vs 4.3 between two always-on runs) |
| Physics of one control step | ~1.5 ms | |
| LIBERO `hard_reset=True` | leaks 50–100 MB RAM per episode | use `hard_reset=False` |
| RAM per simulator process | 1.45–1.9 GB | 8 parallel workers on a 16 GB laptop |
