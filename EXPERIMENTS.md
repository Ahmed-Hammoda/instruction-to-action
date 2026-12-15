# Experiment log — From Instruction to Action

Every experiment we ran, with its setup, exact command, result, and output files, kept so the final report can
be written from this file alone. Negative and inconclusive results are included. Numbers are copied from the
`results.json` files listed in each entry.

> Last updated: 11 Dec 2026 (Phase 4 done, §9; Phase 5 started: language robustness, §10)

---

## Summary of findings (Phases 1–2: LIBERO-Goal, 10 instructions; Phase 3: all 40 instructions; Phase 4: + LIBERO-90)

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
| 9 | **All 40 instructions (one model, 4 suites): regression 78.5 % > flow 65.1 % > diffusion 49.0 %**; regression best on every suite | §8 |
| 10 | One model for 40 tasks loses 9–18.5 points on LIBERO-Goal vs a Goal-only model (least for regression) | §8 |
| 11 | Long-horizon (LIBERO-10) is the hardest suite for every head (34–57 %) | §8 |
| 12 | **Trained to convergence: regression 84.9 % > flow 77.5 %** (regression 26 epochs, flow 150); the first ranking holds, both heads had been under-trained | §8 P3-F |
| 13 | Flow beats regression only on the long two-step suite (63.0 vs 59.5 %, within noise) | §8 P3-F |
| 14 | Validation L1 barely predicts success: −0.0007 val L1 came with +6.4 points of success | §8 P3-F |
| 15 | **One model for 129 tasks / 111 instructions: 87.1 % on LIBERO-90** (88.1 % on the 89 tasks with demos; 73 of 89 tasks ≥ 80 %) | §9 |
| 16 | **Adding LIBERO-90 hurts the original 40: 84.9 % → 73.8 %** (Spatial −17.5, Long −25.5; Object +1, Goal −2.5): interference between instructions that share a scene and differ only in spatial words or in the number of sub-tasks | §9 |
| 17 | An instruction with no demos (LIBERO-90 task 51, objects and scene all seen) is never done (0/20): no compositional generalisation | §9 |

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

---

## 8. Phase 3 — All 40 instructions (Steps 17–19)

**Question:** which action head is best when one model must do all 40 LIBERO tasks (4 suites, 4 different kinds
of difficulty), and does training on more tasks help or hurt the 10 LIBERO-Goal tasks?

**Setup (differences from §0)**

| Item | Value |
|---|---|
| Data | all 4 suites of `lerobot/libero`: Spatial (432 demos), Object (454), Goal (428), Long / LIBERO-10 (379) = **1693 demos, 273,465 frames** (5.3× LIBERO-Goal) → 1525 train / 168 val demos (split by demo, per task, seed 42); 246,332 training samples |
| Model | unchanged (same network, same frozen encoders; all 40 instructions were already in the feature cache) |
| Training | the three heads trained **in parallel** on the one GPU. Diffusion and flow: **40 epochs** (≈ 38.5k steps, validation every 4 epochs, patience 20); regression: **20 epochs** (≈ 19k steps, validation every 2, patience 10). Fewer epochs than §0 because one epoch is 5.3× longer: diffusion/flow get ~70 % of the Goal runs' gradient steps (54.9k), regression ~3× the steps where its Goal run peaked (6.4k) |
| Simulator test | every suite, 10 tasks × **20 starts** (the first 20 of LIBERO's 50) = 200 episodes per suite, **800 per head**; step limits per suite as in LIBERO/OpenVLA: Spatial 220, Object 280, Goal 300, Long 520. Statistical noise: about ±2.5 points per suite, ±1.3 on the 4-suite mean |
| Sampler | diffusion: DDIM 10 steps; flow: Euler 10 steps (the config defaults, same as §2) |

**Commands**
```
bash scripts/run_phase3.sh                # trains the 3 heads, then evaluates each on the 4 suites (resumable)
python scripts/12_phase3_report.py        # the tables below
```
Outputs: `outputs/{regression,diffusion,flow}_all/`, `outputs/eval/<head>_all_<suite>/results.json`, logs
`outputs/phase3_train_<head>.log`, `outputs/phase3_eval_<head>_<suite>.log`.

**Note:** the first launch planned 40 / 80 epochs; after 2 epochs (9.3 min for regression with three runs sharing the
GPU, i.e. ≈ 5 h of training in total) it was stopped and restarted with the epoch counts above, so that training and
evaluation finish in one night. Results of that partial start were discarded (2 epochs only).

### Results

Finished 7 Dec 2026, 00:46. Tables from `scripts/12_phase3_report.py`.

**P3-T. Training** (three runs in parallel on one GPU, so the minutes are shared-GPU minutes)

| Head | val L1 (sampled) | grip acc | best epoch | epochs run | minutes |
|---|---|---|---|---|---|
| regression | **0.1015** | **0.939** | 18 | 20 | 93 |
| diffusion | 0.1260 | 0.924 | **40** (= last) | 40 | 164 |
| flow | 0.1193 | 0.933 | **40** (= last) | 40 | 164 |

Mean action (no training): val L1 0.3225; hold previous action: 0.1717 (on the 40-task validation set).
Val L1 at epochs 24 / 32 / 40: flow 0.1213 / 0.1195 / 0.1193, diffusion 0.1315 / 0.1273 / 0.1260 → both still
improving (slowly) when training stopped.

**P3-S. Simulator success rate** (10 tasks × 20 starts = 200 episodes per suite, 800 per head)

| Suite | Regression | Flow | Diffusion |
|---|---|---|---|
| Spatial (which bowl: position words) | **78.5 %** | 68.5 % | 51.5 % |
| Object (which object into the basket) | **91.0 %** | 72.0 % | 43.5 % |
| Goal (what to do, one kitchen) | **88.0 %** | 73.5 % | 67.0 % |
| Long / LIBERO-10 (two tasks in a row) | **56.5 %** | 46.5 % | 34.0 % |
| **Mean of the 4 suites** | **78.5 %** | **65.1 %** | **49.0 %** |

Inference time per chunk (batch 1, measured during the evaluations, GPU shared with the other runs): regression
~35 ms, flow / diffusion (10 steps) ~75–100 ms; see §4c for the clean measurements.

**Per task** (successes / 20)

| Suite | Task | Instruction | Regression | Flow | Diffusion |
|---|---|---|---|---|---|
| spatial | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 15 | **17** | 10 |
| spatial | 1 | pick up the black bowl next to the ramekin and place it on the plate | 12 | **14** | 11 |
| spatial | 2 | pick up the black bowl from table center and place it on the plate | **19** | 17 | 10 |
| spatial | 3 | pick up the black bowl on the cookie box and place it on the plate | **19** | 16 | 13 |
| spatial | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | **16** | 12 | 8 |
| spatial | 5 | pick up the black bowl on the ramekin and place it on the plate | 8 | 10 | **13** |
| spatial | 6 | pick up the black bowl next to the cookie box and place it on the plate | **16** | 9 | 14 |
| spatial | 7 | pick up the black bowl on the stove and place it on the plate | **20** | 14 | 10 |
| spatial | 8 | pick up the black bowl next to the plate and place it on the plate | 13 | **14** | 6 |
| spatial | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | **19** | 14 | 8 |
| object | 0 | pick up the alphabet soup and place it in the basket | **14** | **14** | 9 |
| object | 1 | pick up the cream cheese and place it in the basket | **19** | 11 | 11 |
| object | 2 | pick up the salad dressing and place it in the basket | **20** | 18 | 6 |
| object | 3 | pick up the bbq sauce and place it in the basket | **18** | 16 | 14 |
| object | 4 | pick up the ketchup and place it in the basket | 17 | **18** | 13 |
| object | 5 | pick up the tomato sauce and place it in the basket | **20** | 9 | 0 |
| object | 6 | pick up the butter and place it in the basket | **19** | 10 | 4 |
| object | 7 | pick up the milk and place it in the basket | **19** | **19** | 11 |
| object | 8 | pick up the chocolate pudding and place it in the basket | **16** | 10 | 11 |
| object | 9 | pick up the orange juice and place it in the basket | **20** | 19 | 8 |
| goal | 0 | open the middle drawer of the cabinet | **20** | 17 | 18 |
| goal | 1 | put the bowl on the stove | **17** | 15 | **17** |
| goal | 2 | put the wine bottle on top of the cabinet | **18** | 16 | 15 |
| goal | 3 | open the top drawer and put the bowl inside | **20** | 10 | 13 |
| goal | 4 | put the bowl on top of the cabinet | 16 | **18** | 16 |
| goal | 5 | push the plate to the front of the stove | **17** | 10 | 9 |
| goal | 6 | put the cream cheese in the bowl | **11** | 8 | 6 |
| goal | 7 | turn on the stove | **20** | **20** | **20** |
| goal | 8 | put the bowl on the plate | **20** | 17 | 13 |
| goal | 9 | put the wine bottle on the rack | **17** | 16 | 7 |
| long | 0 | put both the alphabet soup and the tomato sauce in the basket | **11** | **11** | 7 |
| long | 1 | put both the cream cheese box and the butter in the basket | **18** | 9 | 6 |
| long | 2 | turn on the stove and put the moka pot on it | **20** | 8 | 14 |
| long | 3 | put the black bowl in the bottom drawer of the cabinet and close it | 8 | **13** | **13** |
| long | 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | **4** | **4** | 0 |
| long | 5 | pick up the book and place it in the back compartment of the caddy | **20** | 17 | 15 |
| long | 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | **7** | **7** | 5 |
| long | 7 | put both the alphabet soup and the cream cheese box in the basket | **13** | 7 | 1 |
| long | 8 | put both moka pots on the stove | 4 | **5** | 4 |
| long | 9 | put the yellow and white mug in the microwave and close it | 8 | **12** | 3 |

Regression is best (or tied) on 31 of the 40 tasks, flow on 14, diffusion on 4 (ties counted for each).

**P3-M. One model for 40 tasks vs one model for LIBERO-Goal only** (Goal tasks, the same first 20 starts;
Goal-only numbers recomputed from the §2 results on starts 0–19)

| Head | Goal-only model (§2) | 40-task model | difference |
|---|---|---|---|
| regression | 97.0 % | 88.0 % | −9.0 points |
| flow | 85.5 % | 73.5 % | −12.0 points |
| diffusion | 85.5 % | 67.0 % | −18.5 points |

**For context only (not a direct comparison):** published LIBERO results (OpenVLA paper, Kim et al. 2024) train
one model **per suite** and test 500 episodes per suite: Diffusion Policy (from scratch) 78.3 / 92.5 / 68.3 / 50.5 %
(mean 72.4 %), Octo (fine-tuned) 75.1 % mean, OpenVLA (7B, fine-tuned) 84.7 / 88.4 / 79.2 / 53.7 % (mean 76.5 %).
Our regression head reaches a 78.5 % mean with **one** 7.7 M-parameter model for all 40 tasks (on 200 episodes per
suite).

**Conclusions**
1. **Regression is the best head on all 40 instructions**: best on every suite, mean 78.5 % vs 65.1 % (flow) and
   49.0 % (diffusion). The differences (13 and 30 points) are far above the noise (±1.3 points on a mean of 800
   episodes). The ranking is the same as on LIBERO-Goal alone (§2), but the gaps are larger.
2. **Flow beats diffusion everywhere** (by 6–29 points per suite), as in §4a: with the same network and training it is
   the better generative head.
3. **Long-horizon tasks are the hardest for every head** (34–57 %). All heads fail mostly on the tasks with two
   similar objects (two mugs, two moka pots: 0–5 / 20).
4. **Sharing one model across 40 tasks costs accuracy on each suite** (Goal: −9 to −18.5 points). The cost is
   smallest for regression and largest for diffusion.
5. **Limitation: equal training time, not equal convergence.** One epoch is 5.3× longer than on LIBERO-Goal, so the
   generative heads got 40 epochs (~38.5k steps) and their best checkpoint was the **last** one; on LIBERO-Goal
   they needed ~270–290 epochs. The comparison therefore answers "which head is best for a fixed, small compute
   budget". The question "do they catch up with more training?" is tested in P3-L below.
6. **Why regression wins** (same argument as §2–§5): LIBERO demonstrations are close to one way of doing each task
   once the instruction and the images are known, so there are no several modes for diffusion/flow to capture;
   regression learns the single answer directly, faster and with less data per task. Where several answers do
   exist (empty instruction, §5) the generative heads behave better (they still finish some task).

**P3-L. Flow trained longer (fairness check, part 1)**
`bash scripts/run_phase3_flow_long.sh`: flow, all 40 tasks, **150 epochs** (≈ 144k steps, 2.6× the LIBERO-Goal
run), alone on the GPU, checkpoints at epochs 50 / 100 / 150 (`outputs/flow_long_all/`), then the same 800
episodes. Started 7 Dec 00:46; training 183 min, best epoch = 150 (the last).

Validation L1 (sampled, EMA): 0.1221 (ep 20) → 0.1166 (40) → 0.1157 (50) → 0.1135 (100) → 0.1128 (150). It is
flat after ~110 epochs (≤ 0.0003 change), i.e. converged. Regression (20 epochs) reached 0.1015 and was also
flat from epoch 16 (0.1016 → 0.1015).

| Suite | Regression (20 ep) | Flow (40 ep) | **Flow (150 ep)** | change 40 → 150 ep |
|---|---|---|---|---|
| Spatial | 78.5 % | 68.5 % | **73.5 %** | +5.0 |
| Object | 91.0 % | 72.0 % | **88.5 %** | +16.5 |
| Goal | 88.0 % | 73.5 % | **85.0 %** | +11.5 |
| Long / LIBERO-10 | 56.5 % | 46.5 % | **63.0 %** | +16.5 |
| **Mean of the 4 suites** | **78.5 %** | 65.1 % | **77.5 %** | +12.4 |

The first LIBERO-10 evaluation was killed by the Linux out-of-memory killer (8 simulators × long 520-step episodes
> 15 GB); re-run with 6 simulators (18.4 min).

Per task on Long (successes / 20) — regression · flow 40 ep · flow 150 ep:

| Task | Instruction | Reg. | Flow 40 | Flow 150 |
|---|---|---|---|---|
| 0 | put both the alphabet soup and the tomato sauce in the basket | 11 | 11 | 12 |
| 1 | put both the cream cheese box and the butter in the basket | **18** | 9 | 12 |
| 2 | turn on the stove and put the moka pot on it | **20** | 8 | 17 |
| 3 | put the black bowl in the bottom drawer of the cabinet and close it | 8 | 13 | **16** |
| 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 4 | 4 | **12** |
| 5 | pick up the book and place it in the back compartment of the caddy | **20** | 17 | 15 |
| 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 7 | 7 | **10** |
| 7 | put both the alphabet soup and the cream cheese box in the basket | 13 | 7 | **16** |
| 8 | put both moka pots on the stove | 4 | 5 | **8** |
| 9 | put the yellow and white mug in the microwave and close it | 8 | **12** | 8 |

**Interim reading (before P3-R):** with 150 epochs flow's mean rose 65.1 → 77.5 %, level with the 20-epoch
regression (78.5 %), behind it by 2.5–5 points on the short suites and ahead by 6.5 points on Long. P3-R shows that
this "tie" was because regression was under-trained too.

**P3-R. Regression trained longer (fairness check, part 2).** `bash scripts/run_phase3_regression_long.sh`:
regression, all 40 tasks, up to 60 epochs (eval every 2, patience 15), alone on the GPU, then the same 800 episodes
with 6 simulators. Early-stopped at epoch 42, **best epoch 26**, 50 min. Validation L1 0.1194 (ep 2) → 0.1008 (ep
16–28) → 0.1016 (ep 42, slight overfitting).

**P3-F. Final comparison, both heads trained to convergence** (`python scripts/12_phase3_report.py`)

| Suite | Regression 20 ep | **Regression, converged** (best ep 26) | Flow 40 ep | **Flow, converged** (150 ep) | Diffusion 40 ep |
|---|---|---|---|---|---|
| Spatial | 78.5 % | **91.5 %** | 68.5 % | 73.5 % | 51.5 % |
| Object | 91.0 % | **97.0 %** | 72.0 % | 88.5 % | 43.5 % |
| Goal | 88.0 % | **91.5 %** | 73.5 % | 85.0 % | 67.0 % |
| Long / LIBERO-10 | 56.5 % | 59.5 % | 46.5 % | **63.0 %** | 34.0 % |
| **Mean of the 4 suites** | 78.5 % | **84.9 %** | 65.1 % | 77.5 % | 49.0 % |
| val L1 (sampled) | 0.1015 | **0.1008** | 0.1193 | 0.1128 | – |
| training (epochs to best / minutes) | 18 / 93* | 26 / 50 | 40 / 164* | 150 / 183 | 40 / –* |
| one action chunk (batch 1, during eval) | ~35 ms* | **17–25 ms** | ~75–100 ms* | ~65 ms | ~75–100 ms* |

\* GPU shared by the three parallel Phase 3 runs, so these times are not comparable with the solo runs.

Long, per task (successes / 20), regression converged vs flow converged: 8 vs 12, 18 vs 12, 19 vs 17, 16 vs 16,
**7 vs 12** (two mugs), 19 vs 15, 4 vs 10, 15 vs 16, 3 vs 8 (two moka pots), 10 vs 8 → flow wins 6, regression 3,
1 tie. LIBERO-Goal, 40-task model vs Goal-only model (same starts): regression 91.5 vs 97.0 % (−5.5 points), flow
85.0 vs 85.5 % (−0.5).

**Findings (final for Phase 3):**
1. **Regression is the best head when every head is trained to convergence: 84.9 % vs 77.5 % (flow)**, better on 3
   of 4 suites by 3.5–18 points, and still the cheapest (best at epoch 26 vs 150; ~3× faster per chunk).
2. **Both Phase 3 heads were under-trained in the first run**, not only the generative ones: regression +6.4 points
   (20 → 42 epochs), flow +12.4 points (40 → 150). The original "equal compute" ranking (regression > flow >
   diffusion) holds after convergence; only the gaps change.
3. **Flow is better on the long two-step tasks** (63.0 vs 59.5 %, wins 6 of 10 tasks, e.g. the two-mug and
   two-moka-pot tasks). The difference is within noise (SE ≈ 3.5 points per suite, ≈ 5 points for a difference),
   but it is the only suite where the generative head comes out ahead, and it matches the expectation that long
   tasks offer more than one way to proceed (order of sub-goals, recovery after a slip).
4. **Validation L1 is a poor predictor of success rate:** regression's val L1 changed by only 0.0007 (0.1015 →
   0.1008) while its success rose 6.4 points (Spatial +13). Choosing checkpoints by simulator success, not by
   loss, would be better but costs ~50 min per checkpoint for 800 episodes.
5. **Diffusion was not re-trained** (only 40 epochs). On LIBERO-Goal, fully trained, it was below flow (80.4 vs
   84.6 %, §3), so it is not expected to change the conclusion; this is stated as a limitation.

**Step 19 (demo for 40 instructions):** `demo/app.py` now lists all 40 tasks (`[suite id] instruction`), "auto"
matches over all 40, and a "Trained on" switch chooses the Phase 3 models (`outputs/<head>_all`) or the Goal-only
models (which refuse non-Goal tasks). Tested 7 Dec: regression (40 tasks) on "pick up the black bowl on the stove
and place it on the plate" (Spatial 7, start 0) → SUCCESS in 105 steps; flow (40 tasks) on the rewording "put the
book in the back part of the caddy" → auto-matched to Long 5 (CLIP 0.93) → SUCCESS in 253 steps; Goal-only model on
a Spatial task → refused with a message. Since 11 Dec the demo loads the models trained to convergence for "all 40 tasks"
(`outputs/regression_long_all`, `outputs/flow_long_all`; falls back to `<head>_all`); re-tested: regression on
"pick up the alphabet soup and place it in the basket" (Object 0, start 0) → SUCCESS in 137 steps. `scripts/run_live.py` works with the Phase 3 models via
`--ckpt outputs/<head>_all/best.pt --suite <suite>`.

---

## 9. Phase 4 — 40 tasks + LIBERO-90 (Steps 20–23)

**Goal:** one regression policy for the 40 tasks of the 4 suites **and** LIBERO-90 (90 more tasks in 20 kitchen /
living-room / study scenes), i.e. 111 distinct instructions (113 task ids, 2 sentences shared), and the question "does one small model still work when
the number of tasks triples, and does the extra data help or hurt the original 40?". Only the regression head (best
head trained to convergence, §8 P3-F).

**Step 20 — data (11 Dec).** Source `jesbu1/libero_90_lerobot` (LeRobot v2.0): 3959 episodes, 574,571 frames, 73
instructions. Frames are stored as PNG inside the parquet files → **69.5 GB raw**, more than the free disk (39 GB),
so `scripts/13_cache_libero90.py` streams it: 16 parallel downloads (~3.4–4.2 MB/s; one at a time: 1.5 MB/s) →
DINOv2 features exactly as `05_build_cache.py` (4 views, same augmentation, seeded per episode) → raw file deleted.
Cache: `~/ita_cache/episodes/ep1xxxx.npz` (ids 10000+, task_index 40–112, so the 40-task ids and all earlier models
are unchanged); `lang.npz` gets the 73 instructions as rows 40–112.

Checks on the first 37 episodes against `lerobot/libero`:

| Check | Result |
|---|---|
| Image orientation (scene and wrist) | upright in both datasets, same as `lerobot/libero` → no flip |
| Action range | inside the 40-task min/max on every dimension; gripper −1 / +1 |
| State range | inside, except the axis-angle dims 3–4 (−4.36…4.52 vs −3.64…3.67): slightly outside [−1, 1] after normalisation, harmless |
| Instructions | 73 in the data; the simulator's 90 tasks use 74 → sim task 51 "pick up the butter and put it in the basket" has **no demos** (tested anyway = an unseen-instruction test); 2 LIBERO-90 sentences also exist in the 40 ("turn on the stove", "pick up the book and place it in the back compartment of the caddy") |
| Cached features | same shapes / dtype as the 40-task cache; DINOv2 feature mean/std match (−0.017 / 2.35 vs −0.010 / 2.38) |

**Steps 21–22 — training and evaluation** (`bash scripts/run_phase4.sh`, then `python scripts/14_phase4_report.py`):
regression, `--suite all90` (1693 + 3959 = 5652 demos, ~848k frames), up to 40 epochs, eval every 2, patience 10,
alone on the GPU; then LIBERO-90 (90 tasks × 20 starts = 1800 episodes, max 400 steps) and the 4 suites (800
episodes), compared with the Phase 3 model (`regression_long_all`) on the same starts.
The first cache run was killed at 1614/3959 episodes by a Windows Update restart (11 Dec 04:22); the build is
resumable, so it was restarted at 10:15 without losing work (speed ~13–14 episodes/min, 30–38 frames/s; cache done 12:48).

### Results (P4, 11 Dec)

**Training** (`outputs/regression_all90`, val = 10 % of demos of all 113 task ids, so val L1 is not comparable to Phase 3):

| Model | train / val demos | val L1 | grip acc | best epoch | epochs run | minutes |
|---|---|---|---|---|---|---|
| 40 tasks (Phase 3, `regression_long_all`) | 1525 / 168 | 0.1008 | 0.940 | 26 | 42 | 50 |
| 40 + LIBERO-90 (Phase 4, `regression_all90`) | 5088 / 564 | 0.0957 | 0.946 | 12 | 22 | 83 |

Early stop at epoch 22 (no better val L1 for 10 epochs); train loss kept falling (0.0852 → 0.0756) while val L1 was flat
from epoch 12 → mild overfitting, the epoch-12 weights are used. ~3.75 min per epoch (4× the data of Phase 3).

**LIBERO-90** (90 tasks × 20 starts = 1800 episodes, max 400 steps, 122 min):

| | Success |
|---|---|
| All 90 tasks | **87.1 %** |
| The 89 tasks with demos | **88.1 %** |
| Task 51 "pick up the butter and put it in the basket" (no demos) | 0 / 20 |

Tasks (of the 89) by success: 34 at 100 %, 39 at 80–95 %, 12 at 50–75 %, 3 at 20–45 %, 1 below 20 %. Full per-task table:
`python scripts/14_phase4_report.py`. The weakest tasks all hinge on **which object / which place**:

| Task | Instruction | Success |
|---|---|---|
| 81 | pick up the book and place it in the **front** compartment of the caddy | 1/20 |
| 12 | put the black bowl **at the back** on the plate | 5/20 |
| 83 | pick up the book and place it in the **right** compartment of the caddy | 9/20 |
| 47 | pick up the cream cheese box and put it in the basket | 9/20 |
| 75 | pick up the book and place it in the **right** compartment of the caddy | 10/20 |
| 23 | close the bottom drawer of the cabinet and open the top drawer | 12/20 |
| 36 / 65 | put the white bowl on the plate / put the red mug on the **left** plate | 12/20 |

The same "front / left / right compartment" sentences appear in 3 study scenes with different success (front: 14, 18, 1 /20),
so the scene layout matters as much as the word.

**Original 40 tasks** (same 800 starts as Phase 3):

| Suite | trained on 40 tasks (P3-F) | trained on 40 + LIBERO-90 (P4) | difference |
|---|---|---|---|
| Spatial | 91.5 % | 74.0 % | **−17.5** |
| Object | 97.0 % | 98.0 % | +1.0 |
| Goal | 91.5 % | 89.0 % | −2.5 |
| Long (LIBERO-10) | 59.5 % | 34.0 % | **−25.5** |
| **Mean** | **84.9 %** | **73.8 %** | **−11.1** |

Per task, the losses are concentrated where instructions differ by small words:

- **Spatial** (all "pick up the black bowl [location] and place it on the plate"): "between the plate and the ramekin"
  100 → 50 %, "next to the plate" 90 → 60 %, "in the top drawer" 100 → 70 %, "on the ramekin" 40 → 10 %. LIBERO-90 adds
  many more black-bowl-on-plate tasks in similar scenes ("at the back", "at the front", "middle").
- **Long:** "turn on the stove and put the moka pot on it" 95 → 0 %, "put the yellow and white mug in the microwave and close
  it" 50 → 0 %, "both the cream cheese box and the butter in the basket" 90 → 15 %; but "put both moka pots on the stove"
  15 → 60 % and "white mug on the plate and pudding right of the plate" 20 → 50 %. **Videos** (first start of each task):
  on the stove task the robot puts the moka pot on the stove and never turns the stove on, which is exactly LIBERO-90
  task 19 "put the moka pot on the stove" in the same kitchen scene; on the microwave task it goes to the microwave door
  without picking up the mug (LIBERO-90 has "open / close the microwave" in that scene). The model executes a **single-step
  LIBERO-90 task that shares the scene** instead of the two-step instruction.
- **Object / Goal:** unchanged within noise (tasks differ by object or goal, which CLIP separates well).

**Reading.**
1. Scale works: one 7.7 M model trained from scratch does 89 LIBERO-90 tasks at 88 %, with no change to the architecture.
2. But more tasks **interfere** when they share a scene: the sentence embedding (one CLIP vector) does not separate
   "the bowl next to the plate" from "the bowl between the plate and the ramekin", or "A and B" from "B", strongly
   enough, and the policy falls back to the behaviour that has more demos in that scene. This matches the Phase 2
   language test (§5): rewordings that CLIP puts closer to another task fail.
3. Not compositional: an unseen pairing of seen object (butter) and seen target (basket) is never done.
4. For the original 40 tasks the best model stays `regression_long_all` (84.9 %); the Phase 4 model is the one to use
   when the 73 extra instructions are needed (demo choice "40 tasks + LIBERO-90").
5. Fixes we did not try (Phase 5): CLIP word tokens instead of one sentence vector (step 26), task-balanced sampling, a
   bigger model, or fine-tuning on the 40 after LIBERO-90.

**Step 23 — demo:** `demo/app.py` lists the 90 LIBERO-90 tasks (`[90 i] ...`) and a "40 tasks + LIBERO-90 (Phase 4)"
model (`outputs/regression_all90`).

---

## 10. Phase 5 — One model for everything: any wording, typos, unknown commands refused (Steps 24–27)

**Goal:** one model for the 111 instructions that also works with rewordings and spelling mistakes, and refuses
commands it was never taught. Old models are kept; nothing in `outputs/` is overwritten.

### Step 24 — instruction bank and auto-correct front-end (11 Dec)

**Bank** (`scripts/15_build_lang_bank.py`, `ita/data/language.py`): 113 task rows × 64 variants = 7,232 sentences
(7,216 distinct), variant 0 = the original sentence. Variants are made automatically: sentence structure ("pick up X
and place it in Y" → "put X in Y", "grab X and put it in Y"), synonyms chosen once per sentence (put/place/set,
cabinet/cupboard, plate/dish, next to/beside, back/rear, moka pot/coffee pot, ...), "and" → ", then", fillers
("please", "can you", "now"), dropped articles, and in 40 % of variants 1–3 spelling mistakes (swap, drop, double,
neighbouring key; never the first letter, and never a mistake that makes another real word, e.g. "black" → "back").
Colours, objects and the direction itself are never changed. Encoded once by the frozen CLIP text tower: sentence
vector (512) + up to 32 word-piece vectors (longest sentence 27 pieces). File: `~/ita_cache/lang_bank.npz` (312 MB).

**Held-out test sentences** (never in the bank, checked): 40 hand-written "hard" rewordings, one per original task,
with wording the generator does not produce (`HARD_PARAPHRASES`: "light up the stove", "slot the book into the
rearmost compartment of the caddy", "the bowl should end up sitting on the plate"); the 30 Phase 2 rewordings of
LIBERO-Goal (§5); 14 unknown commands ("open the fridge", "pour the milk into the bowl", "dance").

**Matcher** (`InstructionMatcher`): spelling fixed against the training vocabulary (difflib) → the known instruction
with the most similar bank variant wins → refused if the best meaning similarity is below a threshold.
Text-only test (`python scripts/16_matcher_test.py`, `outputs/eval/matcher_test.json`), right instruction AND
accepted at the chosen threshold, candidates = the 40 original instructions (111 in brackets):

| Similarity used | hard rewordings | Phase 2 rewordings | typos (120) | hard + typo | unknown refused |
|---|---|---|---|---|---|
| CLIP sentence vector (best threshold 0.92) | 85 % | 93 % | 97 % | 85 % | 71 % |
| MiniLM sentence model, threshold 0.80 | 90 % | 93 % | 98 % | 90 % | 100 % |
| **MiniLM + 0.3 × word overlap, threshold 0.80** | **95 % (92)** | **93 % (93)** | **99 % (99)** | **95 % (90)** | **100 % (100)** |

- CLIP's sentence vectors are all close to each other (every command, even "open the fridge", scores ≥ 0.85), so
  no threshold separates known from unknown commands. A sentence-similarity model (all-MiniLM-L6-v2, 22 M
  parameters, frozen, matcher only) puts real rewordings at 0.71–0.95 and unknown commands at ≤ 0.61.
- The word-overlap term fixes near-identical sentences that a sentence model blurs ("the bowl ON the ramekin" vs
  "NEXT TO the ramekin"). Ignoring the threshold, the right instruction is found for 98 / 97 / 100 / 98 % (40
  candidates).
- Caveat: the threshold (0.80) and the overlap weight (0.3) were chosen on these same test sentences (small sets).
- Remaining misses: rewordings with no shared content word ("shove the dish toward the front of the cooker", 0.80)
  are refused rather than mismatched.
- Demo: checkbox "Auto-correct the command" (`demo/app.py`). Checked live: "open the fridge" → refused (0.53),
  "pls opne the midle drawer of the cabnet" → "open the middle drawer of the cabinet" → SUCCESS (Phase 3 model).
  Works with every existing model; it needs no retraining.

### Steps 25–26 — the new model (`regression_lang_all90`, 7.84 M parameters) — results (12 Dec)

**Training** (`--lang-tokens --lang-aug`, 40 tasks + LIBERO-90, 5652 demos): stopped early at epoch 28, best =
epoch 18, val L1 **0.0958** (Phase 4: 0.0957), 274 min (~8.5 min/epoch, slower than Phase 4 because of the word
tokens and the random rewording per batch). Validation uses the original sentences only.

**Simulator, original sentences, 10 tasks × 20 starts per suite (same starts as Phases 3–4):**

| Suite | Phase 3 (40 tasks) | Phase 4 (129 tasks, sentence vector) | **Phase 5 (129 tasks, word tokens + rewordings)** |
|---|---|---|---|
| LIBERO-Spatial | 91.5 | 74.0 | **90.0** |
| LIBERO-Object | 97.0 | 98.0 | **97.5** |
| LIBERO-Goal | 91.5 | 89.0 | **94.0** |
| LIBERO-Long | 59.5 | 34.0 | **67.0** |
| **Mean (40 tasks)** | 84.9 | 73.8 | **87.1** |

- The Phase 4 loss on the original 40 is gone: reading the instruction word by word lets the model tell apart
  sentences that the single CLIP sentence vector blurred together (Spatial +16, Long +33 over Phase 4).
- Phase 5 is the best model so far on the original 40 (87.1 % vs 84.9 %), although it knows 3× more tasks and was
  trained mostly on reworded/misspelled sentences (original sentence only 30 % of the time).
- Same validation L1 as Phase 4 but much better in the simulator → val L1 does not measure task confusion.

**LIBERO-90, original sentences, 90 tasks × 20 starts (1800 episodes):** **90.3 %** overall (Phase 4: 87.1 %);
**90.7 %** on the 89 tasks with demos (Phase 4: 88.1 %); 38 tasks at 100 %, 76 of 89 ≥ 80 %. Weakest: task 12 "put
the black bowl at the back on the plate" 40 % (Phase 4 25 %), task 32 "put the ketchup in the top drawer" 55 %
(Phase 4 100 %). **Task 51, the instruction with no demos** ("pick up the butter and put it in the basket"):
**11 / 20 = 55 %** (Phase 4: 0 / 20) — the first unseen instruction the policy carries out, composed from "pick up
the butter" and "put … in the basket" seen in other tasks.

**Robustness in the simulator** (`scripts/17_robustness_sim.py`; 40 tasks × starts 0–9 = 100 episodes per suite and
test; Phase 2 rewordings: 30 sentences × 10 starts; policy alone, no matcher):

| Test | Phase 3 model (40 tasks) | Phase 3 model + auto-correct | Phase 5 model | **Phase 5 model + auto-correct (final system)** |
|---|---|---|---|---|
| Original sentences, same starts 0–9 | 84.0 | 84.0 | 87.5 | 87.5 |
| 2 spelling mistakes — Spatial / Object / Goal / Long | 84 / 89 / 53 / 62 → 72.0 | 90 / 98 / 89 / 60 → 84.2 (0 % refused) | 83 / 98 / 95 / 58 → 83.5 | 86 / 97 / 91 / 65 → **84.8** (0 % refused) |
| Hand-written rewordings — Spatial / Object / Goal / Long | 68 / 89 / 79 / 57 → 73.2 | 84 / 98 / 81 / 60 → 80.8 (2 % refused) | 70 / 82 / 77 / 57 → 71.5 | 79 / 97 / 84 / 65 → **81.2** (2 % refused) |
| Phase 2 rewordings (LIBERO-Goal, 300 episodes) | 66.7 | 85.3 (3 % refused) | 78.0 | **90.0** (3 % refused) |

(Refused sentences count as failures. Auto-correct candidates = the 40 original instructions.)

- Typos: +11.5 points (Goal +42): training on misspelled variants works.
- Ordinary rewordings (Phase 2): +11.3 points.
- Hand-written rewordings with phrasing the generator never makes ("light up the stove", "slot the book into the
  rearmost compartment"): no gain (−1.8, within noise). Generated rewordings do not reach new phrasing; this is the
  matcher's job (text test: 95 % mapped correctly).
- **Auto-correct in the simulator** (Phase 3 model): typos 72.0 → 84.2 % (= the original-sentence result, 84.0 %),
  hand-written rewordings 73.2 → 80.8 %, Phase 2 rewordings 66.7 → 85.3 %. It needs no training and works in front
  of any model. Remaining loss: a few sentences are refused (22 of 1100 episodes), e.g. one Goal rewording every time.
- **Final system = Phase 5 model + auto-correct** (12 Dec, `outputs/phase5_robust_new_matcher.log`): typos 84.8 %,
  hand-written rewordings 81.2 %, Phase 2 rewordings 90.0 % — the best on all three tests, but only 0.6–4.7 points
  above the Phase 3 model + auto-correct (within the simulator noise below). With auto-correct the remaining gap to
  the original sentence is 2.7 (typos) and 6.3 (hand-written) points; Long (65 %) is the weakest suite in every test.
- **The simulator is not exactly repeatable.** The same model, task, start and sentence (typo → corrected to the
  original) gave the same outcome as the normal evaluation in 93 / 100 episodes (Phase 3 model) and 79 / 90 (Phase 5
  model, Spatial): GPU batches of different episodes change actions by tiny amounts, which can make a grasp slip.
  Differences of a few points between runs are therefore noise (consistent with the ±4-point binomial margin at
  200 episodes).

### Step 27 — closing the gap to 90 % on the original 40 (13 Dec)

**Where the gap is.** The 3 short suites average 93.8 %; LIBERO-Long (67.0 %) pulls the mean to 87.1 %. One task
dominates: "turn on the stove and put the moka pot on it" 1/20 (Phase 3: 19/20, Phase 4: 0/20). Video: the robot
turns the stove on and grasps the moka pot, then hovers beside the stove holding it until time runs out — a
placement failure, not a language one. It appeared when LIBERO-90 was added (it has two other "moka pot on the stove"
tasks in a different kitchen; likely cause, not proven).

**Fair decision protocol.** LIBERO has 50 start states per task; the reported results use states 0–19. Every choice
in Step 27 is made on states **20–39** (never used for reporting), so we do not tune on the test.

**Option 1 — replan more often (no training).** Execute 4 instead of 8 actions of each 16-step chunk before
predicting again. LIBERO-Long, states 20–39, 200 episodes each:

| Execute per chunk | Long success | moka-pot task |
|---|---|---|
| 8 (default) | **59.5 %** | 3 / 20 |
| 4 | 49.5 % | 2 / 20 |

Worse (−10 points, 7 of 10 tasks lower): the model was trained on smooth 16-step chunks; replanning every 4 steps makes
the motion less consistent. Rejected; the default stays 8. Note: the same model gets 67.0 % on states 0–19 and 59.5 %
on states 20–39 — start states alone move Long by ~7 points.

**Option 2 — fine-tune with Long oversampled** (`scripts/run_step27.sh`, `outputs/regression_lang_all90_ftlong`).
Guards against overfitting: start from the Phase 5 best weights (kept unchanged); keep all 129 tasks and the
rewording/typo training (only Long frames are repeated, ×3, 763,849 → 946,551 samples per epoch); learning rate 3e-5
(1/3 of Phase 5); at most 8 epochs; validation every epoch on held-out demos, overall and Long separately, with the
starting model as epoch 0 (val L1 0.0958, Long 0.1000); early stop after 3 epochs without improvement. Gate: the full
test (4 suites, states 0–19, + LIBERO-90 to catch forgetting) runs only if Long on states 20–39 reaches ≥ 64.5 %
(+5 points over 59.5 %).

Training stopped early after epoch 5 (best = epoch 2, 57 min): train loss fell every epoch (0.0776 → 0.0741) while
validation got slightly worse (all tasks 0.0958 → 0.0960–0.0962, Long 0.1000 → 0.1005–0.1008) — the onset of
overfitting, stopped by the guard. Gate, LIBERO-Long states 20–39, 200 episodes:

| Long task (states 20–39) | Phase 5 model | fine-tuned (Long ×3) |
|---|---|---|
| soup + sauce in basket | 15 | 17 |
| cream cheese + butter in basket | 19 | 19 |
| **stove + moka pot** | **3** | **3** |
| bowl in drawer + close | 18 | 18 |
| two mugs on plates | 11 | 14 |
| book in caddy | 14 | 13 |
| white mug + pudding | 2 | 2 |
| soup + cream cheese in basket | 16 | 15 |
| both moka pots on stove | 14 | 16 |
| mug in microwave + close | 7 | 6 |
| **Long** | **59.5 %** | **61.5 %** (+2, within noise) |

**Gate failed (needed ≥ 64.5 %); the full test was not run and the Phase 5 model stays the final model.** The
moka-pot task is unchanged (3/20): showing the Long demos more often does not fix it, so the problem is not too
little Long training. Together with Phase 3 (40 tasks only: 19/20) this points to interference from the LIBERO-90
data rather than capacity or training time. The fine-tuned weights are kept in `outputs/regression_lang_all90_ftlong`
(not used).

**Crash safety (11 Dec, during the Phase 5 run).** Every simulator test now appends each finished episode to
`progress.jsonl` in its output folder at once (flushed to disk), tagged with the checkpoint path and time. Started
again after a crash, restart or sleep, the same command restores the finished episodes and runs only the rest
(checked: a 3-episode run, then the same test with 5 episodes → "3 of 5 already done, 2 to run"). `run_phase5.sh`
skips finished parts; if training is interrupted after epoch 20 (validation flat since epoch 18) it keeps the best
checkpoint instead of training again.


## 11. Phase 6 — Composition: new combinations of known objects and places (Step 28 →)

### Step 28 — composition test, baseline = the final Phase 5 model (13 Dec)

**Question.** Can the model do commands it never trained on when every piece is known? All 7 commands are in the
LIBERO-Goal kitchen; every object and every place occurs in training, but never in this combination, so no LIBERO
task has these goals. Success tests written as BDDL predicates (`LiberoSim.set_custom_goal`, checked to be false at
the start). The model gets the exact sentence (no auto-correct, which would map it to a known task). Scene + start
positions of a trained task with the same object. Also recorded: which of the 10 TRAINED kitchen goals were reached
("did an old task instead", `watch`). Script `scripts/19_compose_test.py`, start positions 0–19 (report set), 140
episodes, 11.5 min. Model checksum verified unchanged (`outputs/backups/2026-12-13_before_step28/`).

| New command | Seen in training | Success | Failed but did a trained task instead |
|---|---|---|---|
| put the wine bottle on the stove | bottle → cabinet top / rack; stove ← bowl | 0/20 | 8 (bottle on the rack) |
| put the cream cheese on the plate | cheese → bowl; plate ← bowl | 0/20 | 3 (cheese in the bowl) |
| put the cream cheese on the stove | cheese → bowl; stove ← bowl | 0/20 | 19 (cheese in the bowl) |
| put the cream cheese on top of the cabinet | cheese → bowl; cabinet top ← bowl, bottle | 2/20 | 0 |
| put the wine bottle on the plate | bottle → rack / cabinet top; plate ← bowl | 0/20 | 13 (11 rack, 3 cabinet top) |
| open the top drawer of the cabinet | first half of "open the top drawer and put the bowl inside" | 20/20 | 0 |
| open the bottom drawer of the cabinet | middle drawer here; "bottom drawer" only in a LIBERO-90 kitchen | 0/20 | 20 (opened the MIDDLE drawer) |
| **All** | | **22/140 (15.7 %)** | **63** |

**Findings.**
- True new object → place combinations: **2/100 = 2 %**. The model does not compose.
- In 63 of the 118 failures it **did a trained task with the same object instead** (cheese in the bowl, bottle on the
  rack, the middle drawer): the object word selects a memorised behaviour; the place word is largely ignored.
- "open the bottom drawer" → opened the middle drawer 20/20: in this kitchen the model maps "open … drawer of the
  cabinet" to its one trained drawer motion, although "bottom drawer" is a trained phrase in another kitchen.
- "open the top drawer" 20/20 is not real composition: it is the first half of a trained task.
- Videos (2 per command): `outputs/eval/compose_regression_lang_all90/videos/`.

**Next (plan):** Step 29 relabel demos into skills ("pick up X" / "place it on Y", cut at gripper events) → Step 30
train (full + skill sentences, overfitting guards, new folder) → Step 31 run new commands as 2 skills → Step 32
re-run this test (decide on starts 20–39, report on 0–19) + check the 40 tasks / LIBERO-90 do not drop.

### Step 29 — demos cut into skills (13 Dec; no new data, no training)

`scripts/20_skill_segments.py` cuts every pick-and-place demo at the gripper events: **pick** = start (or end of the
previous place) → grasp + lift (eef 3 cm higher, ≤ 25 frames); **place** = lift → release + 8 frames (last place: to
the end). Labels from the sentence: "pick up X" | "place it <where>" ("it", so one place skill is shared by every
object). A demo is used only if its number of grasps equals the number of (object, place) pairs in its sentence.
Output: `<cache_dir>/skills.json` (+ copy in `outputs/skills/`), the cache episodes are not changed.

| | |
|---|---|
| Demos cut | **4191 / 5652 (74 %)** → 8724 skill pieces |
| Skipped: not pick-and-place (open / close / turn on / push / "… and close it", "both moka pots") | 1232 demos (keep only their full sentence) |
| Skipped: grasp count ≠ sentence (re-grasps) | 229 demos |
| Pick skills / place skills | 39 / 25 |
| Place skills seen with ≥ 2 different objects | **13 of 25** |

Variety of the place skills used by the composition test: on the plate 18 objects, in the basket 11, in the tray 8,
on top of the cabinet 6 (incl. the wine bottle), on the stove 4 (bowl, frying pan, moka pots), in the bowl 1, on the
rack 1. Check: 20 videos with the skill label drawn on every frame (`outputs/skills/check_videos/`, LIBERO-40 demos;
the LIBERO-90 raw videos are no longer on disk) + frames at the cut points (`outputs/skills/cut_check.png`): at the
pick → place cut the object is grasped and lifted; at place → pick the first object is released.

### Step 30 — training with full sentences + skill sentences (started 14 Dec, 00:00)

Same model (7.84 M), same recipe and the same train/val split as Phase 5, trained from scratch; the only change is
the data: the 8,724 skill pieces of Step 29 are added as extra samples with their own sentences.

| | Phase 5 (final model) | Step 30 |
|---|---|---|
| Sentences | 113 task sentences | 113 task + **64 skill sentences** (39 "pick up X", 25 "place it <where>") |
| Language bank | `lang_bank.npz` | `lang_bank_skills.npz`: the 113 old rows copied (checked identical) + 64 new rows × 64 rewordings/typos; 0 test sentences leaked |
| Training samples / epoch | 763,849 | 1,295,770 (531,921 skill samples) |
| Skill sample | — | same frames as the demo, skill sentence; future actions past the end of the piece masked (like past the episode end) |
| Validation | 564 held-out demos, full sentences | the same + their skill pieces (58,749 samples), scored separately |
| Best checkpoint | lowest val L1 | lowest mean of the full-sentence and the skill val L1 (both must stay good) |
| Schedule | 40 epochs, eval every 2, patience 10 | 28 epochs (each 1.7× longer), eval every 2, patience 8 |

Checks before training: every skill sample has the right frames, sentence row and mask (110 pieces checked); 2-epoch
smoke test on 80 demos ran. **Test-time switch** ("pick up X" → "place it Y", `ita/eval/rollout.py: advance_plan`):
gripper closed and hand 3 cm above where it closed (or 24 steps after closing), checked every 8-step chunk. Replayed on
300 real demos it switches on average 3 steps after the Step 29 cut point, always within one chunk, never missed or
extra. Tests (`scripts/run_step30_eval.sh`): composition test as skills / as whole sentence (decision set: starts
20–39, report set: 0–19) + 3 trained kitchen tasks run as skills (controls) + the 4 suites and LIBERO-90 (starts 0–19).


**Interrupted:** Windows Update restarted the laptop at 02:29 (14 Dec) during epoch 9. Epochs 2–8 had all improved:

| Epoch | val L1, full sentences | val L1, skill pieces | Phase 5 at the same epoch |
|---|---|---|---|
| 2 | 0.1025 | 0.0986 | 0.1049 |
| 4 | 0.0983 | 0.0957 | 0.0997 |
| 6 | 0.0968 | 0.0947 | 0.0976 |
| 8 | 0.0965 | 0.0946 | 0.0966 (its best: 0.0959, epoch 18) |

The epoch-8 checkpoint is kept as `outputs/regression_skills_all90_ep8/` and tested below.

### Step 31 — new commands run as skills (epoch-8 skill model, decision set: start positions 20–39)

Same 7 commands as Step 28, all three models on the SAME start positions 20–39 (`scripts/19_compose_test.py`).

| New command | Phase 5 model, whole sentence | Skill model, whole sentence | **Skill model, 2 skills** |
|---|---|---|---|
| put the cream cheese on top of the cabinet | 2/20 | 6/20 | **16/20** |
| put the wine bottle on the plate | 0/20 | 2/20 | **6/20** |
| put the wine bottle on the stove | 0/20 | 0/20 | 0/20 |
| put the cream cheese on the plate | 0/20 | 0/20 | 0/20 |
| put the cream cheese on the stove | 0/20 | 0/20 | 0/20 |
| **New object → place combinations** | **2/100 (2 %)** | **8/100 (8 %)** | **22/100 (22 %)** |
| open the top drawer of the cabinet (whole sentence in all) | 17/20 | 16/20 | 16/20 |
| open the bottom drawer of the cabinet (whole sentence in all) | 0/20 | 0/20 | 0/20 |
| **All 7 commands** | 19/140 (13.6 %) | 24/140 (17.1 %) | **38/140 (27.1 %)** |
| Failed but did a trained task instead | 69 | 45 | 45 |
| Picked up + lifted the named object (skills mode) | — | — | **100/100** |

Controls (trained kitchen tasks run as 2 skills; Phase 5 whole-sentence rate on starts 0–19 in brackets): bowl → stove
18/20 (95 %), cream cheese → bowl 17/20 (100 %), wine bottle → rack **5/20** (90 %; 14 of 15 failures put the bottle
on top of the cabinet instead).

**Findings.**
- Composition 2 % → 22 %: the skill labels alone give 8 %, running the command as two skills gives 22 %.
- The pick skill is solved: 100/100 on new commands, 160/160 including the controls — the named object is always
  grasped; "did an old task instead" falls from 69 to 45 (wine bottle → plate: 16 → 3).
- The place skill is the bottleneck and is biased towards frequent places: "place it on the rack" (seen with 1
  object) sends the bottle to the cabinet top (363 training pieces) in 14/20; stove and plate never work with the
  cheese / bottle; cheese → stove still ends in the bowl (18/20). Part of the cabinet-top success may be this bias.
- Drawers (not pick-and-place) unchanged.

**Report set (start positions 0–19), epoch-8 skill model** (Step 28 = final Phase 5 model, whole sentence, same starts):

| New command | Step 28 (Phase 5) | Skill model, whole sentence | **Skill model, 2 skills** | Picked + lifted (2 skills) |
|---|---|---|---|---|
| put the cream cheese on top of the cabinet | 2/20 | 4/20 | **12/20** | 20/20 |
| put the wine bottle on the plate | 0/20 | 0/20 | **5/20** | 20/20 |
| put the wine bottle on the stove | 0/20 | 0/20 | 0/20 | 20/20 |
| put the cream cheese on the plate | 0/20 | 0/20 | 0/20 | 20/20 |
| put the cream cheese on the stove | 0/20 | 0/20 | 0/20 (16 in the bowl) | 20/20 |
| **New object → place combinations** | **2/100 (2 %)** | **4/100 (4 %)** | **17/100 (17 %)** | **100/100** |
| open the top drawer of the cabinet (whole sentence in all) | 20/20 | 18/20 | 18/20 | — |
| open the bottom drawer of the cabinet (whole sentence in all) | 0/20 | 0/20 | 0/20 | — |
| **All 7 commands** | 22/140 (15.7 %) | 22/140 (15.7 %) | **35/140 (25.0 %)** | |
| Failed but did a trained task instead | 63 | 44 | 39 | |

Controls on starts 0–19 (trained tasks run as 2 skills; Phase 5 whole sentence in brackets): bowl → stove 19/20
(95 %), cream cheese → bowl 14/20 (100 %), wine bottle → rack **1/20** (90 %); all 60 picked + lifted.

**Findings (report set).** Confirms the decision set: composition 2 % → **17 %** (decision set 22 %), the gain comes
mainly from running the command as two skills (whole sentence only 4 %). Picking is solved (160/160 incl. controls).
The place skill is the bottleneck: it works for the cabinet top and partly the plate, never for the stove with a new
object, and "place it on the rack" fails even for the trained bottle (1/20) → place skills seen with few objects are
weak / pulled towards frequent places.
Logs: `outputs/step30_eval_run.log`; results `outputs/eval/compose_regression_skills_all90_ep8{,_skills}/`.

### Step 32 — do the old tasks still work? (epoch-8 skill model, starts 0–19, whole sentences)

| Suite | Phase 5 final model | Skill model (epoch 8) | Change |
|---|---|---|---|
| LIBERO-Spatial | 90.0 % | 77.5 % | −12.5 |
| LIBERO-Object | 97.5 % | 95.5 % | −2.0 |
| LIBERO-Goal | 94.0 % | 89.0 % | −5.0 |
| LIBERO-Long | 67.0 % | 58.5 % | −8.5 |
| **Mean, original 40 tasks** | **87.1 %** | **80.1 %** | **−7.0** |
| **LIBERO-90 (1800 episodes)** | **90.3 %** | **86.6 %** | **−3.7** |

Results: `outputs/eval/regression_skills_all90_ep8_<suite>/`, logs `outputs/step30_eval_<suite>.log`.
Largest drops: Spatial "bowl in the top drawer" 90 → 60 %, "bowl on the stove" 100 → 70 %; Goal "push the plate"
95 → 75 %, "cream cheese in the bowl" 100 → 75 %.

**Decision.** The skill model loses 7 points on the original 40 tasks and 3.7 on LIBERO-90, so the **Phase 5 model
stays the final model**; the skill model is reported as the composition experiment (2 % → 17 % on new combinations).
**Caveat:** the skill model was stopped at epoch 8 by a Windows restart (Phase 5's best was epoch 18, and its val L1
was the same as Phase 5's at epoch 8), so part of the drop may be unfinished training rather than the skill data. A
full 28-epoch run would separate the two (not run).

### Step 30b — full 28-epoch skill training on the lab GPU server (14 Dec, started 23:48)

Same command as Step 30 (all settings, data, split identical — the server's `split.json` was checked equal to the
laptop's, demo for demo), run to the end on the lab server (ai-lab-0: NVIDIA RTX PRO 6000 Blackwell, 96 GB, shared).
Out: `outputs/regression_skills_all90_full/` (on the server; copied back for testing).

**Speed fix `--data-on-gpu`** (`ChunkDataset.to(device)`): the batches were built on the CPU (GPU load ~10 %, server
CPUs shared with other users), so the whole feature cache (5.8 GB) is now kept on the GPU and batches are gathered
there. Checked on 2632 samples: every batch tensor **bit-identical** to the CPU version (training batches with their
random views / sentence variants, and validation batches). Without the flag nothing changes (laptop).

| Epoch 2 | Laptop (Step 30) | Server, `--data-on-gpu` |
|---|---|---|
| Time | 30.5 min | **7.1 min (4.3×)** |
| Full-sentence val L1 | 0.1025 | 0.1024 |
| Skill val L1 | 0.0986 | 0.0984 |

**Training curve (server, full run).** Early stop at epoch 20 (no better score for 8 epochs); best = **epoch 12**,
70.7 min in total (laptop estimate ~7 h).

| Epoch | 2 | 4 | 6 | 8 | 10 | **12** | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Full-sentence val L1 | 0.1024 | 0.0985 | 0.0970 | 0.0965 | 0.0963 | **0.0963** | 0.0965 | 0.0966 | 0.0968 | 0.0967 |
| Skill val L1 | 0.0984 | 0.0957 | 0.0948 | 0.0944 | 0.0944 | **0.0943** | 0.0947 | 0.0949 | 0.0950 | 0.0949 |

Phase 5 best: 0.0959 (epoch 18). The epoch-8 laptop model: 0.0965 / 0.0946. So the full run improves the validation
error only a little (0.0965 → 0.0963); whether this changes the robot results is tested next
(`scripts/run_step30b_eval.sh`, model copied back to `outputs/regression_skills_all90_full/`, checksum verified; server
log `outputs/step30b_server_train.log`).

**Robot tests of the full model (laptop, 15 Dec 01:00–07:00, `scripts/run_step30b_eval.sh`, log `outputs/step30b_eval_run.log`).**

Old tasks (starts 0–19, whole sentences):

| Suite | Phase 5 final model | Skill model, epoch 8 | **Skill model, full (epoch 12)** |
|---|---|---|---|
| LIBERO-Spatial | 90.0 % | 77.5 % | 81.5 % |
| LIBERO-Object | 97.5 % | 95.5 % | **99.0 %** |
| LIBERO-Goal | 94.0 % | 89.0 % | 90.0 % |
| LIBERO-Long | 67.0 % | 58.5 % | 55.5 % |
| **Mean, original 40 tasks** | **87.1 %** | 80.1 % | **81.5 %** |
| **LIBERO-90 (1800 episodes)** | **90.3 %** | 86.6 % | **89.9 %** |

New object → place combinations (5 commands × 20):

| | Phase 5, whole sentence | Epoch 8, whole | Epoch 8, 2 skills | Full, whole | **Full, 2 skills** |
|---|---|---|---|---|---|
| Report set (starts 0–19) | 2 % | 4 % | 17 % | 9 % | **14 %** |
| Decision set (starts 20–39) | 2 % | 8 % | 22 % | 9 % | **19 %** |
| Picked + lifted (2 skills) | — | — | 100 % | — | **100 %** (200/200) |

Controls as 2 skills (0–19 / 20–39): bowl → stove 19 / 19, cream cheese → bowl 14 / 16, wine bottle → rack 0 / 2 (of 20).

**Findings.**
- Training to the end brings **LIBERO-90 back to the Phase 5 level** (89.9 % vs 90.3 %) and helps Spatial (+4) and
  Object (+3.5), but the **original 40 tasks stay 5.6 points lower** (81.5 % vs 87.1 %): the drop is in Long (−11.5)
  and Spatial (−8.5). So the epoch-8 drop was partly unfinished training, partly a real cost of the skill data.
- Composition is unchanged by longer training (14–19 % as 2 skills, within noise of 17–22 %); the whole sentence
  improves 4–8 % → 9 %. Picking is solved (200/200); placing on places seen with few objects is the bottleneck
  (stove / plate with cheese, rack: 0–2 / 20).
- **Decision:** the Phase 5 model stays the final model for the 40 tasks; the full skill model is the composition
  model (best used only for new commands, e.g. via the known-task check). Next improvement must target the PLACE
  skill (balancing rare places, wrist-camera dropout, patch features), not training length.
