# Experiment log — From Instruction to Action

Every experiment we ran, with its setup, exact command, result, and output files, kept so every result can
be traced from this file alone. Negative and inconclusive results are included. Numbers are copied from the
`results.json` files listed in each entry.

> Last updated: 25 Dec 2026. Version 1: §0–14 (final model §11 Step 35, camera helper §12, V10 / V11 §13–14).
> Version 2: from §15 on (release 2.0.0: end of §23).

## Final results of version 2.0.0 (25 Dec 2026)

| Test (house simulation, no helper) | Stage 1 model | Version 2.0.0 |
|---|---|---|
| Main test: known and new rooms, trained and never-trained combinations | 85.8 % (1,372/1,600) | **95.5 %** (1,540/1,612) |
| Hard groups: turning, look-alikes, lying objects, second task, swapped words, many objects, own stop | - | **91.9 %** (1,485/1,616) |

Model: `v2_full2`, step 30,000, 22.8 M parameters. All groups, objects and failures are at the end of §23. Version 1 used another
benchmark (LIBERO), so its numbers below cannot be compared with these.

## Final results of version 1 (17 Dec 2026)

| System | 40 tasks | LIBERO-90 | 9 held-out new object → place commands (report / decision starts) |
|---|---|---|---|
| Phase 5 (`regression_lang_all90`) | 87.1 % | 90.3 % | 0.6 % |
| **Final model** (`regression_avg_v4a_a70` = 0.3 × Phase 5 + 0.7 × fine-tuned v4a epoch 4) | **85.25 %** | **89.8 %** | **37.2 % / 38.9 %** |
| Final model + camera helper, 3 rules (place, held check, release) | 85.25 % (off) | 89.8 % (off) | **67.2 % / 66.1 %** |
| Final model + camera helper, 6 rules | 85.25 % (off) | 89.8 % (off) | 67.8 % / 68.9 % |

Path: §11 Steps 28–35 (skills, generated demonstrations, contrast pairs, weight averaging), §12 Step 36 (camera
helper, failure analyses, ablation). Variants that did not beat the final model: Steps 35c–i and §13–14.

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

### Step 33 — one model for both: old tasks at the Phase 5 level AND composition (15 Dec, lab server)

**Problem.** The skill model composes (14–19 %) but loses 5.6 points on the original 40 tasks (mostly Long, −11.5);
the user wants ONE model, not Phase 5 + skill model. Likely cause: the skill pieces are +70 % extra samples (41 % of
every epoch), all short, so the full-sentence and especially the long tasks get a smaller share of training.
Two runs side by side on the server (`--data-on-gpu`), new folders, the Phase 5 model only read (copy, checksum checked):

| Run | What | Settings | Out |
|---|---|---|---|
| **A — fine-tune Phase 5** | start from the final model (87.1 %), teach the skills gently | `--init-from outputs/regression_lang_all90/best.pt --skills --lr 3e-5`, ≤ 8 epochs, val every epoch, stop after 3 without improvement (Step 27 guards) | `outputs/regression_skills_ft_phase5` |
| **B — smaller skill share** | from scratch, skill pieces only 25 % of each epoch (new random part every epoch, `--skill-share`, new), Long frames ×2 | `--skills --skill-share 0.25 --oversample-long 2`, 28 epochs, val every 2, patience 8 | `outputs/regression_skills_share25_long2` |

Goal: 40 tasks ≈ 87 % AND composition ≥ ~14 % in one model. Testing (laptop): first LIBERO-Long + Spatial (where the
drop is) and composition, then the full test only for the winner.

**Quick test, decision set (start positions 20–39), `scripts/run_step33_quick.sh`.** Phase 5 reference on the same starts:
Long 59.5 % (Step 27), Spatial 80.5 % (run here), composition 2 % (Step 31).

| Run A — fine-tuned Phase 5 (best epoch 4) | Phase 5 | Run A |
|---|---|---|
| New object → place combinations (2 skills) | 2 % | **21 %** (cheese → cabinet top 16, cheese → stove **4**, cheese → plate **1**, bottle → plate 0, bottle → stove 0) |
| LIBERO-Long | 59.5 % | 54.5 % (−5.0; two mugs 5 vs 11, both moka pots 9 vs 14, mug + pudding 7 vs 2) |
| LIBERO-Spatial | 80.5 % | **80.5 %** (equal) |
| Picked + lifted / controls | — | 100/100; bowl → stove 20, cheese → bowl 17, bottle → rack 3 (of 20) |

First successes ever for cheese → stove and cheese → plate. Fine-tuning keeps Spatial (the from-scratch skill model lost
8.5 there) and halves the Long loss (−5 vs −11.5).

**Run B — same quick test (decision starts 20–39):** composition **17 %** (cheese → cabinet top 10, bottle → plate 5,
cheese → plate 2, cheese → stove 0, bottle → stove 0), LIBERO-Long **55.5 %** (−4.0 vs 59.5), LIBERO-Spatial **82.0 %**
(+1.5 vs 80.5). So A and B end about equal: both keep Spatial, both lose ~4–5 points on Long, A composes a bit more
(21 vs 17 %). Neither changes the picture of Step 31: without new data, composition stays at ~20 %.

**Run A2 (started 15 Dec 09:56):** same as A, plus LIBERO-Long frames ×3 per epoch (`--oversample-long 3`), to close
A's −5 on Long. Out `outputs/regression_skills_ft_phase5_long3`.

### Step 34 — generated demos for new combinations, all environments (15 Dec, lab server)

**Goal (set 15 Dec):** ONE model, > 85 % on everything trained (40 tasks + LIBERO-90) AND > 85 % on new object → place
combinations in several environments. Steps 30–33 showed the bottleneck is data: the robot always picks the right
object (100 %), but a place skill seen with 1–4 objects does not transfer to a new object.

**Pipeline (all on the lab server: simulator installed there too, same versions as the laptop).**
1. `ita/data/scripted.py` — a scripted pick-and-place robot that reads object positions and real sizes (collision
   geometry; LIBERO's own size fields are defaults) from the simulator and drives the same 7-D delta actions as the human
   demos: above object → grasp (boxes across the short side, bottles near the top, bowls / mugs at the rim) → lift →
   above place (object centre over the target) → release 2 cm above the surface → up. On LIBERO's own 96 single
   pick-and-place tasks: 39 % → **59 %** after two fixes (object-centred release; release above a container's rim);
   50 tasks 3/3. Drawers / microwave (need opening), frying pan, standing books: not handled.
2. `scripts/21_compose_candidates.py` — every NEW (object, receptacle) pair in each of the 23 scenes (not the goal of
   any of the 130 tasks; unambiguous names only) tried 4× by the scripted robot: **34 new combinations, 22 doable**
   (≥ 50 %) in 9 scenes. LIBERO scenes are sparse (2–5 objects), so most in-scene combinations are already tasks.
3. `scripts/23_compose_plan.py` — **held-out TEST: 9 combinations in 9 environments** (Goal kitchen ×2, Spatial
   kitchen, kitchens 5 and 10, living room 6, studies 1, 3, 4); never generated, never trained, their sentences never in
   the language bank (checked: 0); each test object is moved elsewhere in training and each test place receives other
   objects. One candidate ("put the wine bottle on top of the cabinet", kitchen 4) was dropped: it is word for word a
   trained task of another kitchen. **12 combinations generated.** New bank `lang_bank_gen.npz` = the 177 skill-bank
   rows (unchanged) + 13 new sentences × 64 variants.
4. `scripts/22_generate_demos.py` — scripted demos from random placements (LIBERO's sampler, not the fixed start
   states), kept only if the simulator's success test passes, encoded right away (same DINOv2 + 4 views):
   `<cache>/episodes/ep2NNNN.npz`, 30 per combination (360 demos, ~1.1 MB each).
5. Training `--gen` (`07_train_policy.py`): generated demos go to TRAINING only (validation = the human demos, still
   comparable with Phase 5), full sentence + pick / place skill pieces; `--oversample-gen N`.
6. `scripts/24_compose_test_v2.py` — the 9 held-out combinations × 20 starts (fixed LIBERO starts of each scene).

**Round 1 result** (fine-tuned Phase 5 + 360 generated demos; the run was killed after epoch 2 — server RAM full
because generation, a test and training ran at once; the epoch-2 checkpoint is tested). Held-out test v2, starts 0–19:

| Held-out combination | Phase 5 (final) | Round 1, whole sentence | Round 1, 2 skills |
|---|---|---|---|
| Study 1: yellow-white mug → left caddy compartment | 0/20 | 19/20 | **20/20** |
| Study 4: black book → top of the shelf | 0/20 | 0/20 | **10/20** |
| Kitchen 10: chocolate pudding → top of the cabinet | 0/20 | 0/20 | 3/20 |
| Study 3: white mug → back caddy compartment | 0/20 | 4/20 | 3/20 |
| Living room 6: chocolate pudding → plate | 1/20 | 0/20 | 1/20 |
| Kitchen 5: ketchup → plate | 0/20 | 0/20 | 1/20 |
| Goal kitchen: cream cheese → stove / wine bottle → plate; Spatial: cookie box → stove | 0/60 | 0/60 | 0/60 |
| **All 9** | **1/180 (0.6 %)** | **23/180 (12.8 %)** | **38/180 (21.1 %)** |

Picked + lifted (2 skills): 180/180. Videos: cream cheese → stove = hovers above the cheese without grasping (two
grasp styles, human vs scripted, after only 2 epochs); ketchup → plate = grasps, then carries it to the cabinet (the
only generated ketchup demo in that kitchen went to the cabinet top: the object word still decides the place).
Generated demos DO create composition where the generated data is close (other mugs into the same caddy's other
compartments → 95–100 %); the kitchens need more objects per place → round 2.

**Round 2** (started 15 Dec 12:10): generation of 98 combinations in the 46 scenes with extra objects stalled after
89 combinations (workers at ~20 % CPU, no new demo for 30 min; stopped, kept every finished demo): **1062 generated
demos, 103 combinations, 57 sentences**. Training: same recipe as round 1, generated ×2, Long ×3
(`outputs/regression_gen_v2_ft`).

**Round 2 result** (best = epoch 6 of 8; val L1 0.0962, Long 0.1013, skill 0.0949 — old-task numbers held). Held-out
test v2, starts 0–19, with a new honest measure: did the OBJECT rise 3 cm (`LiberoSim.track`; the old "picked + lifted"
only checked that the hand closed and rose, which also counts a missed grasp):

| Held-out combination | Round 2, 2 skills | object lifted | Round 2, whole sentence | object lifted |
|---|---|---|---|---|
| Study 1: yellow-white mug → left compartment | 17/20 | 17 | 17/20 | 17 |
| Study 4: black book → top of the shelf | 12/20 | 12 | 0/20 | 0 |
| Kitchen 10: chocolate pudding → top of the cabinet | 2/20 | 2 | 7/20 | 12 |
| Study 3: white mug → back compartment | 4/20 | 12 | 3/20 | 14 |
| Kitchen 5: ketchup → plate | 0/20 | 18 | 1/20 | 17 |
| Living room 6: chocolate pudding → plate | 0/20 | **20** | 0/20 | **20** |
| Goal kitchen: cream cheese → stove | 0/20 | 9 | 0/20 | 13 |
| Goal kitchen: wine bottle → plate | 0/20 | 9 | 0/20 | 9 |
| Spatial kitchen: cookie box → stove | 0/20 | 13 | 0/20 | 12 |
| **All 9** | **35/180 (19.4 %)** | 112 | **28/180 (15.6 %)** | 114 |

(The round-2 epoch-2 checkpoint scored 44/180 = 24.4 % as 2 skills.) Two separate failures: grasping (only ~62 % of
objects really lifted; flat boxes and the bottle worst) and placing (pudding lifted 20/20 but 0 on the plate).
**Correction:** earlier "picked + lifted 100 %" numbers (Steps 31–33) measured the hand, not the object; a missed grasp
counted as picked.

**Check A — can the model even do the generated combinations it was TRAINED on?** Round 2 on the 12 round-1
combinations (original scenes, 30 demos each in training), 2 skills, starts 0–19: **93/240 = 38.8 %** (object lifted
161/240), although the scripted robot does them ~100 %. So the main loss is imitation, not composition: the model does
not learn the generated demos well (short gentle fine-tune, generated data ~15 % of samples, 8 demos per round-2
combination). Held-out (19 %) is ~20 points below trained (39 %): that part is the composition gap.

**Round 3 (started 15 Dec ~13:35):** clean regeneration of all 110 combinations, **20 demos each**, with two controller
fixes (no hand turn for round objects — the human demos turn 2–5°, the old scripted bottle grasp turned 79°; release
1.2 cm instead of 2 cm above the surface, tall bottles tipped over). Scripted robot on LIBERO's 96 tasks after the fixes:
167/288 (before 170/288, same). Stored with 1 view per frame (the dataset repeats it to 4) for the disk (99 % full).
Training **from scratch** on human + generated demos (generated no longer a small fine-tuning extra), two sizes side by
side: d_model 256 × 4+4 layers (7.84 M, as Phase 5) and a wider model (`--d-model`, `--layers`), to see whether model
size limits learning everything at once.

Round 3 generation: **2022 demos** (110 combinations, 59 sentences) in 37.7 min. The laptop lost the connection after
that (~10 h idle overnight), so the trainings only started 16 Dec 00:59 (server time 23:59 UTC): from scratch, normal
size (`outputs/regression_gen_v3_scratch`) and d_model 384 (`outputs/regression_gen_v3_scratch_d384`), side by side.
From now on the tests run on the server by themselves after the trainings (`~/pipeline_v3.sh`: held-out 2 skills +
whole sentence, trained-combination check, 4 suites + LIBERO-90, starts 0–19). Checked first: `08_eval_sim.py` runs on
the server (Phase 5, LIBERO-Goal, 1 start per task: 9/10).

**Round 3 training** (from scratch, human + skills + 2022 generated demos, Long ×2; both sizes side by side, ~6 min per
epoch each on the server):

| Epoch | normal (7.84 M): val L1 / Long / skill | bigger (d_model 384, 17.27 M): val L1 / Long / skill |
|---|---|---|
| 2 | 0.1013 / 0.1038 / 0.0977 | 0.0990 / 0.1019 / 0.0961 |
| 4 | 0.0979 / 0.1025 / 0.0951 | 0.0964 / 0.1018 / 0.0942 |
| 6 | 0.0968 / 0.1018 / 0.0946 | **0.0961 / 0.1017 / 0.0942** (best) |
| 10 | **0.0964 / 0.1022 / 0.0943** | 0.0970 / 0.1035 / 0.0953 |
| 14 | 0.0965 / 0.1036 / 0.0947 | 0.0979 / 0.1042 / 0.0964 (stop) |

The bigger model learns faster and then overfits (train loss 0.0616 → 0.0481 while val rises); early stop keeps epoch 6.

**Bigger model, held-out test v2 (2 skills, starts 0–19): 49/180 = 27.2 %** (best so far; object lifted 109/180).
Goal kitchen for the first time: cream cheese → stove **8/20** (every lifted cheese ended on the stove: the grasp is the
limit there), wine bottle → plate **9/20**; study 1 mug 16/20, study 4 book 12/20, study 3 mug 3/20, kitchen 10 pudding →
cabinet 1/20; cookie box → stove, pudding → plate, ketchup → plate 0/60 although 40/60 lifted (placing on the plate in
living room 6 / kitchen 5 fails).

Bigger model, whole sentence: **48/180 = 26.7 %** (goal kitchen cream cheese → stove **12/20**, wine bottle → plate
**11/20**, study 1 mug 19/20, study 3 mug 4/20, book 0/20, pudding → cabinet 1/20, pudding → plate 1/20, ketchup → plate
0/20, cookie box → stove 0/20). 2 skills and whole sentence give the same total, but differ per scene (book → shelf only
works as 2 skills; the kitchens work better as the whole sentence).

**Trained generated combinations (check A), bigger model, 2 skills: 98/240 = 40.8 %** (round 2: 38.8 %; object lifted
164/240). 2.5× more and cleaner demos, training from scratch and 2.2× the parameters barely changed how well the model
imitates the scripted demos (the scripted robot itself: ~100 %). So the limit is not data quantity or model size but
the imitation of the scripted motion (grasp misses ~1 in 3; imprecise placing in some scenes). Fixing that (e.g. the
policy practising in the simulator with corrections) is a multi-day project → left as future work.

Old tasks, bigger model: **LIBERO-Spatial 73.0 %** (Phase 5: 90.0 %). During the next suite another user's jobs (33 GB)
plus ours (27.6 GB) filled the server's RAM (61/62 GB): our tests were stopped (nothing was killed) and restarted with
6 workers and a wait-until-20-GB-free guard (`~/pipeline_v3b.sh`).

Old tasks, bigger model, continued: **LIBERO-Object 96.0 %** (Phase 5: 97.5 %). LIBERO-Goal (first 100 episodes)
shows **interference**: "put the cream cheese in the bowl" **0/20** (Phase 5 20/20), "open the middle drawer" 6/20
(20/20), "put the bowl on the stove" 10/20 (19/20), "put the wine bottle on top of the cabinet" 8/20 (17/20). The
Goal kitchen is where most generated demos are (cream cheese and wine bottle to plate / stove / cabinet / rack): the
new combinations overwrite the trained behaviour in the same scene (catastrophic interference). So the from-scratch
models trade old-task accuracy for composition. Queued next: the 40 tasks for the round-2 model (fine-tuned from Phase 5,
small generated share; 24.4 % held-out at epoch 2) — possibly the best single compromise.

**Round 3, old tasks (starts 0–19) and held-out, final:**

| | Phase 5 (final) | Round 3 bigger (d384) | Round 3 normal |
|---|---|---|---|
| LIBERO-Spatial | 90.0 % | 73.0 % | 59.5 % |
| LIBERO-Object | 97.5 % | 96.0 % | (running) |
| LIBERO-Goal | 94.0 % | **43.5 %** | |
| LIBERO-Long | 67.0 % | **34.0 %** | |
| **Mean, 40 tasks** | **87.1 %** | **61.6 %** | |
| Held-out new combinations, 2 skills / whole | 0.6 % | 27.2 % / 26.7 % | 16.1 % / 14.4 % |

Training from scratch with the generated demos as a large share damages the old tasks badly (87.1 → 61.6 %), most in
the Goal kitchen (where most generated demos are) and in the long tasks. Round 3 is not a candidate for the final model.
The bigger model beats the normal one on everything (old tasks AND composition): capacity helps, but does not remove
the interference.

Round 3 normal model, rest: LIBERO-Object 96.0 %, Goal **28.0 %**, Long **30.0 %** → 40-task mean **53.4 %**; trained
generated combinations 81/240 = **33.8 %**. **Round 2 (fine-tuned from Phase 5, generated ×2), LIBERO-Goal: 57.0 %**
(Phase 5 94.0 %): even the gentle fine-tune shows the interference in the Goal kitchen.

**Main finding of Step 34.** Whenever the same object in the same scene gets several destinations in training (cream
cheese → bowl from the human demos, → plate / cabinet / rack from the generated ones), the policy often goes to the wrong
one: the action depends mostly on the object (and scene), the place words are followed weakly. New-combination data
therefore competes with the trained tasks of the same scene instead of adding to them — consistent with Step 28 ("did
the old task instead"), the plate / stove failures and these old-task drops. A fix needs stronger language grounding
(e.g. patch features so the place word can attend to a location; training with on-policy corrections), not more data
or a bigger model alone.

**Round 2 (fine-tuned from Phase 5, epoch-2 checkpoint), old tasks:** Spatial **82.5 %**, Object **99.0 %**, Goal **57.0 %**,
Long **62.0 %** → 40-task mean **75.1 %**.

### Step 34 — final comparison and decision (16 Dec, ~04:30)

| Model | Spatial | Object | Goal | Long | **40 tasks** | **Held-out new combinations (9 envs)** |
|---|---|---|---|---|---|---|
| **Phase 5 (final model)** | 90.0 | 97.5 | 94.0 | 67.0 | **87.1 %** | 0.6 % |
| Round 2: fine-tuned + 1062 generated (×2) | 82.5 | 99.0 | 57.0 | 62.0 | **75.1 %** | 24.4 % (2 skills) |
| Round 3 bigger (d384, 17.3 M), from scratch + 2022 generated | 73.0 | 96.0 | 43.5 | 34.0 | 61.6 % | **27.2 %** / 26.7 % (whole) |
| Round 3 normal (7.84 M), from scratch + 2022 generated | 59.5 | 96.0 | 28.0 | 30.0 | 53.4 % | 16.1 % / 14.4 % |

**Decision.** No model reaches both goals (≥ 85 % old tasks and ≥ 85 % new combinations): every gain in composition
costs old-task accuracy, most in the Goal kitchen and the long tasks (interference, see the main finding above).
**Phase 5 stays the final model.** The composition work (0.6 % → 24–27 % on 9 held-out combinations in 9
environments; up to 95 % for a study combination and 55–60 % for the kitchen plate / stove) is reported as the main
experiment, round 2 as the best compromise. LIBERO-90 was not run for these models (they are not final; the shared
server was freed). Experiments stopped here.

Everything from the server (logs, compose plans / candidates, all eval results, the 5 models) is copied to the laptop:
`outputs/server_step33_34/`, `outputs/regression_gen_*`.

### Step 35 — contrast pairs: same start, same object, different places (16 Dec, lab server)

**Why.** Step 34's main finding: the policy links "this object in this scene" to one place and follows the place words
weakly. Contrast pairs remove that shortcut: from ONE saved simulator state, the scripted robot moves the SAME object to
2–4 DIFFERENT places, so the demos of a start share the exact first frame (checked: state and DINOv2 features identical,
difference 0.0) and differ only in the sentence and the actions.

**Data** (`scripts/26_contrast_pairs.py`, plan `outputs/compose/plan_contrast.json`). 46 (scene, object) groups with
≥ 2 doable places, 113 places; 19 of them are ORIGINAL LIBERO places of that object (e.g. "put the cream cheese in the
bowl" next to plate / cabinet / wine rack: the task that was forgotten in Step 34). Same test-safety filters as Step 34
(no held-out combination, no held-out (object type, place type) pair, no held-out sentence; all sentences already in
`lang_bank_gen.npz`, bank unchanged). 12 kept starts per group (a start is kept when ≥ 2 places succeed); episodes
`ep26000 + 50·group + 4·start + place`. Smoke test: 2 groups × 2 starts, 14/14 demos succeeded.

**Training** (both fine-tuned from a copy of Phase 5, lr 3e-5, 4 epochs, every epoch kept, Long ×3, all generated demos of
rounds 1–3 + the contrast pairs, training only):
- **v4a**: generated frames ×1 (human demos weigh more → protect the old tasks);
- **v4b**: generated frames ×2 (same as round 2 → shows what the contrast pairs add).

**Tests** (report starts 0–19, as in Step 34): epoch 2 and epoch 4 of each: held-out new combinations (2 skills) + the 4
suites. Pipeline `~/logs/pipeline_v4.sh` on the server.

**Generation:** 1025 contrast demos in 32.8 min (46 groups; most 12/12 starts with every place succeeding; 0 for
"ketchup in the top drawer" (closed drawer), the three study-3 white-mug groups ("to the right of the caddy" fails) and
2 alphabet-soup groups). 3047 generated demos in total. v4b was killed once by the out-of-memory killer (other users
started ~15 GB of jobs during a test) after epoch 1; restarted from Phase 5 at 10:00 (`regression_gen_v4b_killed` kept).

**v4a, epoch 2** (val L1 0.0962 vs Phase 5 0.0958):

| Model | Spatial | Object | Goal | Long | **40 tasks** | **Held-out new (2 skills)** |
|---|---|---|---|---|---|---|
| Phase 5 | 90.0 | 97.5 | 94.0 | 67.0 | **87.1 %** | 0.6 % |
| Round 2 (ep 2) | 82.5 | 99.0 | 57.0 | 62.0 | **75.1 %** | 24.4 % |
| **v4a ep 2 (contrast pairs, gen ×1)** | 78.5 | 97.0 | 70.0 | 64.5 | **77.5 %** | 21.1 % (lifted 103/180) |

Goal per task: cream cheese → bowl **75 %** (round 3: 0 %; the forgotten task, now in the pairs), bowl → stove 95,
bowl → plate 90, bowl → cabinet 85, drawer + bowl 85, plate push 75, stove 75, middle drawer 50, wine bottle → rack 55,
**wine bottle → cabinet 15** (the bottle has 5 places in training). Held-out: cream cheese → stove 55 %, yellow-white mug
70 %, white mug 25 %, book 25 %; **all 3 plate commands 0/60 although the object was lifted 45/60** (the place half fails).
Reading: the pairs reduce the interference (Goal 70 vs 57 / 43.5, Long kept) but fine-tuning alone stays ~10 points
under 85 % on old tasks, and held-out composition does not rise.

**Step 35b — weight averaging (WiSE-FT)** (`scripts/27_average_weights.py`): ONE model with weights
(1 − α)·Phase 5 + α·v4a epoch 4 (same start, same normalisation, checked); α = 0.5 and 0.7. Quick screen (held-out +
Goal), then the other suites.

| Model | Goal | Held-out new (2 skills) | lifted |
|---|---|---|---|
| Phase 5 | 94.0 | 0.6 % | |
| v4a ep 2 | 70.0 | 21.1 % | 103/180 |
| **avg α = 0.5 (Phase 5 + v4a ep 4)** | **94.5** | **32.2 %** | 137/180 |

α = 0.5, Goal per task: middle drawer 95, bowl → stove 95, wine bottle → cabinet **100** (v4a: 15), drawer + bowl 80, bowl →
cabinet 95, plate push 95, cream cheese → bowl **95**, stove 95, bowl → plate 100, wine bottle → rack 95. Held-out: cream
cheese → stove **95 %**, yellow-white mug → left compartment **95 %**, book → shelf **75 %**, white mug → back 25 %; the
plate (×3), cookie box → stove and pudding → cabinet 0 %. **First model with the Goal kitchen at the Phase 5 level AND
> 30 % on the held-out new combinations.**

| Model (one network, 7.84 M) | Spatial | Object | Goal | Long | **40 tasks** | **Held-out new (2 skills)** |
|---|---|---|---|---|---|---|
| Phase 5 | 90.0 | 97.5 | 94.0 | 67.0 | **87.1 %** | 0.6 % |
| v4a ep 2 (fine-tuned, not mixed) | 78.5 | 97.0 | 70.0 | 64.5 | 77.5 % | 21.1 % |
| avg α = 0.5 (0.5 Phase 5 + 0.5 v4a ep 4) | 85.5 | **100** | **94.5** | **67.0** | **86.75 %** | 32.2 % |
| **avg α = 0.7 (0.3 Phase 5 + 0.7 v4a ep 4)** | **84.5** | **99.0** | **92.5** | **65.0** | **85.25 %** | **37.2 %** (lifted 124/180) |

**α = 0.7 meets the user's target (> 85 % old tasks AND > 30 % new combinations) in ONE model** (16 Dec, 11:03).
Held-out per command (α = 0.7): cream cheese → stove 80, wine bottle → plate 15, cookie box → stove 0, pudding →
cabinet 15, yellow-white mug → left compartment 90, pudding → plate 0, ketchup → plate 10, white mug → back
compartment 55, book → shelf 70. Spatial per task: 60 (bowl on the ramekin) to 100. Failure videos (α = 0.5): the
pudding is carried NEXT TO the plate (its trained places in that room are "left / right of the plate"), the ketchup is
put in the bowl instead of on the plate, the wine bottle falls over → mostly "right object, trained place" (weaker
interference) plus a grasp problem.

**All mixes (screen: held-out new combinations + Goal):**

| Mix | Goal | Held-out new |
|---|---|---|
| v4a α 0.5 | 94.5 | 32.2 % |
| v4a α 0.6 | **95.0** | 32.2 % |
| **v4a α 0.7** | 92.5 | **37.2 %** |
| v4a α 0.85 | 84.5 | 28.3 % |
| v4b (gen ×2) α 0.5 | 94.5 | 33.9 % |
| v4b α 0.7 | 91.0 | 34.4 % |

With 180 held-out episodes each number carries ± 3–4 points of noise: all mixes in α 0.5–0.7 are in the 32–37 % band;
α 0.85 is clearly worse on both. A stronger fine-tune (v4b) does not add composition after mixing. Saved: α 0.7
(`outputs/regression_avg_v4a_a70/best.pt`, read-only, laptop + server, sha256 c344a0af…).
11:20: the server's memory protection stopped all jobs (RAM full: other users + a test + an 8-worker search); the
interrupted test resumed from its progress file; jobs restarted with fewer workers and a 22 GB free-RAM guard.

### Step 35c–e — pushing the new combinations past 40 % (16 Dec, afternoon, lab server)

**Protocol.** To avoid tuning on the test, variants are now SCREENED on the decision starts 20–39 of the 9 held-out
commands only (2 skills); only a clear winner (> ~42 %) gets the report starts 0–19 and the old-task suites.
Reference on 20–39: the saved α = 0.7 mix of v4a = **38.9 %** (37.2 % on 0–19).

**Variants:**
- **v5** (`scripts/26_contrast_pairs.py --extra`, 570 demos): contrast pairs for the plate failures — "on" vs "left of"
  vs "right of" the plate (mugs, butter, wine bottle … in the living rooms) and plate vs bowl (cream cheese), 27
  groups, 21 original LIBERO places; 20 new sentences appended to the bank. Fine-tuned like v4a.
- **soups**: (1 − a − b)·Phase 5 + a·v4a + b·v5 (`27_average_weights.py --ft2`).
- **v6**: like v5 but all contrast pairs ×3 in the epoch (`--oversample-contrast 3`), 6 epochs (killed after epoch 4
  by the server's memory protection at 13:47; epoch 4 used).
- **language guidance** (test time, `ITA_GUIDE_W`, `ita/eval/rollout.py`): for the place skill only,
  chunk = c + w·(c − c_ref), c_ref = prediction for "place it" (null) or the mean over all other places (mean).
  Full sentences (old tasks) are unchanged by construction (checked: difference 0.0).

| Variant (one network) | Held-out new, starts 20–39 |
|---|---|
| **v4a α 0.7 (saved)** | **38.9 %** |
| v6 α 0.7 | 38.3 % |
| v5 α 0.7 (report starts 0–19: 38.3 %, v4a α 0.7: 37.2 %) | 37.2 % |
| soup 0.2 / 0.4 / 0.4 | 36.7 % |
| v5 α 0.5 | 36.1 % |
| soup 0.3 / 0.35 / 0.35 | 35.0 % |
| v5 α 0.6 · v6 α 0.5 | 34.4 % · 34.4 % |
| guidance mean w 1.0 · null w 1.0 · mean w 0.5 | 32.8 % · 28.3 % · 33.3 % |

Reading: nine weight / data variants sit in a 34–39 % plateau (noise ± 3–4). Guidance moves success from the working
commands to the failing ones (w 1.0: wine bottle → plate 5 → 45 %, pudding → cabinet 10 → 35 %, but cream cheese →
stove 75 → 20 %, mug 85 → 45 %), no net gain. Cookie box → stove, pudding → plate and wine bottle → plate stay at
0–5 % in every variant (grasp of the cookie box, the trained "next to the plate" habit, the bottle falling).

**v7 (running):** TARGETED demos for the parts of the weak commands (< 60 %), same rooms, other partners, never the
test pair (`~/logs/plan_v7.py` → `outputs/compose/plan_v7.json`, 31 combinations, 651 demos): cookie box → plate /
cabinet and other objects → stove (spatial kitchen); wine bottle → stove and other objects → plate (goal kitchen);
butter → plate (living room 6); ketchup → cabinet, milk / bbq sauce → plate (kitchen 5); white mug → left compartment,
red mug / cream cheese → back compartment (study 3). Nothing doable for pudding → cabinet (kitchen 10).
Fine-tuned from Phase 5 on everything, contrast + targeted demos ×2, 4 epochs; mixes α 0.7 / 0.6 screened.
Second memory kill at 13:47 (my own 3 parallel jobs + other users): restarted as one sequence (≤ 1 training + 1 test).

**v7 / v7b and LIBERO-90 (16 Dec, 15:15–16:15):**

| Variant | Held-out new, starts 20–39 |
|---|---|
| v4a α 0.7 (saved) | 38.9 % |
| v7 α 0.7 · α 0.6 (targeted demos for the parts of the weak commands) | 38.3 % · 38.3 % |
| **v7b α 0.7** (v7 + 4 more epochs at lr 2e-5 = 8 epochs) | **39.4 %** |

v7 / v7b: the robot now LIFTS the object of the failing commands much more often (cookie box 13/20, pudding 19/20,
wine bottle 13/20) but still fails the placement; cookie box → stove, pudding → plate, wine bottle → plate stay 0 %.
More epochs did not hurt after mixing (unlike round 2) but did not break the plateau (+0.5, inside the noise).

**LIBERO-90 of the saved v4a α 0.7 mix: 89.8 %** (Phase 5 90.3 %, 1800 episodes, starts 0–19).

**Complete table of the best one-model candidate (v4a α 0.7):** Spatial 84.5 · Object 99.0 · Goal 92.5 · Long 65.0 →
40 tasks **85.25 %** · LIBERO-90 **89.8 %** · held-out new combinations **37.2 %** (0–19) / 38.9 % (20–39).
Phase 5: 87.1 % · 90.3 % · 0.6 %.

### Step 35h–i — weak old tasks and the BIG skill-data run (16 Dec, from 16:28)

**v8 (stopped before results, user decision):** the final model's 18 weak trained tasks (≤ 70 %: 5 Long, 2 Spatial,
1 Goal, 10 LIBERO-90; `~/logs/weak_tasks.txt`) ×3 (`--oversample-weak`), everything else as v7. Stopped at 16:30 to agree
on one plan instead of more small screens.

**v9 — agreed plan (one change, one test round).** The 9 earlier variants (mixes, soups, contrast strength, epochs,
guidance, targeted parts with ~22 demos per move) all gave 34–39 %. Untested: MANY more samples per weak PLACE skill with
MANY different objects in MANY rooms, so that "place it on the stove / plate / cabinet" stops depending on the object
and the room (the shortcut seen in the failure videos).
- Rooms: 4 more copies of every LIBERO scene with random extra objects (`25_augment_scenes.py --first-variant 2`,
  `outputs/compose/scenes_v9`) → ~140 rooms.
- Data: every doable object → stove / plate / cabinet top in all rooms (`21_compose_candidates.py`, ITA_TARGETS),
  never a test (object type, place type) pair or sentence (`~/logs/plan_v9.py`), ~2600 demos (ids ep30000+).
- **Old data protected:** all human demos ×2 (`--oversample-human 2`, keeps generated frames at about the v4a share),
  Long ×3, the 18 weak old tasks ×3, contrast / targeted ×1; fine-tuned from Phase 5 (4 epochs), mixed α 0.7 / 0.6.
- **Decision rule fixed in advance:** screen held-out on starts 20–39; only if > 42 %: full tests on the report starts
  (held-out 0–19, 4 suites, LIBERO-90); it replaces the final model only if new > 42 % AND 40 tasks ≥ 85 % AND
  LIBERO-90 ≥ 88 %. Otherwise experiments stop and the v4a α 0.7 mix stays final.
- Tests run 2 at a time when ≥ 30 GB RAM is free (independent episodes, deterministic policy: same results).

**v9 result (16 Dec, 19:27).** Data: 92 new rooms (`outputs/compose/scenes_v9`), 159 new doable placements; plan 200
placements on the stove (59, 10 object types) / plate (61, 9) / cabinet top (80, 11), 13 demos each → **2492 demos**
(6760 generated in total). Training: human ×2 + Long ×3 + 17 weak old tasks ×3 (one weak sentence removed: wording
differed from the bank) → human ≈ 58 % of each 5.55 M-sample epoch; val L1 0.0962 after 4 epochs.

| Mix | Held-out new, starts 20–39 |
|---|---|
| v4a α 0.7 (final) | **38.9 %** |
| v9 α 0.7 | 35.6 % (cookie box → stove 5, pudding → plate 5, ketchup 15, mug 100, white mug 50, book 65) |
| v9 α 0.6 | 36.1 % |

By the rule fixed in advance (> 42 %) v9 is not tested further and **the v4a α 0.7 mix stays the final model**.
**Conclusion of Steps 34–35:** data was the first bottleneck (0.6 % → 37 % with generated demos and contrast pairs);
afterwards 2–3× more data (v5 … v9, up to 10× per weak place skill in 138 rooms), other mixes, more epochs and test-time
guidance all stay at 34–39 %. The remaining limit is the model: one global DINOv2 vector per image (no explicit
"where is the plate"), one network for all skills (object + room shortcuts, e.g. pudding put NEXT TO the plate), an L1
head that averages between possible places, and motion precision (tall bottle falls, cookie box grasp).
Future work: spatial image features (patch tokens), modular / object-centric skills, target-location inputs.

## 12. Step 36 — camera position guidance around the final model ("fix WHERE, keep HOW"), 16–17 Dec

**Why.** Literature check (2026, LIBERO compositional tests): large VLAs also fail on new object → place pairs
(OpenVLA-OFT 14 %, π0.5 39 %, GR00T 13 % vs ~95 % on trained tasks; "vision shortcut"). ReGuide (arXiv 2609.38616):
policies keep HOW (grasp / release skill) but err in WHERE; a training-free wrapper that moves the arm to the right
pre-contact pose (object / destination located by perception) takes π0.5 from 39.0 % to 94.5 %. Our videos show the
same failure (object lifted 19/20, put NEXT TO the plate / back into the bowl). Other options read: CRAFT (counterfactual
skill alignment, arXiv 2610.00524), ACT-VLA (recombined synthetic data, 2607.00351), object-centric slots + goal token
(2607.09825).

**What (no training; the final model's weights unchanged).**
- `ita/eval/perception.py`: one picture of the fixed front camera with depth + object masks → 3D points (pinhole model,
  camera pose / field of view) → object position = median of its points, top = high percentile; a stove's "cook region"
  uses its burner part. Masks come from the simulator renderer (stand-in for a text-prompted detector such as
  GroundingDINO + SAM); NO simulator object positions are used. Accuracy on the 9 held-out scenes: objects 1–2 cm,
  plate 0.2–0.4 cm, stove 1.4–2.2 cm, cabinet / shelf top ~7 cm (visible top centre), caddy compartments not separable
  (one mask) → no place guidance for compartments.
- `LiberoSim.guide / scan / held_check` + rollout loop (`--guide` in `24_compose_test_v2.py`, 2-skill commands only):
  1. scan: camera positions of all objects (no arm motion);
  2. pick: before each chunk, if its endpoint would reach ANOTHER object (< 6 cm) instead of the instructed one → move
     above the instructed object instead (semantic rebinding);
  3. when the place skill starts: check with the camera that the object is lifted and next to the hand; if not → back
     to the pick skill above the object (up to 3 re-grasps); else carry it to just above the place (object bottom ~4 cm
     over the surface, path up–across–down), checking every 8 steps that it is still in the hand (slip → re-grasp);
  4. place: before each chunk, a chunk that would take / release the held object > 6 cm from the place is not
     executed; the object is brought back above the place (max 4); after each chunk a camera check for slips.
- The old tasks run without guidance: re-run of LIBERO-Goal with the new code = 92.5 %, 0 of 200 episodes different.

**Development runs (held-out, decision starts 20–23, 36 episodes each):** model alone 38.9 % (on 20–39) · move to the
object first 44 % (18 ep.) · rebinding + low place 50.0 % · + held check / re-grasp 61.1 % · + burner / cabinet-part
change 52.8 % (the cabinet's "cabinet_top" body is its top DRAWER: reverted) · + place rebinding 58.3 % · + block
off-target releases 61.1 % · + slip checks (centre distance: false alarms on the long book, 50.0 %) · **+ slip checks
with nearest-part distance 63.9 %** (wine bottle → plate 4/4, pudding → cabinet 4/4, mug 4/4, book 4/4, ketchup 3/4,
cookie box / cream cheese / pudding → plate / white mug 1/4).
**Full evaluation (9 held-out commands × 20 starts, 2 skills):**

| Held-out command | Final model alone (0–19) | **+ guidance (report 0–19)** | + guidance (decision 20–39) |
|---|---|---|---|
| wine bottle → plate | 15 % | **85 %** | 75 % |
| black book → top of shelf | 70 % | **100 %** | 100 % |
| yellow-white mug → left compartment | 90 % | **90 %** | 90 % |
| white mug → back compartment | 55 % | **60 %** | 80 % |
| ketchup → plate | 10 % | **55 %** | 55 % |
| pudding → top of cabinet | 15 % | **55 %** | 40 % |
| cream cheese → stove | 80 % | **55 %** | 60 % |
| pudding → plate | 0 % | **40 %** | 15 % |
| cookie box → stove | 0 % | **25 %** | 20 % |
| **All** | **37.2 %** | **62.8 %** (113/180) | **59.4 %** (107/180) |
| object really lifted | 124/180 | 165/180 | 157/180 |

**Result.** With the same network (weights unchanged) plus camera position guidance, held-out new combinations rise
from 37.2 % to **62.8 %** (report starts; 59.4 % on the decision starts); every command that was at 0–15 % now succeeds
(wine bottle 85 %, ketchup 55 %, pudding → cabinet 55 %, pudding → plate 40 %, cookie box 25 %). Only cream cheese →
stove drops (80 → 55 %): the camera's stove place point sometimes disagrees with the place the policy would choose.
Old tasks are unaffected by construction (guidance only for new 2-skill commands; Goal re-run identical).
**Honest scope:** a system (learned policy + perception + guidance), not a new network; object masks come from the
simulator renderer (a real robot would need a text-prompted detector, e.g. GroundingDINO + SAM; ReGuide reports
87.5 % in simulation with detector masks and 15 → 90 % on a real xArm6); object / place names come from the test
definition (a real system would parse them from the sentence).

**Step 36b — failure analysis of the guided run (140 failures of 360) and three fixes (17 Dec).**
Failures: 54 % "lifted and carried but not released on the place in time" (the policy hovers above the place holding
the object, or tries to carry it to its habitual place: pudding → plate 21, cookie box 22, ketchup 12, white mug 11),
27 % never lifted (pudding in kitchen 10: 21/40), 19 % timeout after re-grasps (false "not held" alarms on tall boxes
whose top hides behind the gripper; Spatial has the shortest limit, 220 steps).
Fixes: (A) release help — when the held object is right above the place (< 3 cm, hand < 3 cm above the carry pose)
and the policy either hesitates ≥ 24 steps or wants to carry it away, the gripper is opened there (`LiberoSim.release`);
(B) before a re-grasp the hand is turned across the box's short side (camera: principal axes of its top face,
`perception.object_shape`; round / hollow objects not turned); (C) "held" = nearest visible part < 4 cm from the hand
AND its BOTTOM above its bottom before the grasp (+1.5 cm). Dev run (starts 20–23): 66.7 % (release never triggered:
the place rebinding reset its timer) → 77.8 % (release instead of rebinding when already above the place; 8 releases).

**Full evaluation, guidance v8 (A+B+C):**

| Held-out command | model alone (0–19) | guidance v7 (0–19) | **guidance v8 (report 0–19)** | v8 (decision 20–39) |
|---|---|---|---|---|
| wine bottle → plate | 15 | 85 | **95** | 80 |
| black book → shelf | 70 | 100 | **95** | 100 |
| yellow-white mug → left compartment | 90 | 90 | **100** | 90 |
| white mug → back compartment | 55 | 60 | **65** | 65 |
| ketchup → plate | 10 | 55 | **65** | 70 |
| pudding → top of cabinet | 15 | 55 | **60** | 45 |
| cream cheese → stove | 80 | 55 | **50** | 65 |
| cookie box → stove | 0 | 25 | **40** | 70 |
| pudding → plate | 0 | 40 | **40** | 35 |
| **All** | **37.2 %** | 62.8 % | **67.8 %** (122/180) | **68.9 %** (124/180) |

Release help used in 37 / 47 episodes. Remaining limits: pudding in kitchen 10 is lifted in only 9–12 of 20
(grasp), pudding → plate is lifted 20/20 but placed in 35–40 % (released at the plate's edge / slides off),
cream cheese → stove 50–65 %.

**Step 36c — second failure analysis (v8, 114 failures of 360) and fixes a / b / c (17 Dec).**
Failures of v8: 39 never lifted (pudding kitchen 10: 19, ketchup 11), 38 timeouts after re-grasps (the carry-start
"held" check fired BEFORE the policy lifted the gripped object; the re-grasp opened the gripper and dropped it: 59 such
events in 17 failed cream cheese runs), 30 lifted but not released in time (white mug → compartment 13: no place
guidance for compartments; pudding → plate 13), 22 slips of the pudding.
Fixes tried: (a) gripped but not lifted → the helper lifts it 5 cm (gripper closed) and checks again; (b) slower carry
(speed 0.35); (c) caddy compartments from the camera: caddy centre + the compartment's fixed offset in the caddy frame
(object geometry), orientation = camera long axis snapped to a right angle, left/right ambiguity resolved by the
"caddy faces the robot" prior of the study scenes — accuracy 0.3–2.2 cm (was 4–14 cm).
Dev (starts 20–23): a+b+c 66.7 % (b: carries end after the 220-step Spatial limit, cookie box 75 → 25 %; c: low guided
releases land on the narrow compartment walls, white mug 50 → 0 %) → b and c removed → a only 75.0 %.
Full: **v9 (= v8 + a): 68.9 % (0–19) / 65.6 % (20–39)** vs v8 67.8 / 68.9 → no gain (within noise). By the decision
starts **v8 stays the final guidance** (67.8 % report). Conclusion: the guidance is at ~68 %; the remaining failures
are the policy's own (grasp of the pudding in kitchen 10, "next to the plate" placement, cream cheese placement);
further gains need a better policy (target-position input, CRAFT-style counterfactual training), not more rules.

**Step 36d — ablation: how many helper parts are needed? (17 Dec, 22:09–22:30)**
Switch `ITA_GUIDE_PARTS` (`ita/eval/rollout.py`, default = the full v8 guidance). Same model, same test (9 held-out
commands × 20 starts, both start sets).

| Configuration | parts | report (0–19) | decision (20–39) |
|---|---|---|---|
| model alone | – | 37.2 % | 38.9 % |
| **A** | place (carry low above the place) | **58.9 %** | **58.9 %** |
| **B (minimal)** | place + held check / re-grasp + release help | **67.2 %** | **66.1 %** |
| C (full, v8) | + wrong-object rebinding, place rebinding, slip checks, hand turn | 67.8 % | 68.9 % |

Per command (report starts) A / B / C: cream cheese → stove 75 / 70 / 50, wine bottle → plate 70 / 90 / 95, cookie box →
stove 20 / 25 / 40, pudding → cabinet 85 / 95 / 60, yellow-white mug 100 / 100 / 100, pudding → plate 35 / 30 / 40,
ketchup → plate 10 / 65 / 65, white mug → compartment 60 / 65 / 65, book → shelf 75 / 65 / 95.
**Reading:** one rule (carry to just above the place) gives ~22 of the 31 points; three rules give ~30; the last three
parts add ~1–3 points and trade between commands (they disturb the pudding grasp in kitchen 10 and the cream cheese,
help the cookie box and the book). **Recommended configuration: B — model + 3 simple rules, 67.2 %.**

## 13. V10 — training the placement skill from a lower lift (17 Dec 2026)

We tested whether cutting scripted demonstrations at the same point as human demonstrations improves new
combinations. We kept the existing two-skill inference logic and disabled camera guidance for every test.
The comparison uses the saved v4a 70% model and its recorded outcomes on the same nine commands and starts.

The V10 label script applies the human segmentation rule (3 cm hand rise, 5 to 25 frames after closure)
to the original 3,047 generated demonstrations. The boundary moved earlier in 3,044, later in two and
stayed unchanged in one. Median hand rise changed from 14.27 to 3.38 cm, a median shift of 15 frames earlier.
The original cache was left intact. The training and validation split matched v4a byte for byte, with identical
text, vectors and masks for the 237 original language rows.

Run `bash scripts/run_v10.sh` from the project root in the lab environment with the original v4a split present.
We fine-tuned Phase 5 for four epochs (31.5 min, seed 42, batch 256, lr 3e-5, Long ×3, generated ×1) and
combined 70% of epoch four with 30% of Phase 5. The separate server checkpoint is `~/ita/outputs/v10/avg70/best.pt`.
The two evaluation runs took 5.2 and 5.5 minutes. Use `python scripts/29_compare_v10.py` for paired results.

| Starts | Original | V10 | Gained | Lost | Lifts, original → V10 |
|---|---:|---:|---:|---:|---:|
| 0–19 | 67/180 (37.2%) | 66/180 (36.7%) | 15 | 16 | 124 → 123 |
| 20–39 | 70/180 (38.9%) | 61/180 (33.9%) | 8 | 17 | 123 → 129 |
| Combined | 137/360 (38.1%) | 127/360 (35.3%) | 23 | 33 | 247 → 252 |

Success among episodes where the target rose more than 3 cm fell from 137/247 (55.5%) to 127/252 (50.4%).
Both models lifted the white mug 40 times, yet successful placements fell from 27 to 19. Both lifted the
pudding 40 times on the plate command and completed zero. The paired exact test gives p = 0.229 across
episodes. This single training run on nine commands gives no evidence of a gain and does not establish a
general decline. Keep v4a 70%. No old-task retest or V11 run was triggered.

## 14. V11 — naming the object during placement (17 December 2026)

Both variants start independently from Phase 5, using the original v4a training split, original lift cuts,
3,047 generated demos and the same four-epoch training recipe. Each evaluated V11 model combines 70% of
epoch four with 30% of Phase 5. Neither variant uses the V10 label change. Training excludes all nine test
commands and their named placement phrases. Both runs use the same pick instructions, skill switch and
simulator goals, with camera assistance disabled.

- A uses named placement instructions on all 514,896 training placement frames.
- B groups segments by object and destination, then assigns about half of each group generic wording
  using seed 42. This produces 259,669 named frames and 255,227 generic frames.
- A and B completed 40,848 updates each in 29.8 and 29.6 minutes respectively on ai-lab-0.
  Final skill validation L1 was 0.09433 and 0.09460. Both variants use named validation placement instructions.
- The pure V10 comparison uses the final epoch before weight averaging. The original model with named
  instructions isolates the effect of changing the wording alone. Each model uses the same 360 starts.

| Weights | Placement wording | Starts 0–19 | Starts 20–39 | Combined |
|---|---|---:|---:|---:|
| Original v4a 70% | Generic | 67/180 | 70/180 | 137/360 (38.1%) |
| V10 70% | Generic | 66/180 | 61/180 | 127/360 (35.3%) |
| Pure V10 | Generic | 43/180 | 48/180 | 91/360 (25.3%) |
| Original v4a 70% | Named | 28/180 | 37/180 | 65/360 (18.1%) |
| V11-A 70% | Named | 21/180 | 22/180 | 43/360 (11.9%) |

V11-A lifted the target in 289 of 360 episodes but completed only 43 tasks. Naming the object did not
improve placement on these unseen combinations. The original model also performed worse with named wording.
V11-B evaluation with both wordings was launched. Connection to ai-lab-0 was interrupted during evaluation.

Reproduction scripts are `scripts/30_v11_labels.py`, `scripts/run_v11.sh`, `scripts/run_v11_control.sh`
(default or B_generic) and `scripts/31_compare_v11.py`. Per-run records are under `~/ita/outputs/v11` on
the server. The verified local archive `outputs/v11/recovery_v11.tar` contains the final and mixed weights,
training histories and checksums for A and B. Original and V10 backups are unchanged.

# Version 2

Version 2 leaves LIBERO. It uses its own house simulation (`ita_sim/`) on plain MuJoCo, with rooms, objects and
the Franka description from MolmoSpaces (Ai2, assets CC BY 4.0).

## 15. Simulator trial (22 December 2026)

A single script loaded MolmoSpaces rooms in plain MuJoCo and picked objects already present in the room.
21 of 22 picks succeeded in seven rooms. The one failure had the robot standing outside a window.

## 16. House simulation with pick and place (22 December 2026)

Every seed gives a new room, robot position, set of objects, light, colours, camera view and command. The scripted
demonstrator uses true object positions. The observation holds only the two camera images, the arm state and the
command. No learned policy is involved yet, so these numbers measure the environment and the demonstrator.

"Clean" means the task succeeded and the robot never pushed anything else with more than 15 N.

| Run | Rooms | Objects | Scenes | Success | Clean |
|---|---|---|---:|---:|---:|
| First version | 18 training | training | 24 | 22 | 21 |
| Exact object shapes | 18 training | training | 100 | 94 | 91 |
| Final | 18 training | training | 200 | 197 | 196 |
| Final | 11 test, not used before | test models | 99 | 96 | 94 |

Clean results of the final version by task: pick 143/145, next to 93/94, on 42/46, in 12/14. The "in" group is small.
One of the 100 test seeds gave no valid scene, and test room 29 has no free surface that fits the rules.

Problems found and fixed on the way:

- An endless ground plane lies outside the walls. The robot may now only stand on floor with a ceiling above it.
- The library weights are unusable (egg 12.6 kg, lettuce 95 kg) and were replaced by normal ones.
- The default physics shapes are boxes up to 5 cm wider than the visible object. The `_mesh` files stay within 0.5 cm.
- Round objects rolled without end until rolling resistance was added.
- Wide shallow bowls slide out of fingers that point down. They are now only used to put things in. Bowl picks
  were 7/16 before the changes to the grasp.

Times on the laptop with five processes and no images: about 5 s to build a scene and 5 to 7 s to play it.

Reproduce with `scripts/v2_fetch_assets.py`, then `scripts/v2_demo.py` (seeds 1000–1199 with `--split train`,
5000–5099 with `--split test`). Tests are in `tests/test_sim.py`.

## 17. Demo generator (22 December 2026)

`scripts/v2_generate.py` plays random training scenes with the scripted demonstrator and saves only clean runs.
Each demo holds two camera videos (320x240, 15 per second) and, for every action, the arm state, the action, the
object positions and the camera positions in the robot base frame. Tasks are drawn with equal shares for pick,
on, in and next to. The room is fixed per seed. In 40% of the runs the hand is pushed off its path once or twice
while it moves freely. The saved label stays the correct action.

| Laptop test, five processes | Result |
|---|---:|
| Seeds that gave a clean demo | 100/104 |
| Demos with a problem in the file check | 0/100 |
| Replays from seed and saved actions that succeed | 25/25 |
| Largest hand position difference in a replay | 0.000 mm |
| Size per demo | 390 KB |
| Speed | about 530 per hour |
| Memory in use on the whole system | 10.4 GB |

Stop and resume, tested on an earlier 100-demo run: after a hard kill at 16 demos and a STOP file at 30, the run
continued to 100 with no lost, repeated or changed demo. That first run replayed only 14 of 15, because actions were
rounded on saving but not on execution, and it favoured rooms with large tables. Both were fixed before the run above.

## 18. The first 10,000 demos (22 December 2026)

All 80 training rooms were downloaded and tried with 8 scenes each. 8 rooms never gave a valid scene (309, 404, 408,
409, 413, 418, 419, 420: no free surface, or too small for the robot) and are left out, so 72 rooms are used.

**Mistake found and fixed.** Some rooms have physics surfaces that cannot be seen: filled sinks and leftover pieces of
wall. In room 220 this was 1,606 of 2,163 table points, in room 304 it was 385 of 745. Objects placed there seem to
float. A point now only counts as table when the visible and the physical surface agree within 1 cm. After the fix, 5 such
points were left in all 80 rooms. The scenes of sections 16 and 17 were made before this fix, so some of them contain
floating objects.

| Run on the shared server, 12 processes | Result |
|---|---:|
| Clean demos | 10,000 from 10,995 seeds (91%) |
| Time | 144 min, about 4,180 per hour |
| Files with a problem | 0/10,000 |
| Replays that succeed | 100/100, largest difference 0.000 mm |
| Size | 3.3 GB, 334 KB and 64 steps each |
| Demos with a push | 3,686 |
| Task shares | pick 2,691, in 2,525, next to 2,403, on 2,381 |
| Demos per room | 67 to 189, all 72 rooms present |

Most common reasons for not saving a run: no valid scene 251, goal not reached 161.

## 19. The version 2 policy, first version (22 December 2026)

`ita_policy/`, trained with `scripts/v2_train.py`, tested in the simulator with `scripts/v2_eval.py`.

| Part | Choice |
|---|---|
| Pictures | frozen DINOv2-base, 80 points per camera (4 patches of 14 px joined, nothing averaged) |
| Command | frozen SigLIP 2 text encoder, one vector per word piece |
| Camera | position and viewing direction of every point in the robot frame, because the camera moves between scenes |
| State | hand position, hand rotation, grip; no joint angles |
| Our Transformer | width 384, 5 encoder and 5 decoder layers, 22.6 M parameters (the 100 M size is width 768, 6 + 6 layers) |
| Output | 16 actions, regression; flow matching and a mixture are also written |
| Extra training goal | position of the wanted object and the destination in metres |
| History | one picture per camera, because a second one did not help in version 1 (section 4b) |

After a push the saved action corrects something nobody could see coming, so a chunk is only learned up to the push.

Checks before the first real run: the projected object centre lies on the object in 32 of 32 pictures. A changed picture
cell changes the right point in 7 of 7 cases for both encoders. Training input and live simulator input give nearly the
same actions (difference at most 0.03 on a scale from -1 to 1; the videos are compressed). A trial with 97 demos and 1,200 steps
overfits after 600 steps and solves 0 of 12 scenes, as expected with so little data.

## 20. First simulator test of the version 2 policy, and why it fails (22 December 2026)

Run 1 (22.6 M, DINOv2-base, regression, 10,000 demos) was still training. The best model up to step 16,000 of 60,000 was
tested on 50 seeds per split. Seeds without a valid scene are not counted. val: rooms and object models never used in training.

| How a plan of 16 actions is used | train rooms (46) | val rooms (42) | both (88) |
|---|---:|---:|---:|
| 8 actions, then look again | 50.0% | 47.6% | 48.9% |
| 12 actions | 50.0% | 57.1% | 53.4% |
| 16 actions | 50.0% | 42.9% | 46.6% |
| 8 actions, but the whole plan if the first 8 only wait | 56.5% | 59.5% | 58.0% |

With 42 to 46 tasks one result is uncertain by about 15 points, so these differences are hints, not proof.

**Cause 1: endless waiting (seen directly).** The teacher waited 9 steps after closing the fingers. The policy looked again after 8.
With the tomato firmly in the hand it planned "wait 8, then lift" at every look and never lifted. Changes: a plan that starts
with waiting is carried out completely (`part_to_do`), the teacher now waits 5 steps, and training leaves out waiting
steps after the fifth.

**Cause 2: no second try.** In 42 of 45 failures the object was not lifted by 4 cm. The teacher never missed, so the policy never
saw how to go on after a miss. The teacher now sometimes closes the fingers beside or above the object, or in the
middle of a mug, then opens, goes up and grasps correctly. The wrong part is saved but marked (`learn`) and never used as a
target. Laptop test on 60 scenes: normal teacher 57 clean, teacher that always misses first 40 clean (12 of the 20 lost
ones held the object by accident and were thrown away).

Seen but not solved: the hand goes to the middle of some mugs, perhaps because regression averages the two sides of the rim.

The demo run was stopped at 12,510 demos and continued with the new teacher (goal 30,000 in total).

## 21. Run 1 finished: 70% in known and in new rooms (23 December 2026)

22.6 M policy, DINOv2-base, regression, 10,000 demos (without second tries), 60,000 steps.

| Step | total error, training demos | total error, unseen demos | movement error, unseen demos |
|---|---:|---:|---:|
| 30,000 | 0.067 | 0.116 | 0.0315 |
| 42,000 (best, tested) | 0.053 | 0.114 | 0.0312 |
| 60,000 | 0.043 | 0.117 | 0.0319 |

After step 42,000 the error on unseen demos rises slowly: overfitting. The unseen demos come from the training rooms.

Simulator test of the best model, 200 seeds per split, seeds without a valid scene not counted, new scenes in both splits:

| | train rooms, known object models | val rooms, new object models |
|---|---:|---:|
| Success | **70.4%** (133 / 189) | **70.2%** (113 / 161) |
| 95% interval | 63.5 to 76.4% | 62.7 to 76.7% |
| Success without touching other things | 56.6% | 60.9% |
| Pick | 28 / 43 | 26 / 34 |
| Put in | 47 / 61 | 38 / 52 |
| Put on | 28 / 38 | 22 / 31 |
| Put next to | 30 / 47 | 27 / 44 |

- No sign that the model memorized the rooms. The val tasks come from only 16 rooms, so the interval is somewhat too narrow.
- On the 92 tasks also used in section 20 (same execution): 54 solved at 27% of the training, 68 now (24 gained, 10 lost).
  The movement error improved by only 2% in that time, so it does not predict the success rate well.
- 104 failures, all ran out of time (300 steps). In 77 the object was never lifted.
- Weak objects (both splits): sponge 1 / 12 (only in train), soap bottle 11 / 22, salt shaker 6 / 12 (only in train).
  Potato: 17 / 34 in train, 29 / 35 in val. The cause is not known yet.

**What the test covers.** Every combination of object, relation and destination in this test (66 in train, 55 in val) also
occurs in the training demos (146 combinations, at least 8 demos for each tested one), and so does every sentence. The test
measures new rooms, new object models and new positions, not new combinations or new wordings.

**Why the sponge and long potatoes fail.** All 350 test scenes were rebuilt, and the turn the teacher would make to close the
fingers across the narrow side was computed. Long = one side more than 15% longer than the other.

| Object seen from above | turn needed | solved | lifted |
|---|---|---:|---:|
| round | any | 184 / 244 (75%) | 197 |
| long | 0 to 60 degrees | 51 / 75 (68%) | 55 |
| long | 60 to 90 degrees | 11 / 31 (35%) | 11 |

Close to 90 degrees the teacher turns left in some scenes and right in others that look almost the same. Regression may average
the two and turn too little. This fits the numbers but is not proven: large turns could also just be harder. The sponge is
also only about 1 cm narrower than the open hand and fails at small turns too. The teacher itself solves the sponge in
75% of the seeds, so it can be done. A mixture or flow last layer can keep both ways apart, which makes that comparison worth running.

## 22. What run 1 did wrong, and the setup of runs 2A and 2B (23 December 2026)

**The failures in which the object was lifted** (27 of 104) were played again and filmed; 23 failed again.

| Seen | Change |
|---|---|
| Scoring error: a potato leaning in the bowl counted as a failure, because heights come from a box around the object and the box of a leaning object reaches 1 to 2 cm too low | tolerance 4 cm instead of 1 to 2.5 cm (`LEAN` in `ita_sim/tasks.py`). The 70% of section 21 is therefore slightly too low; run 1 is tested again |
| The object is missed or lost, the hand goes on to the destination empty, opens and stays there | 3,000 new demos with a late mistake (`--late`): the hand travels empty or loses the object, then goes back and takes it |
| The bowl is knocked over with the object in the hand | only more data |

**Error in the second-try demos.** In about 1,600 of 6,021 the planned miss held the object after all (a sponge at its end, a mug at its
rim; finger position between 0.05 and 0.9), and the teacher opened the hand again. That teaches to let go of a good grasp. These demos are skipped
when packing, and the teacher now rejects such cases.

**Data:** 30,000 demos (0 bad files) + 3,000 with late mistakes, minus the demos above, minus 30 of 146 combinations.

**Left-out combinations** (`ita_policy/held_out.json`): 1 of 4 "in", 2 of 10 "on", 27 "next to". Every object and task still occurs in training.

**Runs 2A and 2B:** 22.6 M, DINOv2-base, 60,000 steps, dropout 0.1, as run 1. 2A = regression, 2B = mixture with 5 answers. New for both:
pictures are shifted (up to 6%) and zoomed (up to 10%) together with the lens numbers; the best version is chosen on 350 demos from rooms
and objects that are never trained; versions are kept every 10,000 steps.

**Both are trained in one program**, because the pictures and the frozen encoder are then needed only once: 1.95 steps per second for both,
2.25 for one alone. Each has its own weights, optimizer, average and random numbers. With exactly repeatable GPU arithmetic, 100 steps of the
full-size models give bit for bit the same weights alone and together. (Normal GPU arithmetic is not repeatable: the same model trained alone
twice already differs by 0.0004 after 100 steps, alone and together differ by the same amount.)

**After a crash** training starts again by itself and continues with the same batches and random numbers. At most 1,000 steps are done again.

**New test:** 4 groups of 400 tasks, each judged in phases (right object, lifted, right place, finished).

| Group | Rooms and object models | Combinations |
|---|---|---|
| A | known | known |
| B | new | known |
| C | known | new |
| D | new | new |

The seeds for choosing a version (from 50,000) are not those of the test (from 10,000). Intervals are also computed by drawing whole rooms,
because the new rooms are only 16 to 20.

### 2A and 2B: start of the training (23 Dec 2026, 04:00 UTC)

- New demos: 3,000 with a late mistake (72.6 min, 3,000 of 4,728 seeds, 0 with a problem, 40 of 40 replays exact) and 350 check demos from new rooms (0 with a problem, 10 of 10 replays exact).
- Packed for training: 26,153 of the 33,000 demos (57 GB). Left out: 1,325 that let go of a good grasp, the rest use one of the 30 left-out combinations. 25,613 are used to learn (1.55 million examples), 540 to check in known rooms, 288 to check in new rooms.
- Recovery test: the program was killed (`kill -9`) at 04:10:35 UTC, after the save at step 1,000. It started again by itself at 04:11:35 and both models went on from step 1,000.
- Speed 1.97 steps/s for both together.

| Step 2,000 | Movement error, known rooms | Movement error, new rooms | Grip right, new rooms | Object found within, new rooms |
|---|---|---|---|---|
| Regression | 0.0493 | 0.0504 | 91.0 % | 6.3 cm |
| Mixture | 0.0487 | 0.0503 | 91.0 % | 6.2 cm |

### Model 1 in the big test (groups A and B, 800 tasks)

| | A: known rooms and objects | B: new rooms and objects | Together |
|---|---|---|---|
| Right object | 364/400 | 371/400 | 92 % |
| Lifted | 289/400 | 310/400 | 75 % |
| Right place, if lifted | 179/196 | 185/203 | 91 % |
| **Finished** | **65.0 %** (60.2-69.5) | **71.5 %** (66.9-75.7) | **68.3 %** (546/800) |

- Tasks (A+B): in 145/198, on 132/181, pick 176/254, next to 93/167.
- Objects (A+B): egg 100/124, pepper shaker 31/39, apple 89/114, tomato 74/97, bowl 38/52, mug 47/72, cup 30/47, salt shaker 14/23, potato 74/127, soap bottle 40/69, sponge 9/36.
- Sponge, salt and pepper shaker only exist in group A. Without them A is 206/302 = 68.2 %.
- Long objects: turn of 60 degrees or more 33/80, smaller turn 90/151.
- The earlier 70.3 % came from 350 tasks. The corrected "leaning" rule did not lift the result above 70 %, as I had expected.

**Two more mistakes in the scoring of "next to"**, found because some successes had no lifted object:

1. In 8 of the 800 tasks the robot moved the *other* object (the cup to the mug instead of the mug to the cup) and it counted as a success.
   In all 8 the target had moved 0.0 cm. Now the target must have moved more than the destination.
2. A round destination (egg, apple, potato, tomato) that had rolled counted as "fallen over". Now only objects that can stand are checked. At least 2 failures were unfair.

Changed before 2A and 2B were tested. Checked: 30 of 30 demos still succeed when replayed; the 8 wrong successes are now all failures.
Model 1's "next to" tasks are repeated with the new rule after the big test. The same task can end differently when repeated
(7 of 17 filmed failures ended as a success), so single tasks say little, only the sums do.

### 2A and 2B: end of the training and choice of the version

Training ended on 23 Dec 2026 at 12:54 UTC (60,000 steps, 8.9 h for both together, one planned stop, no real crash).
"Best" is the version with the lowest movement error on the check demos from new rooms. 200 driving tasks, new rooms and objects,
known combinations, seeds from 50,000 (not used in the big test):

| | Version | Movement error, new rooms | Driving success |
|---|---|---|---|
| 2A regression | best, step 28,000 | 0.0327 | **76.5 %** (70.2-81.8) |
| 2A regression | last, step 60,000 | 0.0331 | 63.0 % (56.1-69.4) |
| 2B mixture | best, step 38,000 | 0.0336 | **75.0 %** (68.6-80.5) |
| 2B mixture | last, step 60,000 | 0.0340 | 66.5 % (59.7-72.7) |

- Same tasks: 2A best solves 40 that the last version does not, the last version 13 that the best does not. 2B: 35 against 18.
- **Longer training makes the driving clearly worse, although the movement error hardly changes.** The movement error is not enough to choose
  a version; versions must be driven. Not tested yet: steps 10,000, 20,000, 30,000.
- 2A best against 2B best: 26 tasks only solved by 2A, 23 only by 2B, so no difference here. Big hand turns 10/21 and 11/21.
- The big test runs with the best versions, three tests at a time (same tasks and seeds as planned).

### 2A and 2B: result of the big test (23 Dec 2026, 400 tasks per group)

| Group | Model 1 | 2A regression | 2B mixture | Goal |
|---|---|---|---|---|
| A: known rooms and objects | 62.7 % (57.9-67.3) | 65.5 % (60.7-70.0) | **73.8 %** (69.2-77.8) | 85 %, **missed** |
| B: new rooms and objects | 71.8 % (67.1-75.9) | 73.5 % (69.0-77.6) | **82.8 %** (78.7-86.1) | 70 %, reached |
| C: hidden combinations, known rooms | - | 72.0 % (67.4-76.2) | **76.8 %** (72.4-80.6) | 70 %, reached |
| D: hidden combinations, new rooms and objects | - | 73.5 % (69.0-77.6) | **78.5 %** (74.2-82.2) | 70 %, reached |
| All | 67.3 % (538/800) | 71.1 % (1138/1600) | **77.9 %** (1247/1600) | |

- Model 1 is shown with its "next to" tasks repeated under the corrected rule (A 42/91 instead of 51/91, B 43/76 instead of 42/76). Before: 65.0 % and 71.5 %.
- Same tasks, solved by only one of two models: A 2A 25, 2B 58; B 29, 66; C 39, 58; D 41, 61. Model 1 against 2B: A 29, 73; B 35, 79.
- **Decision: mixture.** Known and hidden combinations are equal for 2B (78.2 % and 77.6 %).
- **Limit of C and D:** two thirds of these tasks are only 3 combinations (tomato in bowl, apple and cup on plate): 84.1 % (451/536).
  The 27 hidden "next to" combinations alone: 64.4 % (170/264), so below 70 %. Known "next to" combinations: 67.1 % (112/167).
- Sponge 4/36 (only exists in group A). Group A without sponge: 79.9 %.

**Where the 353 failures of 2B happen**

| | A | B | C | D | All |
|---|---|---|---|---|---|
| Hand first closed at something else (or never closed), nothing wrong lifted | 50 | 31 | 42 | 37 | 160 (45 %) |
| Wrong object lifted | 10 | 8 | 18 | 25 | 61 (17 %) |
| Hand closed at the right object, not lifted | 32 | 14 | 8 | 10 | 64 (18 %) |
| Lifted, not placed | 12 | 13 | 19 | 7 | 51 (14 %) |
| At the place, not finished | 1 | 3 | 6 | 7 | 17 (5 %) |

| Objects in the scene | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Success of 2B | 87.0 % (60/69) | 84.9 % (489/576) | 75.7 % (384/507) | 71.4 % (230/322) | 66.7 % (84/126) |

More objects in the scene go together with fewer successes. The cause is not known yet: the failures have not been filmed.

### The version 2 dashboard gives the same results as the test (23 Dec 2026)

`run_app_v2.bat` runs the 2B model (step 38,000) on the laptop (RTX 3050, WSL). The first tasks of the big test were repeated with the
dashboard's own code. All 110 scenes were identical to those on the server.

| Group | Tasks | Server | Dashboard | Same outcome |
|---|---|---|---|---|
| A | 40 | 31 | 30 | 37 |
| B | 40 | 34 | 35 | 35 |
| D | 30 | 25 | 22 | 25 |
| Together | 110 | 90 | 87 | 97 |

**What the 23 failures were:** 12 times the robot never closed its hand in 20 seconds, 4 times it lifted another object, 1 time it could not
lift the right one, 6 times it lost it or did not bring it to the place. So the large group "first closed at something else (or never closed)"
of the big test may be mostly hands that never close, not wrong objects. Few tasks, so check this with films.

`docs/instructions_v2.csv`: 449 instructions (146 combinations), 359 trained and 90 never trained. Checked against the 25,613 training demos:
every one of the 359 occurs at least 8 times, none of the 90 occurs.

### Why the hand goes up and down above the soap bottle (23 Dec 2026)

Seen in the dashboard with "place the soap bottle beside the cup" (a never-trained combination). Repeated on the server in 100 new scenes
(50 known rooms, 50 new rooms, seeds from 60,000, not test seeds) with every decision recorded. 2B, step 38,000.

- 68 of 100 solved, 88 lifted. In 10 of the 32 failures the open hand changes 5 times or more between up and down above the bottle (3 of the 68 successes).
- Clearest case (seed 60017): the bottle is found within 1 to 2 cm, the hand is 0.8 cm beside the grasp point, and it hovers until the time is over.
- The policy sees one moment and has no memory. In the demos, with the open hand 5 to 8 cm above the object centre and within 3 cm sideways, the teacher goes
  up in 6 % of the steps (soap bottle 3 %). All of these are after a missed grasp (20 %), none on a first try. A likely cause, not proven.

Without training, same 100 scenes:

| | Solved | Lifted |
|---|---|---|
| Now (8 of 16 actions, best answer) | 68 | 88 |
| All 16 actions before looking again | 56 | 73 |
| Prefer the answer that continues the last plan (weight 3) | 69 | 92 |

Doing the whole plan stops the hovering but grasps worse. Preferring the last plan makes no clear difference. So this needs training: better demos and a short memory.
A third setting (weight 10) was stopped after 50 scenes (36 against 34) because three tests at once used 57 of the server's 62 GB of memory.

## 23. Stage 1: fix the basics with 12 objects (started 24 December 2026)

Goal: no more up and down above the object, better grasps, the same small model. Three changes:

1. **The teacher keeps the fingers closed after a miss until the hand is up again.** Before, it opened them beside the object and then went up, which looks just
   like the moment before a grasp. The 6,021 old second-try demos are left out of training and replaced by 6,000 new ones (new scenes, seeds from 2,000,000).
   Trial: the old demos open while still low in 278 of 300 cases, the new ones in 0 of 40. More tries are thrown away now (42 % saved, before 60 %).
2. **Memory** (option `+memory`): hand position and finger opening 4, 8, 16, 24, 32 and 48 steps ago (0.3 to 3.2 s). It is hidden in 20 % of the training examples,
   so that the policy does not learn to copy its own movement.
3. **A closer look** (option `+close`): the part of the hand camera picture around the finger tips, twice as large, as 80 more points. The hand camera sees 106 degrees,
   so at a grasp one point covered about 5 cm of the table. No new camera: the policy still has two.

Training: three models of 22.6 to 22.8 M side by side on the same batches, mixture head: only the new demos / + memory / + memory and close look. 40,000 steps
(the best version of 2B was step 38,000), same left-out combinations. `scripts/v2_train.py --head mixture,mixture+memory,mixture+memory+close`.

**The teacher is not the limit.** In the 30,000 demos, tries without a planned mistake are clean and successful in 89 % (cup) to 95 % (mug) of the scenes; sponge 91 %,
soap bottle 90 %. The policy solved only 4 of 36 sponge tasks. (Training rooms only; a test on the 1,600 tasks of the big test follows. Its first run crashed while saving.)

**Speed** (batch 256, pictures of three views): three small models together 1.27 steps per second, 16 GB of GPU memory; the 100 M model (104.2 M) alone 1.19 steps
per second, 25 GB. So 60,000 steps of the 100 M model take about 14 hours. The time goes into the frozen vision encoder and the loading, not into the policy.

Dashboard: the big picture now shows a stand of aluminium profiles instead of the plain pillar. The two pictures of the policy are unchanged, because all demos show the pillar.

**The new demos are ready (24 December).** 6,000 saved from 14,069 tries (43 %) in 2.3 hours. Check: 0 of 6,000 with a problem, 40 of 40 replays identical. 4,989 are packed for
training; the others have a combination that is kept for the test, or let go of a good grasp (30). Most tries were thrown away because the hand held the object although it was meant to miss (4,558).

**Training started 24 December, 03:10 UTC:** 26,944 demos, 1,646,743 examples, 1.53 steps per second. First check at step 2,000 (570 demos from training rooms, 204 from new rooms):

| Model | Size | Loss, known rooms | Loss, new rooms | Action error, new rooms | Fingers right, new rooms | Object found, new rooms |
|---|---|---|---|---|---|---|
| mixture | 22.59 M | 0.184 | 0.181 | 0.0456 | 92.2 % | 6.1 cm |
| + memory | 22.76 M | 0.150 | 0.146 | 0.0345 | 94.4 % | 5.1 cm |
| + memory + close look | 22.76 M | 0.147 | 0.144 | 0.0335 | 95.2 % | 5.3 cm |

A smaller action error with memory does not prove better driving: the last movement helps to guess the next one. Only the driving test decides.

**The teacher on the 1,600 tasks of the big test** (one try, no planned mistake; it knows the exact positions, the policy only sees pictures):

| Group | Teacher | Policy 2B | Both fail | Only the teacher fails |
|---|---|---|---|---|
| A: known rooms, trained combinations | 382/400 (95.5 %) | 295 (73.8 %) | 11 | 7 |
| B: new rooms, trained combinations | 392/400 (98.0 %) | 331 (82.8 %) | 4 | 4 |
| C: known rooms, new combinations | 373/400 (93.3 %) | 307 (76.8 %) | 13 | 14 |
| D: new rooms, new combinations | 398/400 (99.5 %) | 314 (78.5 %) | 1 | 1 |
| All | 1545/1600 (96.6 %) | 1247 (77.9 %) | 29 | 26 |

- So the tasks can be solved; almost all failures of the policy are its own. Sponge: teacher 35/36, policy 4/36. Soap bottle: teacher 98/103.
- Part of why A and C are lower than B and D: the teacher finds the known rooms harder too. Most of its failures are "hand stays some cm away" (42 of 55), so probably places the arm cannot reach well.

**Training, step 4,000**, loss in new rooms: mixture 0.149, + memory 0.121, + memory + close look 0.118. Object found within 4.1 / 3.7 / 3.6 cm. No overfitting: the loss in new rooms is not higher than in known rooms.

**Training finished** 24 December, 11:15 UTC: 40,000 steps in 8.1 h, no crash. Last check, new rooms: loss 0.121 / 0.081 / 0.078, object found within 2.3 / 2.1 / 1.9 cm
(mixture / + memory / + memory + close look). The curves are flat after about step 34,000.

**Choosing the version and the model by driving** (own scenes, seeds from 50,000; the same 200 tasks for every model):

| Model | Best on the check demos, new rooms | Step 40,000, new rooms | Step 40,000, known rooms | Soap bottle beside the cup (lifted) |
|---|---|---|---|---|
| 2B, for comparison | 75.0 % | - | - | 68/100 (88) |
| mixture | 82.0 % | 86.5 % | 79.5 % | 66/100 (84) |
| + memory | 86.0 % | 87.5 % | 79.0 % | 69/100 (90) |
| + memory + close look | 91.0 % (the same file as step 40,000) | **93.0 %** | **80.5 %** | **78/100** (89) |

- The two runs of the third model are the same file: 91.0 and 93.0 %. So 2 points of difference are chance. The higher one of two versions was chosen, so these numbers are a little too good.
- The new demos alone bring most of the gain. Memory alone adds nothing that can be measured. The close look adds about 3 points over both tests, which is not proven with 400 tasks.
- Up and down above the soap bottle (two times or more, never lifted): 2B 4, mixture 5, memory 2, memory + close look 1 of 100.

**The big test: 85.8 % (1,372 of 1,600), 2B had 77.9 % (1,247).** Same 1,600 tasks, no helper, model `mixture_memory_close` step 40,000:

| Group | 2B | Stage 1 | Only stage 1 solves | Only 2B solves | Exact sign test | 95 % range when rooms are drawn again |
|---|---|---|---|---|---|---|
| A: known rooms, trained combinations | 73.8 % | **79.2 %** | 52 | 30 | p = 0.02 | 75.5-82.7 % |
| B: new rooms, trained combinations | 82.8 % | **91.8 %** | 55 | 19 | p < 0.001 | 90.2-93.4 % |
| C: known rooms, new combinations | 76.8 % | **86.0 %** | 58 | 21 | p < 0.001 | 82.4-89.3 % |
| D: new rooms, new combinations | 78.5 % | **86.0 %** | 58 | 28 | p = 0.002 | 81.7-89.9 % |

Trained combinations 85.5 % (first target 85 %), new combinations 86.0 % (first target 70 %).

| Object | 2B | Stage 1 | | Task | 2B | Stage 1 |
|---|---|---|---|---|---|---|
| mug | 65/95 | 90/95 | | in | 431/496 | 468/496 |
| tomato | 347/411 | 372/411 | | on | 332/419 | 359/419 |
| egg | 130/158 | 142/158 | | pick | 202/254 | 227/254 |
| apple | 209/247 | 221/247 | | next to | 282/431 | 318/431 |
| bowl | 68/83 | 74/83 | | | | |
| salt shaker | 29/36 | 32/36 | | **Turn of the hand** | | |
| pepper shaker | 38/50 | 44/50 | | below 30 degrees | 1126/1404 | 1236/1404 |
| soap bottle | 71/103 | 90/103 | | 30 to 60 degrees | 61/93 | 69/93 |
| cup | 160/216 | 173/216 | | above 60 degrees | 60/103 | 67/103 |
| potato | 126/165 | 122/165 | | | | |
| sponge | 4/36 | 12/36 | | | | |

- **Why new rooms look easier:** the new rooms have no sponge, salt shaker or pepper shaker, because there are no new models of them. In the 200 + 200 choosing tasks, objects that need no
  turning reach 91 % in known and 94 % in new rooms; long objects 63 and 92 %. The teacher also finds the known rooms harder (94.4 against 98.8 %).
- **228 failures:** 87 did not close the hand at the right object first (some never closed it), 78 were at the right object but did not lift it, 44 lifted it but did not bring it to the place, 22 were at the place but not finished (a few count twice).
- **Next to work on:** long objects that need a turn (sponge, potato), "next to" (74 %), the cup (80 %).

**Dashboard:** uses the new model (`outputs/v2_stage1/best.pt`, 22.8 M). New: a click on anything in the big picture shows its name above it ("not learned yet" or "part of the room" when the
robot cannot use it). The name is drawn after the picture is made; a test checks that the picture of the model stays the same, pixel by pixel.

**Found after the test: the policy never turns its hand (24 December).** In the dashboard it could not pick up the sponge.

- Sponge, turn needed below 30 degrees: 12/15 in the big test and 5/7 in 24 new scenes. 30 degrees or more: **0/21 and 0/17**.
- Recorded runs (24 potato scenes): the hand comes down with the same angle error it began with (59 stays 59, -87 stays -87). The sum of the rotation actions is 0.00 at every look.
- 64 check examples in which the teacher turns a lot (`dbg_soap/off.py`): moves in x, y, z agree with the demo (correlation 0.97, 0.98, 0.89), the turn does not (0.17; mean size 0.00, demo 4.25).
  The largest turn asked anywhere is 0.0. Model 2B is nearly the same (0.12; 0.18 against 4.25). So this is an old fault, not one of stage 1.
- The demos are right: 2,549 demos (sponge and potato alone) turn by more than 40 degrees, 88 % of it in the first 40 % of the way.
- Probable reason: only 3.8 % of all steps turn, and the loss is an absolute error, for which "never turn" is a cheap answer. Not proven.
- Why nobody saw it: `action_error` is one mean over six directions, and turning is zero most of the time. **The check needs its own number for turning.**
- Effect on the big test: turn of 30 degrees or more 136/196 (69 %), below 1236/1404 (88 %). Mugs, bowls and most potatoes can be held at a wrong angle, a sponge cannot
  (7 cm wide, the open hand is about 1 cm wider).

**"It keeps lifting the cup and putting it back on the plate" (seen in the dashboard, room 1).** The picture shows a mug of the kitchen itself on the plate (handle visible in the hand camera); the cup of the task still stood
behind the hand. So it took the wrong object, and the task was rightly not counted. In 48 recorded runs of "put the cup on the plate" (never trained): 45 solved, and only 1 put the cup down on the plate and lifted
it again. But the policy has no "I am finished": the simulator ends a task when it is right, so no demo shows what to do afterwards.

**Looking for faults on purpose (24 December).** The stage 1 model was driven by the dashboard's own code in all 92 rooms (3 scenes in each: a first instruction, a second one on the same
table, and the second one again in free words). 659 instructions, 545 solved (83 %), 114 failures, no crash. This is a search for faults, not a score that can be compared with the big test.

| Group | Solved | | Group | Solved |
|---|---|---|---|---|
| known rooms | 447/538 (83 %) | | in | 26/27 |
| new rooms | 98/121 (81 %) | | on | 56/67 (84 %) |
| trained combinations | 498/583 (85 %) | | pick | 274/310 (88 %) |
| never trained | 47/76 (62 %) | | next to | 189/255 (74 %) |
| first / second instruction | 227/258, 196/240 | | same scene, known / free words | 128/161, 122/161 |

| What happened in the 114 failures | Number |
|---|---|
| lifted another object of the table | 38 |
| lifted the right one, did not place it right | 27 |
| the hand had to turn, not lifted | 26 |
| at the object, not lifted | 12 |
| closed the hand at something else | 7 |
| fell off the table | 2 |
| lifted a thing that belongs to the room, never closed the hand | 1 + 1 |

- **Wrong object:** 45 runs in 34 scenes. In 19 of 28 cases with a place it lifted the place object ("put the potato next to the apple" -> lifts the apple). A look-alike on the table: 96/131 (73 %),
  none: 449/528 (85 %). Pairs: cup and mug 8/13, tomato and apple 8/13, potato and apple 5/10, salt and pepper 10/14. In the big test 96 runs lifted a wrong object and 94 of them failed.
- **Turning:** below 30 degrees 474/551 (86 %), more 71/108 (66 %); sponge 9/11 and 0/21.
- **Lying objects:** in 41 runs a bottle, shaker, cup or mug lies on its side at the end; 17 of the failures have the wanted object lying down. No demo shows how to lift a lying object.
- **Hits:** 113 runs touched furniture or another object hard: 51 solved (45 %), without a hit 494/546 (90 %). Which is the cause and which the effect is not known.
- **Weak rooms** (half solved or less): 2, 4, 12, 16, 215, 325, 401, 423. In 24 rooms everything was solved.
- **Bathrooms 421, 422, 424, 425 cannot be used:** the room map finds no free surface that is large enough. The big test never used them either, so it covers 16 of the 20 new rooms.
- **Sentences (170 tried without the robot):** refused although clear: "give me the apple", "bring me the egg", "i need the salt", "put the apple down", "pikc up the egg". Obeyed although wrong:
  "why did you take the mug", "is the apple in the bowl"; "first pick the egg then the apple" and "pick up two apples" do only a part and do not say so.
- **Dashboard:** every instruction starts again from the first state of the table, so two tasks in a row are not possible; the message after a failure is wrong when the robot took a thing of the room.

**The same 659 instructions again, two more times (24 December).** Second run: the same, but it also measures how far the hand tips from pointing straight down and if the room camera sees the hand.
Third run: a changed controller that takes back a tilt as soon as the arm can.

| Run | Solved | Lifted a wrong object | Turn of 30 degrees or more |
|---|---|---|---|
| 1 | 545 (83 %) | 45 | 71/108 |
| 2, more measurements | 536 (81 %) | 50 | 70/108 |
| 3, changed controller | 544 (83 %) | 50 | 71/108 |

- Runs 1 and 2 differ in 47 tasks (28 one way, 19 the other), so about 7 % of the tasks are luck.
- **88 tasks fail every time.** By cause: wrong object 41, turn 22, "next to" 12, arm tipped 8, other 5. (A wrong lift in any of the three runs counts as wrong object.)
- **The arm tips:** in 49 of 659 tasks the hand tips by 10 degrees or more, and only 15 of these are solved. The policy never asks for a turn, so it cannot bring the hand back.
  Pictures: 401_0_2, 401_2_1, 403_2_0.
- **The changed controller does not help:** of the same 49 tasks 16 solved instead of 15, all together 25 gained and 17 lost (p = 0.28). It is not used.
- **Not a fault:** the hand outside the room camera's picture at the start: 16 of 19 solved.

**Decision on 24 December:** fix the dashboard and the sentences, a short turning trial, 5,000 demos for the faults. The full training and the new big test come after that.

**Why the hand never turned.** None of the five answers of the mixture head turns (largest turn command 0.03), so it is not a wrong choice between them. Only 2.5 % of the examples need a turn, and the absolute
error counts how often something is wrong, not how much: "never turn" is its best answer. Changes (option `+turn`):

- the three turning directions use the squared error (`ita_policy/heads.py`, `miss`);
- the model also has to tell how far the hand still must turn before the fingers close (`missing_turn`); half a turn counts as the same;
- examples with more than 20 degrees to go come four times as often (`--turns 4`, 9.4 % of all examples);
- `turn_follow` (0 never turns, 1 like the teacher) and `angle_right` are new numbers in every check.

Trial, 8,000 steps, learning rate 2e-4, three models side by side. New rooms:

| Step | Stage 1 model + turn | From zero + turn | Stage 1 model, only more turning examples (control) |
|---|---|---|---|
| 1,000 | -0.01 | 0.31 | 0.00 |
| 2,000 | 0.52 | 0.49 | 0.00 |
| 3,000 | 0.53 | 0.59 | 0.00 |
| 4,000 | 0.55 | 0.57 | 0.00 |

**These numbers are misleading: when the robot drives by itself it still does not turn (24 December).** Early driving test with the model of step 3,000 (stage 1 + turn), 30 tasks with sponge or potato that need a turn of 30 degrees or more
(known rooms, seeds from 72,000):

| Model | Solved | Sponge | Potato | Mean turn before the first closing (needed: 60 degrees) |
|---|---|---|---|---|
| Stage 1 + turn, step 3,000 | 14/30 | 0/8 | 14/22 | 8 degrees, often the wrong way |
| Stage 1 | 15/30 | 0/8 | 15/22 | 0 degrees |

The reason, from the 283 turning examples in new rooms (models of step 4,000):

| What the hand has turned already | Examples | `turn_follow` stage 1 + turn / from zero | Right direction | Angle less than 15 degrees wrong |
|---|---|---|---|---|
| nothing, the very first look | 48 | 0.06 / 0.09 | 0.50 / 0.60 | 0.21 / 0.27 (guessing: 0.17) |
| 3 to 15 degrees | 78 | 0.73 / 0.74 | 0.96 / 0.96 | 0.54 / 0.50 |
| more than 15 degrees | 142 | 0.78 / 0.79 | 0.99 / 1.00 | 0.73 / 0.73 |

- The policy continues a turn that has begun, but it cannot begin one: from the first look the direction is a coin flip. The mean over all turning examples (`turn_follow`) hides this, because in most of them the teacher has begun already.
- The teacher turns in the first 8 steps or so, when the hand is still far away and the object is small in both pictures. No demo in this check shows a hand that has moved for a while and still has to turn, so a missed turn is never made up for.
- Next idea: the teacher first moves above the object and turns there, where the hand camera sees it from near. From now on the first look needs its own number.

**Second turning trial: turn above the object (24 December).** 1,500 new demos, a short training, judged by driving, before the full training.

- Teacher (`Expert(above=True)`, lesson `turn`, seeds from 5,000,000): first above the object, then turn, then down. In every second demo the hand arrives there turned by a random wrong angle (up to 60 degrees, this way is not learned),
  so neither the pose of the hand nor a turn that has begun tells the direction; only the picture does.
- Wanted objects: sponge 35 %, potato 30 %, mug 15 %, soap bottle 12 %, others 8 %. In the old demos only these four ever need a turn of more than 20 degrees (sponge 77 %, mug 78 %, potato 75 %, soap bottle 29 %).
- Made on 24 December: 1,500 demos from 1,771 seeds in 24 minutes, and 120 from new rooms (181 seeds) only for checks.
- 27 pilot demos looked at: from above, the direction of the object is clear in the hand camera; at the first look the object is small.
- Training: old examples with more than 20 degrees to go are left out (`--no-early-turns`, 2 % of the examples), the new turning examples come 25 times (about 9 % of a round), 6,000 steps from the stage 1 weights.
  Two models side by side: with the changed loss and the angle output (`+turn`), and without them, to see if the demos alone are enough.
- New numbers in every check: `right_way` (0.5 is a coin flip) and the same numbers only for turns that have not begun (`begin_...`).
- **First driving result of the new model, already at step 2,000 of 6,000: 27 of the 30 quick tasks** (stage 1: 15), sponge 7/8 (0/8), potato 20/22 (15/22). In 29 of 30 the hand turned at least half of what was needed.
- **Correction: the first trial works better than its early test showed.** That test used the model of step 3,000. At step 8,000 it solves 83 of the 100 tasks in known rooms (stage 1: 57), sponge 17/26 (0/26), potato 33/40 (25/40).
  The coin flip at the first look was measured at step 4,000 in new rooms. In driving it often turns the other way round until the fingers fit, which is just as good, because the hand looks the same after half a turn.

Final driving results (24 December). "Turn" is the first trial at step 8,000 (fix, old demos), "above" the second one at step 6,000 (fix + 1,500 new demos, old far turns left out), "demos only" the same without the fix:

| Test | Stage 1 | Turn | Above | Demos only |
|---|---|---|---|---|
| 30 degrees or more, known rooms (100) | 57 | 83 | **91** | 54 |
| of these sponge / potato / mug | 0/26, 25/40, 26/27 | 17/26, 33/40, 27/27 | 24/26, 37/40, 24/27 | 0/26, 23/40, 25/27 |
| 30 degrees or more, new rooms (60) | 54 | **56** | 50 | - |
| of these potato / mug / soap bottle | 16/17, 24/24, 14/19 | 17/17, 23/24, 16/19 | 17/17, 21/24, 12/19 | - |
| 30 quick sponge and potato tasks | 15 | 26 | **29** | - |
| 200 normal tasks, new rooms | 186 and 182 (two runs) | 183 | 178 | 181 |

- Same tasks compared: known rooms, above against stage 1 38 gained and 4 lost, above against turn 13 and 5. New rooms, above against turn 1 gained and 7 lost. The differences between "turn" and "above" may still be luck (about p = 0.1 each).
- The fix is needed: with the new demos but without it the hand still never turns.
- **Why "above" is weaker in new rooms:** it stops in the middle of the turn (mean 31 of 58 degrees), with mugs and soap bottles whose models it does not know. The new demos have only 210 mugs and 165 soap bottles, and the many old turning
  examples were left out. With the sponge the angle is right in 26 of 26 tasks.
- New rooms are a weak test for turning: they have no sponge, and stage 1 solves 90 % there without any turn.
- Idea: use both, the old far turns and the new demos, in one training.
- Driving tests: 100 tasks in known rooms and 60 in new rooms that need 30 degrees or more (seeds from 70,000), 200 normal tasks in new rooms (seeds from 50,000), the same for the stage 1 model and the first trial.

**Salt and pepper shaker look the same.** Both models have the same shape as their partner; only the powder inside is a little darker (mean difference 11 to 13 of 255), and from above nothing can be seen. So a part of
the "salt instead of pepper" failures is not a fault of the policy. The new demos never show both together (`assets.SAME_LOOK`). Old demos and the old big test are not changed.

**5,000 demos with a lesson** (`ita_sim/lessons.py`, `v2_generate.py --lessons`, seeds from 4,000,000, format 5):

| Lesson | Share | What it shows |
|---|---|---|
| twins | 26 % | two look-alikes on the table; the same table twice, each of them is wanted once |
| swap | 20 % | "A next to B" and "B next to A" on the same table |
| second | 20 % | a second task on a table where a first one was done, also from the plate or out of the bowl |
| crowded | 18 % | at least three more objects than needed |
| lying | 16 % | the wanted bottle or shaker lies on its side |

Checks before the start: 24 of 24 new demos and 15 of 15 old ones replay exactly (0.0 mm). Combinations kept for tests are not made. 51 of 70 first tries gave a clean demo.
Finished on 24 December: 5,000 demos from 7,942 seeds (1,396 of them skipped as kept for tests). Twins 1,222, crowded 984, lying 936, second 933, swap 925; next to 2,280, pick 1,604, on 714, in 402.
All 5,000 can be read and make sense, 40 of 40 replay exactly. They are not packed and not trained yet.

**Dashboard:** the table stays as it is between two instructions. The arm first puts down what it holds and goes back to its start (fixed movements, not the model). A new scene comes only when the task is impossible, and the
reason is said. If no new scene can be built, the old one comes back exactly. A thing of the room that was lifted by mistake is named. The four bathrooms without a free place are not offered any more (88 rooms).
Test with the stage 1 model: 14 rooms, 4 instructions in a row each, no crash; 31 of 44 driven tasks solved, 12 were already done.

**Sentences:** "give me the apple", "i need the salt", "take the egg off the plate", "move the apple from the bowl to the plate", "pikc up the mgu" are understood. Questions, "two apples", two tasks in one sentence and
"the shaker" are refused with a fitting reason. 68 tests.

### Search for the remaining faults, and the full training (night of 24 to 25 December 2026)

Plan for 25 December: look for more faults and fix what can be fixed with the 12 objects. The rooms of the final test stay unused.

**Eight hard groups of tasks**, driven by the best model so far (first turning trial, step 8,000):

| Group | Seeds from | Solved |
|---|---|---|
| Two look-alikes on the table, known rooms | 80,000 | 71 of 100 |
| Two look-alikes, new rooms | 92,000 | 38 of 60 |
| A second task on the same table | 82,000 | 56 of 101 |
| The wanted bottle or shaker lies down | 84,000 | 24 of 101 |
| "Next to", never trained, known rooms | 86,000 | 74 of 101 |
| "Next to", never trained, new rooms | 94,000 | 45 of 61 |
| "B next to A" instead of "A next to B" | 88,000 | 75 of 103 |
| Many objects on the table | 90,000 | 83 of 101 |

Causes of 158 failures (without the lying objects and the known-room "next to" group): the model means another object 74, it is at the object but does not lift it 29, lifted but put down wrong 19, it means another place 15, it means the right
object but the hand goes elsewhere 12, the arm tips over near its limit 8, the hand never closes 1.

**Why it means the wrong object.** The model shows a point on the object it was asked for. In new rooms the point is right for 98.5 % of the recorded demos. When the same picture gets a sentence about another object of the table, it is
right for only 50.4 %. So it had learned to look where the hand is going, not to connect the word with the object. This was never checked before, because every picture was only ever used with its own sentence.

**The fix:** the place of every object of the table is now known for old demos too (`scripts/v2_objects.py` builds their scenes again from the seeds). In training each picture also gets a question about another object of the table
(`ask_weight`), only for the point, not for the movement. New checks: `ask_right`, `found_right`.

**A second picture encoder does not help.** One token per object, new rooms, which of the 12 kinds is it: DINOv2 61.9 %, SigLIP2 62.7 %, both 66.1 %. Apple against tomato stays at 66 % or less for all of them: the objects are only about 15 pixels
wide in the room camera. DINOv2 alone stays.

**The model says when it is finished** (option `finish`): one more output, learned from the end of each demo. The dashboard stops when it is above 0.5, instead of waiting for the simulator. `v2_eval.py --own-end` counts a task only when the
model stopped by itself.

**Learning from its own mistakes** (`ita_sim/correct.py`, `scripts/v2_correct.py`, seeds from 6,000,000): the model drives; when it goes to the wrong object, closes on nothing, loses the object, tips the arm over or is too slow, the teacher
takes over from that state and finishes the task. Only the steps of the teacher are learned. Small test: 14 corrected demos in 1.3 minutes.

**Full training `v2_full1`:** 33,000 demos + second tries + 5,000 lessons (twice) + 1,500 turning demos (twice), memory + close look + turn + finish, 22.8M, starts from the first turning trial, learning rate 2e-4, 40,000 steps. Pictures
of a turn near the object count 20 times (`--turns 20`), of a turn far away 3 times (`--early-turns 3`): in the second trial the far turns were left out completely and new rooms got weaker. From step 10,000 on the corrections are added.

Speed: the simulator test now works without waiting for the slowest room, about 4 times faster. One step of 66 ms needs about 75 ms, almost all of it physics; pictures cost nearly nothing.

### Result of the full training, and round 2 (25 December 2026)

`v2_full1` finished all 40,000 steps. Driving, the same seeds for both models ("before" is the first turning trial, step 8,000):

| Group | Before | v2_full1, step 40,000 |
|---|---|---|
| Lying bottle or shaker | 24/101 | 95/102 |
| Second task on the same table | 56/101 | 86/101 |
| Look-alikes, new rooms | 38/60 | 54/62 |
| Look-alikes, known rooms | 71/100 | 92/102 |
| Many objects | 83/101 | 98/103 |
| Turn of 30 degrees or more, known rooms | 83/100 | 92/101 (sponge 22/27, before 17/26) |
| Turn of 30 degrees or more, new rooms | 56/60 | 56/61 |
| "Next to", never trained, new rooms | 45/61 | 51/61 |
| "Next to", never trained, known rooms | 74/101 | 76/101 |
| Swapped pairs | 75/103 | 77/102 |
| Normal tasks, new rooms | 183/200 | 181/200 |

In new rooms the question about another object of the picture is now right in 94.4 % (before 50.4 %).
138 failures: wrong object first 60, lifted but not finished 45, right object but not lifted 20, arm tips or pushes 13.

**Word order.** Swapped pairs that were never trained, while the other order was trained: 5 of 18 solved, in 13 the robot took the place object. Trained pairs: 50 of 56, never the wrong one of the two. The model remembers the pair and does not read
the order. On recorded pictures of new rooms it points at the place object in 19.3 % of such questions. **Fix** (option `apart`): wanted object, what to do and place are read one by one by the text encoder and get their own mark.

**Corrections of round 1** (model of step 10,000 drives): 1,720 from 9,520 seeds, but only 675 were packed. The filter for early second-try demos also threw out every correction in which the hand held something. Also, 660 takeovers were named
"took a thing of the room"; in 651 of them the wanted object was the nearest one: it slipped out of the fingers and they were still closing. The teacher then opened the hand at once, against the rule that it stays closed until it is up.
Now the check waits until the fingers stand still, and those 660 are left out.

**The model ends the task itself** (102 tasks in new rooms, nothing else ends them but the time): 81 of 102 when one look is enough, 91 of 101 with two sure looks in a row, 88 of 100 with three. Two looks are used in the dashboard too.

**Round 2 `v2_full2`:** starts from `v2_full1`, `+apart`, 30,000 steps, learning rate 2e-4; the good corrections of round 1 and new ones of the better model (seeds from 6,020,000, goal 1,200) join after a restart, four times each.
`packed_second` was made again with picture quality 85 (14 GB to 10 GB).
Word order on recorded pictures of new rooms, about 490 questions each ("points at the place" = takes the place object for the wanted one):

| Pair | `v2_full1`, step 40,000 | `v2_full2`, step 10,000 |
|---|---|---|
| Never trained, other order was trained | right 63.7 %, at the place 19.3 % | right 88.9 %, at the place 0.8 % |
| Never trained, both orders | right 81.6 %, at the place 1.0 % | right 84.3 %, at the place 0.2 % |
| Trained, the other order of the first group | right 72.3 %, at the place 16.1 % | right 72.1 %, at the place 1.0 % |

Reading object and place apart removes the mix-up on pictures. Driving tests follow when the training is done.

**Corrections of round 2** (`v2_full1` drives): 1,201 saved from about 9,000 seeds, all checked, 30 of 30 replays succeed. The model solved 5,750 of the seeds alone. With 1,060 good ones of round 1 they are `packed_corr` (2,261 demos, 2.85 GB).
They joined the training at step 14,000 of 30,000: 35,529 demos, 3.12 million examples with the repeats.


**Result of round 2** (25 Dec 2026, 30,000 steps finished; same task seeds as the table above, small test):

| Tasks | `v2_full1` | `v2_full2`, step 20,000 | `v2_full2`, step 30,000 |
|---|---|---|---|
| Lying bottle | 95/102 | 95/103 | 93/101 |
| Second task on the same table | 86/101 | 92/103 | 92/102 |
| Look-alikes, known rooms | 92/102 | 94/102 | 93/102 |
| Look-alikes, new rooms | 54/62 | 57/63 | 57/62 |
| Many objects | 98/103 | 94/102 | 95/102 |
| Turn of 30 degrees or more, known rooms | 92/101 | 96/101 | 98/101 |
| Turn of 30 degrees or more, new rooms | 56/61 | 56/61 | 57/61 |
| "Next to", never trained, new rooms | 51/61 | 58/63 | 56/62 |
| "Next to", never trained, known rooms | 76/101 | 87/101 | 90/101 |
| Swapped pairs | 77/102 | 96/103 | 94/102 |
| Normal tasks, new rooms | 181/200 | 189/202 | 194/202 |
| **All** | 958/1096 (87.4 %) | 1014/1104 (91.8 %) | **1019/1098 (92.8 %)** |
| Ends the task itself (two sure looks) | 91/101 | 91/103 | 94/102 (right 93 of 97 when it said done) |

Failed tasks: 27.6 % (turn trial, step 8,000), 12.6 % (`v2_full1`), 7.2 % (step 30,000). Steps 20,000 and 30,000 are close: 29 tasks solved only by the first, 43 only by the second, which can still be chance.
79 failures of step 30,000: lifted but not put right 40, not lifted 19, wrong object 11 (60 before), arm tips 9. Weakest objects: soap bottle 121/141, pepper shaker 43/49, cup 75/85.
These groups were used to find faults and to choose the step, so this is not the final score. The big test (3,200 tasks) has not been run.
Step 30,000 is now the model of the dashboard (`outputs/v2_full2/best.pt`); four instructions given to the running dashboard were solved.


**Big test of `v2_full2`, step 30,000** (25 Dec 2026, 3,228 tasks, seeds 10,000 to 34,999, never used to choose anything in this round):

| Group | Stage 1 model | `v2_full2` | 95 % range |
|---|---|---|---|
| A: known rooms, trained combinations | 79.2 % | 382/404 = 94.6 % | 91.9 to 96.4 |
| B: new rooms, trained combinations | 91.8 % | 388/402 = 96.5 % | 94.2 to 97.9 |
| C: known rooms, never-trained combinations | 86.0 % | 380/403 = 94.3 % | 91.6 to 96.2 |
| D: new rooms, never-trained combinations | 86.0 % | 390/403 = 96.8 % | 94.6 to 98.1 |
| **A to D** | **85.8 %** | **1540/1612 = 95.5 %** | |
| Turn of 30 degrees or more | - | 193/200 = 96.5 % | 93.0 to 98.3 |
| Many objects | - | 195/205 = 95.1 % | 91.3 to 97.3 |
| Look-alikes | - | 186/201 = 92.5 % | 88.1 to 95.4 |
| Lying objects | - | 184/201 = 91.5 % | 86.9 to 94.7 |
| Ends the task itself (right 182 of 193 when it said done) | - | 185/203 = 91.1 % | 86.4 to 94.3 |
| "Next to", never trained, new rooms | - | 184/202 = 91.1 % | 86.4 to 94.3 |
| Second task on the same table | - | 181/204 = 88.7 % | 83.7 to 92.4 |
| Swapped pairs | - | 177/200 = 88.5 % | 83.3 to 92.2 |
| **Hard groups** | - | **1485/1616 = 91.9 %** | |
| **Everything** | - | **3025/3228 = 93.7 %** | |

On the 1,600 tasks that both models did (same seeds, same scenes): 1,372 before, 1,528 now; 196 fixed, 40 newly failed. Sponge 33 to 92 %, potato 74 to 97 %, cup 80 to 95 %, "next to" 74 to 92 %; salt shaker 89 to 86 % (36 tasks), pepper shaker 88 to 86 % (50 tasks).
203 failures: lifted but not put right 83, not lifted 64, arm tips 30, wrong object 26. Rooms 26 to 30 of each kind are still unused.

The same 3,228 tasks by task, object and room (the known rooms hold more of the hard tasks, so do not compare them directly with the new ones):

| Task | Solved | | Object to pick up | Solved | | Room | Known | New |
|---|---|---|---|---|---|---|---|---|
| in | 664/680 (97.6 %) | | tomato | 534/548 (97.4 %) | | kitchens | 482/523 (92.2 %) | 435/462 (94.2 %) |
| pick up | 615/640 (96.1 %) | | potato | 393/411 (95.6 %) | | living rooms | 483/519 (93.1 %) | 453/465 (97.4 %) |
| on | 630/674 (93.5 %) | | mug | 235/246 (95.5 %) | | bedrooms | 439/473 (92.8 %) | 375/399 (94.0 %) |
| next to | 1116/1234 (90.4 %) | | egg | 327/343 (95.3 %) | | bathrooms | 279/298 (93.6 %) | 79/89 (88.8 %) |
| | | | apple | 433/457 (94.7 %) | | all | 1683/1813 (92.8 %) | 1342/1415 (94.8 %) |
| | | | sponge | 102/109 (93.6 %) | | | | |
| | | | salt shaker | 127/136 (93.4 %) | | | | |
| | | | cup | 302/327 (92.4 %) | | | | |
| | | | bowl | 141/153 (92.2 %) | | | | |
| | | | pepper shaker | 152/169 (89.9 %) | | | | |
| | | | soap bottle | 279/329 (84.8 %) | | | | |

A solved task takes 4.2 seconds of robot time (median). In 247 of the 3,025 solved tasks the arm touched something on the way.

This model is release 2.0.0.


## 24. Version 3, step 1: how does version 2 do with objects it has never seen? (26 Dec 2026)

No training. The release model (`outputs/v2_full2/best.pt`) gets objects of kinds that were never in its demos or in any test.

**Objects.** 28 kinds of the same library are added as a separate list (`NEW_KINDS` in `ita_sim/assets.py`), so all scenes of the 12 known kinds stay the same. Big things are scaled down until the narrow side fits between the fingers
(book, bread, lettuce, statue, teddy bear, ball ...), so they look like the travel or toy size. Left out: knives, credit cards and CDs (1 mm thick), and everything that does not make sense at that size.

**Can the scripted teacher lift them?** Without that the test would not be fair. 4 tries each in 10 training rooms: 23 of the 28 kinds work after two repairs. The repairs: the spray bottle must be held near its top, and the alarm clocks are fixed to the world in the library.
After that 77 of 82 tries with the 23 kinds that stay succeed (the few failures are spread over book, keys, bar of soap, ball and ladle). Pen, pencil, fork, spoon and spatula (about 1 cm thick) cannot be lifted yet, at any finger height tried (+7 to -4 mm); no task asks for them (`TOO_THIN`).

**Test** (`scripts/v2_eval.py --new-objects`): new rooms (21 to 25 of each kind), the four kinds of task equally often, the wanted object is new, the place is a known one, up to 3 known objects beside it. A thing that the same words would also fit is taken away.

**Stopped early (26 December).** The plan changed to one model for many arms, which will learn these objects anyway. Until then 17 of 47 tasks were solved (36 %; 95 % range about 24 to 50 %), in new rooms, one try each. The causes were not
sorted, and the 40 control tasks with known objects were not run, so this is only a rough starting value.

## 25. Version 3: six arms in one simulation (26 December 2026)

Goal: one model that drives different arms. The policy never saw joint angles, only the pose of the hand and the fingers, and it answers with movements of the hand. So its design does not have to change; every arm turns the hand
movement into its own joints (`ita_sim/arms.py`, `EnvConfig(arm=...)`).

| Arm | Field | Joints | Hand |
|---|---|---|---|
| Franka FR3 | research | 7 | Robotiq 2F-85 |
| Universal Robots UR5e | industry | 6 | the same |
| FANUC CRX-5iA | industry | 6 | the same |
| KUKA LBR iiwa 14 | industry, medical | 7 | the same |
| UFACTORY xArm7 | research, service | 7 | the same |
| SO-101 | education | 5 | its own, only one finger moves |

Models: MuJoCo Menagerie, commit 0b8773a, 71 MB, licences BSD-3 or Apache 2.0 (in each folder). The five big arms start with the hand in exactly the same pose and have the same hand camera.

**Teacher, 20 normal tasks (pick, in, on, next to) with the same seeds in 10 training rooms:**

| Arm | First try | After repairs |
|---|---|---|
| Franka | 20/20 | - |
| UR5e | 20/20 | - |
| xArm7 | 10/11 | - |
| FANUC | 16/20 | 16/17 |
| KUKA | 5/17 | 16/17 |
| SO-101 | 2/5 | 27/30 |

Tasks without a valid scene are not counted. What was wrong:

- **KUKA dropped things while lifting.** Its model has no motor inertia (armature 0), so the joints shook (median joint acceleration 184 rad/s2, 27 with armature 0.1). Now all added arms have at least 0.1.
- **FANUC** hit the wall behind it with its elbow (now 30 cm of free floor around it instead of 17) and stopped 2 cm too early, because the motors of the model are very soft (gain 400, now 2000; the force limits are unchanged).
- **The last joint of KUKA, FANUC and UR5e** started close to its limit: the hand is mounted turned by 180 or 90 degrees. KUKA cannot reach down closer than 44 cm, so its table starts there.
- **SO-101**: stands on a 16 cm block on the table, objects at 17 to 30 cm, all of them at 70 % of their size and at most 10 cm high; the hand goes around its own base, not across it; the finger that does not move stands 1 cm beside
  the object; the hand goes 1 cm lower. Before that, normal apples and bottles got stuck between its fingers.

**The old scenes are unchanged:** with the Franka the same seeds give exactly the same movement as before; the pictures differ by as much as two runs of the old code (at most 14 of 255 in a few pixels).

**More variety for the new demos** (`EnvConfig(wide=True)`): scene camera from 0 to 160 degrees around the table, 15 to 70 degrees high and 0.5 to 1.8 m away (before 30 to 150, 22 to 55, 0.75 to 1.25); the stand up to 20 cm below the table
or 5 cm above it; the hand starts up to 8 cm away from its usual place in every direction and turned by up to 40 degrees (SO-101 3 cm).

**Teacher with this variety** (the same seeds for all arms; scenes that could not be built are not counted):

| Arm | Solved | Solved and touched nothing |
|---|---|---|
| Franka | 24/25 | 24 |
| UR5e | 24/25 | 24 |
| FANUC | 20/22 | 20 |
| KUKA | 13/14 | 13 |
| xArm7 | 23/24 | 22 |
| SO-101 | 16/21, after a repair 26/32 | 21 |

KUKA has fewer tries because the time limit ended its test; xArm7 and SO-101 were tested afterwards. The repair for SO-101: "next to" was put down at the free place closest to 50 cm from the base (it reaches 30 cm), and the hand went up 12 cm
after letting go (now 7 cm). 81 % is only just above the goal of 80 %, with few tries.

**Demos for six arms** (`v2_generate.py --arms`). The arm goes round with the seeds. 38 % normal tasks, 25 % with a new object, 25 % lessons, 12 % the lesson "turn"; in half of the normal and new ones the hand also turns only above the object.
Combinations kept for tests are never made, and every fourth model of a new kind is kept for tests too. About half of the other things on the table are of the new kinds.

**Training from the videos** (`v2_pack.py --videos`). Before, all pictures were unpacked first (about 2.2 MB per demo, 264 GB for 120,000 demos). Now they are read out of the videos (47 GB in total). One picture read with `decord` is exactly
the same as when the whole video is unpacked (12 of 12 pictures). It takes about 15 ms with the laptop busy, against 0.8 ms for a JPEG; OpenCV needs 37 ms. 100M training needs about 610 pictures per second, so 6 to 9 processor cores.
This is a calculation; the speed on the server is not measured yet.

**The close look was wrong for SO-101.** The part of the hand camera that is shown twice as large was fixed for the Robotiq hand. SO-101 has its camera elsewhere and holds things close to the finger that does not move, so the object was cut off. Now
every hand has its own window (`ArmKind.look`), checked with pictures, and it is saved with every demo.

**Trial of the generator on the laptop** (combinations kept for tests are not counted):

| | First trial | After the repair |
|---|---|---|
| Usable demos, all arms | 51/87 (59 %) | 47/66 (71 %) |
| with a new object | 10/33 | 10/16 |
| SO-101 | 7/15 | 5/12 |

- **Repair:** 108 planned pick-ups of nine flat kinds with all arms (89 done): the arms lift them (79 of 89), but a demo was thrown away as soon as the fingers pressed on the table with more than 15 N. Measured: mostly 20 to 60 N. Holding them 4 or 8 mm
  higher makes book and newspaper slip with the Franka. Now up to 60 N on the table surface is allowed for flat things and for SO-101; for everything else it stays at 15 N. Keys (7 mm high, 6 of 12) are no longer asked for.
- SO-101 gets 1.7 times as many tries, so that all arms end with about the same number of good demos. New objects have 28 % of the tries.
- All 98 saved demos are complete. 12 of them played again (all six arms, also twins, second, turn and lying): 12 successes, no difference in the hand position.

**Practice run of the 100M training** (laptop, 46 demos, 60 steps of 8 examples): 104.2 M parameters, everything runs, all parts of the error are computed. This says nothing about how good it gets.
Reading examples from the videos: 42 per second with one process, 123 with four, no growing memory. Training on the server needs about 305 per second, so 8 to 12 processes (to be measured there).

**First 1,000 demos on the server** (26 December, 12 processes, 18 minutes, 3,308 per hour):

| Arm | Usable |
|---|---|
| Franka | 151/203 |
| UR5e | 137/204 |
| FANUC | 150/233 |
| KUKA | 171/237 |
| xArm7 | 138/228 |
| SO-101 | 253/417 |

- 1,000 of 1,522 tries are usable (66 %; combinations kept for tests are not counted). The most common reasons for the others: a planned miss that held the object after all (184) and no valid scene (131). Both are thrown away.
- All files are complete. 60 demos played again: 60 successes, no difference in the hand position. 341 MB in total, so 120,000 demos need about 41 GB.
- **Repairs after looking at them:** SO-101 had too many demos (its extra tries go from 1.7 to 1.1 times), and its objects covered only half as many pixels as for the other arms (median 146 against 221 to 301). Its camera now stands at 0.35 to
  1.26 m instead of 0.5 to 1.8 m. The first 1,000 demos stay in the data as they are.
- **Reading from the videos on the server:** 472 examples per second with 16 processes when no file is in memory, 553 when all are. Needed: about 320.
- **Speed of the 100M training there:** 1.25 steps per second with batches of 256 (240 steps, then thrown away). 100,000 steps take about 22 hours without the checks.

### Look at the environments (27 December 2026)

- **Rooms.** 111 room files, all from houses (kitchens, living rooms, bedrooms, bathrooms). 8 have no place for the arm. Used: 72 for training, 20 for checks, 11 kept for the final test. There is no factory, warehouse, laboratory, hospital or office.
- **Fault found.** The model of the xArm7 has its base 12 cm above its origin, so the arm floated above its pillar. Only the look is wrong: positions and movements are right. The demos made so far have this fault in the pictures of the xArm7.
- **Wide stand** (`EnvConfig.stand`, saved in every demo; off = the old thin pillar): plate of 34 to 54 cm with bolts, ribs, tube, mounting plate. Only the tube takes part in the physics. Trial on the server: 60 demos made, 0 broken, 20 of 20 replays exact. All 39 simulation tests passed before the setting was added; after it, the 17 tests that touch the stand passed. Not used in the running demos yet.
- **Replays.** 56 of 60 of the first demos are rebuilt exactly. The other 4 (all SO-101) get another wording of the same instruction, with the old code too, so the stand is not the reason.
- **Bases with wheels.** Share of the robot places in the training rooms (40 rooms, 12 tries each) with enough free floor:

| Base | Kitchen | Living room | Bedroom | Bathroom |
|---|---|---|---|---|
| Cabinet or frame on wheels, 62 x 52 cm | 65 % | 64 % | 49 % | 61 % |
| Mobile robot, 72 x 50 cm | 49 % | 39 % | 36 % | 46 % |

- `scripts/v3_show.py` opens the environments one by one, or makes videos of them.

### Workplaces for the arms (27 December 2026)

Ten kinds of workplace, 30 versions of each, built by code (`ita_sim/places.py`). They follow places where these arms are really used; sources in [REFERENCES.md](REFERENCES.md).
Split as for the houses: 200 for training, 50 for checks, 50 kept for the final test. Not used in the running demos yet.

**Teacher in the training versions** (406 tasks, no trained model; a task counts when it is solved and nothing else was touched):

| Arm | Solved | | Place | Solved | Base used there |
|---|---|---|---|---|---|
| Franka FR3 | 95 % | | Machine tending | 93 % | steel stand |
| UR5e | 97 % | | Production line | 90 % | steel stand |
| FANUC CRX-5iA | 81 % | | Assembly bench | 90 % | frame |
| KUKA iiwa 14 | 98 % | | Packing station | 88 % | mobile robot |
| xArm7 | 90 % | | Test bench | 93 % | frame |
| SO-101 | 88 % | | Chemistry laboratory | 90 % | mobile robot |
| | | | Blood laboratory | 100 % | cabinet |
| | | | Hospital room | 92 % | cabinet |
| | | | Coffee kiosk | 87 % | steel stand |
| | | | Classroom | 92 % | frame |

- 37 to 42 tasks per place and 65 to 70 per arm, so one value can be off by about 10 points.
- A scene was found for every seed. Where the base of a place does not fit after six tries, the arm stands on the steel stand. SO-101 always stands on the table.
- In houses: cabinet in kitchens and bathrooms, mobile robot in living rooms, frame in bedrooms.
- After this check only colours, floors and light were changed, and the hospital rooms got clean walls.
- **Speed.** On the server a look takes 3 to 7 ms in the workplaces and in the houses. The physics is 10 to 20 times faster in the workplaces, because fewer things touch each other. On the laptop drawing is much slower (machine tending 2.5 s per look, kitchen 0.4 s). Shadows and one reflecting floor cost most of it; not solved.
- **Limit.** The objects that the arm moves are still the household objects (cup, apple, plate). Parts, tubes and boxes in the workplaces are fixed scenery.
- **Trial of the demos** (server, temporary folder, houses and workplaces together): 193 tries gave 120 demos (62 %; 27 of the other tries were left out on purpose, because their combinations are kept for tests). 0 broken, 30 of 30 replays exact, 2,180 per hour with 4 workers next to the running demos. 81 of the 120 were in workplaces.
- **Old demos with the new code:** 60 of 60 demos of part 1 replay exactly.
- **Tests:** all simulation, model and app tests pass. The tests of the workplaces ran on the laptop, the others on the server.

### Objects for the workplaces (27 December 2026)

The limit above is now being removed: 15 objects that the arms really handle in such places, and a tray to put them on. All are made by our own code (`ita_sim/parts.py`), in real sizes, 8 versions of each (6 for training, 2 kept for tests).

- Factory: gear, shaft, hex nut, bolt, bearing, metal block, valve. Assembly and tests: battery, screwdriver, tape roll. Packing: cardboard box. Laboratory: sample tube, beaker. Hospital: pill bottle, medicine box.
- **They stand still.** All 128 versions tilt at most 0.3 degrees and do not slide.
- **Teacher, 163 tasks in the workplaces: 148 solved (91 %).** Franka 23/26, UR5e 26/26, CRX-5iA 27/30, iiwa 26/26, xArm7 22/26, SO-101 24/29. Pick 48/51, on the tray 50/56, next to 50/56.

| Object | Solved | Object | Solved | Object | Solved |
| --- | --- | --- | --- | --- | --- |
| battery | 12/12 | pill bottle | 10/10 | hex nut | 9/10 |
| cardboard box | 12/12 | medicine box | 9/9 | bearing | 9/11 |
| metal block | 12/12 | tape roll | 11/12 | sample tube | 9/11 |
| valve | 12/12 | bolt | 10/11 | screwdriver | 9/12 |
| shaft | 9/10 | gear | 8/9 | beaker | 7/10 |

- With 9 to 12 tasks per object, one value can be off by 20 points or more.
- **First try and what was changed.** In a short test of 34 tasks the fingers pressed on the table with the hex nut (0 of 3) and the screwdriver (1 of 3). They now hold these two and the valve a little higher.
- **Not done yet:** the demo generator does not ask for these objects by itself. That comes after the look is approved.

### Real cases: moving line, assembly, repair (27 December 2026)

Work that is more than one pick and place, or that moves something without picking it up (`ita_sim/cases.py`, `ita_sim/fixtures.py`). New places for it: 30 moving lines (1601-1630), 30 small ones for the SO-101 (1701-1730) and 30 repair workshops (1501-1530), split like all others.

- **The belt** really carries the parts by friction, 5 to 12 cm/s (2 to 5 cm/s on the small one). About one in three belts waits when a part is in front of the arm.
- **Teacher, 159 tasks, all six arms: 138 solved (87 %), 134 of them (84 %) without touching anything else.** Franka 24/24, UR5e 21/22, CRX-5iA 20/24, iiwa 23/24, xArm7 24/27, SO-101 26/38.

| Case | Example | Solved |
| --- | --- | --- |
| pack | "put the bolts in the box" (a full box is 4 parts, 1 to 3 are missing) | 24/28 |
| sort | "take the rusty gear off the line and put it in the red box" | 24/27 |
| fit | "put the bearing on the pin" | 24/27 |
| battery | "change the battery" (old one out, new one in) | 16/16 |
| valve | "close the valve", "open the valve" | 20/23 |
| button | "press the green button" | 21/23 |
| toolbox | "close the toolbox" | 9/15 |

- **Left out:** the SO-101 does not get the battery (it needs about 1.5 mm) and the toolbox (too big).
- **What was wrong first:** hinge limits were read as degrees; a fixed fixture touched its own button; the hand followed the belt 1 cm behind with the UR5e (the lead now corrects itself); the box of the small line stood outside the reach of the SO-101.
- **Speed.** One extra friction pass (noslip) took 3/4 of the physics time on the line. It is off for belt scenes only.
- **Laptop drawing.** Here one picture of the line takes about 4 s, and even without shadows and reflections about 0.7 s for 660 pieces, whatever their size. So the number of pieces costs the time. Videos were made on the server.
- **Not known yet:** whether the policy can learn the moving belt. It sees one moment and the past path of its own hand, not the speed of the belt.
- **Not done yet:** saving and replaying these cases as demos, the new sentences in the text part, and their share in the demo mix.

### Six more cases, 87 new kinds of objects and the full demo mix (27 December 2026)

This closes the open points of the section above: cases are now saved and replayed as demos, the text part reads every sentence, and the cases have a fixed share in the mix.

**Six new cases** after real jobs of such arms: load or unload a machine (also its door and start button), test station (red or green lamp, then the right bin), kit tray, tubes in a rack, stacking boxes, feeding a belt from a box. Together 13.

**Better teacher.** 14 of the 21 failures before were poses that the arm cannot reach. The teacher now checks this first, looks for a better way to turn the hand, and tries the same scene again in up to 4 ways. Failed tries are never saved.

| Teacher, 13 cases, six arms | Before | Now |
| --- | --- | --- |
| solved | 138/159 (87 %, 7 cases) | 114/117 (97 %) |

- iiwa 17/17, Franka 20/21, UR5e 16/16, SO-101 16/18, xArm7 23/23, CRX-5iA 22/22. 107 on the first try. 2 more toolbox scenes had no place that the arm can reach.
- The SO-101 does not get battery, toolbox, machine, rack and feed.

**Belt speed as input.** One picture does not show speed. The policy can get the speed of the belt, as a real line measures it (`+belt`). It is saved in every demo and is zero without a belt. Not trained yet.

**New objects.** 594 models of 91 kinds from Objaverse (packed by MolmoSpaces) were chosen by looking at pictures. All licences allow this use; authors are in `ita_sim/library.json`. `scripts/v3_get_objects.py` lets each one fall on a table, makes it as big as the hand can hold and computes where two fingers fit. Every 4th model is kept for tests, and 10 whole kinds are hidden from training: donut, stapler, toy train, wrench, banana, padlock, computer mouse, cheese, power drill, binoculars.

| Picking them up, 3 tasks per model | Franka | SO-101 |
| --- | --- | --- |
| first version | 60 % (426/714, part of the models) | not tested |
| holds through the middle, small feet below the object | 82 % (1430/1746) | 75 % (781/1047, part) |
| plus softer contact and the full width for the fixed finger | 88 % (1531/1746) | 82 % (1241/1506) |

- What was wrong: fingers held round things beside the middle, so they were squeezed out; uneven bottoms touched the table at two points only, trembled and sank in up to 6 mm; hard contacts at a few corners made dice and bricks spin away; the width of a hold was scaled twice.
- 27 models that the Franka never picked up (thin or very flat) and 4 kinds with fewer than 3 models left (chain, crowbar, spark plug, toothbrush) are taken out. **Left: 87 kinds, 547 models.** With the 56 kinds from before: 143 kinds.
- 80 models are too tall for the SO-101 and are not given to it.

**Trial of the full mix** (server, test folder, 8 workers): 400 demos from 460 seeds (87 %; 11 more were left out on purpose for tests), 0 with a problem, 60 of 60 exact replays, about 3,900 per hour, 527 KB and 87 steps per demo. 217 of 400 were cases, 72 had a new object as the target. By arm: iiwa 65/70, UR5e 67/76, Franka 70/80, CRX-5iA 57/66, SO-101 69/82, xArm7 72/86. This was before the 27 models were taken out.

**Part 1 of the demos is finished:** 39,667 demos, 14.1 GB, 0 with a problem, 60 of 60 exact replays. Houses and household objects only.

**Tests** with the final 547 models: 80 of 80 simulator tests and 36 of 36 model tests pass (server).

### New mix for the last 79,333 demos (27 December 2026)

The trial above would give only about 180 demos per new kind of object as the one to pick, about 30 per kind and arm. In the turning trial of version 2, about 200 demos per kind were too few for models it had not seen. So the mix changes; the total stays the same (120,000).

| | Before | Now |
| --- | --- | --- |
| Real cases / single tasks with all objects / lessons | 49 / 36 / 15 % | 40 / 50 / 10 % |
| New objects as the target in these single tasks | 62 % | 80 % |
| New object as the target, all demos of the trial | 72 of 400 (18 %) | 138 of 400 (34 %) |
| Expected demos per new kind, in 79,333 | about 180 | about 355 |

- Among the cases, feeding the belt (4 to 6 %), battery and rack get a little more; kit, button, valve and machine a little less.
- **Trial of the new mix** (server, 13 workers): 400 demos from 486 seeds (82 %), 0 with a problem, 60 of 60 exact replays, 518 KB and 87 steps per demo, about 5,200 per hour. No hidden kind was a target. 201 of 400 are cases.
- Tests with this code: 80 of 80 simulator tests and 36 of 36 model tests pass (server).
- **Started 27 December, 18:10 UTC:** parts 2 and 3, 39,667 demos each, 12 workers.
- **Part 2 finished 28 December, 01:29 UTC:** 39,667 demos from 46,591 seeds (85 %) in 7.3 hours, 0 worker crashes, 516 KB and 87 steps per demo. File check: 0 with a problem. 60 of 60 exact replays.
- Part 2 in numbers: 17,441 demos (44 %) are real cases, all 13 are present (toolbox 647 to pack 2,369). Arms 6,252 (xArm7) to 6,857 (UR5e). No hidden kind was a target. 11,910 with a push, 4,451 with a second try.
- Not saved in part 2: no scene 1,280, goal not reached 1,013, wanted to miss but holds it 935, kept for tests 581, touched surface 458, object slipped 294, no part comes 79, object fell over 65.
- **Part 3 started 28 December, 02:10 UTC.**
- **Part 3 finished 28 December, about 09:26 UTC, checked at 10:06 UTC:** 39,667 demos from 46,462 seeds (85 %), 0 worker crashes. File check: 0 with a problem. 60 of 60 exact replays.

**All demos of version 3 are made: 120,001** (1,000 + 39,667 + 79,334), 9.77 million steps, 53 GB.

| 120,000 demos | Share |
| --- | --- |
| Houses / workplaces / belt lines | 59,758 (50 %) / 49,824 (42 %) / 10,418 (9 %) |
| Single tasks / real cases / lessons | 64,603 (54 %) / 34,991 (29 %) / 20,407 (17 %) |
| Target: household objects of version 2 / more household | 37,093 (31 %) / 14,132 (12 %) |
| Target: workplace objects / new library objects | 34,069 (28 %) / 29,632 (25 %) |
| Target: equipment (valve, button panel, toolbox, machine) | 5,075 (4 %) |

- New library objects: all 77 training kinds are present, 385 demos per kind on average, fewest milk carton 237, lantern 248, wheel 253. Weakest of all: screwdriver 184, beaker 223. Hidden kinds: 0.
- Arms in parts 2 and 3: 12,742 (xArm7) to 13,498 (UR5e).
- **Search for sudden jumps in all 120,001 demos** (joints, hand, target, no infinite numbers): 2 demos are really broken. 20131446 (UR5e, feed): the simulation became unstable and the arm jumped 1.36 m in one step. 30135874 (SO-101, pack): a part flew 9 m away. Both passed the success check and the file check, because these do not look at speed. They have to be left out of the training.
- In 8 single tasks (and 1 swap lesson) the object moved 16 to 27 cm in one step when the hand let go or lost it. In cases with several parts the target changes to the next part, so its jumps are by design.
- 277 lines about an unstable simulation (QACC) in the logs of parts 2 and 3; of the saved demos only 20131446 shows a jump of the arm.
- **Length of the training:** 100,000 steps of 256 examples are only 2.6 passes over this data; the first training of version 2 had 6.2 passes (40,000 steps, 1.65 million examples). 200,000 steps are 5.2 passes, about 44 hours at 1.25 steps per second without the checks. Open, the user decides.

### The one training of version 3 (28 December 2026)

- **Check demos in workplaces** (`demos/check_work`): 400 demos of the validation rooms with the same mix (265 workplaces, 56 belt lines, 79 houses), 0 with a problem, 20 of 20 exact replays. The first try gave 0 of 20, because `--check` was called without `--split val` and so rebuilt the wrong rooms.
- **Data:** the numbers of all parts with `v2_pack.py --videos --leave-out --skip 20131446 30135874` (new option `--skip`), 2.9 GB. 512 demos of parts 1 to 3 are dropped because they let go of a good grasp. To train: 117,082 demos, 10,143,780 examples with the repeats (turns 5 times, early turns 3 times). To check: 2,400 demos of training rooms, 997 of new rooms.
- **Sentences:** all 85,010 normal commands are taken apart into the right object and place. For the cases the model always gets the whole sentence.
- **Disk:** `v2/packed_second/pictures.bin` (10 GB, an unpacked copy) deleted after a check that all 4,989 demos still have both videos.
- **Short test** (300 steps, then thrown away): training, check (about 1.5 minutes), saving and going on after a stop work.
- **Reading the commands:** every new command was read in up to three pieces, "the apple" again for every sentence with it. Now every text is read once: identical for 900 of 900 commands, 10.2 s before, 1.0 s now. The graphics card was 17 % busy at the start of the short test and is 81 to 100 % busy now.
- **Started 28 December, 11:13 UTC:** `v3/v3_train.sh`, 104.8 M parameters, from zero, `mixture+memory+close+turn+finish+apart+belt`, 200,000 steps of 256 (5.0 rounds), learning rate 2e-4, a check every 5,000 steps, a version kept every 25,000.
- **Speed:** 1,000 steps in 829 seconds (1.21 steps per second), so about 46 hours for 200,000 steps and one more hour for the checks: end expected on 30 December, about 10:30 UTC.
- Model tests with the new reading: 35 of 36 passed at first. The last one builds the reader by hand without the new memory; the test is updated and now also proves that every text is read only once.

**Checks during the training** (recorded demos, not the success rate in the simulator; new rooms, training rooms in brackets):

| Step | Object found (6 cm) | Asked other object | Distance | Action error | Gripper right | Finished seen / quiet | Turns the right way | Angle right |
|---|---|---|---|---|---|---|---|---|
| 5,000 | 90.0 (91.0) % | 70.3 (71.7) % | 4.3 (4.0) cm | 0.0503 (0.0511) | 93.9 (94.5) % | 89.8 / 99.0 % | 78.3 (78.3) % | 55.1 (58.4) % |
| 10,000 | 93.1 (95.1) % | 80.6 (83.7) % | 3.3 (2.9) cm | 0.0424 (0.0429) | 95.6 (95.5) % | 93.0 / 99.1 % | 84.0 (84.9) % | 64.2 (66.9) % |
| 15,000 | 94.4 (96.3) % | 84.6 (86.7) % | 2.9 (2.4) cm | 0.0382 (0.0391) | 96.2 (96.1) % | 95.4 / 99.2 % | 86.2 (86.4) % | 68.1 (71.6) % |
| 20,000 | 95.5 (96.9) % | 86.3 (88.9) % | 2.7 (2.2) cm | 0.0359 (0.0367) | 96.5 (96.4) % | 93.9 / 99.3 % | 87.6 (85.3) % | 69.2 (72.4) % |
| 25,000 | 96.0 (97.4) % | 87.8 (90.2) % | 2.5 (2.0) cm | 0.0347 (0.0352) | 96.5 (96.6) % | 94.5 / 99.3 % | 88.2 (86.4) % | 71.9 (74.8) % |
| 30,000 | 96.4 (97.9) % | 88.6 (91.2) % | 2.4 (1.9) cm | 0.0332 (0.0340) | 96.8 (96.7) % | 94.8 / 99.3 % | 87.1 (87.2) % | 73.1 (75.2) % |
| 35,000 | 96.6 (98.0) % | 88.9 (91.9) % | 2.3 (1.8) cm | 0.0324 (0.0329) | 96.8 (96.9) % | 95.7 / 99.4 % | 87.6 (87.2) % | 74.0 (76.7) % |
| 40,000 | 96.6 (97.9) % | 89.8 (92.3) % | 2.2 (1.8) cm | 0.0315 (0.0322) | 96.9 (96.9) % | 95.6 / 99.4 % | 87.7 (88.1) % | 73.5 (77.2) % |
| 45,000 | 97.0 (98.2) % | 90.3 (92.2) % | 2.1 (1.7) cm | 0.0310 (0.0314) | 96.9 (96.9) % | 95.7 / 99.3 % | 87.7 (88.8) % | 74.4 (76.8) % |
| 50,000 | 97.1 (98.2) % | 90.7 (92.8) % | 2.1 (1.7) cm | 0.0303 (0.0310) | 97.1 (97.0) % | 95.7 / 99.3 % | 88.8 (88.0) % | 76.1 (77.7) % |
| 55,000 | 97.2 (98.4) % | 91.1 (93.1) % | 2.0 (1.6) cm | 0.0297 (0.0303) | 97.2 (97.1) % | 95.7 / 99.3 % | 88.1 (88.3) % | 75.5 (78.6) % |
| 60,000 | 97.2 (98.5) % | 90.9 (93.5) % | 2.0 (1.6) cm | 0.0294 (0.0298) | 97.2 (97.2) % | 94.8 / 99.3 % | 88.3 (87.9) % | 75.2 (78.2) % |
| 65,000 | 97.0 (98.6) % | 91.1 (93.5) % | 2.0 (1.6) cm | 0.0290 (0.0293) | 97.1 (97.2) % | 95.7 / 99.4 % | 88.8 (87.7) % | 75.0 (78.2) % |
| 70,000 | 97.1 (98.6) % | 91.2 (93.7) % | 2.0 (1.5) cm | 0.0286 (0.0288) | 97.1 (97.3) % | 94.8 / 99.4 % | 88.3 (88.7) % | 74.4 (78.4) % |
| 75,000 | 97.2 (98.6) % | 91.9 (93.9) % | 2.0 (1.5) cm | 0.0284 (0.0284) | 97.1 (97.4) % | 95.7 / 99.4 % | 89.2 (88.5) % | 76.4 (79.1) % |
| 80,000 | 97.1 (98.7) % | 91.6 (94.3) % | 2.0 (1.5) cm | 0.0279 (0.0285) | 97.2 (97.3) % | 95.7 / 99.4 % | 88.0 (88.5) % | 74.2 (78.4) % |
| 85,000 | 96.9 (98.9) % | 91.8 (94.1) % | 2.0 (1.5) cm | 0.0278 (0.0283) | 97.3 (97.4) % | 95.7 / 99.5 % | 88.4 (88.1) % | 75.0 (77.6) % |
| 90,000 | 97.2 (98.9) % | 91.7 (94.4) % | 1.9 (1.5) cm | 0.0275 (0.0276) | 97.3 (97.4) % | 95.3 / 99.4 % | 88.4 (88.7) % | 75.8 (78.2) % |
| 95,000 | 97.0 (99.0) % | 91.9 (94.7) % | 1.9 (1.4) cm | 0.0270 (0.0276) | 97.3 (97.4) % | 95.3 / 99.4 % | 88.3 (89.0) % | 75.2 (77.7) % |
| 100,000 | 97.2 (99.0) % | 92.3 (94.7) % | 1.9 (1.4) cm | 0.0267 (0.0273) | 97.4 (97.5) % | 95.3 / 99.5 % | 88.4 (88.5) % | 74.9 (77.5) % |
| 105,000 | 97.1 (98.9) % | 92.3 (94.7) % | 1.9 (1.4) cm | 0.0267 (0.0272) | 97.4 (97.5) % | 95.3 / 99.5 % | 88.1 (87.6) % | 75.1 (78.1) % |
| 110,000 | 97.0 (99.0) % | 92.5 (94.8) % | 1.9 (1.4) cm | 0.0261 (0.0269) | 97.5 (97.5) % | 95.3 / 99.4 % | 87.6 (88.9) % | 75.4 (77.7) % |
| 115,000 | 97.4 (99.1) % | 92.5 (95.2) % | 1.9 (1.4) cm | 0.0264 (0.0270) | 97.4 (97.5) % | 95.6 / 99.5 % | 87.2 (89.1) % | 73.6 (78.1) % |
| 120,000 | 97.5 (99.0) % | 92.6 (95.3) % | 1.8 (1.4) cm | 0.0261 (0.0267) | 97.5 (97.6) % | 94.7 / 99.5 % | 86.9 (88.9) % | 75.2 (77.5) % |
| 125,000 | 97.1 (99.0) % | 92.4 (95.6) % | 1.8 (1.3) cm | 0.0257 (0.0265) | 97.5 (97.6) % | 95.0 / 99.5 % | 87.8 (89.1) % | 74.5 (77.6) % |
| 130,000 | 97.1 (99.0) % | 92.6 (95.5) % | 1.8 (1.3) cm | 0.0256 (0.0265) | 97.4 (97.7) % | 95.0 / 99.5 % | 87.6 (89.5) % | 74.0 (78.1) % |
| 135,000 | 97.1 (99.1) % | 92.7 (95.7) % | 1.8 (1.3) cm | 0.0256 (0.0260) | 97.5 (97.7) % | 95.0 / 99.5 % | 87.3 (88.9) % | 73.7 (77.9) % |
| 140,000 | 97.0 (99.2) % | 92.8 (95.7) % | 1.8 (1.3) cm | 0.0252 (0.0257) | 97.5 (97.7) % | 95.7 / 99.5 % | 88.1 (89.3) % | 74.1 (78.4) % |
| 145,000 | 97.3 (99.1) % | 92.7 (95.8) % | 1.8 (1.3) cm | 0.0252 (0.0253) | 97.5 (97.8) % | 95.4 / 99.5 % | 87.5 (88.8) % | 73.6 (78.1) % |
| 150,000 | 97.4 (99.0) % | 92.8 (95.5) % | 1.8 (1.3) cm | 0.0251 (0.0257) | 97.5 (97.7) % | 96.3 / 99.5 % | 87.3 (88.1) % | 74.8 (77.0) % |
| 155,000 | 97.2 (99.1) % | 92.7 (95.7) % | 1.8 (1.3) cm | 0.0251 (0.0257) | 97.6 (97.7) % | 96.0 / 99.5 % | 87.0 (88.4) % | 73.7 (76.7) % |
| 160,000 | 97.4 (99.1) % | 92.9 (95.7) % | 1.7 (1.3) cm | 0.0250 (0.0255) | 97.6 (97.8) % | 94.0 / 99.5 % | 86.5 (88.8) % | 73.1 (77.1) % |
| 165,000 | 97.4 (99.1) % | 92.9 (95.9) % | 1.8 (1.3) cm | 0.0250 (0.0254) | 97.5 (97.8) % | 94.3 / 99.5 % | 86.7 (88.6) % | 73.6 (78.0) % |
| 170,000 | 97.4 (99.1) % | 93.0 (95.8) % | 1.8 (1.3) cm | 0.0247 (0.0253) | 97.5 (97.9) % | 94.3 / 99.6 % | 87.2 (88.3) % | 73.1 (77.3) % |
| 175,000 | 97.3 (99.1) % | 92.9 (96.1) % | 1.8 (1.3) cm | 0.0248 (0.0254) | 97.6 (97.8) % | 94.0 / 99.6 % | 86.9 (87.8) % | 73.3 (77.2) % |
| 180,000 | 97.3 (99.1) % | 93.1 (96.0) % | 1.8 (1.2) cm | 0.0246 (0.0255) | 97.6 (97.8) % | 94.5 / 99.6 % | 87.4 (88.8) % | 73.5 (77.0) % |
| 185,000 | 97.4 (99.0) % | 93.1 (96.0) % | 1.8 (1.2) cm | 0.0245 (0.0253) | 97.6 (97.9) % | 94.7 / 99.6 % | 87.2 (88.3) % | 73.1 (77.4) % |
| 190,000 | 97.5 (99.1) % | 93.3 (96.1) % | 1.8 (1.2) cm | 0.0245 (0.0253) | 97.6 (97.8) % | 94.7 / 99.6 % | 87.1 (88.6) % | 73.1 (77.7) % |
| 195,000 | 97.4 (99.1) % | 93.3 (96.0) % | 1.8 (1.2) cm | 0.0245 (0.0254) | 97.6 (97.8) % | 94.7 / 99.5 % | 86.7 (88.4) % | 72.9 (77.4) % |
| 200,000 | 97.3 (99.1) % | 93.2 (96.1) % | 1.8 (1.2) cm | 0.0245 (0.0255) | 97.6 (97.8) % | 94.7 / 99.5 % | 87.1 (88.7) % | 73.0 (77.2) % |

**Finished 30 December, 18:39 UTC:** 200,000 steps in 55 hours 26 minutes, one start, no stop (46 hours were planned; another user shared the GPU). The whole error in new rooms was lowest at 185,000 (0.1077, saved as `best.pt`; 200,000: 0.1084) and nearly flat since 145,000. All versions are also in `/i2a/a.hamouda/v3_models`.

**Watch point at step 65,000: the turning angle (29 December).** Its error on the training demos still falls (0.0414 at step 40,000, 0.0362 at 50,000, 0.0298 at 65,000), but on the check demos it stands still:
new rooms 0.0410, 0.0421, 0.0435; training rooms 0.0427, 0.0435, 0.0423. Angle right in new rooms 76.1, 75.5, 75.2, 75.0 % (50,000 to 65,000). So this part may begin to learn its demos by heart. The whole error in new rooms
still falls (0.1238, 0.1197, 0.1164), and the learning rate is still high, so the training goes on. The small test compares the saved versions (every 25,000 steps) also by big and small turns.
At step 95,000 the picture is the same: training demos 0.0196, new rooms 0.0455, training rooms 0.0457, angle right 75.2 %; the whole error in new rooms 0.1115, lowest at 90,000 (0.1114).
Since about 01:30 UTC another user shares the GPU: 1.2 steps per second became 0.87.

**Found while designing the final test (28 December):** the case "test" (test station) was meant as 60 % full test, 25 % sort by the lamp, 15 % only put in. The 4,037 demos are 1,046 (26 %) full test, 643 (16 %) sort, 2,348 (58 %) only put in. Likely reason: the full test also needs two bins on the table, so more of its scenes do not fit and the next try often draws the easy form. The machine is close to the plan (3,528: load 1,185, unload 640, start 440, put in 428, open 420, close 415), the valve has 1,118 close and 775 open. In the test every form must be asked for by name and reported on its own.

### The test of version 3 (written 28 December 2026, not run with the new model yet)

`ita_sim/exam.py` (questions and scenes), `scripts/v3_test.py` (runs them, continues after a stop, writes the report), `ita_sim/trained_v3.json` (which arm was trained on which task, from `scripts/v3_trained.py`), `tests/test_exam.py`.

- **8,594 questions:** 1,470 per arm, 1,244 for the SO-101. Basics in new rooms 240, in training rooms 120, new combinations 120, hidden kinds 120, open / close / press 160, whole jobs 270, jobs in new words 80, one scene with four sentences 160, hard scenes 120, says itself when done 80. The 1,600 tasks of version 2 come on top with `scripts/v2_eval.py`.
- **Order:** a small test (`--share 0.12`, about 1,000 questions, check rooms) chooses the version. The final test (`--split test`) runs once.
- **New wordings:** none is among the 16,424 different sentences of the demos.
- **Gap in the training data:** single tasks with "in" only know the bowl (37 combinations), "on" only the plate and the tray (246). All arms learned nearly all of them, so new combinations are mostly "next to". Other places (basket, box, shelf) are missing in single tasks.
- **Trial with the version 2 model** (28 questions, laptop): runs to the end, also after a simulator was killed on purpose. 3 solved, all with the Franka and objects it knows.
- **Trial with the teacher** (it knows the exact positions; check rooms): 554 of 590 = 93.9 %. Franka 97, UR5e 98, CRX-5iA 96, iiwa 95, xArm7 94, SO-101 80 %. 4 more questions had no possible scene, all SO-101. Few different scenes per part, so only a rough look.
- **Closer look:** SO-101 on open / close / press 23 of 36 (valve 14 of 24, mostly "the lever does not turn"). Franka on the hidden kinds 47 of 60 = 78 % (banana, cheese and wrench 3 of 6 each).
- **So the report gives two scores:** all questions (the main one), and only those that the teacher could do (`--possible`). For that the teacher has to do the whole test too.
- Tests: 92 of 92 simulator and exam tests pass. The second score was added after that; only its own test was run again (passes).

### First driving test of the 100M model, step 110,000 (29 December 2026)

Early test while the training still runs, asked by the user to find problems now. `scripts/v3_test.py --share 0.12`, **check rooms** (the final rooms stay unused), 1,018 questions, one try, no helper, 35 minutes with 6 simulators beside the training.

| Part | Solved | 95 % range |
|---|---|---|
| All | 752/1018 = 73.9 % | 71.1 to 76.5 |
| Basics, new rooms | 152/168 = 90.5 % | 85.1 to 94.1 |
| Basics, training rooms | 85/96 = 88.5 % | 80.6 to 93.5 |
| New combinations | 78/84 = 92.9 % | 85.3 to 96.7 |
| New objects | 42/60 = 70.0 % | 57.5 to 80.1 |
| Open, close, press | 77/104 = 74.0 % | 64.9 to 81.5 |
| Whole jobs | 83/177 = 46.9 % | 39.7 to 54.2 |
| Jobs in new words | 51/110 = 46.4 % | 37.3 to 55.6 |
| One scene, four sentences | 85/96 = 88.5 % | 80.6 to 93.5 |
| Hard scenes | 62/70 = 88.6 % | 79.0 to 94.1 |
| Says itself when done | 37/53 = 69.8 % | 56.5 to 80.5 |

- **Arms:** CRX-5iA 83.0 %, Franka 74.4, iiwa 73.3, xArm7 73.3, UR5e 69.3, SO-101 68.8.
- **Targets:** trained tasks, moves and jobs 72.8 % (target 85 %); never trained 78.4 % (target 70 %).
- **The single tasks are good (520/598 = 87 %), the jobs are not.** Weakest: fill the rack 0/15, feed the belt 2/15, make a kit 5/18, test a part 3/10, battery 5/15, pin 6/18, press a button 7/18, stack 8/18. Good: pack 16/18, unload the machine 9/10, open or close the machine 28/30, toolbox 15/15.
- **What they share:** the right part is found and lifted, but it does not get into a narrow place (rack, pin, battery slot, tester) or the finger misses the button, and then the arm stays there until the time is over. Not checked in videos yet.
- **The turning angle is no problem when the robot drives:** below 30 degrees 335/385 = 87 %, more 185/213 = 87 %, although the angle number of the training checks stands still at 75 %.
- **Bug found:** the test stopped when a numpy number was in an answer. Fixed in `scripts/v3_test.py`.
- **The teacher on the same questions:** 949/1018 = 93.2 % (whole jobs 175/177 = 99 %, basics in new rooms 152/168 = 90 %, SO-101 106/138 = 77 %). In the basics and in new combinations (78/84, teacher 76/84) the model is as good as its teacher. The jobs are possible, so the gap there (47 to 99 %) is the model's.
- Only on what the teacher could do: all 712/949 = 75 %, trained 376/509 = 74 %, never trained 72/91 = 79 %.
- The big test (8,594 questions) was not started: the user wanted it only after a good small test.

**Does more training help? Step 75,000 on the same 1,018 questions (29 December):**

| | Step 75,000 | Step 110,000 | Solved only by 75,000 / only by 110,000 |
|---|---|---|---|
| All | 712 = 69.9 % | 752 = 73.9 % | 62 / 102 (p = 0.002) |
| Single tasks (598) | 516 = 86.3 % | 520 = 87.0 % | 36 / 40 (chance) |
| Open, close, press (104) | 66 = 63.5 % | 77 = 74.0 % | 5 / 16 (p = 0.03) |
| Whole jobs, both wordings (287) | 113 = 39.4 % | 134 = 46.7 % | 17 / 38 (p = 0.006) |
| Steps of the jobs done | 230/496 | 278/496 | |
| Trained tasks, moves and jobs (545) | 374 = 68.6 % | 397 = 72.8 % | 34 / 57 (p = 0.02) |
| Never trained (102) | 76 = 74.5 % | 80 = 78.4 % | 4 / 8 (chance) |

- Yes, for the jobs and moves; the single tasks were already as good as the teacher. So the training goes on to the end.
- More training did nothing for two jobs: fill the rack 0/15 both times, feed the belt 2/15 both times. Pin 10/18 to 6/18 and battery 7/15 to 5/15 went down, but these are few tasks.
- Turns of 30 degrees or more: 184/213 and 185/213. The falling angle number of the checks does not show up when the robot drives.

**The finished model: steps 150,000 and 200,000 on the same 1,018 questions (30 December):**

| | 75,000 | 110,000 | 150,000 | **200,000** | Teacher |
|---|---|---|---|---|---|
| All | 69.9 % | 73.9 % | 74.4 % | **777 = 76.3 %** | 93.2 % |
| Single tasks (598) | 86.3 | 87.0 | 88.5 | **90.6** | 91.0 |
| Basics, new rooms (168) | 92.3 | 90.5 | 94.0 | **94.0** | 90.5 |
| New combinations (84) | 90.5 | 92.9 | 83.3 | **91.7** | 90.5 |
| New objects (60) | 65.0 | 70.0 | 76.7 | **76.7** | 88.3 |
| Open, close, press (104) | 63.5 | 74.0 | 64.4 | **72.1** | 92.3 |
| Whole jobs, both wordings (287) | 39.4 | 46.7 | 49.1 | **49.1** | 97.6 |
| Says itself when done (53) | 66.0 | 69.8 | 75.5 | **77.4** | 100 |
| Turn of 30 degrees or more (213) | 86.4 | 86.9 | 85.9 | **91.1** | 89.2 |
| Trained tasks, moves and jobs (545), target 85 % | 68.6 | 72.8 | 72.5 | **76.0** (72.2 to 79.4) | 93.4 |
| Never trained (102), target 70 % | 74.5 | 78.4 | 78.4 | **83.3** (74.9 to 89.3) | 89.2 |

- **200,000 is the best version.** Against 110,000: 98 tasks solved only by it, 73 only by the older one (p = 0.07); single tasks 49 to 27 (p = 0.015). Against 75,000: 119 to 54.
- **Single tasks are as good as the teacher** (542 and 544 of 598), also with big turns, although the angle number of the training checks fell to 73 %.
- **The jobs stopped getting better:** 134, 141, 141 of 287. Still weak: rack 0/15, tester 2/10, kit 2/18, belt 5/15, battery 5/15, button 6/18, stack 8/18. Good now: pack 18/18, sort 17/18, toolbox and opening the machine 15/15, pin 12/18.
- Arms: CRX-5iA 81.2 %, iiwa 77.3, xArm7 76.7, SO-101 74.6 (its teacher 76.8), Franka 73.9, UR5e 73.9.
- The big test was not started: trained tasks are below the 80 % that were agreed for it.

**Why the jobs fail: 394 job and move tasks filmed and measured (30 December).** Finished model (step 200,000) and teacher on the same tasks as the small test, all groups `jobs`, `job_words`, `moves` (391 with a scene). Every step was saved, and every grasp and release was compared with the exact place of the parts.

First time that the part is let go at its place:

| Job | Solved | Beside the place (25 / 50 / 75 %) | Allowed | Inside | Later grasps that lift |
|---|---|---|---|---|---|
| Rack | 1/20 | 2.2 / 3.2 / 3.7 cm | 1.0 cm | 0/20 | 22/268 |
| Battery (new one) | 4/20 | 0.7 / 1.0 / 1.7 cm | 1.2 cm | 11/19 | 12/159 |
| Pin | 15/24 | 0.5 / 1.5 / 2.5 cm | 1.2 cm | 11/23 | 18/77 |
| Kit | 6/24 | 0.8 / 1.3 / 3.1 cm | 3.0 cm | 16/23 | 48/214 |

The teacher is 0.0 cm beside it at rack, battery and pin, and 0.8 cm at the kit.

- **The first grasp works:** 140 of 151 in rack, pin, battery, kit, stack and tester. The second lifts 58 of 117, the sixth 14 of 101.
- **No way back after a mistake:** when the first placing was outside, 1 of 20 racks, 1 of 7 kits, 0 of 8 batteries and 4 of 12 pins were still solved. In 702 of 1,720 grasps the part was already lying or leaning; 48 of these lifted it.
- **The demos do not show it:** 54 of 34,991 job demos have a slip and a second try (rack, battery, pin, belt, button, valve: none). Of the single tasks 24,576 have a mistake on purpose. The teacher itself gives up when a part lies on its side (`cases.take`).
- **Button (8/24):** in 10 of 16 failures no button was pressed at all, mostly because the hand stays 2 to 3 cm above it; 6 pressed a wrong one first. Blue was asked in 10 of the 16 failures, and only 229 of 1,694 button demos ask for blue.
- **Valve (28/48):** the hand stays above the lever and hardly touches it. SO-101 1/8, UR5e 8/8.
- **Possible reason for the missing centimetres (not proven):** every picture reaches the model as 8 x 10 points, also the closer look at the fingers.

**Looking again after fewer actions, no training, same 391 tasks:** 8 actions 218 (216 in the first run), **4 actions 238**, 2 actions 228. 4 against 8: 53 tasks only solved by 4, 33 only by 8 (p = 0.04; two settings were tried, so this is weak evidence). Belt 8 to 13, start the machine 6 to 10, but rack 1, 0, 0. So looking more often helps a little and does not solve the rack.

Files: server `/i2a/a.hamouda/v3_test` (`film200`, `filmT`, `again4`, `again2`, `ev200.json`, `evT.json`).

**General skills and repaired mistakes: new code and its checks (31 December).** Goal: learn the skill, not one object with one fixture.

- `ita_sim/skills.py`: insert (any object into a holder with a fitting hole), peg (parts with a hole on a peg), press (panels with 1 to 5 buttons in 7 colours), turn (valves of any size), stand (stand a lying object up). Every holder, peg, panel and valve is made anew from a number.
- Eleven pairs of object and skill are never in a demo (insert: candle, soda can, salt shaker, flashlight, lighter, thermos, medicine box, toy car, golf ball, compass; peg: tape roll). They test if the skill itself was learned.
- The teacher now makes mistakes on purpose in jobs (bad grasp, part put on the rim, part dropped beside, finger stays above the button or lever) and repairs them. The wrong steps are not learned, only the way back.
- Teacher without mistakes: insert 32/36, peg 36/36, press 35/36, turn 36/36, stand 14/30 (iiwa 0/6, now left out there). With mistakes: insert 27/30, peg 27/30, press 30/30, turn 30/30, rack 14/15, battery 14/15, kit 16/18, stack 14/18, button 18/18, valve 17/18.
- **The test did not change:** 648 exam questions built with the old and the new code give exactly the same scenes and sentences.
- All unit tests of the simulator, the exam and the policy pass on the server, with new ones for skills, mistakes, exact replay and the finer look.
- Where the target is in the hand camera: on the five big arms the hole is about 10 pixels above the finger tips, 1.3 mm per pixel. In the close cut one patch of the encoder is about 10 mm, and one point of the model 20 mm. The rack allows 10 mm.
- New option `fine`: a second cut (60 x 80 pixels) at exactly this place, twice as large as the close one. It costs 80 more points and no new layers.
- **Trial (running):** 5,000 new demos (about 60 % skills, 40 % weak jobs, a good third with a repaired mistake). Two trainings of 12,000 steps from step 200,000 on the same batches, new demos about 23 % of the examples. A: only the new demos. B: also `fine`. Then the same 1,018 questions as before and about 900 skill questions for each.

**Demos of the trial and the present model on the skills (31 December).**

- 5,000 demos in 49 minutes (93 % of the seeds are clean, all 5,000 pass the check), 300 more from check rooms. 2,312 of the 5,000 show one or two repaired mistakes. About 830 demos per arm.
- The finished model (step 200,000), which never saw these places, on 1,000 skill questions in check rooms:

| Skill | Objects used for it in the new demos | Objects never used for it |
|---|---|---|
| Insert | 60/150 = 40 % | 58/150 = 39 % |
| Peg | 40/150 = 27 % | 68/150 = 45 % (only the tape roll) |
| Press | 59/150 = 39 % | |
| Turn | 84/150 = 56 % | |
| Stand up | 5/100 = 5 % | |
| All | 248/700 = 35.4 % | 126/300 = 42.0 % |

- For this model both columns are equally new. The second one only gets its meaning after the training: it must rise as much as the first one, if the skill is learned and not the objects.
- **The teacher on the same 1,000 skill questions:** turn 145/150, insert 138/150 and 139/150 with the kept objects, press 148/150, peg 142/150 and 150/150, stand 54/100. So all skills except standing up are possible in nearly every scene, and the gap is the model's.

**Result of the trial: the skills improve, the hard jobs do not (31 December).** Both trainings: 12,000 steps from step 200,000, 7 hours side by side. A: 5,000 new demos added. B: the same and the `fine` look. Same questions for all three.

| | Step 200,000 | A | B | Only old / only A solved |
|---|---|---|---|---|
| **Skills, all (1,000)** | 37.4 % | **53.2 %** | 52.6 % | 91 / 249 (p < 0.001) |
| Objects shown with the skill (700) | 35.4 | 48.6 | 46.6 | 54 / 146 |
| **Objects never shown with the skill (300)** | 42.0 | **64.0** | 66.7 | 37 / 103 (p < 0.001) |
| Insert, both (300) | 39.3 | 46.7 | 50.3 | 36 / 58 (p = 0.03) |
| Peg, both (300) | 36.0 | 69.3 | 66.7 | 28 / 128 |
| Turn (150) | 56.0 | 78.0 | 66.7 | 13 / 46 |
| Press (150) | 39.3 | 42.0 | 46.0 | 11 / 15 (chance) |
| Stand (100) | 5.0 | 4.0 | 6.0 | chance |
| **Small test, all (1,018)** | 76.3 | 75.8 | 74.7 | 76 / 71 (chance) |
| Trained tasks, moves and jobs (545) | 76.0 | 74.5 | 74.7 | 46 / 38 (chance) |
| Never trained (102) | 83.3 | 82.4 | 77.5 | 6 / 5 (chance) |
| Single tasks (598) | 90.6 | 89.3 | 87.8 | 30 / 22 (chance) |
| Jobs and moves (391) | 55.2 | 57.3 | 55.8 | 38 / 46 (chance) |

- **The skills carry over to other objects:** with objects that no demo shows with this skill the score rises as much as with the others (insert 39 to 47 % in both groups; peg: only the tape roll, 45 to 81 %).
- **B is not better than A** (skills 114 to 108, small test 79 to 67; both chance). The rough picture is not the main reason. The `fine` look stays off.
- **The target (trained tasks above 88 %) did not move.** Rack 0, 1, 1 of 20; tester 2, 0, 0 of 15; battery 6, 3, 3 of 20; button 8, 8, 10 of 24. Perhaps better: stack 10 to 16 of 24, kit 3 to 8, close the valve 14 to 18. Perhaps worse: pack 21 to 17, sort 22 to 18 (single jobs have few tasks, none of this is certain).
- **Model A filmed on the 391 job tasks and measured:** the first placing is as far off as before (rack 3.2 to 2.7 cm, battery 1.0 and 1.0, pin 1.5 to 1.2, kit 1.3 to 2.5). Parts that already lie are picked up more often (48 of 702 to 95 of 589; battery, later grasps that lift: 12 of 159 to 60 of 142), but when the first placing was bad, rack, battery and kit were still never finished (0 of 34).
- **Likely cause, found in the code:** the policy learns two points, the object and "the place". For full jobs the second one is not where the part must go. Distance between this point and where the teacher lets go for the last time (median): rack 8 cm, battery 31 (it is the tray for the old battery), belt 80, kit 6, tester 5.5. Pin, stack, holder and peg: 0.1 to 1.1. The tight jobs with a wrong point are the weakest ones. It is not the only reason: at the pin the point is right and the placing is still 1.2 cm off.
- **New option `aim`:** the policy also learns the exact place of the hand where the fingers close or open next (for buttons and valves the lowest place). It is computed from the demos, so all 125,000 can be used without new ones. Known for 83 % of the learned steps of the new demos. Tested, not trained yet.

**Training C (`aim`, the exact point) does not help either (31 December).** Same start, demos and settings as A, 12,000 steps. Killed once by the system (server memory full, another user's job and maybe my own measurement) and continued from step 7,000.

| | Step 200,000 | A | C | Only A / only C solved |
|---|---|---|---|---|
| Skills, all (1,000) | 37.4 % | 53.2 % | 52.0 % | 123 / 111 (chance) |
| Objects never shown with the skill (300) | 42.0 | 64.0 | 62.3 | 42 / 37 (chance) |
| Turn (150) | 56.0 | 78.0 | 62.0 | 34 / 10 (p < 0.001, C worse) |
| Small test, all (1,018) | 76.3 | 75.8 | 75.0 | 76 / 68 (chance) |
| Trained tasks, moves and jobs (545) | 76.0 | 74.5 | 74.7 | 38 / 39 (chance) |
| Jobs and moves (391) | 55.2 | 57.3 | 55.8 | 43 / 37 (chance) |

First placing in the films: rack 2.5 cm beside the hole (A 2.7), 1 of 20 inside. Rack 0/20, battery 2/20. So "the taught point is wrong" was not the main cause.

**The cause, tested directly.** The teacher holds the part above the hole (rack, battery, holder, peg), then the hand is moved to one side and the policy drives until it lets go. Check rooms, 332 runs per model:

| Hand moved to the side by | A lets go beside the hole (median) | Within 1 cm | C lets go | C's own exact point is wrong by |
|---|---|---|---|---|
| 0 cm | 0.6 cm | 93 % | 0.6 cm | 0.5 cm |
| 1 cm | 1.1 | 45 % | 1.2 | 0.7 |
| 2 cm | 2.0 | 10 % | 2.0 | 0.7 |
| 3.5 cm | 3.3 | 4 % | 3.3 | 1.6 |

- **The policy does not correct a sideways error above the hole at all** (corrected share at 2 cm: median -2 %). It goes down where it is and lets go after about 10 steps.
- **It can see the error:** C's own point is 0.7 cm from the right place when the hand is 2 cm beside it. So neither the eyes nor the size of the model are the limit here, the movement is.
- **Why:** in the job demos the hand is never pushed off its path while it brings a part to its place (`cases.put` never sets `free`). The teacher is always exactly above the hole before it goes down, so no demo shows "beside the hole, first go sideways". The repaired mistakes only begin after the part has touched something or has fallen.
- **Next, not started:** the teacher gets the hand moved 0.5 to 4 cm aside just before it goes down, at several heights, and corrects it; these steps are learned. The same for buttons and levers. Also to try without training: C's own exact point pulls the hand sideways before it goes down.

**Training D (the hand goes sideways first), started 31 December.** The teacher can now arrive 0.5 to 4 cm beside the hole, button or lever, at any height above it, and then goes sideways over it before it goes down. The hand comes straight to the wrong point (this part is not learned), so its past path does not tell where the hole is; the policy has to look. The way back is slow (3 steps, up to 7).

- Teacher with the new move 366 of 378, without it 365 of 378 (11 skills and jobs, six arms). First 140 demos: 97 % of the seeds clean, a way back at 0.9 places per demo, 3.5 % of all steps.
- 5,000 new demos (`--beside`: more holders, pegs, racks and batteries; the hand arrives beside the place at 75 % of the places; 30 % also with another repaired mistake) and 200 check demos from rooms that are never trained.
- Training like A (same start, 12,000 steps, same settings), with the 5,000 old and the 5,000 new skill demos (8 times each); the few steps of the way back come 60 times more (`--fixes`). New measurement `back_follow`: 0 it does not go back over the place, 1 as far as the teacher.
- Then first the direct test (hand moved beside the hole), then the same small test and skills test.

**Training D, results (31 December).** 12,000 steps without a stop, 126,883 demos. `back_follow` in new rooms: 0.65, 0.77, 0.82, 0.83, 0.84, 0.86 (steps 2,000 to 12,000).

Direct test (hand starts beside the hole, 332 runs, same questions). Share let go within 1 cm:

| Hand starts beside by | A | D | D, arm stands still first | D, looks again after 4 actions |
|---|---|---|---|---|
| 0 cm | 93 % | 94 % | 82 % | 93 % |
| 1 cm | 45 | 67 | 67 | 65 |
| 2 cm | 10 | 29 | 46 | 41 |
| 3.5 cm | 4 | 22 | 35 | 48 |

- The policy now goes back towards the place, but only a part of the way. One reason: the arm lags about 1 cm behind its command, so at the first look the error seems smaller than it will be.
- The rack does not change (3.5 cm: lets go 3.3 cm beside), although the new demos hold 683 ways back at the rack. In the pictures the fingers cover the hole and the tube hides its lower end; the teacher also picks one of several free holes by a rule that nobody can see. Not proven.

| Same questions | Step 200,000 | A | D | Only A / only D solved |
|---|---|---|---|---|
| Skills, all (1,000) | 37.4 % | 53.2 % | **60.4 %** | 91 / 163 (p < 0.001) |
| Objects never shown with the skill (300) | 42.0 | 64.0 | **76.3** | 25 / 62 (p < 0.001) |
| Insert (150) / never shown (150) | 40.0 / 38.7 | 46.7 / 46.7 | 56.0 / 60.7 | |
| Peg (150) / never shown (150) | 26.7 / 45.3 | 57.3 / 81.3 | 72.7 / 92.0 | |
| Turn (150) | 56.0 | 78.0 | 76.7 | 19 / 17 (chance) |
| Press (150) | 39.3 | 42.0 | 42.7 | 18 / 19 (chance) |
| Stand (100) | 5.0 | 4.0 | 3.0 | chance |
| Small test, all (1,018) | 76.3 | 75.8 | 76.5 | 72 / 79 (chance) |
| Trained tasks, moves and jobs (545) | 76.0 | 74.5 | 75.2 | 42 / 46 (chance) |
| Never trained (102) | 83.3 | 82.4 | 82.4 | 4 / 4 (chance) |
| Single tasks (598) | 90.6 | 89.3 | 89.5 | 22 / 23 (chance) |
| Jobs and moves (391) | 55.2 | 57.3 | 58.3 | 44 / 48 (chance) |

- Jobs: stack 10, 16, 18 of 24; pin 16, 14, 21 of 24; rack 0, 1, 0 of 20; button 8, 8, 8 of 24.
- D had twice as many skill demos as A (10,000), so the part of the sideways correction alone is not known.

**Buttons: the hand turns back up too early (measured, 60 questions in check rooms, 130 steps each).** Pressed 27. In 17 of the 33 failures the hand is above the right button, goes down, turns 1 to 6 cm above it, and repeats this 4 or 5 times until the time is over. 7 stand beside it, 6 pressed a wrong one first, 3 pressed the right one but failed. Looking again after 4 actions: 28 of 60, no help. Probable reason: the teacher goes up at the very moment the simulator says "pressed", which cannot be seen, so the policy learns "a few steps down, then up". Idea: the teacher presses deeper and holds for a few steps.

**The same model D, looking again after 4 of its 16 actions instead of 8 (1 January 2027, no training).** Same questions:

| | Step 200,000 (8) | D (8) | D (4) |
|---|---|---|---|
| Jobs and moves (391) | 55.2 % | 58.3 % | **62.9 %** (against step 200,000: 26 / 56, p = 0.001; against D: 30 / 48, p = 0.05) |
| Small test, all (1,018) | 76.3 | 76.5 | 78.1 (chance) |
| Trained tasks (545) | 76.0 | 75.2 | 78.0 (chance) |
| Never trained (102) | 83.3 | 82.4 | 80.4 (chance) |
| Single tasks (598) | 90.6 | 89.5 | 88.8 (chance) |

Jobs: battery 6, 6, 11 of 20; pin 16, 21, 22 of 24; close the machine 14, 15, 19 of 20; test a part 2, 1, 6 of 15; rack 0, 0, 0 of 20; button 8, 8, 9 of 24.

Skills test with the same setting: all 1,000 questions 37.4 % (step 200,000), 60.4 (D, 8), **63.7** (D, 4; against D: 69 / 102, p = 0.01). Objects never shown with the skill (300): 42.0, 76.3, **83.3** (11 / 32, p = 0.002); insert 71.3, peg 95.3. Press 42.0 and stand 3.0 do not change. So D with 4 actions is the best version for skills and jobs.

**Before trial E: what the pictures can tell (1 January 2027, 8 minutes, no training of the policy).** On recorded demos model D does only a part of the way back over the place, also on the demos it was trained on: rack 0.39, battery 0.69, holder 0.67, peg 0.78, kit 0.85 (new rooms 0.53, 0.75, 0.63, 0.72, 0.67). So it is not a problem of new rooms.

A small reader (3 layers) on the same frozen camera features only says how far the hand is from the place. 13,500 pictures, hand less than 5 cm beside, tested in check rooms. Median error in cm when the hand is 1.5 to 5 cm beside:

| What it sees | Rack | Battery | Holder | Peg | Kit | Under 0.8 cm (all) |
|---|---|---|---|---|---|---|
| Nothing | 2.58 | 2.56 | 2.76 | 2.55 | 2.80 | |
| A third of the pictures to learn from | 2.09 | 1.11 | 2.11 | 1.41 | 2.28 | 55 % |
| Fixed camera, hand camera, close look (as now) | 1.03 | 0.66 | 1.61 | 0.81 | 1.63 | 67 % |
| The same and the fine look | 0.90 | 0.50 | 1.32 | 0.77 | 1.26 | 73 % |
| Only the fixed camera | 2.57 | 2.58 | 2.80 | 2.59 | 2.70 | 41 % |

- **The hole of the rack can be read from the pictures,** so the idea that the fingers hide it was wrong.
- **Three times as many corrections halve the error;** the fine look gives about 15 % more, now that the demos show corrections (in training B, without them, it did not help).
- Where points are lost, trained tasks (78.0 %, 120 failures; 88 % needs 55 fewer): rack 15 of 15, kit 13 of 18, button 10 of 18, next to 8 of 66, open the valve 8 of 18, battery 8 of 15, belt 8 of 15, test a part 7 of 10, stack 6 of 18.

**Changes for trial E:** buttons are pressed on and held for a few steps, half of them after a missed press that is repaired (teacher 119 of 120); the older button demos are left out (`--firm`), because they show the early turn. Standing up: other splits of the lean and other free places, teacher 61 to 77 of 120. New mix with more of the weak jobs. All 222 tests pass.

**Result of training E (1 January 2027).** Goes on from model D, 12,000 steps (5.1 h, graphics card partly shared), with the fine look, 5,000 new demos (weights 8 for skills, beside and the new ones), the older short button presses left out. 222 code tests pass, 5,000 + 200 demos without a problem. In the tests the model looks again after 4 of its 16 actions.

Direct tests, same questions: let go within 1 cm when the hand starts 0 / 1 / 2 / 3.5 cm beside the place: D 93 / 65 / 41 / 48 %, **E 99 / 80 / 58 / 71 %**. Beside the place, per job: rack 12 to 31 of 60, battery 37 to 51 of 60, peg 50 to 58 of 72, holder 29 to 33 of 57. Buttons: 28 to **49 of 60**; no button pressed in 24 before, 3 now.

| Same questions | Step 200,000 | D, looks after 4 | E, looks after 4 | E against D |
|---|---|---|---|---|
| Trained tasks (545) | 76.0 | 78.0 | **81.5** | +54 -35, p=0.06 |
| Never trained (102) | 83.3 | 80.4 | 80.4 | chance |
| Single tasks (598) | 90.6 | 88.8 | 88.0 | chance; against step 200,000 +22 -38, p=0.05 |
| Jobs and moves (391) | 55.2 | 62.9 | **69.6** | +58 -32, p=0.008 |
| Small test, all (1,018) | 76.3 | 78.1 | **80.5** | +88 -64, p=0.06; against step 200,000 p=0.001 |
| Skills, all (1,000) | 37.4 | 63.7 | **69.6** | +120 -61, p<0.001 |
| Skill and object pairs never in a demo (300) | 42.0 | 83.3 | 85.3 | chance |

- Skills one by one (D to E): press 42 to **66 %**, turn 79 to 85 %, peg 76 to 78 %, insert 59 to 61 %, **stand up 3 to 5 %**. The teacher itself stands up 54 of 100, so this skill alone costs 95 of the 304 failures; without it the skills are at 76.8 %.
- Jobs: press a button 9 to 18 of 24, open the valve 12 to 18 of 24, moves together 74.0 to 88.5 %. Rack 0 to 3 of 20. Still weak: rack 3/20, feed the belt 4/20 (10 before, p=0.07), sort by the lamp 3/12, test a part 4/15, kit 10/24, battery 9/20.
- All 6 wrong buttons were questions for the **blue** button (16 of 26 solved; the other colours never pressed a wrong one).
- SO-101 did not gain (small test 79.7 to 73.2 %, skills 62.7 to 60.0 %, both can be chance); the five big arms all did.

**What still goes wrong with model E (1 January 2027, 138 failed questions driven again and filmed: 90 jobs, 48 skills).**

| Weak spot | What the films and measurements show | Cause |
|---|---|---|
| Stand something up (5 of 100) | It takes the lying object from straight above; in most runs the hand leans less than 15 degrees, the teacher about 45 | Only 159 demos of about 129,000 show it. On recorded demos the model leans well once the hand leans (60 to 100 % of the way), but on the first step 0 %: it never begins |
| Feed the belt (4 of 20) | 13 of 16 runs stand still until the time is over, often with the tube in the hand | The teacher waits above the box, up to 150 steps, for a free place on the belt. The model learned to stand still, and from there the hand camera does not see the belt |
| Rack, battery | The object is brought to 1 to 2 cm from the hole, let go, taken again, many times; 5 of 17 rack runs end standing still | Not exact enough yet |
| Sort by the lamp, test a part | After the part lies in a box it cannot be taken out again; the hand tries for the rest of the time | A wrong box is final; wrong colour choice |
| Kit | Takes a part that was not asked for, or places the same part again and again | Choice of the part, and not knowing that it is done |
| Open the valve (6 failures) | The lever never moves. In 4 of 6 runs (all big arms) the hand goes up and down at the wrong side of the lever, or stays above that side | In the demos the hand never started on the wrong side |

In some runs the wanted point runs up to 60 cm away from a hand that is held back by something; a limit there is a small repair of the simulator.

**Training F (started on 1 January 2027, approved).** Changes of the teacher; the questions of the tests are the same as before:

- Standing up: in most demos the hand first comes to the lying object straight, as if to take it from above (not learned), and begins to lean there (learned, marked as a correction). In 3 of 10 it first takes the object flat and has to put it back. Teacher with these harder starts: 53 of 80.
- Feed the belt: it waits above the belt, where the cameras see what comes, not above the box. Teacher 35 of 40 (25 of 30 before). The long waits above the box in the older demos are no longer learned.
- Valve and lever: in half of the sideways starts the hand is on the wrong side and has to cross over. Teacher 78 of 84.
- New mix: stand 0.20 (0.06 before), rack 0.12, insert 0.10, kit 0.09, test 0.09, battery 0.08, the rest 0.01 to 0.06.
- 16,000 demos of jobs and skills, 250 in check rooms, and 4,000 single tasks (new option `--single`).
- Training: from model E, 24,000 steps, weights 2 for the old demos, 6 for jobs and skills, 4 for the new single tasks, so that about half of the examples are not jobs and skills.
