# From Instruction to Action

Language-conditioned robot manipulation with a Transformer diffusion policy trained from scratch.

CS495 Deep Learning · Mediterranean Institute of Technology (MedTech)

<p align="center">
  <img src="docs/figures/architecture.svg" alt="Model architecture" width="100%">
</p>

A simulated Franka Panda arm receives a natural-language command such as *"open the middle drawer of the cabinet"*, observes the scene through a fixed camera and a wrist camera, and produces the next 16 end-effector actions by iteratively denoising a sample of Gaussian noise. Training and evaluation use the [LIBERO](https://libero-project.github.io/) benchmark.

The pretrained vision and language encoders are kept frozen. Everything that maps their features to actions, including attention, the encoder–decoder stack and the diffusion sampler, is implemented from first principles in PyTorch without `nn.Transformer`, `nn.MultiheadAttention` or `diffusers`.

## Method

**Observation encoding.** At each control step the policy receives the last two frames from both cameras, the robot state, and the instruction. Images are embedded with a frozen DINOv2 ViT-S/14 (384-d CLS token) and the instruction with a frozen CLIP ViT-B/32 text encoder (512-d). Each input type is linearly projected to `d_model = 256`, tagged with a learned type embedding and a positional encoding, giving 7 tokens (1 language + 2 × scene + 2 × wrist + 2 × state). A 4-layer Transformer encoder fuses them into a memory sequence.

**Action denoising.** The action chunk is a 16 × 7 matrix (position delta, rotation delta, gripper). During training, a diffusion step *k* is sampled, noise is added to the ground-truth chunk using a cosine DDPM schedule with *K* = 100 steps, and a 4-layer Transformer decoder predicts that noise from the noisy chunk, the step embedding and cross-attention to the memory. The loss is the mean squared error on the noise.

**Inference.** The observation is encoded once. Starting from pure noise, the decoder is called 10 times with a deterministic DDIM sampler. The robot executes the first 8 actions of the resulting chunk before the policy is queried again.

| Component | Source | Trained | Output |
|---|---|---|---|
| Image encoder | DINOv2 ViT-S/14, `facebook/dinov2-small` | frozen | 384-d per camera frame |
| Text encoder | CLIP ViT-B/32, `openai/clip-vit-base-patch32` | frozen | 512-d per instruction |
| Encoder–decoder Transformer | this repository | from scratch (~10M params) | predicted noise, 16 × 7 |
| Noise scheduler (DDPM / DDIM) | this repository | no parameters | denoised action chunk |

Because the encoders are frozen, their features are computed once over the dataset and cached to disk. This keeps training within a 6 GB GPU. Image augmentations (random crop, colour jitter) are applied before caching, with several augmented views stored per frame.

## Experiments

All results are reported as success rate over the 50 fixed initial states per task.

| Experiment | Question |
|---|---|
| LIBERO-Goal, 10 tasks | Can the policy follow different instructions in the same scene? |
| Regression baseline | Does diffusion help compared to predicting the chunk directly with an L1 loss (ACT-style)? |
| Ablations | Effect of the number of DDIM steps and the observation history length |
| Instruction swap | Given the same initial scene, does changing the command change the behaviour? |
| Paraphrases | Does the policy generalise to rewordings not seen during training? |
| All 40 tasks | How does performance scale to the full LIBERO suite? |

Every experiment (setup, command, numbers, output files) is logged in [EXPERIMENTS.md](EXPERIMENTS.md).

LIBERO-Goal, 10 tasks × 50 fixed start states = 500 episodes per policy:

| Model | LIBERO-Goal SR | Paraphrase SR | Inference (ms / chunk) |
|---|---|---|---|
| "If-else" replay of one human demo per instruction | 80.4 % | – | – |
| Regression head (L1 loss) | **96.2 %** | **76.3 %** | 20 |
| Diffusion head (DDIM, 10 steps) | 84.6 % | 65.7 % | 75 |
| Flow-matching head (Euler, 10 steps) | 87.2 % | 65.7 % | 97 (41 with 3 steps, 87.0 %) |

Paraphrase SR: 3 held-out rewordings per task × 10 start states (300 episodes). Inference: one action chunk, batch 1,
including the 4 DINOv2 images, on an RTX 3050 laptop GPU. Instruction swap (same start, other command) keeps the
success rate of every head (95.6 / 85.2 / 88.9 %); changing the command mid-episode fails for all (8–9 %).

All 40 instructions (Phase 3): **one** model per head for the four LIBERO suites, 10 tasks × 20 start states =
200 episodes per suite:

| Model | Training | Spatial | Object | Goal | Long | **Mean** |
|---|---|---|---|---|---|---|
| Regression head | trained to convergence (best epoch 26) | **91.5 %** | **97.0 %** | **91.5 %** | 59.5 % | **84.9 %** |
| Flow-matching head (10 steps) | trained to convergence (150 epochs) | 73.5 % | 88.5 % | 85.0 % | **63.0 %** | 77.5 % |
| Regression head | equal budget (20 epochs) | 78.5 % | 91.0 % | 88.0 % | 56.5 % | 78.5 % |
| Flow-matching head (10 steps) | equal budget (40 epochs) | 68.5 % | 72.0 % | 73.5 % | 46.5 % | 65.1 % |
| Diffusion head (10 steps) | equal budget (40 epochs) | 51.5 % | 43.5 % | 67.0 % | 34.0 % | 49.0 % |

With equal compute and after training to convergence, regression is best; flow is ahead only on the long two-step
suite. Details and the fairness re-runs: [EXPERIMENTS.md](EXPERIMENTS.md) §8 (P3-L, P3-R, P3-F).

## Repository layout

```
configs/default.yaml       hyperparameters for data, model, diffusion, training and evaluation
ita/
  data/                    embedding cache, normalisation, (observation, action chunk) dataset
  models/                  Transformer layers and the full diffusion policy
  diffusion/               DDPM noise schedule and DDIM sampler
  eval/                    closed-loop rollouts in LIBERO, language-grounding tests
  utils.py                 config loading, seeding, LeRobot helpers
scripts/                   environment check, dataset inspection, simulator sanity checks
tests/                     unit tests for the Transformer and the scheduler
demo/app.py                Gradio demo
docs/figures/              figures used in this README
```

## Installation

LIBERO depends on robosuite and MuJoCo, which are supported on Linux. On Windows, use WSL2 with Ubuntu 22.04; CUDA works inside WSL2 with a recent NVIDIA driver.

```bash
sudo apt update
sudo apt install -y build-essential git cmake ffmpeg libegl1 libgl1 libosmesa6-dev

conda create -n ita python=3.12 -y   # current LeRobot requires Python >= 3.12
conda activate ita

# Clone into the Linux filesystem (~/), not /mnt/c: file access across the boundary is slow.
cd ~
git clone https://github.com/huggingface/lerobot.git
pip install -e "lerobot[libero]"

git clone https://github.com/Ahmed-Hammoda/ita-diffusion-policy.git
cd ita-diffusion-policy
pip install -r requirements.txt
pip install -e .

echo 'export MUJOCO_GL=egl' >> ~/.bashrc   # use osmesa if EGL is unavailable
source ~/.bashrc
```

The name of the LeRobot extra has changed between releases. If the install above fails, check the [LeRobot LIBERO documentation](https://huggingface.co/docs/lerobot/libero). On first import, LIBERO asks whether to set a custom dataset path; answer `N`.

Verify the setup:

```bash
python scripts/00_check_env.py
```

## Getting started

```bash
# Inspect the dataset: features, shapes, instructions and statistics.
python scripts/01_explore_dataset.py --episodes 0 1 2

# Run the simulator with random actions and save a video to outputs/sim/.
python scripts/02_sim_rollout.py --suite libero_goal --task-id 0

# Or watch it live in a MuJoCo window (needs a display; WSLg provides one on Windows 11).
python scripts/02b_sim_live.py --suite libero_goal --task-id 0

# Compare dataset and simulator images, then set eval.flip_sim_images in the config.
python scripts/03_check_orientation.py

# Export one demonstration (video + state/action CSV) to outputs/episodes/.
python scripts/04_view_episode.py --list-tasks
python scripts/04_view_episode.py --task-index 19

# Pre-compute frozen DINOv2 / CLIP features for all 1,693 episodes (~65 min on an RTX 3050, resumable).
python scripts/05_build_cache.py --limit 5     # quick test first
python scripts/05_build_cache.py

# Train the regression baseline on the cache and evaluate it offline (~11 min, writes outputs/baseline/).
python scripts/06_train_baseline.py

# Train the diffusion policy (EMA weights, checkpoints in outputs/diffusion_libero_goal/).
python scripts/07_train_policy.py --overfit 5            # sanity check first: memorise 5 demos (~4 min, prints PASS/FAIL)
python scripts/07_train_policy.py                        # LIBERO-Goal, 10 tasks
python scripts/07_train_policy.py --policy regression    # the baseline through the same loop
python scripts/07_train_policy.py --policy flow          # flow-matching head, same network as diffusion
python scripts/07_train_policy.py --obs-history 1        # ablation: only the current frame

# Success rate in the simulator (10 tasks x 50 start positions, 8 simulators in parallel, ~25 min).
python scripts/08_eval_sim.py --ckpt outputs/diffusion_libero_goal/best.pt
python scripts/08_eval_sim.py --replay                   # "if-else" baseline: replay one human demo per instruction
python scripts/08_eval_sim.py --ckpt outputs/flow_libero_goal/best.pt --ddim-steps 5 --episodes-per-task 20

# Language tests: instruction swap (at the start and mid-episode), held-out rewordings, empty instruction.
python scripts/09_language_tests.py --ckpt outputs/diffusion_libero_goal/best.pt

# Phase 3: train the three heads on all 40 instructions, then test each on the 4 suites (~5 h on the laptop).
bash scripts/run_phase3.sh
bash scripts/run_phase3_flow_long.sh                     # fairness: flow 150 epochs (~3 h + 1 h eval)
bash scripts/run_phase3_regression_long.sh               # fairness: regression to convergence (~1 h + 1 h eval)

# Phase 4: LIBERO-90 into the cache (streaming, ~9 h), train regression on 40 tasks + LIBERO-90, test (~5 h).
bash scripts/run_phase4.sh
python scripts/14_phase4_report.py
python scripts/12_phase3_report.py                       # tables per suite / per task
python scripts/08_eval_sim.py --ckpt outputs/regression_long_all/best.pt --suite libero_spatial --episodes-per-task 20

# THE DEMO APP (final model + auto-correct): live robot in the centre, conversation on the right, chat bar under
# it. On Windows: double-click run_app.bat (window = Windows Python + tkinter + Pillow; the robot program
# scripts/app_robot.py runs in WSL and is started automatically). Options: --camera agentview --speed 1.5
python scripts/app_live.py

# Live demo: type an instruction, watch the robot do it in the MuJoCo window, then type the next one.
python scripts/run_live.py --instruction "put the bowl on the plate"
python scripts/run_live.py --policy regression --instruction "open the middle drawer of the cabinet"
python scripts/run_live.py --ckpt outputs/regression_long_all/best.pt --suite libero_object --instruction "pick up the milk and place it in the basket"

# Gradio demo in the browser (http://localhost:7860): pick one of the 40 tasks or type any sentence, choose the
# action head and the model (all 40 tasks or Goal only), get a video + SUCCESS/FAIL.
python demo/app.py

# Deliverable 2 notebook: acquisition, quality checks, labeling, preprocessing, split, baseline results.
jupyter notebook notebooks/D2_dataset_preprocessing.ipynb

# Unit tests for the from-scratch modules.
pytest
```

## Implementation notes

- **Image orientation.** Raw LIBERO renders are rotated 180° relative to some versions of the dataset. A mismatch here silently drives the success rate to zero, so `scripts/03_check_orientation.py` should be run before any evaluation.
- **State and action conventions.** At evaluation time the 8-D state must be built from the simulator exactly as in the dataset (end-effector position, axis-angle rotation, gripper joint positions), and normalised with the statistics saved during training.
- **Episode-level split.** Validation episodes are held out as whole episodes; frames from one episode never appear in both splits.
- **Language generalisation.** LIBERO has only 40 distinct instructions, so a policy can memorise their embeddings. Paraphrases used for testing are kept separate from any used for training.

## Roadmap

The work is split into phases. Each phase ends with a result that can be presented on its own, so the project
is complete at whichever phase it stops.

| Phase | Goal | Instructions | Status |
|---|---|---|---|
| 0 · Foundations | Data, feature cache, from-scratch Transformer and diffusion, offline baseline | 0 | ✅ done |
| 1 · First live robot | Trained policies, success rates in the simulator, live demo | 10 | ✅ done |
| 2 · Experiments and language | Flow matching, ablations, instruction swap and paraphrases, Gradio demo | 10 | ✅ done |
| 3 · All 40 instructions | One model for the four LIBERO suites | 40 | ✅ done (incl. fairness re-runs) |
| 4 · LIBERO-90 | 129 tasks with demonstrations in 20+ scenes | 111 | ⏳ (data checked) |
| 5 · Server upgrades | Optional, each upgrade measured against the previous model | 111 | ⏳ |
| 6 · Delivery | Results, report, slides, demo video | — | ⏳ |

**Phase 0 · Foundations**
- [x] 1 · GitHub repository
- [x] 2 · Environment (WSL Ubuntu 22.04, conda `ita`, LeRobot + LIBERO, `scripts/00_check_env.py` passes)
- [x] 3 · Data and simulator explored: simulator images are rotated 180°, state and action conventions match, live MuJoCo window
- [x] 4 · Transformer from scratch (attention, positional and step embeddings, pre-LN encoder and decoder) with unit tests
- [x] 5 · Diffusion scheduler from scratch (cosine schedule, K = 100, DDIM sampling) with unit tests
- [x] 6 · Frozen DINOv2 / CLIP feature cache for all 1,693 episodes, 4 augmented views per frame
- [x] 7 · Training examples, episode-level split, quality checks, offline regression baseline (val L1 0.109); Deliverable 2
- [x] 8 · Diffusion policy (8.24 M parameters) with unit tests

**Phase 1 · First live robot (10 instructions, LIBERO-Goal)**
- [x] 9 · Training script with EMA and an action-head switch; overfit test on 5 demonstrations passes
- [x] 10 · Diffusion policy trained on LIBERO-Goal (300 epochs, best EMA checkpoint)
- [x] 11 · Simulator evaluation, 10 tasks × 50 start states: **regression 96.2 %, diffusion 84.6 %, if-else replay 80.4 %**; inference time 16 ms / 77 ms per chunk; videos saved
- [x] 12 · Live demo: `python scripts/run_live.py --instruction "..."`, instruction swap in the same scene

**Phase 2 · Experiments and language (10 instructions)**
- [x] 13 · Flow-matching head on the same network, trained and evaluated: **87.2 %** (between diffusion and regression)
- [x] 14 · Ablations: sampling steps (diffusion 78.0 / 82.5 / 85.5 % at 3 / 5 / 10 DDIM steps; **flow keeps 87–88.5 % with only 3–5 steps**), observation history 1 vs 2 frames (85.4 vs 84.6 %: no effect)
- [x] 15 · Language tests: instruction swap keeps the success rate (95.6 / 85.2 / 88.9 %), mid-episode swap fails (8–9 %), held-out rewordings 76 / 66 / 66 % (regression / diffusion / flow), empty instruction → default behaviour
- [x] 16 · Gradio demo: `python demo/app.py` → task or free text, action head, start position → video + SUCCESS/FAIL

**Phase 3 · All 40 instructions**
- [x] 17 · Regression, diffusion and flow matching trained on all four suites (`bash scripts/run_phase3.sh`)
- [x] 18 · Success rate per suite: regression 78.5 %, flow 65.1 %, diffusion 49.0 % (mean of the 4 suites); trained to convergence: regression 84.9 %, flow 77.5 %
- [x] 19 · Live demo for the 40 instructions (`demo/app.py`, `scripts/run_live.py --ckpt outputs/<head>_all/best.pt`)

**Phase 4 · LIBERO-90 (129 tasks, 111 instructions)**
- [x] 20 · LIBERO-90 data (`jesbu1/libero_90_lerobot`, 69.5 GB raw): streamed into the feature cache by `scripts/13_cache_libero90.py` (download → DINOv2 → delete); conventions checked
- [x] 21 · Train on 129 tasks (regression, 22 epochs, best epoch 12, 83 min)
- [x] 22 · Evaluate: LIBERO-90 87.1 % (88.1 % on the 89 tasks with demos); original 40 tasks 73.8 % (vs 84.9 % when trained on the 40 only: interference)
- [x] 23 · Live demo for 111 instructions (`demo/app.py`: LIBERO-90 tasks + Phase 4 model)

**Phase 5 · One model for everything (111 instructions, any wording, typos, unknown commands refused)**
- [x] 24 · Auto-correct front-end: rewording/typo generator, held-out test sentences, matcher (`ita/data/language.py`), demo checkbox; text test: typos 99 %, hard rewordings 95 %, unknown commands refused 100 %
- [x] 25 · Word-level model: one CLIP vector per word, training on rewordings and typos → `outputs/regression_lang_all90` (7.84 M, best epoch 18, 274 min; old models kept)
- [x] 26 · Tests: original 40 tasks **87.1 %** (best), LIBERO-90 **90.3 %**, unseen butter task 11/20; with auto-correct: typos 84.8 %, hard rewordings 81.2 %, Phase 2 rewordings 90.0 % (`scripts/18_phase5_report.py`)
- [x] 27 · Closing the gap on Long (decided on unused start states 20–39): replanning every 4 actions −10 points; fine-tuning with Long ×3 +2 (noise) → Phase 5 model stays final. The moka-pot task fails because of LIBERO-90 interference, not training time

**Phase 6 · Composition (new combinations of known objects and places)**
- [x] 28 · Composition test (`scripts/19_compose_test.py`, 7 new kitchen commands): final model **2 % on new object→place combinations**; in 63 of 118 failures it did a trained task with the same object instead
- [x] 29 · Demos cut into skills (`scripts/20_skill_segments.py`): 4191/5652 demos → 8724 pieces, 39 pick + 25 place skills; "place it on the plate" seen with 18 objects, "on the stove" with 4
- [x] 30 · Train with full + skill sentences (`--skills`; full run on the lab GPU server with `--data-on-gpu`, 71 min) and run new commands as 2 skills: composition **2 % → 14-19 %**, right object picked 200/200; original 40 tasks 87.1 → 81.5 %, LIBERO-90 90.3 → 89.9 % → the Phase 5 model stays final, the skill model is the composition model
- [x] 33 · One model for both? Fine-tune Phase 5 with skills (run A: Spatial = Phase 5, Long −5, composition 21 %) or smaller skill share (run B): composition stays ~20 % without new data
- [x] 34 · Generated demos (scripted robot in the simulator, lab GPU server): held-out test of 9 new combinations in 9 environments: **0.6 % → 24–27 %**; but new combinations interfere with old tasks (40 tasks 75 % best compromise) → Phase 5 stays final

**Extra upgrades (optional, bigger GPU)**
- [ ] 28 · Fine-tuned DINOv2 with live augmentation
- [ ] 29 · Image patch tokens
- [ ] 30 · SmolVLA as a pretrained reference

**Phase 7 · Delivery** (kept up to date after every phase, so the project can be presented whenever it stops)
- [x] Demo app `run_app.bat` (`scripts/app_live.py` window on Windows + `scripts/app_robot.py` in WSL): 23 rooms with their commands, live robot, 4 camera views, conversation, chat bar, exact-words mode for untrained commands (Phase 5 model + auto-correct)
- [ ] 31 · Results table, charts, demo video, professor summary doc
- [ ] 32 · Report, slides, rehearsed live demo, clean install from a fresh clone

## Team

| Area | Scope |
|---|---|
| Data | Dataset loading, normalisation, episode split, embedding cache |
| Model | Transformer implementation and unit tests |
| Diffusion & training | Noise scheduler, training loop, regression baseline |
| Simulation & evaluation | LIBERO rollouts, language-grounding tests, demo |

## References

1. B. Liu et al. *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning.* NeurIPS 2023. [arXiv:2306.03310](https://arxiv.org/abs/2306.03310)
2. C. Chi et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS 2023. [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
3. T. Z. Zhao et al. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT). RSS 2023. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
4. M. Shukor et al. *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics.* 2025. [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)
5. A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
6. J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
7. J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
8. A. Nichol, P. Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021. [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
9. A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
10. M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
