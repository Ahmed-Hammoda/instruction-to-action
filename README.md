# From Instruction to Action

Language-conditioned robot manipulation with a Transformer policy trained from scratch on frozen DINOv2 and CLIP features.

CS495 Deep Learning · Mediterranean Institute of Technology (MedTech) · Author: Ahmed Hamouda

<p align="center">
  <img src="docs/figures/runtime-architecture.svg" alt="Animated runtime architecture: instruction routing, frozen CLIP and DINOv2 encoders, tokens, Transformer encoder and decoder, regression head, simulator loop and optional camera helper." width="100%">
</p>

A simulated Franka Panda arm receives a natural-language command such as *"put the bowl on the plate"*, observes the
scene through a fixed camera and a wrist camera, and predicts its next 16 end-effector actions. Training and evaluation
use the [LIBERO](https://libero-project.github.io/) benchmark (130 tasks, 113 distinct instructions, 23 rooms).

The pretrained vision and language encoders are kept frozen. Everything that maps their features to actions (attention,
the encoder–decoder stack, the regression / diffusion / flow-matching heads and samplers) is implemented from first
principles in PyTorch, without `nn.Transformer`, `nn.MultiheadAttention` or `diffusers`.

## Final results

Simulator success rate, 20 fixed start positions per task or command.

| System | 40 LIBERO tasks | LIBERO-90 | 9 held-out new object → place commands |
|---|---|---|---|
| Phase 5 model (`outputs/regression_lang_all90`) | 87.1 % | 90.3 % | 0.6 % |
| **Final model** (`outputs/regression_avg_v4a_a70`, 7.84 M parameters) | **85.25 %** | **89.8 %** | **37.2 %** |
| **Final model + camera helper** (3 rules, test time) | 85.25 % (helper off) | 89.8 % (helper off) | **67.2 %** |

<p align="center">
  <img src="docs/figures/results.png" alt="Results" width="100%">
</p>

The held-out commands (for example *"put the cookie box on the stove"*) combine an object and a place that were each
trained, but never together; they were never generated, trained or used to choose a model (choices are made on start
positions 20–39, results reported on 0–19). Every experiment (setup, command, numbers, output files) is logged in
[EXPERIMENTS.md](EXPERIMENTS.md).

## Method

**Observation encoding.** At each control step the policy receives the last two frames of both cameras, the robot state
and the instruction. Images are embedded by a frozen DINOv2 ViT-S/14 (384-d CLS token); the instruction by the frozen
CLIP ViT-B/32 text encoder, as one sentence vector plus one vector per word piece. Each input is projected to
`d_model = 256` with a learned type and time embedding, and a 4-layer Transformer encoder fuses all tokens.

**Action head.** A 4-layer Transformer decoder with 16 learned queries reads the encoder memory and outputs a 16 × 7
action chunk (position delta, rotation delta, gripper); the robot executes 8 actions and predicts again. Three heads
were compared on the same backbone: L1 **regression**, **diffusion** (cosine DDPM schedule, K = 100, 10 DDIM steps) and
**flow matching** (10 Euler steps). Regression is the most accurate and the fastest, and is used for the final model.

**Language robustness.** Each instruction is expanded into 64 automatic rewordings with synonyms and spelling mistakes
and the policy is trained on them. In the demo, an auto-correct front-end (MiniLM sentence similarity + word overlap)
maps free text to the closest known instruction and refuses unknown commands.

**Composition stage.** (1) Demonstrations are cut into *skills* ("pick up X", "place it Y"), and a new command runs as
two skills. (2) A scripted robot generates demonstrations of new object → place pairs in 46 rooms, including *contrast
pairs* (same start, same object, different places). (3) A copy of the Phase 5 model is fine-tuned on human + generated
data, then its weights are averaged with the original (0.3 × Phase 5 + 0.7 × fine-tuned, WiSE-FT).

<p align="center">
  <img src="docs/figures/training-path.svg" alt="Animated pipeline from the Phase 5 model to the final system" width="100%">
</p>

**Camera helper (test time, no training).** The policy knows *how* to grasp and place but often places at the wrong
spot (for example, next to the plate). Following ReGuide, three rules correct *where*, using only the front camera
(depth + object masks → 3-D positions, 1–2 cm error): carry the held object to just above the place; check that the
object is really in the hand (otherwise grasp again); open the gripper when the object is right above the place and the
policy hesitates. The policy does the grasping, lifting and placing motions. Trained tasks run without the helper.

| Component | Source | Trained | Output |
|---|---|---|---|
| Image encoder | DINOv2 ViT-S/14, `facebook/dinov2-small` | frozen | 384-d per camera frame |
| Text encoder | CLIP ViT-B/32, `openai/clip-vit-base-patch32` | frozen | 512-d sentence + word-piece vectors |
| Encoder–decoder Transformer + regression head | this repository | from scratch (7.84 M parameters) | 16 × 7 action chunk |
| Instruction matcher (demo only) | `sentence-transformers/all-MiniLM-L6-v2` | frozen | known instruction or refusal |
| Camera helper (demo / held-out test) | this repository | no parameters | arm moved above the object / place |

Because the encoders are frozen, their features are computed once and cached (4 augmented views per frame: 1 clean +
3 random crop and colour jitter). This keeps training within a 6 GB GPU.

## Main experiments

| Question | Result |
|---|---|
| Which action head? (LIBERO-Goal, 500 episodes) | regression **96.2 %**, flow 87.2 %, diffusion 84.6 %, replay of one demo 80.4 % |
| All 40 instructions, one model | regression **84.9 %**, flow 77.5 % (both trained to convergence) |
| Does the policy follow the words? | instruction swap keeps the success rate; empty instruction → default behaviour |
| 129 tasks with one sentence vector | LIBERO-90 87.1 %, but the 40 tasks drop to 73.8 % (similar instructions get confused) |
| Word tokens + rewordings (Phase 5) | 40 tasks **87.1 %**, LIBERO-90 **90.3 %**; with auto-correct: 2 typos 84.8 %, hand-written rewordings 81.2 % |
| New object → place combinations | Phase 5 0.6 % → skills 17–22 % → generated data 24–27 % (old tasks drop) → contrast pairs + weight averaging **37.2 %** with old tasks kept |
| More data / bigger model / guidance | 12 further variants stay at 34–39 % or below: after the first generated data, more data no longer helps |
| Camera helper (ablation) | 1 rule 58.9 %, **3 rules 67.2 %**, 6 rules 67.8 % on the held-out commands |

<p align="center">
  <img src="docs/figures/qualitative.png" alt="Simulator episodes" width="100%">
</p>

## Repository layout

```
configs/default.yaml       hyperparameters for data, model, diffusion, training and evaluation
ita/
  data/                    feature cache, normalisation, dataset, language bank + matcher, skills, scripted demo generator
  models/                  hand-written Transformer layers, observation encoder, regression / diffusion / flow policies
  diffusion/               DDPM / DDIM scheduler and flow matching
  eval/                    LIBERO simulator wrapper, closed-loop rollouts, camera perception for the helper
  training.py              build, save and load a policy
  utils.py                 config loading, seeding, LeRobot helpers
scripts/                   numbered pipeline (00–31), shell runners for each phase, the demo app
notebooks/                 pre-executed notebooks: dataset & preprocessing, Transformer, diffusion scheduler
tests/                     unit tests (pytest, no simulator needed)
demo/app.py                earlier Gradio demo (video + SUCCESS/FAIL per command)
docs/                      figures and data conventions
EXPERIMENTS.md             full experiment log
```

## Installation

LIBERO depends on robosuite and MuJoCo, which are supported on Linux. On Windows, use WSL2 with Ubuntu 22.04; CUDA
works inside WSL2 with a recent NVIDIA driver.

```bash
sudo apt update
sudo apt install -y build-essential git cmake ffmpeg libegl1 libgl1 libosmesa6-dev

conda create -n ita python=3.12 -y   # current LeRobot requires Python >= 3.12
conda activate ita

# Clone into the Linux filesystem (~/), not /mnt/c: file access across the boundary is slow.
cd ~
git clone https://github.com/huggingface/lerobot.git
pip install -e "lerobot[libero]"

git clone https://github.com/Ahmed-Hammoda/instruction-to-action.git
cd instruction-to-action
pip install -r requirements.txt
pip install -e .

echo 'export MUJOCO_GL=egl' >> ~/.bashrc   # use osmesa if EGL is unavailable
source ~/.bashrc
python scripts/00_check_env.py
```

The name of the LeRobot extra has changed between releases. If the install above fails, check the
[LeRobot LIBERO documentation](https://huggingface.co/docs/lerobot/libero). On first import, LIBERO asks whether to set
a custom dataset path; answer `N`.

## Usage

**Tests and the final model.** The final checkpoint (`outputs/regression_avg_v4a_a70/best.pt`, 31 MB) and the
held-out test definition (`outputs/compose/plan.json`) are in the repository; all other checkpoints and the feature cache
(~5 GB) are not (rebuild them with the pipeline below).

```bash
pytest                                                                    # 36 unit tests
python scripts/08_eval_sim.py --ckpt outputs/regression_avg_v4a_a70/best.pt --suite libero_goal --episodes-per-task 20
python scripts/08_eval_sim.py --ckpt outputs/regression_avg_v4a_a70/best.pt --suite libero_90 --episodes-per-task 20
python scripts/24_compose_test_v2.py --ckpt outputs/regression_avg_v4a_a70/best.pt --skills            # held-out commands
ITA_GUIDE_PARTS=place,held,release \
python scripts/24_compose_test_v2.py --ckpt outputs/regression_avg_v4a_a70/best.pt --skills --guide    # + camera helper
```

**Demo app** (final model, auto-correct and camera helper): on Windows double-click `run_app.bat` (the window runs in
Windows Python; the robot program `scripts/app_robot.py` starts in WSL), or run `python scripts/app_live.py`. Pick a
room, click a command or type your own; a new combination such as *"put the wine bottle on the plate"* runs as two
skills with the camera helper, and the chat explains each step.

**Version 2 dashboard** (in development, branch `v2`): on Windows double-click `run_app_v2.bat`. Choose one of 88 rooms
(★ = the robot never trained there), type an instruction and watch the robot do it live, without any helper. The table
stays as the robot left it, so you can give one task after the other; "Start over" puts everything back.
[`docs/instructions_v2.csv`](docs/instructions_v2.csv) lists all 449 instructions and if the robot was trained on them.
It needs the simulator files in WSL (`scripts/v2_fetch_assets.py`) and the model in `outputs/v2_full2/best.pt`.
Click on anything in the big picture to see its name, so you know which word to type.

**Reproducing the pipeline**

```bash
# Data: inspect, check image orientation, build the frozen-feature caches (40 tasks, then LIBERO-90).
python scripts/01_explore_dataset.py --episodes 0 1 2
python scripts/03_check_orientation.py
python scripts/05_build_cache.py
python scripts/13_cache_libero90.py

# Phases 1-3: one head on LIBERO-Goal, then the three heads on all 40 instructions.
python scripts/07_train_policy.py --overfit 5            # sanity check: memorise 5 demos (prints PASS/FAIL)
python scripts/07_train_policy.py --policy regression    # also: --policy diffusion / --policy flow
python scripts/08_eval_sim.py --ckpt outputs/<run>/best.pt
python scripts/09_language_tests.py --ckpt outputs/<run>/best.pt
bash scripts/run_phase3.sh

# Phases 4-5: 40 tasks + LIBERO-90, word tokens and rewordings.
bash scripts/run_phase4.sh
python scripts/15_build_lang_bank.py
bash scripts/run_phase5.sh

# Phase 6: skills, generated demos, contrast pairs, fine-tuning, weight averaging.
python scripts/20_skill_segments.py
python scripts/21_compose_candidates.py && python scripts/25_augment_scenes.py
python scripts/23_compose_plan.py && python scripts/22_generate_demos.py && python scripts/26_contrast_pairs.py
python scripts/07_train_policy.py --policy regression --suite all90 --lang-tokens --lang-aug --skills --gen \
    --init-from outputs/regression_lang_all90/best.pt --lr 3e-5 --epochs 4 --save-every 1 --out outputs/regression_gen_v4a
python scripts/27_average_weights.py --ft outputs/regression_gen_v4a/ep004.pt --alpha 0.7 --out outputs/regression_avg_v4a_a70/best.pt
```

## Implementation notes

- **Image orientation.** Raw LIBERO renders are rotated 180° relative to some versions of the dataset. A mismatch here
  silently drives the success rate to zero, so `scripts/03_check_orientation.py` should be run before any evaluation.
- **State and action conventions.** At evaluation time the 8-D state must be built from the simulator exactly as in the
  dataset (end-effector position, axis-angle rotation, gripper joint positions) and normalised with the training statistics.
- **Episode-level split.** Validation episodes are held out as whole episodes; frames from one episode never appear in
  both splits. Generated demonstrations are used for training only.
- **Fair decisions.** Every model or helper choice is made on start positions 20–39; results are reported on 0–19.
  With 180 episodes the standard error is about ±3.6 points.
- **Repeatability.** GPU batches of different sizes change actions by tiny amounts, so the same episode can end
  differently between runs; only differences of more than about two standard errors are claimed.
- **Honest scope of the helper.** Object masks come from the simulator renderer (a real robot would need a text-prompted
  detector such as GroundingDINO + SAM) and object / place names from the command; results with the helper are system
  results, not the network alone.

## Roadmap

| Phase | Goal | Instructions | Status |
|---|---|---|---|
| 0 · Foundations | Data, feature cache, from-scratch Transformer and diffusion, offline baseline | 0 | ✅ |
| 1 · First live robot | Trained policies, success rates in the simulator, live demo | 10 | ✅ |
| 2 · Experiments and language | Flow matching, ablations, instruction swap and paraphrases, Gradio demo | 10 | ✅ |
| 3 · All 40 instructions | One model for the four LIBERO suites | 40 | ✅ |
| 4 · LIBERO-90 | 129 tasks with demonstrations in 20+ scenes | 111 | ✅ |
| 5 · One model for everything | Word tokens, rewordings and typos, auto-correct, refusal of unknown commands | 111 | ✅ |
| 6 · Composition | New object → place combinations: skills, generated data, weight averaging, camera helper | 111 + new | ✅ |
| 7 · Delivery | Demo app, tests, experiment log | — | ✅ |

<details>
<summary>Steps</summary>

**Phase 0 · Foundations**
- [x] 1–3 · Repository, environment (WSL Ubuntu 22.04, LeRobot + LIBERO), data and simulator explored (images rotated 180°)
- [x] 4–5 · Transformer and diffusion scheduler from scratch, with unit tests
- [x] 6–8 · Frozen DINOv2 / CLIP feature cache (1,693 episodes, 4 views per frame), episode split, offline baseline, diffusion policy

**Phase 1–2 · LIBERO-Goal (10 instructions)**
- [x] 9–12 · Training with EMA, simulator evaluation (**regression 96.2 %**, diffusion 84.6 %, replay 80.4 %), live demo
- [x] 13–16 · Flow matching 87.2 %, ablations (flow keeps 87–88.5 % with 3–5 steps), language tests, Gradio demo

**Phase 3–4 · 40 instructions, then LIBERO-90**
- [x] 17–19 · Three heads on all 40 instructions: regression 84.9 %, flow 77.5 % (converged), diffusion 49.0 % (equal budget)
- [x] 20–23 · LIBERO-90 streamed into the cache; one model for 129 tasks: LIBERO-90 87.1 %, 40 tasks 73.8 % (interference)

**Phase 5 · One model for everything**
- [x] 24 · Auto-correct front-end: typos 99 %, hard rewordings 95 %, unknown commands refused 100 % (text test)
- [x] 25–26 · Word tokens + rewordings: 40 tasks 87.1 %, LIBERO-90 90.3 %; with auto-correct typos 84.8 %, rewordings 81.2 %
- [x] 27 · Long-horizon gap examined on unused start positions (replanning, fine-tuning): Phase 5 stays

**Phase 6 · Composition**
- [x] 28–29 · Composition test (2 % on new combinations); demonstrations cut into pick / place skills
- [x] 30–33 · Skill training and one-model attempts: composition 14–22 %, old tasks drop
- [x] 34 · Scripted demonstrations of new combinations in 46 rooms, held-out test of 9 commands in 9 rooms: 0.6 → 24–27 %
- [x] 35 · Contrast pairs + weight averaging → **final model**: 40 tasks 85.25 %, LIBERO-90 89.8 %, held-out 37.2 %;
  plateau of further variants at 34–39 % (V10 / V11 label changes did not help)
- [x] 36 · Camera helper (perception + 3 rules): held-out 37.2 → **67.2 %**, trained tasks unchanged; ablation 1 / 3 / 6 rules

**Phase 7 · Delivery**
- [x] Demo app `run_app.bat`: 23 rooms, live robot, 4 camera views, chat with auto-correct, camera helper for new combinations
- [x] Unit tests and experiment log

</details>

## Author

Ahmed Hamouda: design, implementation, experiments and demo application.

## References

1. B. Liu et al. *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning.* NeurIPS 2023. [arXiv:2306.03310](https://arxiv.org/abs/2306.03310)
2. C. Chi et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS 2023. [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
3. T. Z. Zhao et al. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT). RSS 2023. [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
4. A. Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
5. J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
6. J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
7. Y. Lipman et al. *Flow Matching for Generative Modeling.* ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
8. A. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
9. M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
10. M. Wortsman et al. *Robust Fine-Tuning of Zero-Shot Models* (WiSE-FT). CVPR 2022. [arXiv:2109.01903](https://arxiv.org/abs/2109.01903)
11. Zhang et al. *Correcting WHERE, Preserving HOW: Compositional Generalization for Vision-Language-Action Models via Referential Guidance* (ReGuide). 2026. [arXiv:2609.38616](https://arxiv.org/abs/2609.38616)
12. T. Yang et al. *Same Scene, Different Task: Skill Alignment for Compositional Generalization in VLAs* (CRAFT). 2026. [arXiv:2610.00524](https://arxiv.org/abs/2610.00524)
13. M. Shridhar, L. Manuelli, D. Fox. *CLIPort: What and Where Pathways for Robotic Manipulation.* CoRL 2021. [arXiv:2109.12098](https://arxiv.org/abs/2109.12098)
14. N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)

## License

Released under the [MIT License](LICENSE).
