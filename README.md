# From Instruction to Action

**Type a sentence. The robot arm does it.**

[![Tests](https://github.com/Ahmed-Hammoda/instruction-to-action/actions/workflows/tests.yml/badge.svg)](https://github.com/Ahmed-Hammoda/instruction-to-action/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/Ahmed-Hammoda/instruction-to-action)](https://github.com/Ahmed-Hammoda/instruction-to-action/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

<p align="center">
  <img src="docs/figures/v2-same-table.gif" alt="Three runs on the same table: asked for the tomato, the egg and the apple, the robot arm picks up the right one each time" width="100%"><br>
  <em>Same table, three different sentences. The robot never trained in this kitchen. Real speed, version 2.0.0.</em>
</p>

A Transformer policy reads your sentence, looks through two cameras and moves a simulated Franka arm in 88 house rooms.
The policy is trained in this project on the project's own demonstrations; no pretrained robot policy is used.

- **It works on things it never trained on:** 95.5 % of 1,612 test tasks solved, and just as many with new combinations of object and place.
- **It is small:** 22.8 million trained parameters. The dashboard was tested on a laptop with 6 GB of graphics memory.
- **Everything is here:** simulation, demonstration generator, training, test program, dashboard and the trained model.
- **The failures are here too:** the [experiment log](EXPERIMENTS.md) shows what did not work and why.

[Try it](#use-it) · [How it works](#how-it-works) · [Train it yourself](#train-it-yourself) · [Known limits](#known-limits) ·
[Changelog](CHANGELOG.md) · [Version 1](docs/VERSION_1.md)

## The robot that could not read

<p align="center">
  <img src="docs/figures/v2-before-after.gif" alt="Asked for the tomato, the earlier model picks up the apple and version 2.0.0 picks up the tomato" width="620">
</p>

An earlier model pointed at the right object in **98.5 %** of the recorded pictures from new rooms. It looked solved. Then I
kept the same pictures and asked about *another* object on the table: **50.4 %**.

Every training picture had come with only one sentence, so the model could guess the object from the picture and ignore the
words. The fix was to ask, during training, about the other objects in the same picture too. After retraining, the same
check gives **94.4 %**.

> Before you trust a good score, change one input and check that the answer changes too.

The retraining also used more demonstrations, so not all of the gain comes from this one change. The left clip shows the
stage 1 model and the right clip version 2.0.0; the three numbers were measured on models trained between these two.
Details are in the [experiment log](EXPERIMENTS.md), section 23.

## Results

**95.5 %** of the main test and **91.9 %** of the hard groups are solved, 3,228 simulator tasks in total.

<p align="center">
  <img src="docs/figures/v2-demo.gif" alt="The robot arm picks up an apple behind a mug and puts it in a bowl" width="520"><br>
  <em>"put the apple in the bowl", no helper</em>
</p>

<p align="center">
  <img src="docs/figures/v2-results.svg" alt="Success rates of version 2.0.0 in the main test and in the hard groups" width="100%">
</p>

| Main test | Stage 1 model | Version 2.0.0 | 95 % range |
|---|---|---|---|
| Known rooms, trained combinations | 79.2 % | **94.6 %** (382/404) | 91.9 to 96.4 |
| New rooms, trained combinations | 91.8 % | **96.5 %** (388/402) | 94.2 to 97.9 |
| Known rooms, never-trained combinations | 86.0 % | **94.3 %** (380/403) | 91.6 to 96.2 |
| New rooms, never-trained combinations | 86.0 % | **96.8 %** (390/403) | 94.6 to 98.1 |
| **All** | 85.8 % | **95.5 %** (1,540/1,612) | |

- **Never-trained combinations:** 30 of the 146 combinations of object, task and place were left out of all training. The
  model solves them as often as the trained ones (95.5 % each).
- **New rooms:** 16 rooms that were never used for training. Where the object library has them, the objects are new models
  too. There is no new model of the sponge and the two shakers, so these appear only in known rooms.
- **By task:** put in 97.6 %, pick up 96.1 %, put on 93.5 %, put next to 90.4 % (main test and hard groups together).
- **Speed:** a solved task takes about 4 seconds of robot time (median).

The stage 1 model is an earlier version 2 model with the same tasks (24 December 2026). Version 1 was tested on another
benchmark, so its numbers cannot be compared with these.

### Known limits

- Simulation only. The policy has never run on a real robot.
- 12 kinds of objects and four tasks: pick up, put on, put in, put next to. Drawers, doors and stacking are not learned.
- The most common failure is putting the object down wrong (83 of 203 failures), then not lifting it (64).
- Weakest: the soap bottle (84.8 %), swapped object and place (88.5 %) and a second task on the same table (88.7 %).
- The salt and the pepper shaker look almost the same in the object library, so the robot can confuse them.
- In 8 % of the solved tasks the arm bumped into something on the way.
- 20 further rooms (numbers 26 to 30 of each kind) have not been used for any test of a policy. They are kept for a later final test.

## How it works

<p align="center">
  <img src="docs/figures/v2-runtime-architecture.svg" alt="Runtime architecture: the sentence, three pictures and the hand state go through frozen encoders into a Transformer with a mixture head; 8 of 16 actions are done in the house simulation, then it looks again; a separate output stops the robot when the task is finished" width="100%">
</p>

| Part | Choice |
|---|---|
| Pictures | frozen DINOv2-base, 80 points per picture; room camera, hand camera and a closer look at the centre of the hand camera |
| Camera position | every point also gets its viewing direction in the robot's frame, because the room camera moves between scenes |
| Instruction | frozen SigLIP 2 text encoder; the object, the task and the place are read apart, so that word order counts |
| Hand | position, rotation and grip now, and at 6 moments of the last 3 seconds |
| Policy | Transformer, 5 encoder and 5 decoder layers, width 384, **22.8 million trained parameters** |
| Output | the next 16 actions (66 ms each); 8 are done, then it looks again. A mixture head gives 5 possible movements, the most likely one is used |
| End of a task | the policy says itself when it is finished; two sure looks in a row stop the robot |

**Simulation.** `ita_sim/` builds a new scene for every seed on plain MuJoCo: room, robot position, objects, light, colours,
camera and instruction. Rooms, objects and the robot model come from MolmoSpaces.

**Data.** A scripted teacher that knows the true positions makes the demonstrations; only clean runs are kept. The final
model learned from 35,529 demonstrations:

| Demonstrations | What they teach |
|---|---|
| Normal tasks | picking and placing, also after a push off the path |
| Second tries | what to do after a missed grasp |
| Lessons | look-alikes, swapped words, a second task on the same table, many objects, lying objects |
| Turning | turning the hand above the object |
| Corrections | the policy drives, and the teacher takes over when it makes a mistake (DAgger) |

**What brought the last ten points** (85.8 to 95.5 %; the full story is in [EXPERIMENTS.md](EXPERIMENTS.md), section 23):

| Fault found | Fix |
|---|---|
| The hand never turned, so the sponge failed | squared error for turns, an extra output for the missing angle, turning demonstrations |
| It looked where the hand was going, not at the word | every training picture is also asked about the other objects on the table (right answers in new rooms 50.4 → 94.4 %) |
| "A next to B" was learned as a pair, not as an order | object, task and place are read apart |
| It did not know when to stop | an output that says "finished" |
| Lying objects and second tasks failed | lesson demonstrations and corrections |

## Use it

Linux, or Windows with WSL2 (Ubuntu), and an NVIDIA graphics card. Tested on a laptop with 6 GB of graphics memory.

**1. Install**

```bash
sudo apt install -y git libegl1 libgl1 ffmpeg
git clone https://github.com/Ahmed-Hammoda/instruction-to-action.git
cd instruction-to-action
conda create -n ita2 python=3.12 -y && conda activate ita2
pip install torch torchvision                 # choose the CUDA build that fits: https://pytorch.org
pip install -r requirements-v2.txt
pip install -e . --no-deps
```

**2. Get the rooms and objects** (made by Ai2; about 5 GB for 18 rooms). The download needs the `molmo-spaces` package,
which is best kept in its own environment:

```bash
git clone https://github.com/allenai/molmospaces.git ~/molmospaces
conda create -n molmo python=3.11 -y && conda activate molmo && pip install -e ~/molmospaces

export MLSPACES_CACHE_DIR=~/ita_data/cache MLSPACES_ASSETS_DIR=~/ita_data/assets
python scripts/v2_fetch_assets.py --rooms 1-25,201-225,301-325,401-425      # or fewer, for example 1-5,21
conda activate ita2
```

**3. Get the model** (91 MB, from the [release page](https://github.com/Ahmed-Hammoda/instruction-to-action/releases/tag/v2.0.0))

```bash
mkdir -p outputs/v2_full2
curl -L -o outputs/v2_full2/best.pt https://github.com/Ahmed-Hammoda/instruction-to-action/releases/download/v2.0.0/ita-v2.0.0.pt
```

**4. Start the dashboard**, then open <http://localhost:8765>

```bash
export ITA_ASSETS_DIR=~/ita_data/assets MUJOCO_GL=egl
python scripts/v2_app.py
```

On Windows, `run_app_v2.bat` starts it in WSL and opens the page. It expects the folder `~/v2_trial` with `env/`,
`assets/` and `ita_cache/`; other places can be given with `--data` and `--brain-python` (see `scripts/v2_app_open.py`).

<p align="center">
  <img src="docs/figures/v2-dashboard.jpg" alt="The dashboard: rooms on the left, the robot in the middle, the task and the camera pictures on the right" width="100%">
</p>

- Choose a room (★ = the robot never trained there) and type an instruction in your own words.
- The table stays as the robot left it, so you can give one task after the other. "Start over" puts everything back.
- Click on anything in the big picture to see its name.
- [`docs/instructions_v2.csv`](docs/instructions_v2.csv) lists all 449 instructions and whether the robot trained on them.
- What the robot cannot do (two tasks in one sentence, unknown objects) is refused with a reason.

**Test the model without the dashboard**

```bash
python scripts/v2_eval.py --model outputs/v2_full2/best.pt --split val --combos new --tasks 100 --first-seed 10000 --workers 4 --out outputs/test_D.json
```

`--split train` uses known rooms and `val` new ones; `--combos known` or `new` chooses trained or never-trained combinations.
`--lesson twins`, `second`, `lying`, `swap` or `crowded`, `--min-turn 30`, `--relation "next to"` and `--own-end` give the hard groups.

## Train it yourself

```bash
D=~/ita_data
python scripts/v2_generate.py --out $D/demos --demos 10000 --workers 8                      # demonstrations, can be stopped and continued
python scripts/v2_generate.py --out $D/demos --check --replay 20                            # check the files, replay some of them
python scripts/v2_generate.py --out $D/lessons --lessons --first-seed 4000000 --demos 5000 --workers 8
python scripts/v2_objects.py  --demos $D/demos $D/lessons --out $D/objects.jsonl --workers 8 # where every object stood
python scripts/v2_pack.py     --demos $D/demos --out $D/packed
python scripts/v2_pack.py     --demos $D/lessons --out $D/packed_lessons

python scripts/v2_train.py --data $D/packed $D/packed_lessons --repeat 1 2 --objects $D/objects.jsonl --leave-out \
    --head mixture+memory+close+turn+finish+apart --turns 20 --early-turns 3 --steps 40000 --out outputs/my_policy

python scripts/v2_correct.py --model outputs/my_policy/best.pt --out $D/corrections --demos 1200 --workers 8   # learn from own mistakes
```

Pack the corrections too and continue with `--begin outputs/my_policy/best.pt`. The released model was trained in four
rounds of this kind on one shared NVIDIA RTX PRO 6000 (96 GB); each round and its settings are in the experiment log.

**Tests:** `pytest tests/test_v2_policy.py tests/test_v2_app.py tests/test_sim.py` (124 tests, the last file needs the rooms).

## Repository layout

```
ita_sim/                   version 2: house simulation, scripted teacher, lessons, corrections, recording
ita_policy/                version 2: encoders, Transformer policy, heads, data, training, reading of sentences
scripts/v2_*.py            version 2: demonstrations, packing, training, test, dashboard
run_app_v2.bat             version 2: starts the dashboard on Windows
ita/  scripts/00 to 31     version 1: LIBERO policy, pipeline and demo app (run_app.bat)
outputs/                   version 1: final model and test plan
notebooks/  demo/  configs/   version 1
docs/                      figures, instruction table, conventions of version 1 and version 2, version 1 README
tests/                     unit tests of both versions
EXPERIMENTS.md             every experiment: sections 0 to 14 version 1, from section 15 version 2
CHANGELOG.md               what changed between the releases
CONTRIBUTING.md            how to help, good places to start
```

## Versions

| Version | Simulator | Policy | Result |
|---|---|---|---|
| **2.0.0** | own house simulation, 88 rooms | 22.8 M parameters, mixture head | 95.5 % main test, 91.9 % hard groups |
| [1.0.0](docs/VERSION_1.md) | LIBERO, 23 scenes | 7.84 M parameters, regression head | 85.25 % on 40 LIBERO tasks, 89.8 % on LIBERO-90 |

Planned: about 300 kinds of objects and free sentences (2.1), new skills such as pushing, stacking and drawers (2.2), a larger model
and the final test in the 20 unused rooms (3.0).

## Contributing

Questions, ideas and sentences that make the robot fail are welcome as an [issue](https://github.com/Ahmed-Hammoda/instruction-to-action/issues).
[CONTRIBUTING.md](CONTRIBUTING.md) lists good places to start. If the project is useful to you, a star helps other people find it.

To cite it, use "Cite this repository" on the GitHub page ([CITATION.cff](CITATION.cff)).

## Credits

- **Rooms, objects and robot model:** [MolmoSpaces](https://github.com/allenai/molmospaces) by the Allen Institute for AI
  (code Apache 2.0; the rooms and objects used here CC BY 4.0), based on AI2-THOR. They are downloaded by the user and are not part of this repository.
  The pictures in this README show them, with changed light, colours and object sizes.
- **Encoders:** [DINOv2](https://arxiv.org/abs/2304.07193) (Meta) and [SigLIP 2](https://arxiv.org/abs/2502.14786) (Google), used frozen.
- **Simulator:** [MuJoCo](https://mujoco.org).
- **Ideas:** action chunks from [ACT](https://arxiv.org/abs/2304.13705), learning from corrections from [DAgger](https://arxiv.org/abs/1011.0686).
- The references of version 1 are in its [README](docs/VERSION_1.md#references).

Version 1 was built for CS495 Deep Learning at the Mediterranean Institute of Technology (MedTech). Design, implementation
and experiments: Ahmed Hamouda.

## License

The code and the model are released under the [MIT License](LICENSE). The rooms and objects have their own licence, see Credits.
