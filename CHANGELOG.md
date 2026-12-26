# Changelog

## Unreleased

- New start of the README with the story of the robot that could not read, and two new animated pictures.
- Automatic tests on GitHub, issue forms, `CONTRIBUTING.md` and `CITATION.cff`.

## 2.0.0 (25 December 2026)

A new start: own simulation, own demonstrations and a new policy. Version 1 stays in the repository and is described in
[docs/VERSION_1.md](docs/VERSION_1.md).

### Added
- **House simulation** (`ita_sim/`) on plain MuJoCo: 88 rooms, 12 kinds of objects, a new scene for every seed.
- **Scripted teacher and demonstration generator** with second tries, lessons for hard cases, checks and exact replays.
- **Learning from own mistakes:** the policy drives, the teacher takes over and the correction is learned.
- **New policy** (`ita_policy/`, 22.8 million parameters): DINOv2-base and SigLIP 2 features, camera geometry, memory of the hand,
  a closer look, a mixture head, and an output that says when the task is finished.
- **Dashboard** (`run_app_v2.bat`, `scripts/v2_app.py`): 88 rooms, free wording, several tasks on the same table, names on click.
- **Test program** (`scripts/v2_eval.py`) with never-trained combinations, new rooms and eight hard groups of tasks.
- 124 tests, a table of all 449 instructions, and the experiment log from section 15 on.

### Results
- Main test 95.5 % (1,540 of 1,612 tasks), hard groups 91.9 % (1,485 of 1,616).
- Never-trained combinations of object and place are solved as often as trained ones (95.5 % each).

### Changed
- The README describes version 2. The version 1 README moved to `docs/VERSION_1.md`.

## 1.0.0 (21 December 2026)

- Language-conditioned Transformer policy on LIBERO, 7.84 million parameters, trained on frozen DINOv2 and CLIP features.
- 85.25 % on 40 LIBERO tasks, 89.8 % on LIBERO-90, 37.2 % on held-out object and place combinations (67.2 % with the camera helper).
- Demo app with auto-correct and camera helper.
