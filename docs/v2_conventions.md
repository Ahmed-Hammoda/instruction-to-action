# Version 2: data and simulator conventions

For version 1 (LIBERO) see [data_conventions.md](data_conventions.md).

## Rooms, objects and seeds

Rooms have AI2-THOR numbers: 1 to 30 kitchens, 201 to 230 living rooms, 301 to 330 bedrooms, 401 to 430 bathrooms. In each group:

| Numbers | Name | Use |
|---|---|---|
| 1 to 20 | `train` | training and tests in known rooms; 72 of 80 can be used |
| 21 to 25 | `val` | tests in new rooms, with new object models where there are any; 16 of 20 can be used |
| 26 to 30 | `test` | kept for a final test |

The other rooms have no free surface that is large enough (`NO_PLACE` and `TOO_SMALL` in `ita_sim/assets.py`).

A seed fixes the whole scene: room, robot position, objects, light, colours, camera and instruction. Tests use seeds below 100,000,
demonstrations use seeds from 100,000 on. The 30 combinations in `ita_policy/held_out.json` are never trained.

## What the policy gets

| Input | Shape | Meaning |
|---|---|---|
| room camera, hand camera | 240 × 320 × 3 | pictures before the action |
| camera positions | | position, rotation and lens of both cameras, in the robot base frame |
| hand | 3 + 3 × 3 + 1 | position (metres), rotation, how closed the fingers are (0 open, 1 closed) |
| path | up to 64 steps | where the hand was before; the policy uses 4, 8, 16, 24, 32 and 48 steps ago |
| instruction | text | for example "put the egg next to the cup" |

Object positions and joint angles are saved in the demonstrations, but the policy does not get them.

## Actions

```
action = [ dx, dy, dz | rx, ry, rz | grip ]        every number from -1 to 1, one action every 66 ms
```

Movement and rotation are changes of the hand in the robot base frame. A grip above 0 closes the fingers, otherwise they open.

## When a task is solved

| Task | Rule |
|---|---|
| pick up | the object is more than 8 cm higher than at the start and the hand holds it |
| on, in | the object lies still on the plate or in the bowl, let go by the hand |
| next to | the gap to the other object is at most 10 cm, both stand on the table, and the wanted object was the one that moved |

The goal must stay true for 5 steps. After 300 steps (20 seconds) a task counts as failed. The exact rules are in `Task.done` in
`ita_sim/tasks.py`.

## A demonstration on disk

One folder per seed: `scene.mp4` and `wrist.mp4` (320 × 240, 15 pictures per second) and `data.npz` with one row per action:

| Key | Meaning |
|---|---|
| `q`, `hand_pos`, `hand_rot`, `grip` | arm and hand before the action |
| `action` | the right action, this is what the policy learns |
| `executed` | the action that was done; differs from `action` during a push off the path |
| `learn` | 0 for steps that must not be learned, for example a miss on purpose |
| `target_pos`, `dest_pos`, `all_pos` | true object positions in the robot base frame |
| `scene_cam_*`, `wrist_cam_*` | camera positions and lenses |
| `meta` | seed, room, words, instruction, lesson and more, as JSON |

`scripts/v2_generate.py --check --replay 20` reads every file and plays some of them again; a replay must end in the same place.
