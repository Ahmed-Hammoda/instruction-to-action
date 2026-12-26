# Contributing

Questions, bug reports and small fixes are all welcome. You do not need a robot.

## Good places to start

| Idea | Where | Needs a graphics card |
|---|---|---|
| More ways to say the same task: "spud" is not understood yet, and "coffee cup" becomes the cup, not the mug | `ita_policy/understand.py`, `tests/test_v2_app.py` | no |
| Report how the installation went on your Linux or WSL computer | an issue | yes |
| A Dockerfile that starts the dashboard | new file | yes |
| Find a sentence and a room where the robot fails | an issue with the room number and the sentence | yes |

For something bigger, such as a new skill or a new object, please open an issue first so we can agree on the way.

## Before you open a pull request

```bash
pip install -r requirements-v2.txt einops pyyaml      # after torch and torchvision
pip install -e . --no-deps
python -m pytest -q
```

- Tests that need the downloaded rooms are skipped when the rooms are missing.
- If you change how the robot behaves, say how you measured it: command, seeds, and solved tasks out of how many.
- Do not test on the rooms 26 to 30 of each kind. They are kept for a final test.
