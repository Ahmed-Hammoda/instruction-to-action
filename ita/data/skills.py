"""Skills (Phase 6): split a pick-and-place sentence into "pick up X" | "place it <where>" (Steps 29-31).

    parse("put the bowl on the stove")  -> [("the bowl", "on the stove")]
    plan("put the bowl on the stove")   -> ["pick up the bowl", "place it on the stove"]
    plan("open the top drawer")         -> None   (not pick-and-place: run the whole sentence)

The same rule labels the training pieces (scripts/20_skill_segments.py) and splits a new command at test time
(ita/eval/rollout.py: the robot switches from the pick sentence to the place sentence once the object is grasped
and lifted LIFT_M higher, the same rule that cut the demos).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

PREP = r"(on top of|on|in|into|under|to the left of|to the right of|to the front of|to the back of)"
SKIP_WORDS = ("open ", "close ", "turn ", "push ", " and close it", " on it", " in it", "them ")
LIFT_M = 0.03          # grasp + this much higher = the object is picked (cut rule and test-time switch rule)


def parse(sentence: str) -> list[tuple[str, str]] | None:
    """Sentence -> [(object phrase, place phrase), ...] in grasp order, or None if it is not plain pick-and-place."""
    s = " ".join(sentence.lower().split())
    if s.startswith(("open", "close", "turn", "push")) or any(w in s for w in SKIP_WORDS[4:]):
        return None
    m = re.fullmatch(r"put both (the .+?) and (the .+?) " + PREP + r" (the .+)", s)
    if m:
        return [(m[1], f"{m[3]} {m[4]}"), (m[2], f"{m[3]} {m[4]}")]
    m = re.fullmatch(r"put (the .+?) " + PREP + r" (the .+?) and put (the .+?) " + PREP + r" (the .+)", s)
    if m:
        return [(m[1], f"{m[2]} {m[3]}"), (m[4], f"{m[5]} {m[6]}")]
    if " and " in s.replace("yellow and white", "yellow&white").replace("between the plate and the", "between&"):
        m = re.fullmatch(r"pick up (the .+?) and (?:place|put) it (.+)", s)
        return [(m[1], m[2])] if m else None
    m = re.fullmatch(r"(?:put|stack) (the .+?) " + PREP + r" (the .+)", s)
    if m:
        return [(m[1], f"{m[2]} {m[3]}")]
    m = re.fullmatch(r"pick up (the .+?) and (?:place|put) it (.+)", s)
    return [(m[1], m[2])] if m else None


def pick_text(obj: str) -> str:
    return f"pick up {obj}"


def place_text(where: str) -> str:
    return f"place it {where}"


def plan(sentence: str) -> list[str] | None:
    """The skill sentences of a command, in order, or None (not pick-and-place)."""
    pairs = parse(sentence)
    return None if not pairs else [t for o, w in pairs for t in (pick_text(o), place_text(w))]


def load_segments(cache_dir: str | Path) -> list[dict]:
    """The skill pieces of scripts/20_skill_segments.py: {episode, task, kind, text, start, end[, object]}."""
    path = Path(os.path.expanduser(str(cache_dir))) / "skills.json"
    return json.loads(path.read_text())["segments"]
