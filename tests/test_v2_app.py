"""The sentence reader and the instruction table of the version 2 dashboard."""
import csv
from pathlib import Path

import pytest

from ita_policy.held_out import HELD_OUT
from ita_policy.understand import CannotDo, all_instructions, understand


def test_every_instruction_is_understood_as_itself():
    rows = all_instructions()
    assert len(rows) == len({r["instruction"] for r in rows}) == 449
    assert len({(r["object"], r["place"], r["task"]) for r in rows}) == 146
    for r in rows:
        m = understand(r["instruction"])
        assert m.sentence == m.typed == r["instruction"]
        assert m.words == (r["object"], r["place"] or None, "" if r["task"] == "pick up" else r["task"])
        assert m.trained == (r["trained"] == "yes") == (m.words not in HELD_OUT)


def test_the_table_in_docs_is_up_to_date():
    with open(Path(__file__).parents[1] / "docs/instructions_v2.csv", encoding="utf8", newline="") as f:
        table = list(csv.DictReader(f))
    assert list(table[0])[:2] == ["instruction", "trained"] and table == all_instructions()


@pytest.mark.parametrize("text, words", [
    ("Please pick up the red apple!", ("apple", None, "")),
    ("put the aple into the bowl", ("apple", "bowl", "in")),
    ("put the tomato in the plate", ("tomato", "plate", "on")),
    ("bring the salt to the mug", ("salt shaker", "mug", "next to")),
    ("bring the egg to the bowl", ("egg", "bowl", "in")),
    ("on the plate put the cup", ("cup", "plate", "on")),
    ("place the soap near the glass", ("soap bottle", "cup", "next to")),
    ("pick up the apple next to the mug", ("apple", None, "")),
    ("grab the spong and place it on top of the plate", ("sponge", "plate", "on")),
    ("give me the apple", ("apple", None, "")),
    ("Bring me the egg, please", ("egg", None, "")),
    ("i need the salt", ("salt shaker", None, "")),
    ("I'd like the mug", ("mug", None, "")),
    ("can i have the cup?", ("cup", None, "")),
    ("can you pick up the apple?", ("apple", None, "")),
    ("i want you to put the apple on the plate", ("apple", "plate", "on")),
    ("put the mug and the cup together", ("mug", "cup", "next to")),
    ("stack the cup on the plate", ("cup", "plate", "on")),
    ("take the apple out of the bowl", ("apple", None, "")),
    ("remove the egg from the plate", ("egg", None, "")),
    ("pikc up the mgu", ("mug", None, "")),
    ("put the aple in the bol", ("apple", "bowl", "in")),
    ("pick up the cup and then put it on the plate", ("cup", "plate", "on")),
    ("move the apple from the bowl to the plate", ("apple", "plate", "on")),
    ("take the egg off the plate and put it in the bowl", ("egg", "bowl", "in")),
    ("pick up 1 egg", ("egg", None, "")),
])
def test_own_wording(text, words):
    assert understand(text).words == words


@pytest.mark.parametrize("text", [
    "", "fly to the moon", "open the drawer", "pick up the plate", "put the mug in the bowl", "put the apple on the mug",
    "put the banana next to the apple", "put the apple", "apple", "don't pick up the apple", "put the plate on the bowl",
    "put the apple in front of the bowl", "put the egg next to the egg", "put the apple, the egg and the cup in the bowl",
    "put the apple on the table", "why did you take the mug", "is the apple in the bowl?", "where is the egg", "pick up two apples",
    "put all the apples in the bowl", "first pick the egg then the apple", "pick up the egg, then put the apple in the bowl",
    "clear the plate", "stack the mug on the cup", "put the fruit in the bowl", "put the \U0001f34e in the bowl", "pick up the shaker",
    "put the apple down", "but the apple", "pick up 2 eggs", "put the shaker on the plate", "swap the apple and the egg", "help",
    "put the mug between the egg and the apple", "put the apple that is next to the egg in the bowl", "pick up the apple and the egg", "put the bowl on the plate", "close the bowl",
])
def test_refused_with_a_reason(text):
    with pytest.raises(CannotDo) as e:
        understand(text)
    assert len(str(e.value)) > 20


def test_the_reason_fits_the_sentence():
    for text, why in (("why did you take the mug", "question"), ("pick up two apples", "one object at a time"),
                      ("first pick the egg then the apple", "First: pick the egg"), ("pick up the shaker", "salt shaker or the pepper"),
                      ("put the fruit in the bowl", "What should I put in the bowl"), ("clear the plate", "can't “clear” yet")):
        with pytest.raises(CannotDo, match=why):
            understand(text)
    assert "hand it to you" in understand("give me the apple").note and not understand("pick up the apple").note


def test_it_says_what_it_cannot_do():
    with pytest.raises(CannotDo, match="can't “open” yet"):
        understand("open the drawer")


@pytest.mark.parametrize("why, drives, says", [
    ("", True, ""),
    ("the apple is too close to the edge", True, "but I try"),
    ("there is no apple for me on this table", False, "I can't do this here: there is no apple for me on this table. On this table: egg."),
])
def test_an_instruction_never_changes_the_scene(why, drives, says):
    """It works with what is on the table now, or says why it can't."""
    from types import SimpleNamespace as Some

    from scripts.v2_app import Robot
    said, drove = [], []
    robot = Robot.__new__(Robot)
    robot.used = False
    robot.board = Some(say=lambda text, kind: said.append(text), set=lambda **_: None)
    robot.env = Some(scene=Some(placed=[Some(word="egg", z=0.8), Some(word="cup", z=0.0)], centre=lambda p: (0, 0, p.z), spot=Some(height=0.8)))
    robot.why_not = lambda words: why
    robot.drive = lambda *a: drove.append(a)
    robot.build = robot.build_or_stay = lambda *a: pytest.fail("it made another scene")
    robot.do_instruction("pick up the apple")
    assert len(drove) == drives and says in " ".join(said)
