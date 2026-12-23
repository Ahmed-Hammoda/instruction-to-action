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
])
def test_own_wording(text, words):
    assert understand(text).words == words


@pytest.mark.parametrize("text", [
    "", "fly to the moon", "open the drawer", "pick up the plate", "put the mug in the bowl", "put the apple on the mug",
    "put the banana next to the apple", "put the apple", "apple", "don't pick up the apple", "put the plate on the bowl",
    "put the apple in front of the bowl", "put the egg next to the egg", "put the apple, the egg and the cup in the bowl",
    "put the apple on the table", "pick up the apple and the egg", "put the bowl on the plate", "close the bowl",
])
def test_refused_with_a_reason(text):
    with pytest.raises(CannotDo) as e:
        understand(text)
    assert len(str(e.value)) > 20


def test_it_says_what_it_cannot_do():
    with pytest.raises(CannotDo, match="can't “open” yet"):
        understand("open the drawer")
