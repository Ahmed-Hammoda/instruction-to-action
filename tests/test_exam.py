"""The final test of version 3 (ita_sim/exam.py, scripts/v3_test.py) asks what it says it asks."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
pytest.importorskip("mujoco")
from ita_sim import assets, cases, exam, tasks  # noqa: E402

try:
    READY = bool(assets.list_rooms("val")) and bool(assets.lib_items("banana"))
except FileNotFoundError:
    READY = False
needs_rooms = pytest.mark.skipif(not READY, reason="the rooms and objects are not downloaded")


@pytest.fixture(scope="module")
def env():
    e = exam.make_env("val")
    yield e
    e.close()


@pytest.fixture(scope="module")
def program():
    spec = importlib.util.spec_from_file_location("v3_test", Path(__file__).parents[1] / "scripts/v3_test.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ask(cell, group, arm="franka", k=0):
    return next(q for q in exam.paper("val", (arm,), (group,)) if q.cell == cell and q.k == k)


def test_the_paper_is_always_the_same_and_the_same_for_every_arm():
    full = exam.paper("test")
    assert full == exam.paper("test") and len({q.id for q in full}) == len(full)
    assert {q.id for q in exam.paper("test", share=0.1)} < {q.id for q in full}
    of = {a: {(q.group, q.cell, q.k, q.seed) for q in full if q.arm == a} for a in exam.ALL_ARMS}
    assert all(of[a] == of["franka"] for a in exam.ALL_ARMS if a != "so101") and of["so101"] < of["franka"]
    assert min(q.seed for q in full) > 10**11                                        # demos have seeds below 10**8
    assert not {q.seed for q in full if q.split == "test"} & {q.seed for q in exam.paper("val")}
    assert {q.group for q in full if q.split == "train"} == {"known_rooms", "hard"}


def test_the_program_knows_the_same_arms_and_parts(program):
    assert program.ARMS == exam.ALL_ARMS and tuple(program.TITLES) == exam.GROUPS + exam.EXTRA and program.EXTRA == exam.EXTRA


def test_new_sentences_are_in_no_demo():
    assert not {x for v in exam.SAY.values() for x in v} & {x for v in ([tasks.PICK_MANY], tasks.PLACE_MANY.values()) for y in v for x in y}
    source = Path(cases.__file__).read_text(encoding="utf8")
    for cell in {**exam.MOVES, **exam.JOBS}:
        for x in exam.SAY_JOB[cell]:
            for name in ("{as}", "{part}"):
                x = x.replace(name, "{a}")
            assert f'"{x.replace("{colour}", "{self.colour}")}"' not in source, x


def test_spelling_mistakes_change_the_sentence():
    for i in range(200):
        rng = np.random.default_rng(i)
        a, b = "put the apple next to the soap bottle", None
        b = exam.misspell(a, rng)
        assert a != b and len(a.split()) == len(b.split()) and sum(x != y for x, y in zip(a.split(), b.split())) <= 2


@needs_rooms
def test_new_is_really_new(env):
    env.cfg.many = True
    for arm in ("ur5e", "so101"):
        env.use(arm)
        for q in exam.paper("val", (arm,), ("new_combos", "new_rooms", "new_objects")):
            words = exam.choose(q, env, np.random.default_rng([q.seed, 0, 1]))
            by = exam.trained().get(words, set())
            if q.group == "new_combos":
                assert not by if q.cell.startswith("never") else by and arm not in by
                assert words[0] in exam._known(arm)[1] and words[1] in exam._known(arm)[2][words[2]]
            elif q.group == "new_objects":
                assert words[0] == q.cell and not any(words[0] in t for t in exam.trained())
            else:
                assert arm in by
            assert env.models(words[0], True) and (not words[1] or env.models(words[1]))


@needs_rooms
def test_four_sentences_for_one_scene(env):
    seen = []
    for k in range(4):
        q = ask("next to", "words", k=k)
        assert exam.begin(env, q)[0] is not None
        seen.append((env.task.command, {p.word: tuple(env.scene.centre(p).round(4)) for p in env.scene.placed}, env.task.target.word))
    assert len({s[0] for s in seen}) == 4 and all(s[1] == seen[0][1] for s in seen)
    assert seen[0][2] == seen[1][2] == seen[2][2] != seen[3][2]


@needs_rooms
@pytest.mark.parametrize("cell", ["open the machine", "test a part", "close the valve", "unload the machine"])
def test_the_form_that_is_asked_for_is_built_and_counted(env, program, cell):
    group = "moves" if cell in exam.MOVES else "jobs"
    q = ask(cell, group)
    obs, tries = exam.begin(env, q)
    assert obs is not None and env.task.form == exam.__dict__[group.upper()][cell][1] and env.scene.room % 100 in range(21, 26)
    if env.task.name != "valve":
        assert env.task.mode == env.task.form
    done, of, wrong = exam.progress(env)
    assert done < of and not wrong
    old = env.task.command
    assert exam.begin(env, ask(cell, "job_words"))[0] is not None and env.task.command != old        # the same scene in other words
    program._envs["val"] = env
    row = program.teach(q.row())
    assert row["success"] and row["done"] == row["of"], row


@needs_rooms
def test_nothing_done_is_not_solved(env, program):
    q = ask("make a kit", "jobs")
    obs, tries = exam.begin(env, q)
    watch = program.Watch(env, q, tries)
    stay = np.array([0, 0, 0, 0, 0, 0, -1.0])
    for _ in range(5):
        watch.before(stay)
        _, _, info = env.step(stay)
    row = watch.result(info["success"])
    assert not row["success"] and row["done"] == 0 and row["of"] >= 1 and json.dumps(row)


def test_report_counts_right(program, tmp_path):
    rows = [dict(id=f"{a}{i}", group="new_rooms", cell="pick", arm=a, split="val", k=i, variant="", success=i < 3, job="", relation="pick", site="kitchen", house=True, shelf="old", object="apple",
                 place="", right=True, lifted=i < 4, there=None, wrong=False, hits=0, tipped=0, said_done=False, in_tests=True, command="lift the apple") for a in ("franka", "so101") for i in range(5)]
    (tmp_path / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in [*rows, dict(rows[0], id="x", none=True)]) + '\n{"half')
    text = program.report([tmp_path])
    assert "6/10 = 60.0 %" in text and "10 questions answered, 1 without a possible scene" in text and "lifted, not held 2" in text and "not lifted 2" in text
    assert "It solved 6 of the 10 questions" in program.report([tmp_path], tmp_path)
    assert "The same 10 questions" in program.report([tmp_path, tmp_path])


def test_the_skills_are_not_part_of_the_test():
    assert not {q.group for q in exam.paper("test")} & set(exam.EXTRA)
    more = exam.paper("val", groups=exam.EXTRA)
    assert {q.group for q in more} == set(exam.EXTRA) and ("stand" in {q.cell for q in more if q.arm == "franka"}) and not any(q.cell == "stand" and q.arm == "so101" for q in more)


@needs_rooms
@pytest.mark.parametrize("cell", ["insert", "peg"])
def test_kept_objects_are_in_no_demo_of_the_skill(env, cell):
    from ita_sim import skills
    for group, kept in (("kept", True), ("skills", False)):
        for k in range(3):
            obs, _ = exam.begin(env, ask(cell, group, k=k))
            assert obs is not None and (env.task.target.word in skills.KEPT[cell]) == kept
            assert int(env.task.dest.item.name.rsplit("_", 1)[1]) % 2 == 1        # demos have even numbers
