"""The test of version 3 (ita_sim/exam.py): the same exam for all six arms, and a report.

    python scripts/v3_test.py --plan                                                     how many questions of what
    python scripts/v3_test.py --teacher --out ~/exam/teacher --share 0.1                  can the scripted teacher do them?
    python scripts/v3_test.py --model best.pt --out ~/exam/small --share 0.12             small test, to choose a model
    python scripts/v3_test.py --model best.pt --out ~/exam/final --split test             the final test, only once
    python scripts/v3_test.py --report ~/exam/final                                       tables; several folders are compared

Every answer is written at once. After a stop the same line goes on where it was. One try per question and no helper: the
model gets the pictures, the state of the hand and the sentence as it is, with its spelling mistakes.
"""
import argparse
import collections
import json
import math
import multiprocessing as mp
import multiprocessing.connection
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ARMS = ("franka", "ur5e", "crx5", "iiwa", "xarm7", "so101")               # as in ita_sim.arms; the policy may run in a Python without MuJoCo


class Watch:
    """Follows one run and says afterwards how far it got. Only looks; the policy never gets anything from here."""

    def __init__(self, env, q, tries):
        from ita_sim import exam
        self.env, self.q, self.exam, self.tries = env, q, exam, tries
        s, t = env.scene, env.task
        self.job = t.skill == "case"
        self.z0 = [s.centre(p)[2] for p in s.placed]
        self.closed_at, self.up, self.tipped, self.t0 = None, [], 0.0, time.time()
        self.turn = None if self.job else exam.turn_needed(env)[0]

    def before(self, action):
        """Before every step."""
        s = self.env.scene
        if action[6] > 0 and self.closed_at is None:
            hand = (s.spot.base + s.R_base @ self.env.arm.state().pos)[:2]
            self.closed_at = int(np.argmin([max(0, np.linalg.norm(s.centre(p)[:2] - hand) - p.radius) + 1e-3 * np.linalg.norm(s.centre(p)[:2] - hand) for p in s.placed]))
        self._look()

    def _look(self):
        s, k = self.env.scene, self.env.kin
        self.tipped = max(self.tipped, float(np.degrees(np.arccos(np.clip(-self.env.arm.state().rot[2, k.out_axis] * k.out_sign, -1, 1)))))
        self.up += [i for i, p in enumerate(s.placed) if i not in self.up and s.centre(p)[2] > self.z0[i] + 0.04]

    def result(self, success, said_done=False) -> dict:
        from ita_sim.tasks import NEXT_TO
        self._look()
        env, q, ok = self.env, self.q, bool(success)
        s, t = env.scene, env.task
        row = dict(q.row(), success=ok, room=s.room, site=self.exam.site(s.room), house=s.room < 500, base=env.base, command=t.command, steps=env.steps, hits=len(env.hits),
                   tipped=round(self.tipped), tries=self.tries, objects=len(s.placed), said_done=said_done, sec=round(time.time() - self.t0, 1),
                   first_up=s.placed[self.up[0]].word if self.up else "", closed_at="" if self.closed_at is None else s.placed[self.closed_at].word)
        if self.job:
            done, of, wrong = self.exam.progress(env)
            return dict(row, job=t.name, form=t.form, done=of if ok else done, of=of, wrong=bool(wrong))
        a, b, there = t.target, t.dest, None
        if b:
            there = ok or bool(0 in self.up and np.linalg.norm(s.centre(a)[:2] - s.centre(b)[:2]) < a.radius + b.radius + NEXT_TO)
        return dict(row, job="", object=a.word, place=b.word if b else "", relation=t.relation or "pick", shelf=self.exam.shelf_of(a.word), model=a.item.name, in_tests=self.exam._has_test_model(a.word), turn=self.turn,
                    right=ok or self.closed_at == 0 or bool(self.up and self.up[0] == 0), lifted=ok or 0 in self.up, there=there,
                    wrong=any(i > 0 for i in self.up))


_envs = {}


def env_for(q):
    """One simulator per split and process; only one of them keeps its pictures open."""
    from ita_sim import exam
    for split, env in _envs.items():
        if split != q.split:
            env.close()
    if q.split not in _envs:
        _envs[q.split] = exam.make_env(q.split)
    return _envs[q.split]


def simulator(pipe, film):
    """One simulator in its own process. Gets a question or a list of actions, answers with what the robot sees."""
    from ita_sim import exam
    from ita_sim.scene import WRIST_CAM
    env = watch = None
    while (job := pipe.recv()) is not None:
        kind, x = job
        done = False
        if kind == "ask":
            q = exam.Question(**x)
            env, frames = env_for(q), []
            env.cfg.images = True
            obs, tries = exam.begin(env, q)
            if obs is None:
                pipe.send(("answer", dict(q.row(), none=True)))
                continue
            watch = Watch(env, q, tries)
        elif kind == "act":
            for k, a in enumerate(x):
                env.cfg.images = bool(film) or k == len(x) - 1           # the policy only sees the last one; drawing takes most of the time
                watch.before(a)
                obs, done, info = env.step(a)
                if film:
                    frames.append(np.concatenate([obs["scene"], obs["wrist"]], 1))
                if done:
                    break
        if kind == "end" or done:
            own = q.group == "own_end"
            row = watch.result(env.held > 0 if own else info["success"], kind == "end")
            if film:
                import imageio
                name = f"{'ok' if row['success'] else 'fail'}_{q.id.replace('/', '_')}_{env.task.command}".replace(" ", "_")[:150]
                imageio.mimsave(Path(film) / f"{name}.mp4", frames, fps=15, macro_block_size=16)
            pipe.send(("answer", row))
            continue
        pipe.send(("look", obs, dict(scene=env.camera_info(), wrist=env.camera_info(WRIST_CAM))))


def teach(x):
    """One question; a crash gives no answer, so the next start of the test asks it again."""
    try:
        return _teach(x)
    except Exception as e:  # noqa: BLE001                              for example no room on the graphics card
        print(f"{x['id']}: {type(e).__name__}: {e}", flush=True)
        _envs.clear()


def _teach(x):
    """The scripted teacher does a question. It knows the exact positions, so this says if the question is fair."""
    from ita_sim import exam
    from ita_sim.expert import Expert
    q = exam.Question(**x)
    env = env_for(q)
    env.cfg.images = False
    row = dict(q.row(), none=True)
    for way in range(4):
        obs, tries = exam.begin(env, q)
        if obs is None:
            return row
        env.cfg.hold_steps = 5
        t, watch = env.task, Watch(env, q, tries)
        expert = Expert(env, 1.0, rng=np.random.default_rng([q.seed, 2, way]), way=way)
        try:
            r = expert.run(lambda obs, action, executed: watch.before(executed), None, *([t.teach(expert)] if t.skill == "case" else []))
        except Exception as e:  # noqa: BLE001                          one bad scene must not end the test
            r = dict(success=False, why=f"error {type(e).__name__}: {e}"[:200])
        row = dict(watch.result(r["success"]), way=way, why=r.get("why", ""))
        if row["success"]:
            break
    return row


def questions(split, arms, groups, share) -> list[dict]:
    from ita_sim import exam
    return [q.row() for q in exam.paper(split, tuple(arms), tuple(groups), share)]


# ---------------------------------------------------------------- running
def memory_free() -> float:
    """GB that are still free."""
    f = Path("/proc/meminfo")
    return next(int(x.split()[1]) for x in f.read_text().splitlines() if x.startswith("MemAvailable")) / 2**20 if f.exists() else math.inf


class Simulators:
    """Keeps the simulator processes alive. They are replaced after some questions, because every new room stays in their memory."""

    def __init__(self, python, film, fresh):
        self.python, self.film, self.fresh, self.of = python, film, fresh, {}

    def start(self):
        ours, theirs = mp.Pipe()
        proc = subprocess.Popen([os.path.expanduser(self.python or sys.executable), __file__, "--simulator", str(theirs.fileno()), self.film], pass_fds=[theirs.fileno()])
        theirs.close()
        self.of[ours] = [proc, 0]
        return ours

    def stop(self, pipe):
        proc, _ = self.of.pop(pipe)
        try:
            pipe.send(None)
            proc.wait(20)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
        pipe.close()

    def ask(self, pipe, q):
        """The next question, in a fresh process when this one is old. Returns the pipe that has it."""
        if self.of[pipe][1] >= self.fresh:
            self.stop(pipe)
            pipe = self.start()
        self.of[pipe][1] += 1
        pipe.send(("ask", q))
        return pipe


def run_policy(a, todo, write):
    import torch
    from ita_policy import Policy
    from ita_policy.agent import Agent, part_to_do
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    agent = Agent(Policy.from_file(a.model, dev), dev)
    sims, asked, died = Simulators(a.sim_python, a.film, a.fresh), {}, collections.Counter()
    sure = collections.Counter()

    def give(pipe):
        low = memory_free() < a.keep_ram
        if low and todo:
            print(f"less than {a.keep_ram} GB memory free, one simulator less", flush=True)
        if not todo or (low and len(asked) > 0):
            sims.stop(pipe)
            return
        q = todo.pop()
        asked[sims.ask(pipe, q)] = q
    for _ in range(min(a.workers, len(todo))):
        give(sims.start())
    while asked:
        looks = []
        for pipe in mp.connection.wait(list(asked)):                       # only those that are ready; building a scene stops nobody else
            try:
                kind, *x = pipe.recv()
            except (EOFError, ConnectionResetError):                      # it died: the same question again, twice at most
                q = asked.pop(pipe)
                sims.stop(pipe)
                died[q["id"]] += 1
                print(f"a simulator died at {q['id']}", flush=True)
                if died[q["id"]] < 3:
                    todo.append(q)
                else:
                    write(dict(q, none=True, why="simulator died"))
                give(sims.start())
                continue
            if kind == "answer":
                asked.pop(pipe)
                sure[pipe] = 0
                write(x[0])
                give(pipe)
            else:
                looks.append((pipe, *x))
        if looks:
            actions, _, over = agent.act([o for _, o, _ in looks], [c for *_, c in looks], over=True)
            for (pipe, *_), act, end in zip(looks, actions, [0] * len(looks) if over is None else over):
                sure[pipe] = sure[pipe] + 1 if asked[pipe]["group"] == "own_end" and end > 0.5 else 0
                pipe.send(("end", []) if sure[pipe] >= 2 else ("act", part_to_do(act, a.look_after)))


def run_teacher(a, todo, write):
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=a.fresh) as pool:
        for row in pool.imap_unordered(teach, todo):
            if row:
                write(row)


# ---------------------------------------------------------------- the report
def read(folder) -> list[dict]:
    rows = {}
    for line in (Path(folder).expanduser() / "answers.jsonl").read_text(encoding="utf8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:                                       # half a line after a power cut
            continue
        rows[r["id"]] = r
    return list(rows.values())


def sure_range(k, n, z=1.96):
    """Wilson interval: the true share lies in it with 95 % certainty, when all tasks are independent."""
    q = k / n
    mid, half = (q + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(q * (1 - q) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return mid - half, mid + half


def share(rows, key="success") -> str:
    rows = [r for r in rows if r.get(key) is not None]
    k = sum(bool(r[key]) for r in rows)
    return f"{100 * k / len(rows):.0f} % ({k}/{len(rows)})" if rows else "-"


def with_range(rows) -> str:
    if not rows:
        return "-"
    k, n = sum(r["success"] for r in rows), len(rows)
    lo, hi = sure_range(k, n)
    return f"{k}/{n} = {100 * k / n:.1f} % ({100 * lo:.1f} to {100 * hi:.1f})"


TITLES = dict(new_rooms="Basics, new rooms", known_rooms="Basics, training rooms", new_combos="New combinations", new_objects="New objects", moves="Open, close, press",
              jobs="Whole jobs", job_words="Jobs in new words", words="One scene, four sentences", hard="Hard scenes", own_end="Says itself when done",
              skills="General skills", kept="Skills with objects never used so")
EXTRA = ("skills", "kept")                                                # not in the test, only with --groups


def table(first, heads, lines) -> list[str]:
    return ["| " + " | ".join([first, *heads]) + " |", "|" + "---|" * (len(heads) + 1)] + ["| " + " | ".join(map(str, x)) + " |" for x in lines] + [""]


def by(rows, first, key, arms, order=None) -> list[str]:
    """One line per value of key, one column per arm."""
    values = [v for v in (order or sorted({r[key] for r in rows}, key=str)) if any(r[key] == v for r in rows)]
    lines = [[v, *(share([r for r in rows if r["arm"] == a and r[key] == v]) for a in arms), share([r for r in rows if r[key] == v])] for v in values]
    return table(first, [*arms, "all"], lines)


def report(folders, teacher="") -> str:
    """teacher: folder with its answers to the same questions; then there is also a score for what it could do."""
    from collections import defaultdict
    sets = [(Path(f).name, [r for r in read(f)]) for f in folders]
    if len(sets) > 1:                                                     # only questions that all of them answered
        good = [{r["id"] for r in rows if not r.get("none")} for _, rows in sets]
        both = set.intersection(*good)
        sets = [(n, [r for r in rows if r["id"] in both]) for n, rows in sets]
        lines = [[TITLES[g], *(share([r for r in rows if r["group"] == g]) for _, rows in sets)] for g in TITLES if any(r["group"] == g for r in sets[0][1])]
        arms = list(dict.fromkeys(r["arm"] for r in sets[0][1]))
        lines += [[a, *(share([r for r in rows if r["arm"] == a]) for _, rows in sets)] for a in arms]
        lines += [["**Everything**", *(with_range(rows) for _, rows in sets)]]
        return "\n".join([f"# The same {len(both)} questions", "", *table("", [n for n, _ in sets], lines)])
    name, everything = sets[0]
    rows, none = [r for r in everything if not r.get("none")], [r for r in everything if r.get("none")]
    if not rows:
        return "no answers yet"
    arms = [x for x in ARMS if any(r["arm"] == x for r in rows)]
    group = defaultdict(list)
    for r in rows:
        group[r["group"]].append(r)
    single = [r for r in rows if not r["job"]]
    out = [f"# Test {name}", "", f"{len(rows)} questions answered, {len(none)} without a possible scene. One try, no helper. In brackets: 95 % range.", "", "## Every arm", ""]
    out += table("Arm", ["Solved"], [[a, with_range([r for r in rows if r["arm"] == a])] for a in arms] + [["**all**", with_range(rows)]])
    if teacher:
        can = {r["id"] for r in read(teacher) if r.get("success")}
        asked = {r["id"] for r in read(teacher)}
        fair = [r for r in rows if r["id"] in can]
        out += [f"The teacher knows the exact positions. It solved {len([r for r in rows if r['id'] in can])} of the {len([r for r in rows if r['id'] in asked])} questions here that it also tried. Only on those:", "",
                *table("Arm", ["Solved, of what the teacher could do"], [[a, with_range([r for r in fair if r["arm"] == a])] for a in arms] + [["**all**", with_range(fair)]])]
    out += ["## Every part", "", *table("Part", [*arms, "all"], [[TITLES[g], *(share([r for r in group[g] if r["arm"] == a]) for a in arms), with_range(group[g])] for g in TITLES if group[g]])]
    new = [r for g in ("new_objects", "new_combos") for r in group[g] if g == "new_objects" or r["cell"].startswith("never")]
    old = [r for g in ("new_rooms", "known_rooms", "moves", "jobs") for r in group[g]]
    out += ["## The two targets", "", *table("", ["Result", "Target"], [["Trained tasks, moves and jobs", with_range(old), "85 %"], ["Never trained: hidden objects and new combinations", with_range(new), "70 %"]])]
    seen = group["known_rooms"]
    if group["new_rooms"] and seen:
        out += ["Fair comparison of the rooms, only kinds of objects that are in both: new rooms " + with_range(group["new_rooms"]) + ", training rooms " +
                with_range([r for r in seen if r["in_tests"]]) + ".", ""]
    if group["new_rooms"]:
        out += ["## Basics in new rooms", "", *by(group["new_rooms"], "Task", "relation", arms, ("pick", "in", "on", "next to")), *by(group["new_rooms"], "Room", "site", arms)]
    if group["new_combos"]:
        out += ["## New combinations", "", *by(group["new_combos"], "Trained", "cell", arms)]
    if group["new_objects"]:
        g = group["new_objects"]
        out += ["## New objects", "", *by(g, "Object", "cell", arms), *by([dict(r, where="houses" if r["house"] else "workplaces") for r in g], "Where", "where", arms), "Step by step:", ""]
        out += table("Arm", ["Right object", "Lifted", "Right place", "Finished"], [[a, *(share([r for r in g if a in (r["arm"], "") or a == "all"], k) for k in ("right", "lifted", "there", "success"))] for a in [*arms, "all"]])
    for g in ("moves", "jobs", *EXTRA):
        if group[g]:
            out += [f"## {TITLES[g]}", "", *by(group[g], "Task", "cell", arms, list(dict.fromkeys(r["cell"] for r in group[g])))]
    if group["jobs"]:
        cells = list(dict.fromkeys(r["cell"] for r in group["jobs"]))
        pick = lambda c: [r for r in group["jobs"] if r["cell"] == c]  # noqa: E731
        out += ["How much of the job was done, also when it was not finished:", "",
                *table("Job", ["Finished", "Steps of the job done", "Did something wrong"], [[c, share(pick(c)), f"{sum(r['done'] for r in pick(c))}/{sum(r['of'] for r in pick(c))}", share(pick(c), "wrong")] for c in cells])]
    if group["job_words"]:
        first = {(r["cell"], r["k"], r["arm"]): r for g in ("moves", "jobs") for r in group[g]}
        pairs = [(first[k], r) for r in group["job_words"] if (k := (r["cell"], r["k"], r["arm"])) in first]
        out += ["## Jobs in new words", "", f"The same {len(pairs)} scenes: normal sentence {share([x for x, _ in pairs])}, new words {share([y for _, y in pairs])}.", ""]
    if group["words"]:
        g = group["words"]
        out += ["## One scene, four sentences", "", *by(g, "Sentence", "variant", arms, ("normal", "new wording", "spelling", "other object"))]
        turned = [r for r in g if r["variant"] == "new wording" and "," in r["command"]]
        out += [f"New wording with the place named first (\"in the bowl, put the apple\"): {share(turned)}. Lifted a wrong object when another one was asked: {share([r for r in g if r['variant'] == 'other object'], 'wrong')}.", ""]
    if group["hard"]:
        out += ["## Hard scenes", "", *by(group["hard"], "Scene", "cell", arms)]
    if group["own_end"]:
        g = group["own_end"]
        out += ["## Says itself when done", "", f"Finished and said so: {share([dict(r, both=r['success'] and r['said_done']) for r in g], 'both')}. Said done: {share(g, 'said_done')}. Right when it said done: {share([r for r in g if r['said_done']])}.", ""]
    if single:
        bad = [r for r in single if not r["success"]]
        why = collections.Counter("wrong object" if not r["right"] else "not lifted" if not r["lifted"] else "lifted, not put right" if r["place"] else "lifted, not held" for r in bad)
        out += ["## Single tasks: how far they got", "", *table("Arm", ["Right object", "Lifted", "Right place", "Finished"], [[a, *(share([r for r in single if a in (r["arm"], "all") or a == "all"], k) for k in ("right", "lifted", "there", "success"))] for a in [*arms, "all"]]),
                f"{len(bad)} failures: " + ", ".join(f"{k} {n}" for k, n in why.most_common()) + ".", "", *by(single, "Objects", "shelf", arms, ("old", "new", "work", "library", "hidden"))]
        sizes = ("below 30 degrees", "30 degrees or more")
        turned = [dict(r, size=sizes[r["turn"] >= 30]) for r in single if r.get("turn") is not None]
        out += ["How far the hand must turn to hold the object:", "", *by(turned, "Turn", "size", arms, sizes)] if turned else []
        kinds = {w: [r for r in single if r["object"] == w] for w in {r["object"] for r in single}}
        worst = sorted((w for w in kinds if len(kinds[w]) >= 10), key=lambda w: np.mean([r["success"] for r in kinds[w]]))[:15]
        if worst:
            out += ["Weakest objects (at least 10 tasks):", "", *table("Object", ["Solved", "Lifted"], [[w, share(kinds[w]), share(kinds[w], "lifted")] for w in worst])]
    out += ["## Other", "", f"Touched something it must not: {share([dict(r, hit=r['hits'] > 0) for r in rows], 'hit')}. Hand tipped more than 40 degrees: {share([dict(r, tip=r['tipped'] > 40) for r in rows], 'tip')}.", ""]
    if none:
        out += ["No possible scene: " + ", ".join(f"{k} {n}" for k, n in collections.Counter(f"{r['group']}/{r['cell']} {r['arm']}" for r in none).most_common(20)), ""]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="")
    p.add_argument("--teacher", action="store_true", help="the scripted teacher instead of a model, to see if the questions are possible")
    p.add_argument("--plan", action="store_true", help="only show how many questions there are")
    p.add_argument("--report", nargs="+", default=[], help="folders with answers")
    p.add_argument("--possible", default="", help="with --report: folder with the answers of the teacher")
    p.add_argument("--out", default="")
    p.add_argument("--split", default="val", choices=("val", "test"), help="test: rooms for the final test, once and never to choose something")
    p.add_argument("--share", type=float, default=1.0, help="only this part of every cell; a larger share later adds to the answers")
    p.add_argument("--arms", default="", help="only these, with commas")
    p.add_argument("--groups", default="", help="only these, with commas")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--fresh", type=int, default=60, help="a simulator is replaced after so many questions")
    p.add_argument("--keep-ram", type=float, default=8, help="fewer simulators when less than so many GB are free")
    p.add_argument("--look-after", type=int, default=8, help="the policy looks again after so many of its 16 actions")
    p.add_argument("--film", default="", help="folder for a video of every question; only for small shares")
    p.add_argument("--sim-python", default="", help="another Python for the simulators, when MuJoCo and the policy need different ones")
    a = p.parse_args()
    if a.report:
        text = report(a.report, a.possible)
        print(text)
        if len(a.report) == 1:
            (Path(a.report[0]).expanduser() / "report.md").write_text(text + "\n", encoding="utf8")
        return
    arms, groups = tuple(filter(None, a.arms.split(","))) or ARMS, tuple(filter(None, a.groups.split(","))) or tuple(g for g in TITLES if g not in EXTRA)
    if not set(arms) <= set(ARMS) or not set(groups) <= set(TITLES):
        p.error("unknown arm or group")
    what = [a.split, arms, groups, a.share]
    todo = questions(*what) if not a.sim_python else json.loads(subprocess.check_output([os.path.expanduser(a.sim_python), __file__, "--questions", json.dumps(what)]))
    if a.plan:
        c = collections.Counter((q["group"], q["arm"]) for q in todo)
        print("\n".join(table("Part", [*arms, "all"], [[TITLES[g], *(c[g, x] for x in arms), sum(c[g, x] for x in arms)] for g in groups] + [["**all**", *(sum(c[g, x] for g in groups) for x in arms), len(todo)]])))
        return
    if not a.out or bool(a.model) == a.teacher:
        p.error("give --out and either --model or --teacher")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    who, f = dict(model="teacher" if a.teacher else str(Path(a.model).resolve()), split=a.split, **({} if a.look_after == 8 else dict(look_after=a.look_after))), out / "settings.json"
    if f.exists() and json.loads(f.read_text()) != who:
        sys.exit(f"{out} holds the answers of {json.loads(f.read_text())}")
    f.write_text(json.dumps(who))
    if a.film:
        Path(a.film).mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read(out)} if (out / "answers.jsonl").exists() else set()
    todo = [q for q in todo if q["id"] not in done]
    random.Random(0).shuffle(todo)                                         # so that a part of the answers already says something about all
    print(f"{len(done)} answers present, {len(todo)} questions to go", flush=True)
    n, good, t0, total = 0, 0, time.time(), len(todo)
    with open(out / "answers.jsonl", "a", encoding="utf8") as file:
        if done:
            file.write("\n")

        def write(row):
            nonlocal n, good
            file.write(json.dumps(row, default=lambda x: x.item()) + "\n")            # item: numbers of numpy
            file.flush()
            n, good = n + 1, good + bool(row.get("success"))
            if n % 20 == 0 or n == total:
                left = (total - n) / n * (time.time() - t0) / 3600
                print(f"{time.strftime('%H:%M')} {n}/{total}, solved {good / n:.1%}, {n / (time.time() - t0) * 3600:.0f} per hour, {left:.1f} h left", flush=True)
        (run_teacher if a.teacher else run_policy)(a, todo, write)
    print("ALL DONE" if n >= total else f"stopped early, {total - n} questions left", flush=True)
    report_text = report([out])
    (out / "report.md").write_text(report_text + "\n", encoding="utf8")
    print(report_text.split("## Every part")[0])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--simulator"]:                                   # started by Simulators.start
        simulator(mp.connection.Connection(int(sys.argv[2])), sys.argv[3])
    elif sys.argv[1:2] == ["--questions"]:                                 # asked by main() with --sim-python
        print(json.dumps(questions(*json.loads(sys.argv[2]))))
    else:
        main()
