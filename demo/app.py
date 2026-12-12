"""Gradio demo (Step 16): pick a task or type any instruction, the trained policy runs it in the LIBERO
simulator, and the page shows a video of the robot (left: scene camera, right: wrist camera) + SUCCESS / FAIL.

    python demo/app.py                 # then open http://localhost:7860 in the Windows browser
    python demo/app.py --port 7861

"Task" (any of the 40 LIBERO instructions in 4 suites, or the 90 LIBERO-90 tasks) decides the scene, the start position and LIBERO's success test. "auto" picks the task closest in meaning to
your sentence (CLIP similarity, over all 40 tasks). The POLICY always receives exactly the sentence in the text box, so you can test
rewordings ("place the bowl onto the plate") or even a different command than the task (instruction swap).
"Auto-correct" (Phase 5): the typed command first goes through ita/data/language.py's InstructionMatcher: spelling
is fixed, the closest known instruction (by meaning and words) is given to the robot instead, and a command that is
no known task is refused ("I don't know this task") instead of executed.
"Trained on": the Phase 5 model (outputs/regression_lang_all90: word-level instructions, trained on rewordings and
typos), the Phase 3 models (all 40 tasks), the Phase 4 model (40 tasks + LIBERO-90, outputs/<head>_all90) or the Phase 1-2 models (LIBERO-Goal only,
outputs/<head>_libero_goal; these only know the 10 Goal tasks). For all 40 tasks the demo uses the model trained to
convergence when it exists (outputs/<head>_long_all: regression 84.9 %, flow 77.5 %), else outputs/<head>_all.
"""

import argparse
import ctypes
import os
import sys
import threading
import time
from pathlib import Path

ctypes.CDLL("libc.so.6").prctl(4, 0, 0, 0, 0)     # no multi-GB core dump if MuJoCo/EGL crashes
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repo root, so `ita` imports without install

import torch  # noqa: E402

from ita.data.embed import sim_task_names  # noqa: E402
from ita.eval.rollout import MAX_STEPS, LearnedPolicy, SimWorker  # noqa: E402
from ita.utils import PROJECT_ROOT, load_config  # noqa: E402

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]
SHORT = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal", "libero_10": "long",
         "libero_90": "90"}
AUTO = "auto: closest task to my sentence"
POLICIES = ["regression", "flow", "diffusion"]
TRAINED_ON = {"all 40 tasks (Phase 3)": "all", "40 tasks + LIBERO-90 (Phase 4)": "all90",
              "111 instructions, any wording (Phase 5)": "lang_all90", "LIBERO-Goal only (Phase 1-2)": "libero_goal"}
KNOWS = {"all": SUITES[:4], "all90": SUITES, "lang_all90": SUITES,
         "libero_goal": ["libero_goal"]}                                   # suites each model was trained on
VIDEO_DIR = PROJECT_ROOT / "outputs" / "demo"


class Demo:
    """One simulator + the trained policies (loaded on first use). One episode at a time (a lock).
    The simulator runs in its own process (the evaluation's SimWorker): Gradio calls `run` from a worker thread,
    and MuJoCo's EGL rendering crashes when it is used from a thread other than the one that created it."""

    def __init__(self):
        self.cfg = load_config()
        self.tasks = [(s, i, n) for s in SUITES for i, n in enumerate(sim_task_names(s))]
        self.labels = [f"[{SHORT[s]} {i}] {n}" for s, i, n in self.tasks]
        self.policies: dict[str, LearnedPolicy] = {}
        self.matcher = None                                    # InstructionMatcher, loaded on first use
        self.sim = SimWorker(flip=self.cfg["eval"]["flip_sim_images"])
        self.lock = threading.Lock()
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    def policy(self, name: str, data: str) -> LearnedPolicy:
        key = f"{name}_{data}"
        if key not in self.policies:
            ckpt = PROJECT_ROOT / "outputs" / key / "best.pt"
            longer = PROJECT_ROOT / "outputs" / f"{name}_long_{data}" / "best.pt"   # trained to convergence
            if longer.exists():
                ckpt = longer
            if not ckpt.exists():
                raise FileNotFoundError(f"{ckpt} not found (train it first)")
            self.policies[key] = LearnedPolicy(ckpt, self.cfg["data"]["cache_dir"],
                                               execute_steps=self.cfg["eval"]["execute_steps"])
        return self.policies[key]

    def match(self, pol: LearnedPolicy, text: str, allowed: list[int]) -> tuple[int, float]:
        sims = torch.stack([pol.lang_embedding(self.tasks[k][2]) for k in allowed]) @ pol.lang_embedding(text)
        return allowed[int(sims.argmax())], float(sims.max())

    def autocorrect(self, text: str, allowed: list[int]) -> dict:
        """The matcher, restricted to the instructions of the tasks the chosen model was trained on."""
        if self.matcher is None:
            from ita.data.language import InstructionMatcher
            self.matcher = InstructionMatcher(self.cfg["data"]["cache_dir"])
        names = {self.tasks[k][2] for k in allowed}
        rows = [i for i, t in enumerate(self.matcher.texts[:, 0]) if str(t) in names]
        return self.matcher.match(text, rows)

    def run(self, task_choice: str, instruction: str, policy_name: str, trained_on: str, start: int,
            correct: bool = False):
        instruction = typed = (instruction or "").strip()
        if not instruction:
            return None, "Type an instruction first."
        data = TRAINED_ON[trained_on]
        allowed = [k for k, (s, _, _) in enumerate(self.tasks) if s in KNOWS[data]]
        fixed = None
        if correct:
            fixed = self.autocorrect(instruction, allowed)
            if not fixed["known"]:
                return None, (f"🤔 **I don't know this task.** Closest known instruction: *\"{fixed['instruction']}\"* "
                              f"(similarity {fixed['score']:.2f}, needs {self.matcher.threshold:.2f}). "
                              f"Nothing was executed. Untick auto-correct to send the sentence anyway.")
            instruction = fixed["instruction"]
        with self.lock:
            try:
                pol = self.policy(policy_name, data)
            except FileNotFoundError as e:
                return None, f"❌ {e}"
            if task_choice == AUTO and fixed is not None:
                k = next(k for k in allowed if self.tasks[k][2] == instruction)
                how = "the auto-corrected instruction"
            elif task_choice == AUTO:
                k, score = self.match(pol, instruction, allowed)
                how = f"auto-matched by meaning (CLIP similarity {score:.2f})"
            else:
                k, how = self.labels.index(task_choice), "chosen in the list"
                if k not in allowed:
                    return None, f"❌ The {trained_on} model never saw this suite. Pick another model or task."
            suite, task, _ = self.tasks[k]
            # (suite, task, start, record video, goal task, watched tasks): that task's scene, start and success test
            self.sim.send("reset", (suite, task, int(start), True, None, None))
            hist = self.sim.recv()["hist"]
            steps, ok, t0 = 0, False, time.time()
            max_steps = MAX_STEPS.get(suite, 300)
            while steps < max_steps:
                self.sim.send("step", pol.act([hist], [instruction])[0])
                r = self.sim.recv()
                steps += r["steps"]
                if r["done"]:
                    ok = True
                    break
                hist = r["hist"]
            path = VIDEO_DIR / f"{policy_name}_{data}_{SHORT[suite]}{task}_start{int(start)}_{int(time.time())}.mp4"
            self.sim.send("save_video", str(path))            # left: scene camera, right: wrist camera
            self.sim.recv()
        verdict = "✅ **SUCCESS**" if ok else "❌ **FAIL**"
        ms = [t for b, t in pol.times_ms[-max(1, steps // 8):]]
        status = (f"{verdict} after {steps} steps ({steps / 20:.1f} s of robot time)\n\n"
                  + (f"- You typed: *\"{typed}\"* → auto-corrected (spelling: *\"{fixed['corrected']}\"*, "
                     f"similarity {fixed['score']:.2f})\n" if fixed is not None else "")
                  + f"- Robot was told: *\"{instruction}\"*\n"
                  f"- Success test: {SHORT[suite]} task {task}, *\"{self.tasks[k][2]}\"* ({how})\n"
                  f"- Policy: **{policy_name}** trained on {trained_on}, start position {int(start)} | "
                  f"{sum(ms) / len(ms):.0f} ms per action chunk | episode took {time.time() - t0:.0f} s to simulate")
        return str(path), status


def build_ui(demo: Demo):
    import gradio as gr

    with gr.Blocks(title="From Instruction to Action") as ui:
        gr.Markdown("# From Instruction to Action\nA from-scratch Transformer policy (frozen DINOv2 + CLIP "
                    "features) controls a robot arm in LIBERO (40 tasks in 4 suites + LIBERO-90). Pick a task, edit the sentence if "
                    "you like, and press **Run**. Simulating one attempt takes about 20–40 s.")
        with gr.Row():
            with gr.Column(scale=1):
                first = demo.labels[demo.tasks.index(next(t for t in demo.tasks if t[0] == "libero_goal" and t[1] == 8))]
                task = gr.Dropdown([AUTO] + demo.labels, value=first, label="Task (scene + start position + success test)")
                text = gr.Textbox(value=first.split("] ", 1)[1], label="Instruction given to the robot (free text)")
                pol = gr.Radio(POLICIES, value="regression", label="Action head")
                trained = gr.Radio(list(TRAINED_ON), value=next(iter(TRAINED_ON)), label="Trained on")
                start = gr.Slider(0, 49, value=0, step=1, label="Start position (LIBERO's 50 fixed starts)")
                correct = gr.Checkbox(value=False, label="Auto-correct the command (fix typos, map to the closest "
                                                         "known instruction, refuse unknown commands)")
                btn = gr.Button("Run", variant="primary")
            with gr.Column(scale=2):
                video = gr.Video(label="Robot (left: scene camera, right: wrist camera)", autoplay=True)
                status = gr.Markdown()
        task.change(lambda t: gr.update() if t == AUTO else t.split("] ", 1)[1], task, text)   # fills its sentence
        btn.click(demo.run, [task, text, pol, trained, start, correct], [video, status], concurrency_limit=1)
    return ui


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    args = p.parse_args()
    demo = Demo()
    build_ui(demo).launch(server_name="0.0.0.0", server_port=args.port, share=args.share,
                          allowed_paths=[str(VIDEO_DIR)])


if __name__ == "__main__":
    main()
