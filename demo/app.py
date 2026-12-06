"""Gradio demo (Step 16): pick a task or type any instruction, the trained policy runs it in the LIBERO
simulator, and the page shows a video of the robot (left: scene camera, right: wrist camera) + SUCCESS / FAIL.

    python demo/app.py                 # then open http://localhost:7860 in the Windows browser
    python demo/app.py --port 7861

"Task" decides the kitchen's start position and LIBERO's success test. "auto" picks the task closest in meaning to
your sentence (CLIP similarity). The POLICY always receives exactly the sentence in the text box, so you can test
rewordings ("place the bowl onto the plate") or even a different command than the task (instruction swap).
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

SUITE = "libero_goal"
AUTO = "auto: closest task to my sentence"
POLICIES = ["diffusion", "flow", "regression"]
VIDEO_DIR = PROJECT_ROOT / "outputs" / "demo"


class Demo:
    """One simulator + the trained policies (loaded on first use). One episode at a time (a lock).
    The simulator runs in its own process (the evaluation's SimWorker): Gradio calls `run` from a worker thread,
    and MuJoCo's EGL rendering crashes when it is used from a thread other than the one that created it."""

    def __init__(self):
        self.cfg = load_config()
        self.names = sim_task_names(SUITE)
        self.policies: dict[str, LearnedPolicy] = {}
        self.sim = SimWorker(flip=self.cfg["eval"]["flip_sim_images"])
        self.lock = threading.Lock()
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    def policy(self, name: str) -> LearnedPolicy:
        if name not in self.policies:
            ckpt = PROJECT_ROOT / "outputs" / f"{name}_{SUITE}" / "best.pt"
            self.policies[name] = LearnedPolicy(ckpt, self.cfg["data"]["cache_dir"],
                                                execute_steps=self.cfg["eval"]["execute_steps"])
        return self.policies[name]

    def match(self, pol: LearnedPolicy, text: str) -> tuple[int, float]:
        sims = torch.stack([pol.lang_embedding(n) for n in self.names]) @ pol.lang_embedding(text)
        return int(sims.argmax()), float(sims.max())

    def run(self, task_choice: str, instruction: str, policy_name: str, start: int):
        instruction = (instruction or "").strip()
        if not instruction:
            return None, "Type an instruction first."
        with self.lock:
            pol = self.policy(policy_name)
            if task_choice == AUTO:
                task, score = self.match(pol, instruction)
                how = f"auto-matched by meaning (CLIP similarity {score:.2f})"
            else:
                task, how = self.names.index(task_choice), "chosen in the list"
            # (suite, task, start, record video, goal task, watched tasks): that task's scene, start and success test
            self.sim.send("reset", (SUITE, task, int(start), True, None, None))
            hist = self.sim.recv()["hist"]
            steps, ok, t0 = 0, False, time.time()
            max_steps = MAX_STEPS.get(SUITE, 300)
            while steps < max_steps:
                self.sim.send("step", pol.act([hist], [instruction])[0])
                r = self.sim.recv()
                steps += r["steps"]
                if r["done"]:
                    ok = True
                    break
                hist = r["hist"]
            path = VIDEO_DIR / f"{policy_name}_task{task}_start{int(start)}_{int(time.time())}.mp4"
            self.sim.send("save_video", str(path))            # left: scene camera, right: wrist camera
            self.sim.recv()
        verdict = "✅ **SUCCESS**" if ok else "❌ **FAIL**"
        ms = [t for b, t in pol.times_ms[-max(1, steps // 8):]]
        status = (f"{verdict} after {steps} steps ({steps / 20:.1f} s of robot time)\n\n"
                  f"- Robot was told: *\"{instruction}\"*\n"
                  f"- Success test: task {task}, *\"{self.names[task]}\"* ({how})\n"
                  f"- Policy: **{policy_name}**, start position {int(start)} | "
                  f"{sum(ms) / len(ms):.0f} ms per action chunk | episode took {time.time() - t0:.0f} s to simulate")
        return str(path), status


def build_ui(demo: Demo):
    import gradio as gr

    with gr.Blocks(title="From Instruction to Action") as ui:
        gr.Markdown("# From Instruction to Action\nA from-scratch Transformer policy (frozen DINOv2 + CLIP "
                    "features) controls a robot arm in the LIBERO kitchen. Pick a task, edit the sentence if you "
                    "like, and press **Run**. Simulating one attempt takes about 20–40 s.")
        with gr.Row():
            with gr.Column(scale=1):
                task = gr.Dropdown([AUTO] + demo.names, value=demo.names[8], label="Task (start position + success test)")
                text = gr.Textbox(value=demo.names[8], label="Instruction given to the robot (free text)")
                pol = gr.Radio(POLICIES, value="diffusion", label="Action head")
                start = gr.Slider(0, 49, value=0, step=1, label="Start position (LIBERO's 50 fixed starts)")
                btn = gr.Button("Run", variant="primary")
            with gr.Column(scale=2):
                video = gr.Video(label="Robot (left: scene camera, right: wrist camera)", autoplay=True)
                status = gr.Markdown()
        task.change(lambda t: gr.update() if t == AUTO else t, task, text)   # picking a task fills its sentence
        btn.click(demo.run, [task, text, pol, start], [video, status], concurrency_limit=1)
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
