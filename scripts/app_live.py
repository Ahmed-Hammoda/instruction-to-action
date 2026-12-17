"""The demo app: live robot on screen, chat bar under it (Phase 5 model + auto-correct).

On Windows: double-click run_app.bat, or   python scripts\\app_live.py   [--speed 1.5] [--camera agentview]
Needs only Windows Python with tkinter + Pillow. The window is drawn by Windows (sharp fonts, correct scaling); the
simulator and the model run in WSL (scripts/app_robot.py, started automatically) and send the pictures over a pipe.
On Linux it starts scripts/app_robot.py directly.

Type a command and press Enter (or click an example): auto-correct says what it understood (or refuses unknown
commands), then the robot does it live. Esc = stop, F11 = full screen. Log: outputs/app_live.log
"""

import argparse
import ctypes
import io
import json
import queue
import shlex
import struct
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
C = {"bg": "#0d1117", "panel": "#161b22", "card": "#1c2128", "line": "#30363d", "text": "#e6edf3",
     "muted": "#8b949e", "accent": "#2f81f7", "accent2": "#1f6feb", "ok": "#3fb950", "fail": "#f85149",
     "warn": "#d29922", "you": "#79c0ff", "robot": "#d2a8ff"}
FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"


# =========================================================================== the robot program (WSL)

class Backend:
    """Starts scripts/app_robot.py and turns its stdout messages into a queue of (type, payload)."""

    def __init__(self, args, view_size: int):
        extra = ["--speed", str(args.speed), "--frame-every", str(args.frame_every), "--view-size", str(view_size),
                 "--camera", args.camera, "--suite", args.suite, "--task", str(args.task),
                 "--init-state", str(args.init_state)] + (["--ckpt", args.ckpt] if args.ckpt else [])
        if sys.platform == "win32":
            p = str(ROOT)
            wsl_root = f"/mnt/{p[0].lower()}{p[2:].replace(chr(92), '/')}"
            inner = (f"source ~/miniconda3/etc/profile.d/conda.sh && conda activate {shlex.quote(args.env)} && "
                     f"cd {shlex.quote(wsl_root)} && exec python -u scripts/app_robot.py "
                     + " ".join(shlex.quote(x) for x in extra))
            cmd, flags = ["wsl.exe", "-e", "bash", "-lc", inner], subprocess.CREATE_NO_WINDOW
        else:
            cmd, flags = [sys.executable, "-u", str(ROOT / "scripts" / "app_robot.py"), *extra], 0
        (ROOT / "outputs").mkdir(exist_ok=True)
        self.log = open(ROOT / "outputs" / "app_live.log", "wb")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     cwd=ROOT, creationflags=flags)
        self.inbox: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _exact(self, n: int) -> bytes:
        b = b""
        while len(b) < n:
            chunk = self.proc.stdout.read(n - len(b))
            if not chunk:
                raise EOFError
            b += chunk
        return b

    def _read(self) -> None:
        try:
            last = b""
            while last != b"ITA1":                   # skip anything the shell printed before the program started
                last = (last + self._exact(1))[-4:]
            while True:
                kind, n = struct.unpack(">cI", self._exact(5))
                data = self._exact(n)
                self.inbox.put((kind, json.loads(data) if kind == b"T" else data))
        except (EOFError, OSError, ValueError):
            self.inbox.put((b"X", None))

    def send(self, cmd: str, *args) -> None:
        try:
            self.proc.stdin.write((json.dumps({"cmd": cmd, "args": list(args)}) + "\n").encode())
            self.proc.stdin.flush()
        except OSError:
            pass

    def close(self) -> None:
        try:
            self.proc.stdin.close()                  # the robot program exits when its input closes
            self.proc.wait(timeout=3)
        except Exception:                             # noqa: BLE001
            self.proc.kill()


# =========================================================================== small widgets

class Button(tk.Label):
    """Flat button with hover and a disabled state (tk.Button cannot be styled the same on every system)."""

    def __init__(self, parent, text, command, bg=None, fg=None, hover=None, size=11, bold=False, padx=16, pady=7,
                 **kw):
        self.bg, self.hover = bg or C["card"], hover or C["line"]
        self.fg, self.command, self.enabled = fg or C["text"], command, True
        super().__init__(parent, text=text, bg=self.bg, fg=self.fg, cursor="hand2", padx=padx, pady=pady,
                         font=(FONT, size, "bold" if bold else "normal"), **kw)
        self.bind("<Enter>", lambda e: self.enabled and self.configure(bg=self.hover))
        self.bind("<Leave>", lambda e: self.configure(bg=self.bg))
        self.bind("<Button-1>", lambda e: self.enabled and self.command())

    def set_enabled(self, on: bool) -> None:
        self.enabled = on
        self.configure(fg=self.fg if on else C["muted"], cursor="hand2" if on else "arrow")

    def set_colors(self, bg, fg=None) -> None:
        self.bg = bg
        self.fg = fg or self.fg
        self.configure(bg=bg, fg=self.fg)


def card(parent, title: str) -> tuple[tk.Frame, tk.Frame]:
    outer = tk.Frame(parent, bg=C["panel"], highlightthickness=1, highlightbackground=C["line"])
    tk.Label(outer, text=title.upper(), bg=C["panel"], fg=C["muted"], font=(FONT, 9, "bold"), anchor="w") \
        .pack(fill="x", padx=14, pady=(10, 4))
    inner = tk.Frame(outer, bg=C["panel"])
    inner.pack(fill="both", expand=True, padx=14, pady=(0, 12))
    return outer, inner


# =========================================================================== the window

class App:
    def __init__(self, args):
        if sys.platform == "win32":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)        # sharp text on scaled (125 %, 150 %) screens
            except Exception:                                         # noqa: BLE001
                pass
        self.root = root = tk.Tk()
        root.title("From Instruction to Action · live robot")
        root.configure(bg=C["bg"])
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.scale = root.winfo_fpixels("1i") / 96
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        sc = self.scale
        self.side_w = int(330 * sc)
        self.S = max(360, min(760, sh - int(325 * sc), sw - self.side_w - int(520 * sc)))   # the big picture
        self.W = min(int(180 * sc), self.S // 2)                                             # the wrist picture
        if sys.platform == "win32":
            root.state("zoomed")
        else:
            root.geometry(f"{sw}x{sh}")
        self.full = False
        root.bind("<F11>", lambda e: self.toggle_full())
        root.bind("<Escape>", lambda e: self.stop())

        self.build()
        self.busy, self.stats, self.last_who = True, {"ok": 0, "fail": 0, "refuse": 0}, None
        self.set_busy(True, loading=True)
        self.robot = Backend(args, self.S)
        root.after(15, self.poll)

    # ------------------------------------------------------------------ layout
    def build(self) -> None:
        r, sc = self.root, self.scale
        pad = int(14 * sc)

        head = tk.Frame(r, bg=C["bg"])
        head.pack(fill="x", padx=pad * 2, pady=(pad, int(6 * sc)))
        left = tk.Frame(head, bg=C["bg"])
        left.pack(side="left")
        tk.Label(left, text="From Instruction to Action", bg=C["bg"], fg=C["text"], font=(FONT, 18, "bold")) \
            .pack(anchor="w")
        tk.Label(left, text="Type a command; the robot does it live.  Frozen DINOv2 + CLIP · Transformer policy "
                            "trained from scratch · 130 LIBERO tasks", bg=C["bg"], fg=C["muted"], font=(FONT, 10)) \
            .pack(anchor="w")
        self.status = tk.Label(head, text="● Loading", bg=C["card"], fg=C["warn"], font=(FONT, 11, "bold"),
                               padx=14, pady=6)
        self.status.pack(side="right")

        # bottom: the chat bar (under the robot)
        bar = tk.Frame(r, bg=C["panel"], highlightthickness=1, highlightbackground=C["line"])
        bar.pack(side="bottom", fill="x", padx=pad * 2, pady=pad)
        self.entry = tk.Entry(bar, font=(FONT, 15), bg=C["panel"], fg=C["text"], insertbackground=C["text"],
                              relief="flat", bd=0, highlightthickness=0)
        self.entry.pack(side="left", fill="x", expand=True, padx=(16, 8), ipady=int(10 * sc))
        self.entry.bind("<Return>", lambda e: self.send())
        self.placeholder = "Type a command for the robot (any wording), e.g. “put the bowl on the plate”, and press Enter"
        self.entry.bind("<FocusIn>", lambda e: self._ph(False))
        self.entry.bind("<FocusOut>", lambda e: self._ph(True))
        self._ph(True)
        self.exact = tk.BooleanVar(value=False)
        tk.Checkbutton(bar, text="Exact words (no auto-correct)", variable=self.exact, bg=C["panel"], fg=C["muted"],
                       selectcolor=C["card"], activebackground=C["panel"], activeforeground=C["text"],
                       font=(FONT, 10), bd=0, highlightthickness=0).pack(side="left", padx=8)
        self.keep = tk.BooleanVar(value=False)
        tk.Checkbutton(bar, text="Continue from here", variable=self.keep, bg=C["panel"], fg=C["muted"],
                       selectcolor=C["card"], activebackground=C["panel"], activeforeground=C["text"],
                       font=(FONT, 10), bd=0, highlightthickness=0).pack(side="left", padx=8)
        self.b_reset = Button(bar, "Reset", lambda: self.job("reset", False))
        self.b_new = Button(bar, "New start", lambda: self.job("reset", True))
        self.b_stop = Button(bar, "Stop", self.stop, fg=C["fail"])
        self.b_send = Button(bar, "Send", self.send, bg=C["accent2"], hover=C["accent"], fg="white", bold=True,
                             padx=22)
        for b in (self.b_reset, self.b_new, self.b_stop, self.b_send):
            b.pack(side="left", padx=(0, 8), pady=8)

        body = tk.Frame(r, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=pad * 2)

        # left column: room, its commands, current task
        side = tk.Frame(body, bg=C["bg"], width=self.side_w)
        side.pack(side="left", fill="y", padx=(0, pad))
        side.pack_propagate(False)
        c, inner = card(side, "Room")
        c.pack(fill="x")
        self.room_var = tk.StringVar(value="Loading ...")
        self.room_menu = tk.OptionMenu(inner, self.room_var, "Loading ...")
        self.room_menu.configure(bg=C["card"], fg=C["text"], activebackground=C["line"], activeforeground=C["text"],
                                 font=(FONT, 13, "bold"), relief="flat", bd=0, highlightthickness=0, anchor="w",
                                 indicatoron=True, padx=10, pady=6, cursor="hand2")
        self.room_menu["menu"].configure(bg=C["card"], fg=C["text"], activebackground=C["accent2"],
                                         activeforeground="white", font=(FONT, 11), bd=0)
        self.room_menu.pack(fill="x")
        self.room_info = tk.Label(inner, text="", bg=C["panel"], fg=C["muted"], font=(FONT, 10), anchor="w",
                                  justify="left")
        self.room_info.pack(fill="x", pady=(6, 0))
        c, inner = card(side, "Commands in this room (click one)")
        c.pack(fill="both", expand=True, pady=(pad, 0))
        self.cmds = tk.Text(inner, wrap="word", bg=C["panel"], fg=C["text"], relief="flat", bd=0, font=(FONT, 11),
                            cursor="arrow", highlightthickness=0, spacing1=3, spacing3=3, state="disabled",
                            width=1, height=1)
        self.cmds.pack(fill="both", expand=True)
        c, inner = card(side, "Current task")
        c.pack(fill="x", pady=(pad, 0))
        self.task = tk.Label(inner, text="—", bg=C["panel"], fg=C["text"], font=(FONT, 12, "bold"), anchor="w",
                             justify="left", wraplength=self.side_w - int(40 * sc))
        self.task.pack(fill="x")
        self.task_state = tk.Label(inner, text="", bg=C["panel"], fg=C["muted"], font=(FONT, 10), anchor="w")
        self.task_state.pack(fill="x")
        tk.Frame(inner, bg=C["line"], height=1).pack(fill="x", pady=(8, 6))
        self.session = tk.Label(inner, text="No tasks run yet", bg=C["panel"], fg=C["muted"], font=(FONT, 10),
                                anchor="w", justify="left")
        self.session.pack(fill="x")

        # centre: camera switch, the big picture, scene line
        mid = tk.Frame(body, bg=C["bg"])
        mid.pack(side="left", fill="y")
        self.cam_bar = tk.Frame(mid, bg=C["bg"])
        self.cam_bar.pack(fill="x", pady=(0, int(6 * sc)))
        tk.Label(self.cam_bar, text="View:", bg=C["bg"], fg=C["muted"], font=(FONT, 10)).pack(side="left")
        self.cam_buttons: dict[str, Button] = {}
        frame = tk.Frame(mid, bg=C["line"], padx=1, pady=1)
        frame.pack()
        self.view = tk.Label(frame, bg="black", fg=C["muted"], text="Starting the simulator and the model ...",
                             font=(FONT, 13), width=self.S, height=self.S, compound="center")
        self.view.pack()
        self.view_img = ImageTk.PhotoImage(Image.new("RGB", (self.S, self.S), "black"))
        self.view.configure(image=self.view_img)
        self.scene = tk.Label(mid, text="", bg=C["bg"], fg=C["muted"], font=(FONT, 10))
        self.scene.pack(pady=(int(4 * sc), 0))

        # right: wrist camera + the conversation
        right = tk.Frame(body, bg=C["bg"])
        right.pack(side="left", fill="both", expand=True, padx=(pad, 0))
        c, inner = card(right, "Wrist camera")
        c.pack(fill="x")
        self.wrist = tk.Label(inner, bg="black", width=self.W, height=self.W)
        self.wrist.pack(anchor="w")
        chat_card = tk.Frame(right, bg=C["panel"], highlightthickness=1, highlightbackground=C["line"])
        chat_card.pack(fill="both", expand=True, pady=(pad, 0))
        tk.Label(chat_card, text="CONVERSATION", bg=C["panel"], fg=C["muted"], font=(FONT, 9, "bold"), anchor="w") \
            .pack(fill="x", padx=14, pady=(10, 0))
        self.chat = tk.Text(chat_card, wrap="word", bg=C["panel"], fg=C["text"], relief="flat", bd=0,
                            font=(FONT, 12), padx=14, pady=8, state="disabled", cursor="arrow",
                            highlightthickness=0, spacing1=2, spacing3=2)
        sb = tk.Scrollbar(chat_card, command=self.chat.yview)
        self.chat.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.chat.pack(fill="both", expand=True)
        t = self.chat.tag_config
        t("who_you", foreground=C["you"], font=(FONT, 10, "bold"), spacing1=10)
        t("who_robot", foreground=C["robot"], font=(FONT, 10, "bold"), spacing1=10)
        t("you", foreground=C["text"], font=(FONT, 12))
        t("robot", foreground=C["text"], font=(FONT, 12))
        t("info", foreground=C["muted"], font=(FONT, 10))
        t("ok", foreground=C["ok"], font=(FONT, 12, "bold"))
        t("fail", foreground=C["fail"], font=(FONT, 12, "bold"))
        t("refuse", foreground=C["warn"], font=(FONT, 12))
        t("error", foreground=C["fail"], font=(FONT, 11))

    def _ph(self, show: bool) -> None:
        cur = self.entry.get()
        if show and not cur:
            self.entry.insert(0, self.placeholder)
            self.entry.configure(fg=C["muted"])
        elif not show and cur == self.placeholder:
            self.entry.delete(0, "end")
            self.entry.configure(fg=C["text"])

    # ------------------------------------------------------------------ actions
    def say(self, who: str | None, text: str, tag: str) -> None:
        self.chat.configure(state="normal")
        if who and who != self.last_who:
            self.chat.insert("end", ("You" if who == "you" else "Robot") + "\n", "who_" + who)
        self.last_who = who or self.last_who
        self.chat.insert("end", text + "\n", tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def set_busy(self, on: bool, loading: bool = False) -> None:
        self.busy = on
        for b in (self.b_send, self.b_new, self.b_reset):
            b.set_enabled(not on)
        self.b_stop.set_enabled(on and not loading)
        if loading:
            self.status.configure(text="● Loading", fg=C["warn"])
        else:
            self.status.configure(text="● Working" if on else "● Ready", fg=C["accent"] if on else C["ok"])

    def send(self, text: str | None = None, exact: bool | None = None) -> None:
        if text is None:
            text = self.entry.get().strip()
            if text == self.placeholder:
                text = ""
        if not text or self.busy:
            return
        self.entry.delete(0, "end")
        self.say("you", text, "you")
        self.job("command", text, self.keep.get(), self.exact.get() if exact is None else exact)

    def job(self, cmd: str, *args) -> None:
        if not self.busy:
            self.set_busy(True)
            self.robot.send(cmd, *args)

    def stop(self) -> None:
        if self.busy:
            self.robot.send("stop")

    def set_camera(self, name: str) -> None:
        self.camera = name
        for n, b in self.cam_buttons.items():
            b.set_colors(C["accent2"] if n == name else C["card"], "white" if n == name else C["text"])
        self.robot.send("camera", name)

    def toggle_full(self) -> None:
        self.full = not self.full
        self.root.attributes("-fullscreen", self.full)

    def update_session(self) -> None:
        s = self.stats
        n = s["ok"] + s["fail"]
        parts = [f"{s['ok']} of {n} tasks done" if n else "No tasks run yet"]
        if s["refuse"]:
            parts.append(f"{s['refuse']} unknown command{'s' if s['refuse'] > 1 else ''} refused")
        self.session.configure(text="Session: " + " · ".join(parts))

    def set_rooms(self, rooms: list) -> None:
        self.rooms = {f"{name}   ({n} command{'s' if n > 1 else ''})": rid for rid, name, n in rooms}
        self.room_label = {rid: label for label, rid in self.rooms.items()}
        menu = self.room_menu["menu"]
        menu.delete(0, "end")
        for i, label in enumerate(self.rooms):
            if i in (3,) or label.startswith(("Living room 1 ", "Study 1 ")):
                menu.add_separator()
            menu.add_command(label=label, command=lambda l=label: self.pick_room(l))

    def pick_room(self, label: str) -> None:
        if self.busy:
            return
        self.room_var.set(label)
        self.job("room", self.rooms[label])

    def set_room(self, e: dict) -> None:
        self.room_var.set(self.room_label.get(e["id"], e["name"]))
        n = len(e["commands"])
        self.room_info.configure(text=f"{n} command{'s' if n > 1 else ''} here · or type your own words")
        t = self.cmds
        t.configure(state="normal")
        t.delete("1.0", "end")
        items = [(c, ok, False) for c, ok in e["commands"]] + [("fly to the moon", True, True)]
        if e["id"] == "goal":                      # the untrained task is shown in the first room as well
            items.insert(-1, ("pick up the butter and put it in the basket", False, False))
        for i, (c, ok, refuse) in enumerate(items):
            tag = f"c{i}"
            mark = "\u2715  " if refuse else ("\u2605  " if not ok else "\u203a  ")
            note = "   (unknown: refused)" if refuse else ("   (never trained)" if not ok else "")
            t.insert("end", mark + c, (tag, "refuse" if refuse else ("new" if not ok else "cmd")))
            t.insert("end", note + "\n", (tag, "note"))
            t.tag_bind(tag, "<Button-1>", lambda ev, c=c, ok=ok: self.send(c, exact=not ok))
            t.tag_bind(tag, "<Enter>", lambda ev, tag=tag: (t.tag_configure(tag, background=C["card"]),
                                                            t.configure(cursor="hand2")))
            t.tag_bind(tag, "<Leave>", lambda ev, tag=tag: (t.tag_configure(tag, background=""),
                                                            t.configure(cursor="arrow")))
        t.tag_configure("cmd", foreground=C["text"])
        t.tag_configure("new", foreground=C["warn"])
        t.tag_configure("refuse", foreground=C["muted"])
        t.tag_configure("note", foreground=C["muted"], font=(FONT, 9))
        t.configure(state="disabled")

    def show_overlay(self, text: str) -> None:
        """Darken the current picture and write `text` on it (while a room is being built)."""
        from PIL import ImageDraw, ImageEnhance, ImageFont
        base = getattr(self, "last_main", None) or Image.new("RGB", (self.S, self.S), "black")
        im = ImageEnhance.Brightness(base).enhance(0.35)
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("segoeuib.ttf" if sys.platform == "win32" else "DejaVuSans-Bold.ttf",
                                      int(26 * self.scale))
        except OSError:
            font = ImageFont.load_default()
        w = d.textlength(text, font=font)
        d.text(((self.S - w) / 2, self.S / 2 - 20 * self.scale), text, fill="white", font=font)
        self.view_img = ImageTk.PhotoImage(im)
        self.view.configure(image=self.view_img, text="")

    # ------------------------------------------------------------------ messages from the robot program
    def poll(self) -> None:
        main = wrist = None
        try:
            while True:
                kind, data = self.robot.inbox.get_nowait()
                if kind == b"M":
                    main = data                                        # only the newest picture is drawn
                elif kind == b"W":
                    wrist = data
                elif kind == b"T":
                    self.event(data)
                elif kind == b"X":
                    self.say(None, "The robot program stopped. Details: outputs/app_live.log", "error")
                    self.status.configure(text="● Stopped", fg=C["fail"])
                    return
        except queue.Empty:
            pass
        if main is not None:
            im = Image.open(io.BytesIO(main))
            if im.size != (self.S, self.S):
                im = im.resize((self.S, self.S), Image.LANCZOS)
            self.last_main = im
            self.view_img = ImageTk.PhotoImage(im)
            self.view.configure(image=self.view_img, text="")
        if wrist is not None:
            im = Image.open(io.BytesIO(wrist)).resize((self.W, self.W), Image.LANCZOS)
            self.wrist_img = ImageTk.PhotoImage(im)
            self.wrist.configure(image=self.wrist_img, width=self.W, height=self.W)
        self.root.after(10, self.poll)

    def event(self, e: dict) -> None:
        k = e["kind"]
        if k == "msg":
            tag = e["tag"]
            self.say(None if tag in ("info", "error") else "robot", e["text"], tag)
            if tag in self.stats:
                self.stats[tag] += 1
                self.update_session()
            if tag in ("ok", "fail"):
                self.task_state.configure(text="done ✔" if tag == "ok" else "failed ✘",
                                          fg=C["ok"] if tag == "ok" else C["fail"])
            elif tag == "info" and e["text"].startswith("Stopped"):
                self.task_state.configure(text="stopped", fg=C["muted"])
        elif k == "busy":
            self.set_busy(e["on"])
        elif k == "scene":
            self.scene.configure(text="Scene: " + e["text"])
        elif k == "task":
            self.task.configure(text=e["text"])
            self.task_state.configure(text="working ...", fg=C["accent"])
        elif k == "rooms":
            self.set_rooms(e["rooms"])
        elif k == "room":
            self.set_room(e)
        elif k == "overlay":
            self.show_overlay(e["text"])
        elif k == "cameras":
            for name, label in e["cameras"]:
                b = Button(self.cam_bar, label, lambda n=name: self.set_camera(n), size=10, padx=12, pady=4)
                b.pack(side="left", padx=(8, 0))
                self.cam_buttons[name] = b
            self.camera = e["current"]
            for n, b in self.cam_buttons.items():
                b.set_colors(C["accent2"] if n == self.camera else C["card"], "white" if n == self.camera else None)
        elif k == "ready":
            self.entry.focus_set()

    def quit(self) -> None:
        self.robot.close()
        self.root.destroy()

    def mainloop(self) -> None:
        self.root.mainloop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=None, help="default: the final model, outputs/regression_avg_v4a_a70/best.pt "
                                                "(a path relative to the project folder)")
    p.add_argument("--suite", default="libero_goal", help="scene shown at start")
    p.add_argument("--task", type=int, default=0, help="task whose scene is shown at start")
    p.add_argument("--init-state", type=int, default=0, help="which of the 50 fixed start positions")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 2 = twice as fast")
    p.add_argument("--frame-every", type=int, default=1, help="draw every n-th step (2 = faster on slow GPUs)")
    p.add_argument("--camera", default="frontview", help="frontview | agentview | sideview | birdview")
    p.add_argument("--env", default="ita", help="conda environment in WSL")
    App(p.parse_args()).mainloop()


if __name__ == "__main__":
    main()
