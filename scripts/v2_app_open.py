"""Windows side of the version 2 dashboard: start scripts/v2_app.py in WSL if needed, then open the page in its own window.

Started by run_app_v2.bat. The program in WSL ends by itself half a minute after the window is closed.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "outputs" / "v2_app.log"


def runs(url):
    try:
        return b"ita-v2" in urllib.request.urlopen(url + "/hello", timeout=2).read()
    except OSError:
        return False


def show(url):
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
        for name in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            browser = Path(os.environ.get(base, "")) / name
            if browser.exists():
                subprocess.Popen([str(browser), f"--app={url}", "--start-maximized"])
                return
    webbrowser.open(url)


def problem(text):
    import tkinter.messagebox
    root = tkinter.Tk()
    root.withdraw()
    tkinter.messagebox.showerror("Instruction to Action", text)
    sys.exit(1)


def in_wsl(path):
    """Quote a path for bash, but let ~ keep its meaning."""
    return '"$HOME"' + shlex.quote(path[1:]) if path.startswith("~") else shlex.quote(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="~/v2_trial", help="folder in WSL with env/, assets/ and ita_cache/")
    p.add_argument("--brain-python", default="~/miniconda3/envs/ita/bin/python", help="Python in WSL with PyTorch for the GPU")
    p.add_argument("--model", default="outputs/v2_mixture/best.pt")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()
    url = f"http://localhost:{a.port}"
    if not (ROOT / a.model).exists():
        problem(f"The model is missing:\n{ROOT / a.model}")
    if not runs(url):
        here = f"/mnt/{ROOT.drive[0].lower()}{ROOT.as_posix()[2:]}"
        data = in_wsl(a.data)
        command = (f"cd {shlex.quote(here)} && export ITA_ASSETS_DIR={data}/assets ITA_CACHE_DIR={data}/ita_cache "
                   f"PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 && exec {data}/env/bin/python -u scripts/v2_app.py "
                   f"--model {shlex.quote(a.model)} --brain-python {in_wsl(a.brain_python)} --port {a.port}")
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "wb") as log:
            wsl = subprocess.Popen(["wsl.exe", "-e", "bash", "-c", command], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        for _ in range(120):
            if runs(url):
                break
            if wsl.poll() is not None:
                problem(f"The dashboard could not start. Details:\n{LOG}")
            time.sleep(0.5)
        else:
            problem(f"The dashboard does not answer. Details:\n{LOG}")
    if not a.no_window:
        show(url)


if __name__ == "__main__":
    main()
