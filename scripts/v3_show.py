"""Look at the environments one by one, with the scripted teacher moving the arm. No trained model is used.

    python scripts/v3_show.py                                  # a window for every scene; close it to see the next one
    python scripts/v3_show.py --arms ur5e,crx5 --rooms 5,501   # only these arms (in turn) and rooms
    python scripts/v3_show.py --video tour                     # a video per scene in the folder tour instead of windows

In the window: left mouse button turns the view, right button moves it, the wheel zooms.
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ita_sim import EnvConfig, HouseEnv, SceneError  # noqa: E402
from ita_sim.arms import ARMS  # noqa: E402
from ita_sim.cases import CASES, can  # noqa: E402
from ita_sim.expert import Expert  # noqa: E402
from ita_sim.places import place_name  # noqa: E402
from ita_sim.robot import CONTROL_DT  # noqa: E402
from ita_sim.scene import SCENE_CAM, WRIST_CAM  # noqa: E402


def overview(env):
    """A view of the whole arm and its table, from the place in the room that sees them best."""
    s, cam, gid = env.scene, mujoco.MjvCamera(), np.zeros(1, np.int32)
    near = env.task.skill == "case" and not env.task.line                     # small work: closer
    size, base = (1.0 if env.kind.on_table else 1.35 if near else 2.0), np.array(s.spot.base[:2])
    goals = [np.array([*s.centre(p)[:2], s.z_range(p)[1] + 0.02]) for p in getattr(env.task, "must_see", s.placed)]
    things = np.mean(goals, 0)
    middle = things + [0, 0, 0.12] if near else 0.5 * things + 0.5 * np.array([*base, things[2] + 0.25])
    points = goals + [middle, np.array([*base, things[2] + 0.2 * size]), np.array([*base, things[2] + 0.35 * size])]

    def clear(a, b):
        """Nothing but the arm between a and b."""
        r = mujoco.mj_ray(s.m, s.d, a, b - a, None, 1, -1, gid)
        return not 0 <= r < 1.05 or s.is_robot[gid[0]]
    best = (-1, 0, 0, 0)
    for side in np.radians(np.arange(0, 360, 15)):
        for up in np.radians([15, 25, 40, 55]):
            way = np.array([np.cos(up) * np.cos(side), np.cos(up) * np.sin(side), np.sin(up)])
            for far in size * np.array([0.6, 0.75, 0.9, 1.05]):
                pos = middle + far * way                                      # both ways: a camera inside a wall fails one
                seen = np.mean([clear(pos, x) and clear(x, pos) for x in points])
                across = abs(np.sin(side - s.spot.yaw))                       # the arm looks best from its side
                best = max(best, (3 * seen + 0.5 * far / size + 0.3 * across - 0.2 * up, side, up, far))
    _, side, up, far = best
    cam.lookat[:], cam.distance = middle, far
    cam.azimuth, cam.elevation = np.degrees(side) + 180, -np.degrees(up)
    return cam


def play(env, frame, rest=2.0):
    """The teacher does the task; frame() is called 30 times per second of simulation and returns False to end."""
    s, half, case = env.scene, round(CONTROL_DT / env.scene.m.opt.timestep / 2), env.task.skill == "case"
    for _ in range(30):
        if not frame():
            return
    teacher, env.cfg.max_steps = Expert(env, 1.0 if case else 0.8), 10**6
    for action in env.task.teach(teacher) if case else teacher.actions():
        env.ctrl.act(action)
        if case:
            env.task.update(s)
        for _ in range(2):
            s.run(half)
            if not frame():
                return
    for i in range(round(30 * rest)):
        if case and i % 2 == 0:
            env.task.update(s)
        s.run(half)
        if not frame():
            return


def window(env):
    import mujoco.viewer
    cam, last = overview(env), [time.time()]
    with mujoco.viewer.launch_passive(env.scene.m, env.scene.d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = cam.lookat, cam.distance, cam.azimuth, cam.elevation

        def frame():
            v.sync()
            time.sleep(max(0.0, last[0] + CONTROL_DT / 2 - time.time()))
            last[0] = time.time()
            return v.is_running()
        try:
            play(env, frame)
        except RuntimeError as e:
            print("   the teacher gave up:", e)
        while v.is_running():                                                 # until you close the window
            time.sleep(0.1)


def video(env, file, size=(720, 1280)):
    import imageio
    s, cam, frames = env.scene, overview(env), []
    s.m.vis.global_.offwidth, s.m.vis.global_.offheight = max(size[1], s.m.vis.global_.offwidth), max(size[0], s.m.vis.global_.offheight)
    h, w = size
    r, r2 = mujoco.Renderer(s.m, h, w - h * 2 // 3), mujoco.Renderer(s.m, h // 2, h * 2 // 3)      # beside it: what the two cameras of the robot see

    def eye(camera):
        r2.update_scene(s.d, camera)
        return r2.render().copy()

    def frame():
        r.update_scene(s.d, cam)
        if len(frames) % 2 == 0:
            eyes[:] = [np.concatenate([eye(SCENE_CAM), eye(WRIST_CAM)])]
        frames.append(np.concatenate([r.render(), eyes[0]], 1))
        return True
    eyes = []
    try:
        play(env, frame, 1.0)
    except RuntimeError as e:
        print("   the teacher gave up:", e)
    r.close(), r2.close()
    done = env.task.done(s)
    imageio.mimsave(file, frames, fps=30, codec="libx264", macro_block_size=16, quality=7)
    return done


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--rooms", default="501,601,701,801,901,1001,1101,1201,1301,1401,1,204,302,405",
                   help="1-30 kitchens, 201-230 living rooms, 301-330 bedrooms, 401-430 bathrooms, 501-530 machine tending, 601-630 production line, "
                        "701-730 assembly, 801-830 packing, 901-930 test bench, 1001-1030 chemistry, 1101-1130 blood laboratory, 1201-1230 hospital, "
                        "1301-1330 coffee kiosk, 1401-1430 classroom")
    p.add_argument("--cases", default="", help="real cases instead of single tasks: all, or some of pack,sort,fit,battery,valve,button,toolbox")
    p.add_argument("--seed", type=int, default=20)
    p.add_argument("--video", default="", help="folder for videos, instead of windows")
    a = p.parse_args()
    arms, rooms = a.arms.split(","), [int(r) for r in a.rooms.split(",")]
    env = HouseEnv(EnvConfig(images=False, wide=True, stand=True, look=0.4))
    for i, case in enumerate((list(CASES) if a.cases == "all" else a.cases.split(",")) if a.cases else []):
        arm = arms[i % len(arms)]
        if case not in can(arm):
            print(f"{case}: not possible for {ARMS[arm].title}")
            continue
        env.use(arm)
        env.go("places")
        env.reset_case(a.seed + i, case, room=rooms[i % len(rooms)] if a.rooms != p.get_default("rooms") else None)
        name = f"{case}_{arm}_{a.seed + i}"
        print(f"{case}: {place_name(env.scene.room)}, {ARMS[arm].title}: {env.task.command}", flush=True)
        if a.video:
            Path(a.video).mkdir(parents=True, exist_ok=True)
            print("   solved" if video(env, Path(a.video) / f"{name}.mp4") else "   NOT solved", flush=True)
        else:
            window(env)
    for i, room in enumerate(rooms if not a.cases else []):
        arm = arms[i % len(arms)]
        env.use(arm)
        try:
            env.reset(a.seed + i, room=room, skill="place")
        except SceneError:
            print(f"room {room}: no good place for {ARMS[arm].title}")
            continue
        name = f"{i + 1}_{place_name(room).replace(' ', '_')}_{room}_{arm}"
        print(f"{i + 1} of {len(rooms)}: {place_name(room)} {room}, {ARMS[arm].title}: {env.task.command}", flush=True)
        if a.video:
            Path(a.video).mkdir(parents=True, exist_ok=True)
            video(env, Path(a.video) / f"{name}.mp4")
        else:
            window(env)
