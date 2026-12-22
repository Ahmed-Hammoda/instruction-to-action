"""House simulation for robot learning: plain MuJoCo, a Franka arm, real-size rooms and objects.

Rooms, objects and the robot description come from MolmoSpaces (Ai2). Everything else is ours:
scene building, tasks, control, cameras, variation and the scripted demonstrator.
"""
from ita_sim.env import EnvConfig, HouseEnv, SceneError

__all__ = ["EnvConfig", "HouseEnv", "SceneError"]
