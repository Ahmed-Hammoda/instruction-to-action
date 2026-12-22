"""The arm. One interface for the simulated Franka now and a real arm later.

All poses are in the robot base frame, so a policy or a demonstrator never needs to know where the
robot stands, and never needs the simulator to move the arm.
"""
from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy as np

from ita_sim import assets

HOME = np.array([0, -0.7853, 0, -2.35619, 0, 1.57079, 0.0])
PREFIX = "robot_0/"
CONTROL_DT = 0.066            # seconds per action, the same as the MolmoBot demonstrations
MAX_MOVE = 0.035              # metres per action at full scale
MAX_TURN = 0.25               # radians per action at full scale
MAX_JOINT = 0.15              # radians per action, below the real FR3 speed limits


@dataclass
class ArmState:
    q: np.ndarray             # 7 joint angles
    pos: np.ndarray           # hand position in the base frame
    rot: np.ndarray           # hand rotation matrix in the base frame
    grip: float               # 0 open, 1 closed


class Arm(Protocol):
    """What a simulated or real arm must offer."""
    def state(self) -> ArmState: ...
    def command(self, q: np.ndarray, grip: float) -> None: ...


def rotvec(R):
    q = np.zeros(4)
    v = np.zeros(3)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rotmat(v):
    a = np.linalg.norm(v)
    q, R = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(q, np.asarray(v, float) / a if a > 1e-9 else np.array([1.0, 0, 0]), a)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


class Kinematics:
    """Hand pose from joint angles and back, on a model that contains only the robot."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(assets.robot_xml()))
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("gripper/grasp_site").id
        j = [self.m.joint(f"fr3_joint{i}") for i in range(1, 8)]
        self.jq, self.jv = [x.qposadr[0] for x in j], [x.dofadr[0] for x in j]
        self.limits = np.array([x.range for x in j]) + [[0.02, -0.02]]
        # which axes of the hand frame close the fingers and point out of the hand
        p, R = self.fk(HOME)
        a = R.T @ (self.d.geom("gripper/left_pad2").xpos - self.d.geom("gripper/right_pad2").xpos)
        self.close_axis = int(np.argmax(abs(a)))
        out = R.T @ np.array([0, 0, -1.0])
        self.out_axis = int(np.argmax(abs(out)))
        self.out_sign = float(np.sign(out[self.out_axis]))

    def fk(self, q):
        self.d.qpos[self.jq] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, q, pos, rot, iters: int = 6):
        """Joint angles near q that bring the hand towards (pos, rot)."""
        start = q = np.array(q, float)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, R = self.fk(q)
            v = np.r_[pos - p, rotvec(rot @ R.T)]
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.r_[jp[:, self.jv], jr[:, self.jv]]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), v)
            N = np.eye(7) - np.linalg.pinv(J, rcond=1e-2) @ J
            q = np.clip(q + dq + N @ (0.02 * (HOME - q)), *self.limits.T)
        return start + np.clip(q - start, -MAX_JOINT, MAX_JOINT)

    def top_down(self, yaw):
        """Hand pointing straight down, fingers closing along direction yaw (base frame)."""
        ax = [None] * 3
        z = np.array([0, 0, -1.0]) * self.out_sign
        c = np.array([np.cos(yaw), np.sin(yaw), 0])
        ax[self.out_axis], ax[self.close_axis] = z, c
        k = 3 - self.out_axis - self.close_axis
        even = (self.out_axis, self.close_axis, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        ax[k] = np.cross(z, c) * (1 if even else -1)
        return np.stack(ax, 1)


class HandController:
    """Turns hand-movement actions into joint commands. Works on any Arm.

    action = [dx, dy, dz, rx, ry, rz, grip], all in [-1, 1], base frame, grip > 0 closes.
    """

    def __init__(self, arm: Arm, kin: Kinematics):
        self.arm, self.kin = arm, kin
        self.reset()

    def reset(self):
        self.q = self.arm.state().q.copy()
        self.pos, self.rot = self.kin.fk(self.q)
        self.grip = 0.0

    def act(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.q = self.kin.ik(self.q, self.pos + a[:3] * MAX_MOVE, rotmat(a[3:6] * MAX_TURN) @ self.rot)
        self.pos, self.rot = self.kin.fk(self.q)          # what the arm can really do, so errors never pile up
        self.grip = float(a[6] > 0)
        self.arm.command(self.q, self.grip)


class SimFranka:
    """Franka FR3 with a Robotiq 2F-85 gripper inside a MuJoCo scene."""

    def __init__(self, m, d, kin: Kinematics):
        self.m, self.d, self.kin = m, d, kin
        j = [m.joint(f"{PREFIX}fr3_joint{i}") for i in range(1, 8)]
        self.jq = [x.qposadr[0] for x in j]
        self.act = [m.actuator(f"{PREFIX}fr3_joint{i}").id for i in range(1, 8)]
        self.finger = next(i for i in range(m.nu)
                           if "fingers" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""))
        self.range = m.actuator_ctrlrange[self.finger].copy()
        self.pads = [m.geom(f"{PREFIX}gripper/{s}_pad2").id for s in ("left", "right")]
        d.qpos[self.jq] = HOME
        self.command(HOME, 0.0)
        mujoco.mj_forward(m, d)
        self.open_width = self._pad_gap()

    def _pad_gap(self):
        return float(np.linalg.norm(self.d.geom_xpos[self.pads[0]] - self.d.geom_xpos[self.pads[1]]))

    def state(self) -> ArmState:
        q = self.d.qpos[self.jq].copy()
        return ArmState(q, *self.kin.fk(q), float(np.clip(1 - self._pad_gap() / self.open_width, 0, 1)))

    def command(self, q, grip):
        self.d.ctrl[self.act] = q
        self.d.ctrl[self.finger] = self.range[0] + grip * (self.range[1] - self.range[0])
