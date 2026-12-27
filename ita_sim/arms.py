"""The arms. All but the SO-101 carry the same hand and hand camera, so for the policy they differ only in how they move.

The models come from MuJoCo Menagerie (folder arms/ of the assets, licences inside). The hand is the one of the Franka model.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from ita_sim import assets

GRIPPER = "robotiq_2f85_v4/2f85.xml"
ARM = "arm/"                                       # in front of all names of an added arm


@dataclass(frozen=True)
class ArmKind:
    title: str
    field: str
    file: str
    joints: tuple                                  # names, from the base to the hand
    home: tuple                                    # a start for the search of the home position, elbow up
    flange: str = "attachment_site"
    turn: float = 0.0                              # the flange turned about its own axis, radians
    near: float = 0.36                             # the surface in front of the arm, metres from its base
    far: float = 0.70
    start: tuple = ()                              # where the hand starts, base frame; () = like the Franka
    start_turn: float = 0.0                        # and how far it is turned there, radians
    pads: tuple = ("gripper/left_pad2", "gripper/right_pad2")
    fingers: str = "gripper/fingers_actuator"
    grip: tuple = ()                               # finger command for open and closed; () = the whole range
    space: float = 0.17                            # free floor around the base; more for arms whose elbow swings back
    tall: float = 1.0                              # the highest object it can work with, metres
    shrink: float = 1.0                            # size of all objects: a small hand gets small ones
    stiff: tuple = ()                              # motor gains, where the model has very soft ones
    on_table: float = 0.0                          # > 0: it stands on the table, this high above it, not beside it
    foot: float = 0.0                              # the model's own base starts this high above its origin, so the pillar must be higher
    one_jaw: bool = False                          # only one finger moves, so the other one must start close to the object
    look: tuple = (48, 80)                         # first row and column of the 120 x 160 pixels of the hand camera around the finger tips


ARMS = {
    "franka": ArmKind("Franka FR3", "research", "robots/franka_droid/model.xml", tuple(f"fr3_joint{i}" for i in range(1, 8)),
                      (0, -0.7853, 0, -2.35619, 0, 1.57079, 0.0)),
    "ur5e": ArmKind("Universal Robots UR5e", "industry", "arms/universal_robots_ur5e/ur5e.xml",
                    ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"),
                    (np.pi, -1.9, 2.2, -1.87, -1.57, 0.0), turn=-np.pi / 2),
    "crx5": ArmKind("FANUC CRX-5iA", "industry", "arms/fanuc_crx5ia/crx5ia.xml", tuple(f"J{i}" for i in range(1, 7)),
                    (0, 0, 0, 0, -1.57, 0), turn=np.pi, space=0.30, stiff=(2000, 2000, 2000, 1000, 1000, 1000)),
    "iiwa": ArmKind("KUKA LBR iiwa 14", "industry and medical", "arms/kuka_iiwa_14/iiwa14.xml", tuple(f"joint{i}" for i in range(1, 8)),
                    (0, 0.3, 0, -1.9, 0, 0.95, 0), turn=np.pi, near=0.44),
    "xarm7": ArmKind("UFACTORY xArm7", "research and service", "arms/ufactory_xarm7/xarm7_nohand.xml", tuple(f"joint{i}" for i in range(1, 8)),
                     (0, -0.25, 0, 0.91, 0, 1.16, 0), foot=0.12),
    "so101": ArmKind("SO-101", "education", "arms/robotstudio_so101/so101.xml",
                     ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"), (0, -0.6, 0.6, 1.4, 0), flange="",
                     near=0.17, far=0.30, start=(0.22, 0, 0.05), start_turn=np.pi / 2,
                     pads=("arm/fixed_jaw_sph_tip1", "arm/moving_jaw_sph_tip1"),
                     fingers="arm/gripper", grip=(1.0, -0.17), on_table=0.16, tall=0.10, shrink=0.7, one_jaw=True, look=(88, 104)),
}
JAW = 0.085                                        # metres between the open fingers of the Robotiq hand; the point of the hand is in the middle


def robot_spec(arm: str = "franka") -> mujoco.MjSpec:
    """The arm with the hand on it, standing at the origin and looking along x."""
    kind = ARMS[arm]
    if arm == "franka":
        return mujoco.MjSpec.from_file(str(assets.robot_xml()))
    arm_spec = mujoco.MjSpec.from_file(str(assets.assets_dir() / kind.file))
    for k in list(arm_spec.keys):
        arm_spec.delete(k)                         # saved poses of the arm without the hand
    spec = mujoco.MjSpec()
    spec.attach(arm_spec, prefix=ARM, frame=spec.worldbody.add_frame())
    if not kind.flange:                            # it keeps its own hand and camera
        hand = next(b for b in spec.bodies if b.name == ARM + "gripper")
        # like the other hand: z out of the hand, y across the fingers, in the middle of the open fingers
        hand.add_site(name="gripper/grasp_site", pos=[-0.0081 + JAW / 2, 0, -0.098], quat=[0, 0.5 ** 0.5, 0.5 ** 0.5, 0], group=5)
        next(c for c in spec.cameras if c.name == ARM + "wrist_cam").name = "wrist_cam"
        return spec
    for j in spec.joints:                          # motors without inertia make the hand shake and drop things (KUKA)
        j.armature = max(j.armature, 0.1)
    for joint, kp in zip(kind.joints, kind.stiff):
        a = next(a for a in spec.actuators if a.target == ARM + joint)
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = kp, -kp, -kp / 10          # like the Franka: 0.1 s behind the command
    site = next(s for s in spec.sites if s.name == ARM + kind.flange)
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.array(site.quat, float), np.array([np.cos(kind.turn / 2), 0, 0, np.sin(kind.turn / 2)]))
    flange = site.parent.add_body(name=ARM + "flange", pos=site.pos, quat=q)
    # the same places on the flange as in the Franka model
    flange.add_body(name="wrist_cam_body", pos=[0.05, 0, 0]).add_camera(name="wrist_cam", fovy=90, quat=[0, 0.5 ** 0.5, 0.5 ** 0.5, 0])
    spec.attach(mujoco.MjSpec.from_file(str(assets.robot_xml().parent / GRIPPER)), prefix="gripper/",
                frame=flange.add_frame(quat=[0.5 ** 0.5, 0, 0, 0.5 ** 0.5]))
    return spec


def joint_names(arm: str) -> list[str]:
    return [("" if arm == "franka" else ARM) + j for j in ARMS[arm].joints]
