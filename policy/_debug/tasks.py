"""
Task recorders: the ground truth each UniVTAC task's success and early stop checks look at, recomputed from the
object poses (the same expressions as in `envs/<task>.py`, without calling its check_* methods).
Poses are `[x, y, z, qw, qx, qy, qz]`; `*_in_<frame>` is the pose relative to that frame (`Pose.rebase`).
"""

from __future__ import annotations

import numpy as np

from .base import EpisodeRecorder, axis, pose7, register, yaw

Z = np.array([0.0, 0.0, 1.0])


def _gripper(task):
    return task._robot_manager.get_gripper_center_pose()


@register("pull_out_key")
class PullOutKeyRecorder(EpisodeRecorder):
    """
    Turn the key until it lines up with the slot, then pull it out. The key starts `key_rotation` (-90..-45 deg,
    random per seed) off; `key_yaw_to_target_deg` is the rotation it still needs (about -3 deg at the end of the
    expert's turn). Early stops: `ee_key_z_gap` >= 0.14 m (the hand left the key), `slot_x_rotate` < 0.99 (the slot
    turned). Success: key higher than 0.09 m and upright (`key_up` > 0.965).
    """

    def episode_constants(self, task):
        return {
            "key_rotation_rad": float(task.key_rotation),
            "required_rotation_deg": float(np.degrees(-task.key_rotation)),
            "target_pose": pose7(task.target_pose),
            "slot_init_pose": pose7(task.slot_init_pose),
            "key_start_pose": pose7(task.key.get_pose()),
        }

    def task_state(self, task):
        key, slot = task.key.get_pose(), task.slot.get_pose()
        ee = task._robot_manager.get_ee_pose()
        return {
            "key_pose": pose7(key),
            "slot_pose": pose7(slot),
            "key_yaw_to_target_deg": np.degrees(yaw(key.rebase(task.target_pose))),
            "key_height": key.p[2],
            "key_up": float(np.dot(axis(key, 2), Z)),
            "ee_key_z_gap": abs(ee.p[2] - key.p[2]),
            "slot_x_rotate": float(np.dot(axis(slot.rebase(task.slot_init_pose), 0), [1.0, 0.0, 0.0])),
            "key_in_gripper": pose7(key.rebase(_gripper(task))),
        }


@register("lift_bottle")
class LiftBottleRecorder(EpisodeRecorder):
    """
    Grasp the lying bottle, tilt it up against the wall. Success: bottle x in the target frame > -0.02 m, |y|, |z|
    small, upright (`bottle_x_up` > 0.99). `bottle_in_gripper` shows slip in the grasp.
    """

    def episode_constants(self, task):
        return {"target_pose": pose7(task.target_pose), "wall_pose": pose7(task.wall.get_pose()),
                "bottle_start_pose": pose7(task.bottle.get_pose())}

    def task_state(self, task):
        bottle = task.bottle.get_pose()
        rel = bottle.rebase(task.target_pose)
        return {
            "bottle_pose": pose7(bottle),
            "bottle_in_target": pose7(rel),
            "bottle_x_up": float(abs(np.dot(axis(rel, 0), Z))),
            "bottle_in_gripper": pose7(bottle.rebase(_gripper(task))),
        }


@register("lift_can")
class LiftCanRecorder(EpisodeRecorder):
    """
    Grasp the can, rotate it upright and set it down. Early stops: tactile min depth < 20 (pressed too hard),
    `inhand_z_drift` > 0.05 m while the can stands. Success: can z < 0.01 m and upright (`can_x_up` > 0.99).
    """

    def episode_constants(self, task):
        size = next((k for k, v in getattr(task, "cans", {}).items() if v is task.can), None)
        return {"can_size": size, "origin_inhand_pose": pose7(task.origin_inhand_pose),
                "can_start_pose": pose7(task.can.get_pose())}

    def task_state(self, task):
        can = task.can.get_pose()
        inhand = can.rebase(_gripper(task))
        return {
            "can_pose": pose7(can),
            "can_in_gripper": pose7(inhand),
            "inhand_z_drift": abs(inhand.p[2] - task.origin_inhand_pose.p[2]),
            "can_x_up": float(abs(np.dot(axis(can, 0), Z))),
            "can_z_up": float(abs(np.dot(axis(can, 2), Z))),
        }


@register("put_bottle_in_shelf")
class PutBottleInShelfRecorder(EpisodeRecorder):
    """
    Carry the grasped bottle into the shelf. Early stop: tactile min depth < 20. Success: bottle within
    (0.02, 0.1, 0.02) m of the place target and upright (`bottle_z_up` > 0.965).
    """

    def episode_constants(self, task):
        return {"place_target": pose7(task.place_target), "shelf_pose": pose7(task.shelf.get_pose()),
                "bottle_start_pose": pose7(task.bottle.get_pose())}

    def task_state(self, task):
        bottle = task.bottle.get_pose()
        rel = bottle.rebase(task.place_target)
        return {
            "bottle_pose": pose7(bottle),
            "bottle_in_target": pose7(rel),
            "bottle_z_up": float(np.dot(axis(rel, 2), Z)),
            "bottle_in_gripper": pose7(bottle.rebase(_gripper(task))),
        }


class _InsertRecorder(EpisodeRecorder):
    """The grasped prism into the hole (`target_attr` the frame of the success check)."""

    target_attr = "hole_pose"
    extra_constants: tuple[str, ...] = ()

    def episode_constants(self, task):
        out = {"hole_pose": pose7(task.hole_pose), "target_pose": pose7(getattr(task, self.target_attr)),
               "origin_inhand_pose": pose7(task.origin_inhand_pose), "prism_start_pose": pose7(task.prism.get_pose())}
        for name in self.extra_constants:
            value = getattr(task, name)
            out[name] = value.tolist() if hasattr(value, "tolist") else value
        return out

    def task_state(self, task):
        prism = task.prism.get_pose()
        rel = prism.rebase(getattr(task, self.target_attr))
        inhand = prism.rebase(_gripper(task))
        return {
            "prism_pose": pose7(prism),
            "prism_in_target": pose7(rel),
            "prism_xy_err": np.abs(rel.p[:2]),
            "prism_depth": rel.p[2],
            "prism_z_align": float(np.dot(axis(rel, 2), Z)),
            "prism_in_gripper": pose7(inhand),
            "inhand_bias": abs(task.origin_inhand_pose.p[2] - inhand.p[2]),
        }


@register("insert_tube")
class InsertTubeRecorder(_InsertRecorder):
    """
    Early stop: `inhand_bias` > 0.03 m (the prism slid in the grasp). Success: |xy| < 5 mm in the hole frame, depth
    < -0.03 m, `prism_z_align` > 0.965, inhand_bias < 0.03 m. `random_noise` is the seed's offset of the start.
    """

    target_attr = "hole_pose"
    extra_constants = ("random_noise",)


@register("insert_hole")
class InsertHoleRecorder(_InsertRecorder):
    """
    Early stop: `inhand_bias` > 0.04 m. Success in the tilted target frame (`rotate` 0 or pi picks the side): |xy| <
    10 mm, depth < -0.04 m, `prism_z_align` > 0.99, inhand_bias < 0.04 m.
    """

    target_attr = "target_pose"
    extra_constants = ("rotate",)
