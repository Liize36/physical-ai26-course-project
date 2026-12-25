"""State machine for the Franka toy-blocks-collection task."""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
)

from leisaac.datagen.state_machine.base import StateMachineBase

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
_OBJECT_NAMES = ("green_block", "blue_block", "red_block")
_STORAGE_BOX_NAME = "storage_box"
_EE_BODY_NAME = "panda_hand"
_FRANKA_ARM_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

_GRIPPER_OPEN = 1.0
_GRIPPER_CLOSE = -1.0

_MAX_CARTESIAN_DELTA = 0.018
_MAX_ROT_DELTA = 0.08
_IK_DLS_LAMBDA = 0.01

_HOVER_Z_OFFSET = 0.3
_GRASP_Z_OFFSET = 0.02
_LIFT_Z_OFFSET = 0.4
_RELEASE_Z_OFFSET = 0.15
_GRIPPER_DOWN_ROLL_W = math.pi
_GRIPPER_DOWN_PITCH_W = 0.0
_GRIPPER_DOWN_YAW_OFFSET_RANGE = (-0.15, 0.15)
# Narrower yaw jitter for objects whose grasp tolerates less. Bridge (green): measured in Isaac Sim 5.1
# (128 grasps, total offset _GRASP_YAW_OFFSET_PER_OBJECT + jitter swept 0.03-0.53 rad), the grasp held in
# 42/48 between 0.295 and 0.461 rad but dropped at both ends of 0.378 +- 0.15 (0.228: 3/8, 0.495: 5/8),
# where the closing fingers spin the block out. +- 0.08 keeps the jitter inside that band.
_GRIPPER_DOWN_YAW_OFFSET_RANGE_PER_OBJECT: dict[str, tuple[float, float]] = {
    "green_block": (-0.08, 0.08),
}
# Grasp yaw bias (rad) on top of the object's world yaw, before the random
# jitter. π/2 because the gripper's fingers open along the EE local Y axis,
# 90° from the detected object +x heading. Per-USD orientation correction
# lives in env_cfg's ``per_object_yaw_offset``.
#_GRASP_YAW_OFFSET: float = math.pi / 2.0
_GRASP_YAW_OFFSET_PER_OBJECT: dict[str, float] = {
    "green_block": 0.378,
    "blue_block": math.pi / 2.0,
    "red_block": 0.0,
}
# Horizontal retreat (m) toward the robot base applied to approach + grasp
# targets. Stops the EE from overshooting the object when the IK budget is tight
# at the edge of the workspace. Per-object because thin / hollow USDs (Bridge,
# Triangle) can miss the grip if the fingers land off-centre.
_GRASP_RETREAT_PER_OBJECT: dict[str, float] = {
    "green_block": 0.0,
    "blue_block": 0.025,
    "red_block": 0.0,
}
# Per-object z target during the grasp (close) phase, relative to obj_pos_w.
# Setting it below ``_GRASP_Z_OFFSET`` lets the EE descend further while the
# fingers close (helps short / hollow shapes like Bridge); equal to it keeps
# the EE still while fingers close (helps wide cylinders like the Cylinder USD).
_GRASP_Z_AT_CLOSE_PER_OBJECT: dict[str, float] = {
    "green_block": 0.0,
    "blue_block": _GRASP_Z_OFFSET,
    "red_block": 0.0,
}
# Per-object world-frame xy nudge added to the grasp anchor. Use this when a
# specific USD's centre-of-mesh is offset from the tag-detected pose.
_GRASP_XY_OFFSET_PER_OBJECT: dict[str, tuple[float, float]] = {
    "green_block": (-0.005, -0.01),
    "blue_block": (-0.04, 0.015),
    "red_block": (0.0, 0.0),
}
# Per-object world-frame xy offset added to the storage box position when
# placing each object. Triangle layout so the three blocks land in clearly
# separated quadrants of the box rather than along the same line.
_DROP_XY_OFFSET_PER_OBJECT: dict[str, tuple[float, float]] = {
    "green_block": (-0.05, 0.04),
    "blue_block": (0.02, 0.0),
    "red_block": (0.03, 0.04),
}

# Success check = the evaluation's ``success`` term (``toys_in_box`` in eval/toy_blocks_collection_eval.py
# and in the task configuration): every block root inside the storage-box footprint shrunk by 1 cm, in the
# box's own frame, and 0-11 cm above the box root (the box bottom). The ranges are in the box frame; the
# box is yawed by 90 degrees, so box x is world y. An episode is recorded only when it passes this test
# shrunk by a further ``_SUCCESS_MARGIN`` at the walls (both sides in x and y) and at the top (z upper
# bound), so no recorded demonstration ends with a block on the rim or just outside a wall, which the
# evaluation would grade as a failure. The z lower bound gets no margin: a block lying on the box floor has
# its root only the floor thickness above the box root (the triangle measured 0.0049-0.0050 m in Isaac
# Sim 5.1), so a margin there rejected correctly placed blocks at random.
# (The original state machine checked +-12 cm in world x/y and +-8 cm in z around the box root: it accepted
# blocks up to 1.5 cm outside the box's side walls and rejected none on the rim.)
_EVAL_SUCCESS_X_RANGE = (-0.1425, 0.1332)
_EVAL_SUCCESS_Y_RANGE = (-0.0959, 0.0932)
_EVAL_SUCCESS_Z_RANGE = (0.0, 0.11)
_SUCCESS_MARGIN = 0.005

# Early failure: once the arm has moved on to the next block, every block placed before it must still be
# in the box (plain evaluation ranges, no margin). Checked from this many steps into the next block's
# first phase on, so a block dropped at the end of the previous phase has landed.
_EARLY_FAILURE_GRACE_STEPS = 30
# Env-local z (m) below which a block has fallen off the table (table top ~0.364, box bottom ~0.363).
_TABLE_FALL_Z = 0.25

# Optional adaptive phases (collection profile ``"state_machine": {"adaptive_phases": true}``): the travel
# phases below end as soon as the hand has reached its target and stopped in every env, instead of
# running for their fixed duration. A fixed duration keeps the arm standing still for the rest of the
# phase, and such pauses give the policy identical observations with different next actions ("wait" or
# "go"). Phase indices: 0 hover (second and third block only: the first block's hover is a timed
# interpolation from the start pose, so it has no pause), 1 approach, 4 move above box, 5 lower. The hover
# of the second and third block was the longest pause: the hand arrives above the block within about a
# second and then stood still for the rest of its 250 steps. The fixed durations stay the upper bound.
_ADAPTIVE_PHASES = (0, 1, 4, 5)
_ADAPTIVE_POS_TOL = 0.01  # m, hand to target
_ADAPTIVE_ROT_TOL = 0.1  # rad, hand orientation to target (the hover also turns the hand to the next block)
_ADAPTIVE_SPEED_TOL = 0.03  # m/s, hand linear speed
_ADAPTIVE_HOLD_STEPS = 5  # consecutive steps at the target before the phase ends
_ADAPTIVE_MIN_STEPS = 15  # never end a phase earlier than this

# Optional pushes (collection profile ``"state_machine": {"perturbation_cm": 1.5, "perturbation_prob": 0.5}``):
# recovery demonstrations. In a travel phase, with probability ``perturbation_prob``, the hand is pushed off
# its path: the executed action aims at the target plus an offset that rises and falls as a half sine (peak
# 0.5-1 x ``perturbation_cm`` sideways in a random direction per env, plus up to 0.5 x upward, never down),
# while ``label_action`` keeps the action toward the true target. The recorder stores ``label_action``, so
# the dataset shows the hand off its path together with the action that brings it back (DART, Laskey et al.,
# CoRL 2017). Pure scripted demonstrations never leave the ideal path, so a policy that drifts a centimetre
# has no example of how to recover. The push is planned once per phase for all envs together (the envs run
# in lockstep), starts in the first ``_PUSH_MAX_START`` steps of the phase and ends at least
# ``_PUSH_END_MARGIN`` steps before the phase's fixed duration, so it never reaches into the grasp or the
# release. Adaptive phases do not end while a push is under way.
_PUSH_PHASES = (0, 1, 4, 5)  # hover, approach, move above box, lower
_PUSH_STEPS = (30, 60)  # duration range of one push, steps (0.5-1 s at 60 Hz)
_PUSH_MIN_STEPS = 20  # skip the push when the phase leaves less room than this
_PUSH_MAX_START = 20
_PUSH_END_MARGIN = 5

# Optional grasp retries (collection profile ``"state_machine": {"retry_prob": 1.0}``): demonstrations of a
# failed grasp and its correction. A scripted grasp almost never fails, so a policy trained on it has never
# seen what to do after closing the gripper beside a block; in rollouts it then lifts the empty gripper and
# carries on. In a share ``retry_prob`` of the rounds, one block (chosen at random, the same for all envs: they
# run in lockstep) gets a deliberately missed first grasp, as a policy misses: the executed approach and
# close go down to the normal grasp height but beside the block, so the fingers close next to it and may
# brush and nudge it. (A miss that closes in the air above the block is not used: policies do not fail that
# way.) ``_RETRY_CHECK_STEPS`` into the lift the state machine looks: if the block has not risen and the
# fingers closed on nothing, the arm opens the gripper and backs off to ``_RETRY_BACKOFF_Z`` above the block's
# current position (re-aiming at its current yaw), then approaches, grasps and lifts again with the normal
# phases.
# Labels (what the recorder stores, see ``_retry_label``): the action an attentive demonstrator would take in
# each recorded state, not the scripted miss. During the missed approach and close: move toward the true
# grasp with the gripper kept OPEN, so the dataset never shows closing while misaligned. From the start of
# the lift (the fingers have closed on nothing): open and back off, which the back-off then does. The miss
# itself, the empty fingers, the back-off and the second grasp are what the dataset shows. An env whose
# deliberate miss grasped the block after all ("not missed") cannot show a retry: it is not recorded. One
# retry per episode keeps the demonstration well inside the 60 s evaluation episode (about 4 s longer).
# Miss offset per block, m: signed range along the block's grasp axis, the horizontal direction at
# (block yaw + ``_GRASP_YAW_OFFSET_PER_OBJECT``). That is the hand's local x without the yaw jitter, i.e. across
# the closing direction of the fingers, and it is fixed to the block: it turns with the block's yaw. Each block
# is missed on one side only, the one where it reaches less far from the grasp point. Missing on the long side
# too would take 6-8 cm, close to the smallest distance between two block centres (8 cm).
# How the numbers were measured (Isaac Sim 5.1, 2026-12-25, 48 attempts with hand and block poses logged at every
# step): the block's USD mesh, placed at its simulated pose when the fingers start to close in a normal grasp,
# expressed in the hand frame. It reaches past the grasp point, on the short side / on the long side, by
#   green (bridge)    at most 1.0 cm (-) / 4.6 cm (+)
#   blue (cylinder)   typically 2.8, at most 4.4 cm (-, the end with the root) / 5.7 cm (+)
#   red (triangle)    at most 3.2 cm (+) / 5.1 cm (-)
# A finger is about 2 cm wide, so it clears the block from (short side + 1 cm) on; the ranges start 0.6-1 cm
# beyond that. The former 3-4.5 cm on a random side for every block still grasped blue 16 times out of 16.
# Blue has 1 cm more: the hand can stop up to 1 cm short of the offset, and at 6-7 cm a finger then touched the end
# of the cylinder in 7 of 32 logged misses and set it rolling, by up to 50 cm. A cylinder that rolls off the table
# ends the round for every env (2 of the first 3 blue rounds of the recording).
_RETRY_SIDE_M: dict[str, tuple[float, float]] = {
    "green_block": (-0.040, -0.030),
    "blue_block": (-0.078, -0.070),
    "red_block": (0.048, 0.060),
}
_RETRY_CHECK_STEPS = 30  # lift steps before the state machine checks the grasp (0.5 s at 60 Hz)
_RETRY_LIFTED_M = 0.015  # block risen more than this since the close: grasped
_RETRY_HOLDING_GAP_M = 0.01  # finger gap wider than this at the check: something is between the fingers
# Back off to this height above the block's root before the second approach, m. All targets here are for the
# ``panda_hand`` body, and the fingertips are 11.3 cm below it (measured: hand height above the table with the
# fingertips resting on it). The highest block top is 3.5 cm above its root (red; green 3.4, blue 1.5), so 0.20
# leaves the fingertips at least 5 cm above the block. The former 0.10 left them on the table, where re-aiming
# pushed the block by several cm and every retry of the red block failed.
_RETRY_BACKOFF_Z = 0.20
_RETRY_BACKOFF_STEPS = 90  # longest back-off; it ends earlier once the hand is there and at rest
_RETRY_BACKOFF_POS_TOL = 0.015  # m
_RETRY_BACKOFF_SPEED_TOL = 0.05  # m/s
# The second approach ends once no env's hand has gone lower by more than this per step, m, for
# ``_ADAPTIVE_HOLD_STEPS`` steps: the hand has stopped (fingertips on the table, or the hand on a tall block).
# It starts 10 cm lower than a first approach, so it is down after 50-65 of the phase's 100 steps, and the
# grasp target lies below what the hand can reach, so the pose test of the adaptive phases never ends it. Kept
# pressing for the rest of the phase, the hand slid sideways and a finger pushed the red block by up to 4.7 cm.
# On the logged trajectories any value from 0.1 to 0.5 mm ends the phase at the same step (+- 1).
_RETRY_DESCENT_TOL = 0.0003
_FRANKA_FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")

_FRANKA_REST_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -math.pi / 4.0,
    "panda_joint3": 0.0,
    "panda_joint4": -3.0 * math.pi / 4.0,
    "panda_joint5": 0.0,
    "panda_joint6": math.pi / 2.0,
    "panda_joint7": math.pi / 4.0,
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}

# Per-object phase durations: hover, approach, grasp, lift, move_above_box, lower, release/retreat
_PHASE_DURATIONS_PER_OBJECT = (250, 100, 30, 100, 250, 50, 30)
_PHASES_PER_OBJECT = len(_PHASE_DURATIONS_PER_OBJECT)


def _constant_gripper(num_envs: int, device: torch.device, value: float) -> torch.Tensor:
    return torch.full((num_envs, 1), value, device=device)


def _clamp_delta(delta: torch.Tensor, max_norm: float = _MAX_CARTESIAN_DELTA) -> torch.Tensor:
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    scale = torch.clamp(max_norm / norm, max=1.0)
    return delta * scale


def _shortest_quat(quat: torch.Tensor) -> torch.Tensor:
    return torch.where(quat[:, 0:1] < 0.0, -quat, quat)


def _retreat_xy_toward(
    target_pos_w: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    distance: float,
) -> torch.Tensor:
    """Pull ``target_pos_w`` xy toward ``anchor_pos_w`` by ``distance`` metres."""
    out = target_pos_w.clone()
    delta_xy = out[:, :2] - anchor_pos_w[:, :2]
    norm = torch.linalg.norm(delta_xy, dim=-1, keepdim=True).clamp_min(1e-6)
    out[:, :2] -= distance * (delta_xy / norm)
    return out


def _miss_offset_w(block_yaw: torch.Tensor, grasp_yaw_offset: float, distance: torch.Tensor) -> torch.Tensor:
    """(num_envs, 3) horizontal world offset: ``distance`` (signed, m) along the grasp axis of blocks at ``block_yaw``."""
    angle = block_yaw + grasp_yaw_offset
    return torch.stack((distance * torch.cos(angle), distance * torch.sin(angle), torch.zeros_like(distance)), dim=-1)


def _descent_stopped(lowest_z: torch.Tensor, z: torch.Tensor, tol: float) -> bool:
    """True when no env's hand went more than ``tol`` below its lowest height so far (all envs share one timeline)."""
    return bool(((lowest_z - z) < tol).all().item())


def _yaw_from_quat_wxyz(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world z) from a (w, x, y, z) quaternion."""
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def _blocks_in_box(env, object_names, margin: float = 0.0) -> torch.Tensor:
    """(num_envs,) bool: every named block passes the evaluation's in-box test, shrunk by ``margin``."""
    box = env.scene[_STORAGE_BOX_NAME]
    box_pos_w = box.data.root_pos_w
    box_quat_w = box.data.root_quat_w
    inside = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    # (range, margin at the low end, margin at the high end) per box axis; no margin at the box floor.
    limits = (
        (_EVAL_SUCCESS_X_RANGE, margin, margin),
        (_EVAL_SUCCESS_Y_RANGE, margin, margin),
        (_EVAL_SUCCESS_Z_RANGE, 0.0, margin),
    )
    for obj_name in object_names:
        offset = quat_apply_inverse(box_quat_w, env.scene[obj_name].data.root_pos_w - box_pos_w)
        for axis, ((low, high), low_margin, high_margin) in enumerate(limits):
            inside &= (offset[:, axis] > low + low_margin) & (offset[:, axis] < high - high_margin)
    return inside


def _find_body_index(robot, body_name: str) -> int:
    if hasattr(robot, "find_bodies"):
        body_ids, _ = robot.find_bodies(body_name)
        if len(body_ids) > 0:
            return int(body_ids[0])

    body_names = getattr(robot.data, "body_names", None)
    if body_names is not None and body_name in body_names:
        return body_names.index(body_name)

    return -1


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class ToyBlocksCollectionStateMachine(StateMachineBase):
    """Scripted Franka policy for collecting toy blocks into a storage box.

    Picks up green_block, blue_block, and red_block sequentially and places
    each into the storage_box.  Each object goes through 7 phases:

    0. Move above object
    1. Approach down to object
    2. Close gripper to grasp
    3. Lift object upward
    4. Move above storage box
    5. Lower and release
    6. Retreat upward

    The action vector is ``[panda_joint1, ..., panda_joint7, gripper]``.
    """

    # The last term is the longest grasp retry: the back-off plus a second approach, grasp and lift.
    MAX_STEPS: int = (
        len(_OBJECT_NAMES) * sum(_PHASE_DURATIONS_PER_OBJECT) + 100
        + _RETRY_CHECK_STEPS + _RETRY_BACKOFF_STEPS + sum(_PHASE_DURATIONS_PER_OBJECT[1:4])
    )

    def __init__(self) -> None:
        self._step_count: int = 0
        self._episode_done: bool = False
        self._ee_body_idx: int = -1
        self._jacobi_body_idx: int = -1
        self._arm_joint_ids: list[int] = []
        self._jacobi_joint_ids: list[int] = []
        self._rest_joint_pos: torch.Tensor | None = None
        self._rest_ee_pos_w: torch.Tensor | None = None
        self._initial_ee_pos_w: torch.Tensor | None = None
        self._gripper_down_yaw_w: torch.Tensor | None = None
        self._gripper_down_yaw_offset_w: torch.Tensor | None = None
        self._current_object_idx: int = 0
        self._event: int = 0
        self._events_dt: list[int] = list(_PHASE_DURATIONS_PER_OBJECT) * len(_OBJECT_NAMES)
        self._adaptive_phases: bool = False
        self._steps_at_target: int = 0
        self._push_size_m: float = 0.0
        self._push_prob: float = 0.0
        self._push_start: int = -1  # step of the current phase where its push starts; -1: no push in this phase
        self._push_end: int = -1
        self._push_peak: torch.Tensor | None = None  # (num_envs, 3) offset at the middle of the push, m
        self._finger_joint_ids: list[int] = []
        self._retry_prob: float = 0.0
        self._retry_block: int = -1  # index of this round's block with a missed first grasp; -1: none
        self._retry_stage: int = 0  # 0 before the check, 1 backing off, 2 after the back-off
        self._backoff_steps: int = 0
        self._approach_lowest_z: torch.Tensor | None = None  # (num_envs,) lowest hand height of the second approach
        self._miss_offset: torch.Tensor | None = None  # (num_envs, 3) aim offset of the missed grasp, m
        self._block_z_at_close: torch.Tensor | None = None  # (num_envs,) block height when the close started
        self._not_missed: torch.Tensor | None = None  # (num_envs,) bool: the deliberate miss grasped the block
        self._check_rise: torch.Tensor | None = None  # (num_envs,) block rise at the check, m (attempt log)
        self._check_gap: torch.Tensor | None = None  # (num_envs,) finger gap at the check, m (attempt log)
        self._num_envs: int = 0
        # The action toward the true target, for the recorder when pushes or retries are on (None when off).
        self.label_action: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def setup(self, env) -> None:
        # Options of a collection profile (simulator.datagen.collection_profile), if one was applied.
        options = getattr(env.cfg, "state_machine_options", None) or {}
        self._adaptive_phases = bool(options.get("adaptive_phases", False))
        if self._adaptive_phases:
            print("[ToyBlocksCollectionStateMachine] adaptive phases on: travel phases end once the hand is at its target.")
        self._push_size_m = float(options.get("perturbation_cm", 0.0)) / 100.0
        self._push_prob = float(options.get("perturbation_prob", 0.5)) if self._push_size_m > 0.0 else 0.0
        if self.perturbs_actions:
            print(
                f"[ToyBlocksCollectionStateMachine] pushes on: up to {self._push_size_m * 100:.1f} cm in "
                f"{self._push_prob:.0%} of the travel phases; the recorder stores the unpushed action."
            )
        self._retry_prob = float(options.get("retry_prob", 0.0))
        if self._retry_prob > 0.0:
            print(
                f"[ToyBlocksCollectionStateMachine] grasp retries on: in {self._retry_prob:.0%} of the rounds one "
                "block's first grasp misses on purpose and the arm grasps it again; the recorder stores the "
                "action toward the true grasp during the miss."
            )
        self._num_envs = env.num_envs
        robot = env.scene["robot"]
        self._ee_body_idx = _find_body_index(robot, _EE_BODY_NAME)
        joint_names = list(robot.data.joint_names)
        missing = [j for j in _FRANKA_ARM_JOINT_NAMES + _FRANKA_FINGER_JOINT_NAMES if j not in joint_names]
        if missing:
            raise ValueError(f"Missing Franka joints {missing} in {joint_names}")
        self._arm_joint_ids = [joint_names.index(j) for j in _FRANKA_ARM_JOINT_NAMES]
        self._finger_joint_ids = [joint_names.index(j) for j in _FRANKA_FINGER_JOINT_NAMES]

        if self._ee_body_idx < 0:
            raise ValueError(f"Could not find body '{_EE_BODY_NAME}' in Franka.")
        if robot.is_fixed_base:
            self._jacobi_body_idx = self._ee_body_idx - 1
            self._jacobi_joint_ids = self._arm_joint_ids
        else:
            self._jacobi_body_idx = self._ee_body_idx
            self._jacobi_joint_ids = [jid + 6 for jid in self._arm_joint_ids]

        self._rest_joint_pos = torch.zeros(env.num_envs, len(joint_names), device=env.device)
        for idx, name in enumerate(joint_names):
            if name in _FRANKA_REST_JOINT_POS:
                self._rest_joint_pos[:, idx] = _FRANKA_REST_JOINT_POS[name]

        robot.write_joint_state_to_sim(
            position=self._rest_joint_pos,
            velocity=torch.zeros_like(self._rest_joint_pos),
        )
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        self._rest_ee_pos_w = self._ee_pos_w(robot).clone()

    def success_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: which envs completed the task, by the evaluation's test with a safety margin.

        In a round with a grasp retry, an env also needs the retry to have happened and its deliberate miss
        to have missed: otherwise its episode does not show the correction it was planned for.
        """
        ok = _blocks_in_box(env, _OBJECT_NAMES, margin=_SUCCESS_MARGIN)
        if self._retry_block >= 0:
            if self._retry_stage != 2:
                return torch.zeros_like(ok)
            if self._not_missed is not None:
                ok &= ~self._not_missed
        return ok

    def check_success(self, env) -> bool:
        """True when every env completed the task."""
        return bool(self.success_mask(env).all().item())

    def failed_mask(self, env) -> torch.Tensor:
        """(num_envs,) bool: envs whose attempt can no longer succeed (a block placed earlier left the box).

        Only blocks the arm has finished with (index < current) are tested, and only from
        ``_EARLY_FAILURE_GRACE_STEPS`` into the next block's first phase, so a block that is still
        landing is never flagged. ``scripts/datagen/generate.py`` ends a round early once every env
        has failed, which saves the time of the remaining blocks.
        """
        failed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        if self._episode_done:
            return failed
        # A block below the table top has fallen off the table (generate.py's own fall check uses world
        # z < 0, which a block lying on the floor of this scene never reaches).
        for obj_name in _OBJECT_NAMES:
            z = env.scene[obj_name].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
            failed |= z < _TABLE_FALL_Z
        n_placed = self._current_object_idx
        if n_placed == 0:
            return failed
        if self._event % _PHASES_PER_OBJECT == 0 and self._step_count < _EARLY_FAILURE_GRACE_STEPS:
            return failed
        return failed | ~_blocks_in_box(env, _OBJECT_NAMES[:n_placed], margin=0.0)

    def check_early_failure(self, env) -> bool:
        """True if any env already failed (see :meth:`failed_mask`)."""
        return bool(self.failed_mask(env).any().item())

    def pre_step(self, env) -> None:
        pass

    @property
    def _second_approach(self) -> bool:
        """True during the approach after the back-off of a missed grasp."""
        return (
            self._retry_stage == 2
            and self._current_object_idx == self._retry_block
            and self._event % _PHASES_PER_OBJECT == 1
        )

    def _update_target_reached(self, env, target_pos_w: torch.Tensor, target_quat_w: torch.Tensor) -> None:
        """Adaptive phases: count consecutive steps at which the hand is at its target pose and at rest in every env."""
        if self._retry_stage == 1:
            # The back-off always ends once the hand is there (it is short; a fixed length would leave a pause).
            robot = env.scene["robot"]
            error = torch.linalg.norm(target_pos_w - self._ee_pos_w(robot), dim=-1)
            rot_error = torch.linalg.norm(
                axis_angle_from_quat(_shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))), dim=-1
            )
            speed = torch.linalg.norm(robot.data.body_lin_vel_w[:, self._ee_body_idx, :], dim=-1)
            there = (error < _RETRY_BACKOFF_POS_TOL) & (rot_error < _ADAPTIVE_ROT_TOL) & (speed < _RETRY_BACKOFF_SPEED_TOL)
            self._steps_at_target = self._steps_at_target + 1 if bool(there.all().item()) else 0
            return
        phase = self._event % _PHASES_PER_OBJECT
        if self._second_approach:
            z = self._ee_pos_w(env.scene["robot"])[:, 2].clone()
            if self._step_count == 0 or self._approach_lowest_z is None:
                self._approach_lowest_z = z
                self._steps_at_target = 0
                return
            stopped = _descent_stopped(self._approach_lowest_z, z, _RETRY_DESCENT_TOL)
            self._steps_at_target = self._steps_at_target + 1 if stopped else 0
            self._approach_lowest_z = torch.minimum(self._approach_lowest_z, z)
            return
        adaptive = self._adaptive_phases and phase in _ADAPTIVE_PHASES and not (phase == 0 and self._current_object_idx == 0)
        if not adaptive or self._push_pending():
            self._steps_at_target = 0
            return
        robot = env.scene["robot"]
        error = torch.linalg.norm(target_pos_w - self._ee_pos_w(robot), dim=-1)
        rot_error = torch.linalg.norm(
            axis_angle_from_quat(_shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))), dim=-1
        )
        speed = torch.linalg.norm(robot.data.body_lin_vel_w[:, self._ee_body_idx, :], dim=-1)
        at_target = (error < _ADAPTIVE_POS_TOL) & (rot_error < _ADAPTIVE_ROT_TOL) & (speed < _ADAPTIVE_SPEED_TOL)
        self._steps_at_target = self._steps_at_target + 1 if bool(at_target.all().item()) else 0

    # ------------------------------------------------------------------
    # Pushes (recovery demonstrations)
    # ------------------------------------------------------------------

    @property
    def perturbs_actions(self) -> bool:
        """True when pushes or grasp retries are on: the executed action then differs from ``label_action``
        while a push or a deliberate miss is under way."""
        return self._pushes_on or self._retry_prob > 0.0

    @property
    def _pushes_on(self) -> bool:
        return self._push_size_m > 0.0 and self._push_prob > 0.0

    def _push_pending(self) -> bool:
        """True from the start of the current phase until its push (if any) has ended."""
        return self._push_start >= 0 and self._step_count < self._push_end

    def _plan_push(self, num_envs: int, device, dtype) -> None:
        """At the first step of a phase: decide whether, when and where this phase's push happens."""
        self._push_start = self._push_end = -1
        phase = self._event % _PHASES_PER_OBJECT
        if not self._pushes_on or phase not in _PUSH_PHASES:
            return
        if phase == 1 and self._current_object_idx == self._retry_block:
            return  # the approaches of a retried block carry the miss and the retry; a push would blur both
        if torch.rand(1).item() >= self._push_prob:
            return
        room = self._events_dt[self._event] - _PUSH_END_MARGIN
        steps = min(int(torch.randint(_PUSH_STEPS[0], _PUSH_STEPS[1] + 1, (1,)).item()), room)
        if steps < _PUSH_MIN_STEPS:
            return
        start = int(torch.randint(0, min(_PUSH_MAX_START, room - steps) + 1, (1,)).item())
        angle = torch.rand(num_envs, device=device, dtype=dtype) * (2.0 * math.pi)
        sideways = self._push_size_m * (0.5 + 0.5 * torch.rand(num_envs, device=device, dtype=dtype))
        upward = self._push_size_m * 0.5 * torch.rand(num_envs, device=device, dtype=dtype)
        self._push_peak = torch.stack((sideways * torch.cos(angle), sideways * torch.sin(angle), upward), dim=-1)
        self._push_start, self._push_end = start, start + steps

    def _push_offset(self) -> torch.Tensor | None:
        """(num_envs, 3) world-frame offset of the executed target at this step, or None outside a push."""
        if self._push_peak is None or not (self._push_start <= self._step_count < self._push_end):
            return None
        fraction = (self._step_count - self._push_start) / (self._push_end - self._push_start)
        return math.sin(math.pi * fraction) * self._push_peak

    # ------------------------------------------------------------------
    # Grasp retries (demonstrations of a failed grasp and its correction)
    # ------------------------------------------------------------------

    def _plan_miss(self, obj_name: str, obj_quat_w: torch.Tensor) -> None:
        """At the start of the retried block's first approach: where each env's grasp will miss.

        Only sideways, at the normal grasp height: the fingers close along the hand's local y axis, and the
        offset is along the block's grasp axis (the hand's local x, see ``_RETRY_SIDE_M``), so they come down
        beside the block's shorter side (and may brush it) instead of landing on top of it.
        """
        block_yaw = _yaw_from_quat_wxyz(obj_quat_w)
        distance = torch.empty_like(block_yaw).uniform_(*_RETRY_SIDE_M[obj_name])
        self._miss_offset = _miss_offset_w(block_yaw, _GRASP_YAW_OFFSET_PER_OBJECT.get(obj_name, 0.0), distance)

    def _check_grasp(self, env, obj_pos_w: torch.Tensor) -> None:
        """``_RETRY_CHECK_STEPS`` into the lift of the missed grasp: note which envs did grasp, start the back-off."""
        robot = env.scene["robot"]
        z_at_close = self._block_z_at_close if self._block_z_at_close is not None else obj_pos_w[:, 2]
        self._check_rise = obj_pos_w[:, 2] - z_at_close
        self._check_gap = robot.data.joint_pos[:, self._finger_joint_ids].sum(dim=-1)
        self._not_missed = (self._check_rise > _RETRY_LIFTED_M) | (self._check_gap > _RETRY_HOLDING_GAP_M)
        self._retry_stage = 1
        self._backoff_steps = 0
        self._steps_at_target = 0
        # Re-aim at the block's current yaw: the missed grasp may have turned it.
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None

    def attempt_info(self) -> list[dict] | None:
        """Per env, how this round's grasp retry went, for the attempt log (None when retries are off)."""
        if self._retry_prob <= 0.0:
            return None
        rows = []
        for env_id in range(self._num_envs):
            if self._retry_block < 0:
                rows.append({"retry_block": None})
                continue

            def value(tensor, cast):
                return None if tensor is None else cast(tensor[env_id].item())

            missed = value(self._not_missed, bool)
            rows.append(
                {
                    "retry_block": _OBJECT_NAMES[self._retry_block],
                    "retry_miss": None if self._miss_offset is None else "side",
                    "retry_missed": None if missed is None else not missed,
                    "retry_done": self._retry_stage == 2,
                    "retry_block_rise_m": value(self._check_rise, lambda v: round(float(v), 4)),
                    "retry_finger_gap_m": value(self._check_gap, lambda v: round(float(v), 4)),
                }
            )
        return rows

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]

        device = env.device
        num_envs = env.num_envs

        obj_name = _OBJECT_NAMES[self._current_object_idx]
        obj_pos_w = env.scene[obj_name].data.root_pos_w.clone()
        obj_quat_w = env.scene[obj_name].data.root_quat_w.clone()
        box_pos_w = env.scene[_STORAGE_BOX_NAME].data.root_pos_w.clone()
        robot_root_pos_w = robot.data.root_pos_w.clone()

        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()

        phase_in_cycle = self._event % _PHASES_PER_OBJECT

        # Grasp retry: the missed first grasp of this round's retried block, then the back-off.
        retried_block = self._current_object_idx == self._retry_block
        missing = retried_block and self._retry_stage == 0
        if missing and phase_in_cycle == 2 and self._step_count == 0:
            self._block_z_at_close = obj_pos_w[:, 2].clone()
        if missing and phase_in_cycle == 3 and self._step_count == _RETRY_CHECK_STEPS:
            self._check_grasp(env, obj_pos_w)
        backing_off = retried_block and self._retry_stage == 1

        target_quat_w = self._gripper_down_quat_w(
            obj_quat_w,
            num_envs,
            device,
            obj_quat_w.dtype,
            #yaw_offset=_GRASP_YAW_OFFSET,
            yaw_offset=_GRASP_YAW_OFFSET_PER_OBJECT.get(obj_name, 0.0),
            jitter_range=_GRIPPER_DOWN_YAW_OFFSET_RANGE_PER_OBJECT.get(obj_name, _GRIPPER_DOWN_YAW_OFFSET_RANGE),
        )

        grasp_anchor_w = _retreat_xy_toward(
            obj_pos_w,
            robot_root_pos_w,
            _GRASP_RETREAT_PER_OBJECT.get(obj_name, 0.0),
        )
        grasp_dx, grasp_dy = _GRASP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        grasp_anchor_w[:, 0] += grasp_dx
        grasp_anchor_w[:, 1] += grasp_dy

        drop_dx, drop_dy = _DROP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        drop_pos_w = box_pos_w.clone()
        drop_pos_w[:, 0] += drop_dx
        drop_pos_w[:, 1] += drop_dy

        # Back-off point: above where the block is now, ready for a second, vertical approach.
        backoff_pos_w = grasp_anchor_w.clone()
        backoff_pos_w[:, 2] = obj_pos_w[:, 2] + _RETRY_BACKOFF_Z

        if backing_off:
            target_pos_w = backoff_pos_w
            gripper_cmd = _constant_gripper(num_envs, device, _GRIPPER_OPEN)
        elif phase_in_cycle == 0:
            target_pos_w, gripper_cmd = self._phase_move_above_object(obj_pos_w, num_envs, device)
        elif phase_in_cycle == 1:
            target_pos_w, gripper_cmd = self._phase_approach_object(grasp_anchor_w, num_envs, device)
        elif phase_in_cycle == 2:
            target_pos_w, gripper_cmd = self._phase_grasp(
                grasp_anchor_w,
                num_envs,
                device,
                z_offset=_GRASP_Z_AT_CLOSE_PER_OBJECT.get(obj_name, 0.0),
            )
        elif phase_in_cycle == 3:
            target_pos_w, gripper_cmd = self._phase_lift(obj_pos_w, num_envs, device)
        elif phase_in_cycle == 4:
            target_pos_w, gripper_cmd = self._phase_move_above_box(drop_pos_w, num_envs, device)
        elif phase_in_cycle == 5:
            target_pos_w, gripper_cmd = self._phase_lower_to_release(drop_pos_w, num_envs, device)
        else:
            target_pos_w, gripper_cmd = self._phase_retreat(drop_pos_w, num_envs, device)

        if self._step_count == 0 and not backing_off:
            self._plan_push(num_envs, device, target_pos_w.dtype)
            if missing and phase_in_cycle == 1:
                self._plan_miss(obj_name, obj_quat_w)
        self._update_target_reached(env, target_pos_w, target_quat_w)
        action = self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)
        if not self.perturbs_actions:
            self.label_action = None
            return action
        # The recorder stores this action toward the true target; the executed one may be pushed or miss.
        self.label_action = action
        missing_now = missing and not backing_off
        if missing_now and phase_in_cycle in (1, 2) and self._miss_offset is not None:
            # The missed approach and close: the label moves toward the true grasp and keeps the gripper open
            # (closing while misaligned is the failure the data must not teach); the executed action goes down
            # beside the block and closes there.
            open_cmd = _constant_gripper(num_envs, device, _GRIPPER_OPEN)
            self.label_action = self._joint_position_franka_action(env, target_pos_w, target_quat_w, open_cmd)
            offset = self._miss_offset
            push = self._push_offset()
            if push is not None:
                offset = offset + push
            return self._joint_position_franka_action(env, target_pos_w + offset, target_quat_w, gripper_cmd)
        if missing_now and phase_in_cycle == 3:
            # The fingers have closed on nothing: the label already opens and backs off; the executed action
            # lifts until the check notices, as a demonstrator needs a moment to see the block stay behind.
            open_cmd = _constant_gripper(num_envs, device, _GRIPPER_OPEN)
            self.label_action = self._joint_position_franka_action(env, backoff_pos_w, target_quat_w, open_cmd)
            return action
        offset = None if backing_off else self._push_offset()
        if offset is None:
            return action
        return self._joint_position_franka_action(env, target_pos_w + offset, target_quat_w, gripper_cmd)

    # ------------------------------------------------------------------
    # Phase helpers
    # ------------------------------------------------------------------

    def _phase_move_above_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _HOVER_Z_OFFSET
        if self._initial_ee_pos_w is not None:
            denom = max(self._events_dt[self._event] - 1, 1)
            alpha = min(self._step_count / denom, 1.0)
            target = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_approach_object(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _GRASP_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    def _phase_grasp(self, obj_pos_w, num_envs, device, z_offset: float):
        target = obj_pos_w.clone()
        target[:, 2] += z_offset
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lift(self, obj_pos_w, num_envs, device):
        target = obj_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_move_above_box(self, box_pos_w, num_envs, device):
        target = box_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_lower_to_release(self, box_pos_w, num_envs, device):
        target = box_pos_w.clone()
        target[:, 2] += _RELEASE_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_CLOSE)

    def _phase_retreat(self, box_pos_w, num_envs, device):
        target = box_pos_w.clone()
        target[:, 2] += _LIFT_Z_OFFSET
        return target, _constant_gripper(num_envs, device, _GRIPPER_OPEN)

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------

    def advance(self) -> None:
        if self._episode_done:
            return

        if self._retry_stage == 1:
            # Back-off after the missed grasp; then the normal approach, grasp and lift of the same block again.
            self._backoff_steps += 1
            there = self._backoff_steps >= _ADAPTIVE_MIN_STEPS and self._steps_at_target >= _ADAPTIVE_HOLD_STEPS
            if self._backoff_steps >= _RETRY_BACKOFF_STEPS or there:
                self._retry_stage = 2
                self._event = self._current_object_idx * _PHASES_PER_OBJECT + 1
                self._step_count = 0
                self._steps_at_target = 0
            return

        self._step_count += 1
        reached_early = (
            (self._adaptive_phases or self._second_approach)
            and (self._event % _PHASES_PER_OBJECT) in _ADAPTIVE_PHASES
            and self._step_count >= _ADAPTIVE_MIN_STEPS
            and self._steps_at_target >= _ADAPTIVE_HOLD_STEPS
        )
        if self._step_count < self._events_dt[self._event] and not reached_early:
            return

        self._event += 1
        self._step_count = 0
        self._steps_at_target = 0

        if self._event >= len(self._events_dt):
            self._episode_done = True
            return

        new_obj_idx = self._event // _PHASES_PER_OBJECT
        if new_obj_idx != self._current_object_idx:
            self._current_object_idx = new_obj_idx
            self._initial_ee_pos_w = None
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None

    def reset(self) -> None:
        self._step_count = 0
        self._steps_at_target = 0
        self._push_start = self._push_end = -1
        self._push_peak = None
        self.label_action = None
        # Grasp retry of the new round: which block (the same for every env), if any.
        retry = self._retry_prob > 0.0 and torch.rand(1).item() < self._retry_prob
        self._retry_block = int(torch.randint(0, len(_OBJECT_NAMES), (1,)).item()) if retry else -1
        self._retry_stage = 0
        self._backoff_steps = 0
        self._approach_lowest_z = None
        self._miss_offset = None
        self._block_z_at_close = None
        self._not_missed = None
        self._check_rise = None
        self._check_gap = None
        self._episode_done = False
        self._event = 0
        self._current_object_idx = 0
        self._initial_ee_pos_w = None
        self._gripper_down_yaw_w = None
        self._gripper_down_yaw_offset_w = None

    # ------------------------------------------------------------------
    # IK / control helpers (same as CupStackingStateMachine)
    # ------------------------------------------------------------------

    def _ee_pos_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_pos_w[:, body_idx, :]

    def _ee_quat_w(self, robot) -> torch.Tensor:
        body_idx = self._ee_body_idx if self._ee_body_idx >= 0 else -1
        return robot.data.body_quat_w[:, body_idx, :]

    def _joint_position_franka_action(
        self,
        env,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        root_quat_inv = quat_inv(root_quat_w)

        target_pos_root = quat_apply(root_quat_inv, target_pos_w - root_pos_w)
        ee_pos_root = quat_apply(root_quat_inv, self._ee_pos_w(robot) - root_pos_w)
        delta_pos_root = _clamp_delta(target_pos_root - ee_pos_root)

        delta_quat_w = _shortest_quat(quat_mul(target_quat_w, quat_inv(self._ee_quat_w(robot))))
        delta_rot_w = axis_angle_from_quat(delta_quat_w)
        delta_rot_root = _clamp_delta(quat_apply(root_quat_inv, delta_rot_w), _MAX_ROT_DELTA)

        pose_delta_root = torch.cat([delta_pos_root, delta_rot_root], dim=-1)
        joint_pos_target = self._arm_joint_pos(robot) + self._compute_delta_joint_pos(
            pose_delta_root, self._ee_jacobian_root(robot)
        )
        joint_pos_target = self._clamp_arm_joint_pos(robot, joint_pos_target)
        return torch.cat([joint_pos_target, gripper_cmd], dim=-1)

    def _arm_joint_pos(self, robot) -> torch.Tensor:
        if not self._arm_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")
        return robot.data.joint_pos[:, self._arm_joint_ids]

    def _ee_jacobian_root(self, robot) -> torch.Tensor:
        if self._jacobi_body_idx < 0 or not self._jacobi_joint_ids:
            raise RuntimeError("setup() must run before requesting actions.")

        jacobian = robot.root_physx_view.get_jacobians()[
            :, self._jacobi_body_idx, :, self._jacobi_joint_ids
        ].clone()
        root_rot_matrix = matrix_from_quat(quat_inv(robot.data.root_quat_w))
        jacobian[:, :3, :] = torch.bmm(root_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(root_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_delta_joint_pos(self, pose_delta: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
        jacobian_t = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (_IK_DLS_LAMBDA**2) * torch.eye(
            jacobian.shape[1], device=jacobian.device, dtype=jacobian.dtype
        )
        delta_joint_pos = (
            jacobian_t @ torch.inverse(jacobian @ jacobian_t + lambda_matrix) @ pose_delta.unsqueeze(-1)
        )
        return delta_joint_pos.squeeze(-1)

    def _clamp_arm_joint_pos(self, robot, joint_pos: torch.Tensor) -> torch.Tensor:
        joint_pos_limits = getattr(robot.data, "soft_joint_pos_limits", None)
        if joint_pos_limits is None:
            joint_pos_limits = getattr(robot.data, "joint_pos_limits", None)
        if joint_pos_limits is None:
            return joint_pos
        arm_joint_pos_limits = joint_pos_limits[:, self._arm_joint_ids, :]
        return torch.clamp(joint_pos, arm_joint_pos_limits[..., 0], arm_joint_pos_limits[..., 1])

    def _gripper_down_quat_w(
        self,
        obj_quat_w: torch.Tensor,
        num_envs: int,
        device: torch.device,
        dtype: torch.dtype,
        yaw_offset: float = 0.0,
        jitter_range: tuple[float, float] = _GRIPPER_DOWN_YAW_OFFSET_RANGE,
    ) -> torch.Tensor:
        if self._gripper_down_yaw_w is None or self._gripper_down_yaw_w.shape[0] != num_envs:
            base_yaw = _yaw_from_quat_wxyz(obj_quat_w).to(device=device, dtype=dtype)
            self._gripper_down_yaw_offset_w = torch.empty(num_envs, device=device, dtype=dtype).uniform_(
                jitter_range[0],
                jitter_range[1],
            )
            self._gripper_down_yaw_w = (
                base_yaw + yaw_offset + self._gripper_down_yaw_offset_w
            ).clone()

        roll = torch.full((num_envs,), _GRIPPER_DOWN_ROLL_W, device=device, dtype=dtype)
        pitch = torch.full((num_envs,), _GRIPPER_DOWN_PITCH_W, device=device, dtype=dtype)
        yaw = self._gripper_down_yaw_w.to(device=device, dtype=dtype)
        return quat_from_euler_xyz(roll, pitch, yaw)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_episode_done(self) -> bool:
        return self._episode_done

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def progress(self) -> str:
        """Where the timeline is, for logs: '<object>:<phase index>' (e.g. 'blue_block:4'), or 'done'."""
        if self._episode_done:
            return "done"
        name = _OBJECT_NAMES[self._current_object_idx]
        if self._retry_stage == 1:
            return f"{name}:backoff"
        retried = self._current_object_idx == self._retry_block and self._retry_stage == 2
        # 'r' marks the second approach, grasp and lift of a retried block (e.g. 'green_block:3r').
        phase = self._event % _PHASES_PER_OBJECT
        return f"{name}:{phase}{'r' if retried and phase <= 3 else ''}"

    @property
    def task_object_names(self) -> tuple[str, ...]:
        return _OBJECT_NAMES + (_STORAGE_BOX_NAME,)
