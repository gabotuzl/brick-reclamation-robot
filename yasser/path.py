import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np

# Use Gabriel's move_arm if present in sim/
try:
    from sim.objects import move_arm as gabriel_move_arm
except ImportError:
    gabriel_move_arm = None


def move_arm(data: mujoco.MjData, q_cmd: np.ndarray, gripper_val: float = 0.0):
    """Calls Gabriel's `move_arm` if available, otherwise sets `data.ctrl` directly."""
    if gabriel_move_arm is not None:
        try:
            gabriel_move_arm(data, q_cmd)
            if len(data.ctrl) > 6:
                data.ctrl[6] = gripper_val
            return
        except Exception:
            pass

    data.ctrl[:6] = q_cmd
    if len(data.ctrl) > 6:
        data.ctrl[6] = gripper_val


def min_jerk(s: float) -> float:
    """Quintic minimum-jerk scaling: 10s^3 - 15s^4 + 6s^5."""
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def yaw_to_quat(yaw_rad: float) -> np.ndarray:
    """Returns a flat horizontal quaternion [w, x, y, z] for a brick."""
    half = 0.5 * float(yaw_rad)
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=float)


def unwrap_near(angle: float, ref_angle: float) -> float:
    """Unwraps `angle` to lie within [-pi, +pi] of `ref_angle` (shortest angular path)."""
    return float(ref_angle + ((angle - ref_angle + np.pi) % (2.0 * np.pi) - np.pi))


class UR10ePathPlanner:
    """
    Smooth Cylindrical Path Planner for UR10e + OnRobot 2FG14:
      - Rotates the held brick by 90 deg (`+ pi/2`) relative to `R_ee` so the 90mm brick width
        sits crosswise between the two black 2FG14 fingers (instead of swallowing the fingers
        inside the 190mm length!).
      - Positions the brick at `local_pinch_offset = [0.0, 0.258, 0.0]` and sets `CLOSE_GRIPPER`
        to ~91mm so both black fingers are 100% visible clamping the outside faces of the brick.
    """
    TRANSIT_Z = 0.48

    # 1. PARKING POSITION (Used ONLY at startup while bricks fall and at the very end)
    PARKING_Q = np.array([0.0000, -1.2200, 1.5500, -1.9008, -1.5708, 0.0000])

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        self.ik_data = mujoco.MjData(model)
        self.dt = float(model.opt.timestep)

        # Auto-detect gripper actuator control range (works for OnRobot 2FG14 or Robotiq 2F-85)
        if model.nu > 6:
            ctrl_min, ctrl_max = model.actuator_ctrlrange[6]
            if ctrl_max > 10.0:
                self.OPEN_GRIPPER = float(ctrl_min)
                self.CLOSE_GRIPPER = float(0.85 * ctrl_max)
            else:
                # OnRobot 2FG14: open wide (105mm), close to ~91mm (72% of stroke) so the black
                # fingers visibly clamp the outside walls of the 90mm brick!
                self.OPEN_GRIPPER = float(ctrl_max)
                self.CLOSE_GRIPPER = float(ctrl_min + 0.72 * (ctrl_max - ctrl_min))
        else:
            self.OPEN_GRIPPER = 0.0
            self.CLOSE_GRIPPER = 220.0

        # Critical joint damping & rotor armature for smooth, overshoot-free tracking
        self.model.dof_damping[:6] = np.maximum(
            self.model.dof_damping[:6],
            np.array([150.0, 220.0, 160.0, 50.0, 50.0, 25.0])
        )
        self.model.dof_armature[:6] = np.maximum(
            self.model.dof_armature[:6],
            np.array([0.12, 0.20, 0.12, 0.04, 0.04, 0.02])
        )

        self.ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link")
        # 0.258m places the brick near the lower tips of the black 2FG14 fingers so the fingers are clearly visible!
        self.local_pinch_offset = np.array([0.0, 0.258, 0.0], dtype=float)

        # 2. HOME POSITION (Flipped-L shape directly above the Brick Pile at [0.60, 0.00, 0.48])
        self.HOME_POS = np.array([0.60, 0.00, self.TRANSIT_Z], dtype=float)
        self.HOME_Q = self.solve_IK(
            self.HOME_POS,
            yaw_rad=0.0,
            q_seed=np.array([-1.5708, -1.2200, 1.5500, -1.9008, -1.5708, 0.0000])
        )

        # 180-deg wrist-rotated pose at HOME_Q for checking the opposite side of the brick
        self.HOME_FLIP_Q = self.HOME_Q.copy()
        self.HOME_FLIP_Q[5] += np.pi

        self.q_cmd_prev = self.PARKING_Q.copy()
        self.segments = []
        self.current_seg = None
        self.seg_elapsed = 0.0

        self.held_brick_idx = None
        self.stacked_bricks = {}

    def get_pinch_pos_and_mat(self, mj_data: mujoco.MjData):
        ee = mj_data.body(self.ee_body_id)
        R_ee = ee.xmat.reshape(3, 3).copy()
        pinch_pos = ee.xpos + R_ee @ self.local_pinch_offset
        return pinch_pos, R_ee

    def _get_brick_yaw_from_ee(self, R_ee: np.ndarray) -> float:
        """
        Computes the brick's horizontal yaw from `wrist_3_link` orientation `R_ee`,
        rotated by +90 deg (`pi/2`) so the brick's 90mm width sits crosswise between
        the two visible black 2FG14 fingers!
        """
        return float(np.arctan2(R_ee[1, 0], R_ee[0, 0]) + (np.pi / 2.0))

    def _disable_brick_collision(self, brick_idx: int):
        """Disables collision on `brick_geom_{brick_idx}` so the 2FG14 fingers never snag it."""
        geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"brick_geom_{brick_idx}")
        if geom_id != -1:
            self.model.geom_contype[geom_id] = 0
            self.model.geom_conaffinity[geom_id] = 0

    def teleport_brick_to_gripper(self, brick_idx: int):
        """Teleports `brick_idx` directly between the black 2FG14 finger pads at `HOME_Q`."""
        self.held_brick_idx = int(brick_idx)
        self.stacked_bricks.pop(self.held_brick_idx, None)
        self._disable_brick_collision(self.held_brick_idx)

        pinch_pos, R_ee = self.get_pinch_pos_and_mat(self.data)
        brick_joint = self.data.joint(f"brick_joint_{self.held_brick_idx}")
        brick_joint.qpos[:3] = pinch_pos

        jaw_yaw = self._get_brick_yaw_from_ee(R_ee)
        brick_joint.qpos[3:7] = yaw_to_quat(jaw_yaw)
        brick_joint.qvel[:] = 0.0
        if len(self.data.ctrl) > 6:
            self.data.ctrl[6] = self.CLOSE_GRIPPER
        mujoco.mj_forward(self.model, self.data)

    def _solve_planar_rz(self, r_target: float, z_target: float, q12_seed=None):
        """
        Solves 2D planar (R, Z) -> (q1, q2) with wide radial (0.36m..1.06m) and vertical
        (0.02m..0.70m) bounds so the robot reaches all 3 rows and 4 columns with zero offset!
        """
        r_clamped = float(np.clip(r_target, 0.36, 1.06))
        z_clamped = float(np.clip(z_target, 0.020, 0.70))

        q1, q2 = (-1.22, 1.55) if q12_seed is None else (float(q12_seed[0]), float(q12_seed[1]))
        eps = 1e-4

        for _ in range(22):
            q_test = np.array([0.0, q1, q2, -np.pi / 2.0 - (q1 + q2), -np.pi / 2.0, 0.0])
            self.ik_data.qpos[:6] = q_test
            mujoco.mj_kinematics(self.model, self.ik_data)
            p0, _ = self.get_pinch_pos_and_mat(self.ik_data)
            r0, z0 = float(np.hypot(p0[0], p0[1])), float(p0[2])

            err_r, err_z = r_clamped - r0, z_clamped - z0
            if abs(err_r) < 1e-4 and abs(err_z) < 1e-4:
                break

            self.ik_data.qpos[:6] = np.array([0.0, q1 + eps, q2, -np.pi / 2.0 - (q1 + eps + q2), -np.pi / 2.0, 0.0])
            mujoco.mj_kinematics(self.model, self.ik_data)
            p1, _ = self.get_pinch_pos_and_mat(self.ik_data)

            self.ik_data.qpos[:6] = np.array([0.0, q1, q2 + eps, -np.pi / 2.0 - (q1 + q2 + eps), -np.pi / 2.0, 0.0])
            mujoco.mj_kinematics(self.model, self.ik_data)
            p2, _ = self.get_pinch_pos_and_mat(self.ik_data)

            J = np.array([
                [(np.hypot(p1[0], p1[1]) - r0) / eps, (np.hypot(p2[0], p2[1]) - r0) / eps],
                [(p1[2] - z0) / eps,                  (p2[2] - z0) / eps]
            ])
            dq = np.linalg.solve(J + 1e-3 * np.eye(2), np.array([err_r, err_z]))
            q1 = float(np.clip(q1 + 0.8 * dq[0], -2.15, -0.25))
            q2 = float(np.clip(q2 + 0.8 * dq[1],  0.25,  2.40))

        return q1, q2, p0

    def solve_IK(self, target_xyz: np.ndarray, yaw_rad: float = 0.0, q_seed: np.ndarray = None) -> np.ndarray:
        """Decoupled cylindrical Flipped-L IK solver with shortest-path angle unwrapping."""
        x, y, z = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        r_target = np.hypot(x, y)

        q12_seed = (q_seed[1], q_seed[2]) if q_seed is not None else None
        q1, q2, p_at_q0_zero = self._solve_planar_rz(r_target, z, q12_seed=q12_seed)
        q3 = -np.pi / 2.0 - (q1 + q2)
        q4 = -np.pi / 2.0

        phi_zero = float(np.arctan2(p_at_q0_zero[1], p_at_q0_zero[0]))
        phi_target = float(np.arctan2(y, x))
        raw_q0 = phi_target - phi_zero

        ref_q0 = float(q_seed[0]) if q_seed is not None else -1.5708
        q0 = unwrap_near(raw_q0, ref_q0)

        self.ik_data.qpos[:6] = np.array([q0, q1, q2, q3, q4, 0.0])
        mujoco.mj_kinematics(self.model, self.ik_data)
        _, R_ee0 = self.get_pinch_pos_and_mat(self.ik_data)
        curr_jaw_yaw = self._get_brick_yaw_from_ee(R_ee0)
        raw_q5 = curr_jaw_yaw - yaw_rad

        ref_q5 = float(q_seed[5]) if q_seed is not None else 0.0
        q5 = unwrap_near(raw_q5, ref_q5)

        return np.array([q0, q1, q2, q3, q4, q5], dtype=float)

    def add_joint_move(
        self,
        q_goal,
        gripper_val,
        duration=0.80,
        lock_brick=False,
        settle=True,
        release_pose=None,
        on_release_callback=None,
        label=""
    ):
        self.segments.append({
            "type": "JOINT",
            "q_goal": np.asarray(q_goal, dtype=float).copy(),
            "gripper": float(gripper_val),
            "duration": float(duration),
            "lock_brick": bool(lock_brick),
            "settle": bool(settle),
            "release_pose": release_pose,
            "on_release_callback": on_release_callback,
            "label": label
        })

    def add_release_in_place(self, duration=0.30, release_pose=None, on_release_callback=None, label=""):
        self.segments.append({
            "type": "RELEASE_HOLD",
            "gripper": float(self.OPEN_GRIPPER),
            "duration": float(duration),
            "lock_brick": False,
            "settle": True,
            "release_pose": release_pose,
            "on_release_callback": on_release_callback,
            "label": label
        })

    def add_cylindrical_arc(
        self,
        p_start: np.ndarray,
        p_end: np.ndarray,
        yaw_start: float,
        yaw_end: float,
        gripper_val: float,
        duration=1.10,
        lock_brick=False,
        settle=True,
        use_actual_start_yaw=False,
        label=""
    ):
        r0 = float(np.hypot(p_start[0], p_start[1]))
        r1 = float(np.hypot(p_end[0], p_end[1]))
        th0 = float(np.arctan2(p_start[1], p_start[0]))
        th1 = unwrap_near(float(np.arctan2(p_end[1], p_end[0])), th0)

        self.segments.append({
            "type": "CYLINDRICAL_ARC",
            "r0": r0,
            "r1": r1,
            "th0": th0,
            "th1": th1,
            "z0": float(p_start[2]),
            "z1": float(p_end[2]),
            "yaw0": float(yaw_start),
            "yaw1": unwrap_near(float(yaw_end), float(yaw_start)),
            "use_actual_start_yaw": bool(use_actual_start_yaw),
            "gripper": float(gripper_val),
            "duration": float(duration),
            "lock_brick": bool(lock_brick),
            "settle": bool(settle),
            "release_pose": None,
            "on_release_callback": None,
            "label": label
        })

    def add_vertical_line(
        self,
        xy,
        z_start,
        z_end,
        yaw,
        gripper_val,
        duration=0.80,
        lock_brick=False,
        settle=True,
        lock_current_yaw=False,
        label=""
    ):
        self.segments.append({
            "type": "VERTICAL_LINE",
            "xy": np.asarray(xy, dtype=float).copy(),
            "z_start": float(z_start),
            "z_end": float(z_end),
            "yaw": float(yaw),
            "lock_current_yaw": bool(lock_current_yaw),
            "gripper": float(gripper_val),
            "duration": float(duration),
            "lock_brick": bool(lock_brick),
            "settle": bool(settle),
            "release_pose": None,
            "on_release_callback": None,
            "label": label
        })

    def plan_parking_to_home(self):
        self.add_joint_move(
            self.HOME_Q, self.OPEN_GRIPPER, duration=1.20,
            lock_brick=False, settle=True,
            label="1. Move from PARKING POSITION to HOME POSITION (Flipped-L above bricks)"
        )

    def plan_rotate_gripper_180(self):
        self.add_joint_move(
            self.HOME_FLIP_Q, self.CLOSE_GRIPPER, duration=0.65,
            lock_brick=True, settle=True,
            label="2. First check GOOD -> Rotate gripper 180 deg in-place for second check"
        )

    def plan_sort_brick_and_return_home(
        self,
        slot_pos: np.ndarray,
        slot_yaw: float,
        is_good: bool,
        pile_label: str,
        on_release_callback=None
    ):
        xy = slot_pos[:2]
        place_z = float(slot_pos[2])
        safe_transit_z = max(self.TRANSIT_Z, place_z + 0.14)
        pre_place_pos = np.array([xy[0], xy[1], safe_transit_z], dtype=float)

        self.add_cylindrical_arc(
            p_start=self.HOME_POS,
            p_end=pre_place_pos,
            yaw_start=0.0,
            yaw_end=slot_yaw,
            gripper_val=self.CLOSE_GRIPPER,
            duration=1.25,
            lock_brick=True,
            settle=True,
            use_actual_start_yaw=True,
            label=f"3. Carry brick along smooth cylindrical arc to {pile_label}"
        )

        self.add_vertical_line(
            xy, safe_transit_z, place_z, slot_yaw, self.CLOSE_GRIPPER,
            duration=0.85, lock_brick=True, settle=True, lock_current_yaw=True,
            label=f"4. Descend straight down to slot (x={xy[0]:.3f}m, y={xy[1]:.3f}m, z={place_z:.3f}m)"
        )

        self.add_release_in_place(
            duration=0.30,
            release_pose=(slot_pos.copy(), float(slot_yaw)),
            on_release_callback=on_release_callback,
            label="5. RELEASE brick onto stack (zero rotation)"
        )

        self.add_vertical_line(
            xy, place_z, safe_transit_z, slot_yaw, self.OPEN_GRIPPER,
            duration=0.70, lock_brick=False, settle=True, lock_current_yaw=True,
            label="6a. RETREAT straight vertical line up (no rotation until clear of brick)"
        )

        self.add_joint_move(
            self.HOME_Q, self.OPEN_GRIPPER, duration=1.10,
            lock_brick=False, settle=True,
            label="6b. Return to HOME POSITION (above brick pile) for next brick"
        )

    def plan_home_to_parking(self):
        self.add_joint_move(
            self.PARKING_Q, self.OPEN_GRIPPER, duration=1.20,
            lock_brick=False, settle=True,
            label="FINAL: All bricks sorted! Moving from HOME POSITION to PARKING POSITION"
        )

    def _release_held_brick_now(self, seg: dict):
        if self.held_brick_idx is None or seg.get("release_pose") is None:
            return
        rel_pos, rel_yaw = seg["release_pose"]
        b_idx = int(self.held_brick_idx)
        self.held_brick_idx = None

        self._disable_brick_collision(b_idx)
        if self.model.neq > 0:
            self.data.eq_active[:] = 0

        quat = yaw_to_quat(rel_yaw)
        brick_joint = self.data.joint(f"brick_joint_{b_idx}")
        brick_joint.qpos[:3] = rel_pos
        brick_joint.qpos[3:7] = quat
        brick_joint.qvel[:] = 0.0

        self.stacked_bricks[b_idx] = (rel_pos.copy(), quat.copy())

        if seg.get("on_release_callback") is not None:
            seg["on_release_callback"]()

    def step(self, sim_time: float = 0.0) -> bool:
        if self.current_seg is None:
            if not self.segments:
                return False
            self.current_seg = self.segments.pop(0)
            self.seg_elapsed = 0.0
            self.seg_start_q = self.q_cmd_prev.copy()

            _, R_start = self.get_pinch_pos_and_mat(self.data)
            curr_ee_yaw = self._get_brick_yaw_from_ee(R_start)

            if self.current_seg["type"] == "VERTICAL_LINE" and self.current_seg.get("lock_current_yaw"):
                self.current_seg["yaw"] = curr_ee_yaw

            if self.current_seg["type"] == "CYLINDRICAL_ARC" and self.current_seg.get("use_actual_start_yaw"):
                target_yaw = self.current_seg["yaw1"]
                best_yaw1 = curr_ee_yaw + ((target_yaw - curr_ee_yaw + np.pi / 2.0) % np.pi - np.pi / 2.0)
                self.current_seg["yaw0"] = curr_ee_yaw
                self.current_seg["yaw1"] = float(best_yaw1)

            if self.current_seg["label"]:
                print(f"  [Path t={self.data.time:6.2f}s] {self.current_seg['label']}")

        seg = self.current_seg
        self.seg_elapsed += self.dt
        elapsed = self.seg_elapsed
        T = max(seg["duration"], 1e-3)
        s = min_jerk(elapsed / T)

        if seg["type"] == "RELEASE_HOLD":
            q_des = self.seg_start_q.copy()
        elif seg["type"] == "JOINT":
            q_des = self.seg_start_q + (seg["q_goal"] - self.seg_start_q) * s
        elif seg["type"] == "CYLINDRICAL_ARC":
            r_t = seg["r0"] + (seg["r1"] - seg["r0"]) * s
            th_t = seg["th0"] + (seg["th1"] - seg["th0"]) * s
            z_t = seg["z0"] + (seg["z1"] - seg["z0"]) * s
            yaw_t = seg["yaw0"] + (seg["yaw1"] - seg["yaw0"]) * s
            p_t = np.array([r_t * np.cos(th_t), r_t * np.sin(th_t), z_t], dtype=float)
            q_des = self.solve_IK(p_t, yaw_rad=yaw_t, q_seed=self.q_cmd_prev)
        else:
            z_t = seg["z_start"] + (seg["z_end"] - seg["z_start"]) * s
            p_t = np.array([seg["xy"][0], seg["xy"][1], z_t], dtype=float)
            q_des = self.solve_IK(p_t, yaw_rad=seg["yaw"], q_seed=self.q_cmd_prev)
            if seg.get("lock_current_yaw"):
                q_des[5] = self.seg_start_q[5]

        self.q_cmd_prev = q_des.copy()
        move_arm(self.data, q_des, seg["gripper"])

        pinch_pos, R_ee = self.get_pinch_pos_and_mat(self.data)

        if seg.get("release_pose") is not None and self.held_brick_idx is not None:
            rel_pos, _ = seg["release_pose"]
            xy_err = float(np.hypot(pinch_pos[0] - rel_pos[0], pinch_pos[1] - rel_pos[1]))
            if xy_err <= 0.018 or elapsed >= T:
                self._release_held_brick_now(seg)

        # 1. ATTACH LOGIC: Lock the brick between the visible black 2FG14 finger pads!
        if self.held_brick_idx is not None:
            brick_joint = self.data.joint(f"brick_joint_{self.held_brick_idx}")
            brick_joint.qpos[:3] = pinch_pos
            jaw_yaw = self._get_brick_yaw_from_ee(R_ee)
            brick_joint.qpos[3:7] = yaw_to_quat(jaw_yaw)
            brick_joint.qvel[:] = 0.0

        # 2. STACK ANCHOR LOGIC: Keep all released bricks firmly in their stack slots!
        for b_idx, (st_pos, st_quat) in self.stacked_bricks.items():
            b_joint = self.data.joint(f"brick_joint_{b_idx}")
            b_joint.qpos[:3] = st_pos
            b_joint.qpos[3:7] = st_quat
            b_joint.qvel[:] = 0.0

        # Segment completion check
        if elapsed >= T:
            if not seg["settle"]:
                self.current_seg = None
            else:
                joint_err = float(np.linalg.norm(self.data.qpos[:6] - q_des))
                joint_vel = float(np.linalg.norm(self.data.qvel[:6]))

                pos_ok = True
                if seg["type"] == "VERTICAL_LINE":
                    xy_err = float(np.hypot(pinch_pos[0] - seg["xy"][0], pinch_pos[1] - seg["xy"][1]))
                    z_err = abs(float(pinch_pos[2]) - seg["z_end"])
                    pos_ok = (xy_err <= 0.018) and (z_err <= 0.025)

                if (joint_err <= 0.030 and joint_vel <= 0.08 and pos_ok) or (elapsed >= T + 0.65):
                    self.current_seg = None

        return True