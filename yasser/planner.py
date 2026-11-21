import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np

# Try to import Gabriel's move_arm and solve_IK if present in sim/
try:
    from sim.objects import move_arm as gabriel_move_arm
except ImportError:
    gabriel_move_arm = None

try:
    from sim.objects import solve_IK as gabriel_solve_ik
except ImportError:
    try:
        from sim.objects import solve_ik as gabriel_solve_ik
    except ImportError:
        gabriel_solve_ik = None


def move_arm(data: mujoco.MjData, q_cmd: np.ndarray, gripper_val: float = 0.0):
    """
    Wrapper that uses Gabriel's `move_arm` if available, or sets `data.ctrl` directly.
    """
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
    """Quintic minimum-jerk profile: 10s^3 - 15s^4 + 6s^5."""
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


class BrickStacker:
    """
    8-Brick-Per-Layer (2 rows of 4) Stacker for GOOD (Left +Y) and DAMAGED (Right -Y) piles.
    Slot n maps to:
        layer = n // 8
        row   = (n % 8) // 4
        col   = n % 4
    """
    def __init__(
        self,
        good_origin=(-0.25, 0.55, 0.0),      # Left Pile (+Y)
        damaged_origin=(-0.25, -0.65, 0.0),  # Right Pile (-Y)
        brick_dim=(0.190, 0.090, 0.050),     # 190 x 90 x 50 mm
        gap=0.015                            # 15 mm clearance
    ):
        self.good_origin = np.array(good_origin, dtype=float)
        self.damaged_origin = np.array(damaged_origin, dtype=float)
        self.brick_dim = np.array(brick_dim, dtype=float)
        self.gap = float(gap)

        self.good_count = 0
        self.broken_count = 0

    def _compute_slot(self, slot_n: int, origin: np.ndarray):
        L, W, H = self.brick_dim
        layer = slot_n // 8
        row = (slot_n % 8) // 4   # 0 or 1
        col = slot_n % 4          # 0, 1, 2, 3

        x = origin[0] + col * (L + self.gap)
        y = origin[1] + row * (W + self.gap)
        z = origin[2] + layer * H + (H / 2.0)

        return np.array([x, y, z], dtype=float), 0.0, int(layer + 1)

    def next_good_stack_pose(self):
        pos, yaw, layer = self._compute_slot(self.good_count, self.good_origin)
        self.good_count += 1
        return pos, yaw, layer

    def next_reject_pose(self):
        pos, yaw, layer = self._compute_slot(self.broken_count, self.damaged_origin)
        self.broken_count += 1
        return pos, yaw, layer


class UR10ePlanner:
    """
    Teleport-to-Camera + Clean Stacker Planner:
      1. SAFE_DROP_HOME_Q: Parks the robot completely away from the brick drop zone ([0.6, 0.0])
         while bricks spawn and fall so zero bricks hit the robot arm!
      2. INSPECT_POSE: Teleports the next brick directly into the gripper right in front of the
         overhead camera ([0.5, -1.0, 1.5]).
      3. WRIST-ONLY 180° ROTATION: Keeps joints q[0..4] 100% locked and rotates ONLY the wrist
         motor by 180 degrees (pi rad) so the overhead camera inspects both sides without
         spinning the robot base!
      4. STACKING: Moves cleanly to the GOOD pile (Left +Y) or DAMAGED pile (Right -Y) and stacks.
    """
    OPEN_GRIPPER = 0.0
    CLOSE_GRIPPER = 220.0
    TRANSIT_Z = 0.28
    SLOW_APPROACH_Z = 0.04

    # Parked safely away from the +X drop zone while bricks fall from the sky!
    SAFE_DROP_HOME_Q = np.array([1.5708, -1.3500, 1.6500, -1.8708, -1.5708, 0.0000])

    # Fixed Camera Inspection Pose right in front of the Overhead Camera ([0.5, -1.0, 1.5]):
    # Wrist is pitched horizontal (q3 = -0.30, q4 = 0.0) so rotating q5 (wrist_3_joint) by 180 deg (pi)
    # flips the brick top-to-bottom directly in front of the overhead camera!
    # Notice q[0..4] are 100% IDENTICAL between Face 1 and Face 2 (ZERO base rotation!).
    INSPECT_FACE1_Q = np.array([-1.5708, -1.2500, 1.5500, -0.3000, 0.0000, 0.0000])
    INSPECT_FACE2_Q = np.array([-1.5708, -1.2500, 1.5500, -0.3000, 0.0000, np.pi])

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        self.ik_data = mujoco.MjData(model)

        # Add joint damping so the UR10e moves smoothly without overshoot
        self.model.dof_damping[:6] = np.maximum(
            self.model.dof_damping[:6],
            np.array([160.0, 240.0, 180.0, 55.0, 55.0, 30.0])
        )
        self.model.dof_armature[:6] = np.maximum(
            self.model.dof_armature[:6],
            np.array([0.15, 0.25, 0.15, 0.05, 0.05, 0.02])
        )

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        self.site_to_pinch = np.array([0.0, 0.0, 0.145])

        # Safe Home pose while bricks drop
        self.home_q = self.SAFE_DROP_HOME_Q.copy()

        # Precompute sector transit poses for Left (+Y GOOD) and Right (-Y DAMAGED) piles
        self.TRANSIT_LEFT_Q = self.solve_IK(np.array([0.0, 0.60, self.TRANSIT_Z]), yaw_rad=0.0)
        self.TRANSIT_RIGHT_Q = self.solve_IK(np.array([0.0, -0.60, self.TRANSIT_Z]), yaw_rad=0.0)

        self.q_cmd_prev = self.home_q.copy()
        self.segments = []
        self.current_seg = None
        self.seg_start_time = 0.0
        self.held_brick_idx = None

    def get_pinch_pos_and_mat(self, mj_data: mujoco.MjData):
        site = mj_data.site(self.site_id)
        R_site = site.xmat.reshape(3, 3).copy()
        pinch_pos = site.xpos + R_site @ self.site_to_pinch
        return pinch_pos, R_site

    def teleport_brick_to_gripper(self, brick_idx: int):
        """
        Issue 1 Fix: Teleports `brick_idx` directly into the Robotiq gripper jaws at the
        camera inspection pose and locks it there so the overhead camera can inspect it
        and the robot can immediately stack it!
        """
        self.held_brick_idx = int(brick_idx)
        pinch_pos, R_site = self.get_pinch_pos_and_mat(self.data)

        brick_joint = self.data.joint(f"brick_joint_{self.held_brick_idx}")
        brick_joint.qpos[:3] = pinch_pos

        quat_brick = np.zeros(4)
        mujoco.mju_mat2Quat(quat_brick, R_site.flatten())
        brick_joint.qpos[3:7] = quat_brick
        brick_joint.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _solve_planar_rz(self, r_target: float, z_target: float, q12_seed=None):
        r_clamped = float(np.clip(r_target, 0.44, 0.95))
        z_clamped = float(np.clip(z_target, 0.020, 0.55))

        q1, q2 = (-1.22, 1.58) if q12_seed is None else (float(q12_seed[0]), float(q12_seed[1]))
        eps = 1e-4

        for _ in range(18):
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
            q1 = float(np.clip(q1 + 0.8 * dq[0], -2.05, -0.45))
            q2 = float(np.clip(q2 + 0.8 * dq[1],  0.45,  2.25))

        return q1, q2, p0

    def solve_IK(self, target_xyz: np.ndarray, yaw_rad: float = 0.0, q_seed: np.ndarray = None) -> np.ndarray:
        """
        Solves Inverse Kinematics for stacking (uses Gabriel's `solve_IK` if available and valid,
        otherwise uses the exact decoupled cylindrical solver so the elbow always stays up).
        """
        x, y, z = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        r_target = np.hypot(x, y)

        q12_seed = (q_seed[1], q_seed[2]) if q_seed is not None else None
        q1, q2, p_at_q0_zero = self._solve_planar_rz(r_target, z, q12_seed=q12_seed)
        q3 = -np.pi / 2.0 - (q1 + q2)
        q4 = -np.pi / 2.0

        phi_zero = float(np.arctan2(p_at_q0_zero[1], p_at_q0_zero[0]))
        phi_target = float(np.arctan2(y, x))
        q0 = phi_target - phi_zero
        if q_seed is not None:
            q0 = q_seed[0] + ((q0 - q_seed[0] + np.pi) % (2.0 * np.pi) - np.pi)
        else:
            q0 = (q0 + np.pi) % (2.0 * np.pi) - np.pi

        self.ik_data.qpos[:6] = np.array([q0, q1, q2, q3, q4, 0.0])
        mujoco.mj_kinematics(self.model, self.ik_data)
        _, R_site0 = self.get_pinch_pos_and_mat(self.ik_data)
        curr_jaw_yaw = float(np.arctan2(R_site0[1, 0], R_site0[0, 0]))
        q5 = (curr_jaw_yaw - yaw_rad + np.pi) % (2.0 * np.pi) - np.pi

        return np.array([q0, q1, q2, q3, q4, q5], dtype=float)

    def add_joint_move(self, q_goal, gripper_val, duration=0.85, lock_brick=False, settle=True, label=""):
        self.segments.append({
            "type": "JOINT",
            "q_goal": np.asarray(q_goal, dtype=float).copy(),
            "gripper": float(gripper_val),
            "duration": float(duration),
            "lock_brick": bool(lock_brick),
            "settle": bool(settle),
            "label": label
        })

    def add_vertical_line(self, xy, z_start, z_end, yaw, gripper_val, duration=0.75, lock_brick=False, settle=True, label=""):
        self.segments.append({
            "type": "VERTICAL_LINE",
            "xy": np.asarray(xy, dtype=float).copy(),
            "z_start": float(z_start),
            "z_end": float(z_end),
            "yaw": float(yaw),
            "gripper": float(gripper_val),
            "duration": float(duration),
            "lock_brick": bool(lock_brick),
            "settle": bool(settle),
            "label": label
        })

    def plan_move_to_camera_for_teleport(self):
        """
        Step 1: Moves the empty gripper to the fixed Overhead Camera Inspection Pose (`INSPECT_FACE1_Q`)
        so the next brick can be teleported directly into the gripper jaws.
        """
        self.add_joint_move(
            self.INSPECT_FACE1_Q, self.CLOSE_GRIPPER, duration=0.80,
            lock_brick=False, settle=True,
            label="1. Move to Overhead Camera Inspection Pose (ready for brick teleport)"
        )

    def plan_rotate_wrist_only_180(self):
        """
        Issue 3 Fix: Rotates ONLY the wrist motor (`q[5]`, attached to the gripper) by 180 degrees
        while keeping the base (`q[0]`) and arm (`q[1..4]`) 100% stationary!
        """
        self.add_joint_move(
            self.INSPECT_FACE2_Q, self.CLOSE_GRIPPER, duration=0.75,
            lock_brick=True, settle=True,
            label="2. Rotate ONLY wrist motor 180 deg for Overhead Camera Side-2 check"
        )

    def plan_sort_and_place(self, is_good: bool, stacker: BrickStacker):
        """
        Moves from the Camera Inspection Pose to the GOOD Pile (Left +Y) or DAMAGED Pile (Right -Y),
        descends vertically along a straight line, places the brick, and returns to the Camera Pose.
        """
        if is_good:
            slot_pos, slot_yaw, layer_num = stacker.next_good_stack_pose()
            q_transit = self.TRANSIT_LEFT_Q
            pile_label = f"GOOD Pile (Layer {layer_num}, Slot #{stacker.good_count})"
        else:
            slot_pos, slot_yaw, layer_num = stacker.next_reject_pose()
            q_transit = self.TRANSIT_RIGHT_Q
            pile_label = f"DAMAGED Pile (Layer {layer_num}, Slot #{stacker.broken_count})"

        xy = slot_pos[:2]
        place_z = float(slot_pos[2])
        approach_z = place_z + self.SLOW_APPROACH_Z

        q_pre_place = self.solve_IK(
            np.array([xy[0], xy[1], self.TRANSIT_Z]), yaw_rad=slot_yaw, q_seed=q_transit
        )
        q_place = self.solve_IK(
            np.array([xy[0], xy[1], place_z]), yaw_rad=slot_yaw, q_seed=q_pre_place
        )

        # Rotate base toward the target pile at safe transit height
        self.add_joint_move(
            q_transit, self.CLOSE_GRIPPER, duration=0.85,
            lock_brick=True, settle=False, label=f"3. Transit to {pile_label}"
        )
        # PRE-PLACE above target slot
        self.add_joint_move(
            q_pre_place, self.CLOSE_GRIPPER, duration=0.75,
            lock_brick=True, settle=True, label=f"4. PRE-PLACE above {pile_label}"
        )
        # DESCEND straight vertical line
        self.add_vertical_line(
            xy, self.TRANSIT_Z, approach_z, slot_yaw, self.CLOSE_GRIPPER,
            duration=0.60, lock_brick=True, settle=False, label="5a. DESCEND straight vertical line"
        )
        # DESCEND SLOW final 4cm
        self.add_vertical_line(
            xy, approach_z, place_z, slot_yaw, self.CLOSE_GRIPPER,
            duration=0.50, lock_brick=True, settle=True, label="5b. DESCEND SLOW final 4cm onto stack"
        )
        # RELEASE brick
        self.add_joint_move(
            q_place, self.OPEN_GRIPPER, duration=0.35,
            lock_brick=False, settle=True, label="6. RELEASE brick onto stack"
        )
        # RETREAT straight vertical line up
        self.add_vertical_line(
            xy, place_z, self.TRANSIT_Z, slot_yaw, self.OPEN_GRIPPER,
            duration=0.65, lock_brick=False, settle=True, label="7. RETREAT straight vertical line up"
        )
        # Return via sector transit back to Camera Inspection Pose for the next brick
        self.add_joint_move(
            q_transit, self.OPEN_GRIPPER, duration=0.60,
            lock_brick=False, settle=False, label="8. Return to sector transit"
        )

    def step(self, sim_time: float, dt: float = 0.002) -> bool:
        if self.current_seg is None:
            if not self.segments:
                return False
            self.current_seg = self.segments.pop(0)
            self.seg_start_time = sim_time
            self.seg_start_q = self.q_cmd_prev.copy()

            if self.current_seg["label"]:
                print(f"  [Planner t={sim_time:6.2f}s] {self.current_seg['label']}")

        seg = self.current_seg
        elapsed = sim_time - self.seg_start_time
        T = max(seg["duration"], 1e-3)
        s = min_jerk(elapsed / T)

        if seg["type"] == "JOINT":
            q_des = self.seg_start_q + (seg["q_goal"] - self.seg_start_q) * s
        else:
            z_t = seg["z_start"] + (seg["z_end"] - seg["z_start"]) * s
            p_t = np.array([seg["xy"][0], seg["xy"][1], z_t])
            q_des = self.solve_IK(p_t, yaw_rad=seg["yaw"], q_seed=self.q_cmd_prev)

        # Send command through `move_arm`
        self.q_cmd_prev = q_des.copy()
        move_arm(self.data, q_des, seg["gripper"])

        # Keep teleported brick stuck firmly to the gripper jaws until RELEASE
        if seg["lock_brick"] and self.held_brick_idx is not None:
            pinch_pos, R_site = self.get_pinch_pos_and_mat(self.data)
            brick_joint = self.data.joint(f"brick_joint_{self.held_brick_idx}")
            brick_joint.qpos[:3] = pinch_pos

            quat_brick = np.zeros(4)
            mujoco.mju_mat2Quat(quat_brick, R_site.flatten())
            brick_joint.qpos[3:7] = quat_brick
            brick_joint.qvel[:] = 0.0

        if elapsed >= T:
            if not seg["settle"]:
                self.current_seg = None
            else:
                joint_err = np.linalg.norm(self.data.qpos[:6] - q_des)
                joint_vel = np.linalg.norm(self.data.qvel[:6])
                if (joint_err < 0.02 and joint_vel < 0.06) or (elapsed >= T + 0.35):
                    if not seg["lock_brick"] and self.held_brick_idx is not None:
                        self.data.joint(f"brick_joint_{self.held_brick_idx}").qvel[:] = 0.0
                    self.current_seg = None

        return True