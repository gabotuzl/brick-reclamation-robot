import sys
from pathlib import Path

# Fix ModuleNotFoundError if this file is run directly from inside sim/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np

# Exact specifications for the 6 CAD brick meshes (kept here so sim/objects.py stays untouched):
# mesh_id: {name, dims (L,W,H in m), damage_desc, is_good, local_grasp_offset (x,y,z in m)}
BRICK_SPECS = {
    0: {
        "name": "Brick 1: Standard Brick",
        "dims": [0.190, 0.090, 0.050],
        "damage": "None (190x90x50 mm)",
        "is_good": True,
        "grasp_offset": np.array([0.0, 0.0, 0.0]),
    },
    1: {
        "name": "Brick 2: Large Center Crack Brick",
        "dims": [0.190, 0.090, 0.050],
        "damage": "30mm wide x 40mm deep center crack",
        "is_good": False,
        "grasp_offset": np.array([0.045, 0.0, 0.0]),  # +45mm offset to avoid 30mm center crack
    },
    2: {
        "name": "Brick 3: Front-Right Corner Chipped",
        "dims": [0.190, 0.090, 0.050],
        "damage": "Corner chip 40x40x30 mm",
        "is_good": False,
        "grasp_offset": np.array([-0.020, 0.0, 0.0]), # Shift away from chipped corner
    },
    3: {
        "name": "Brick 4: Rear-Left Corner Chipped",
        "dims": [0.190, 0.090, 0.050],
        "damage": "Corner chip 60x50x35 mm",
        "is_good": False,
        "grasp_offset": np.array([0.025, 0.0, 0.0]),  # Shift away from chipped corner
    },
    4: {
        "name": "Brick 5: Half-Broken Brick",
        "dims": [0.095, 0.090, 0.050],
        "damage": "50% remaining (95x90x50 mm)",
        "is_good": False,
        "grasp_offset": np.array([0.0, 0.0, 0.0]),    # Handled via true CoM (body.xipos)
    },
    5: {
        "name": "Brick 6: Severe Structural Fracture",
        "dims": [0.190, 0.090, 0.050],
        "damage": "Diagonal fracture (25-30% removed)",
        "is_good": False,
        "grasp_offset": np.array([0.0, 0.0, 0.0]),    # Handled via true CoM (body.xipos)
    },
}


class BrickStacker:
    """
    Task 3: Sorting & Pallet Stacking
    - GOOD BRICKS (Brick 1): Sorted cleanly on a pallet by length (190mm along X)
      and depth (90mm along Y), stacked in layers (2x2 = 4 bricks/layer -> >=2 layers).
    - DAMAGED BRICKS (Bricks 2..6): Dumped from mid-air into a separate reject/landfill
      pile without neat alignment, since damaged bricks are crushed in real life.
    """
    def __init__(
        self,
        stack_origin=(0.12, 0.50, 0.0),      # Clean pallet zone (+Y side)
        reject_origin=(0.15, -0.58, 0.28),   # Damaged/crusher dump zone (-Y side)
        brick_dim=(0.190, 0.090, 0.050),    # Exact 190 x 90 x 50 mm brick dimensions
        bricks_along_length=2,              # 2 bricks along length (X)
        bricks_along_depth=2,               # 2 bricks along depth (Y) -> 4 bricks per layer
        clearance=0.008                     # 8 mm spacing on pallet
    ):
        self.stack_origin = np.array(stack_origin, dtype=float)
        self.reject_origin = np.array(reject_origin, dtype=float)
        self.brick_dim = np.array(brick_dim, dtype=float)
        self.bricks_along_length = bricks_along_length
        self.bricks_along_depth = bricks_along_depth
        self.clearance = clearance

        self.good_count = 0
        self.broken_count = 0

    def next_good_stack_pose(self):
        """
        Calculates exact (x, y, z) and squared orientation for the next Good Brick on the pallet.
        Layer 1 center Z = 0.025m, Layer 2 center Z = 0.075m, Layer 3 center Z = 0.125m.
        """
        per_layer = self.bricks_along_length * self.bricks_along_depth
        layer = self.good_count // per_layer
        idx_in_layer = self.good_count % per_layer

        row_depth = idx_in_layer // self.bricks_along_length
        col_length = idx_in_layer % self.bricks_along_length

        L, W, H = self.brick_dim  # 0.190, 0.090, 0.050

        x = self.stack_origin[0] + col_length * (L + self.clearance)
        y = self.stack_origin[1] + row_depth * (W + self.clearance)
        z = self.stack_origin[2] + (layer * H) + (H / 2.0)

        self.good_count += 1
        aligned_quat = np.array([0.0, 1.0, 0.0, 0.0])
        return np.array([x, y, z]), aligned_quat, layer + 1

    def next_reject_pose(self):
        """Returns a randomized mid-air drop pose above the damaged brick landfill pile."""
        scatter_xy = np.random.uniform(-0.09, 0.09, size=2)
        drop_pos = self.reject_origin.copy()
        drop_pos[:2] += scatter_xy

        rand_yaw = np.random.uniform(-np.pi, np.pi)
        random_quat = np.array([0.0, np.cos(0.5 * rand_yaw), np.sin(0.5 * rand_yaw), 0.0])

        self.broken_count += 1
        return drop_pos, random_quat


class UR10ePlanner:
    """
    Task 2: Path Planning & Motion Execution
    Damped Least-Squares (DLS) Inverse Kinematics and Two-Stage Trajectory State Machine
    for the UR10e arm + Robotiq 2F-85 gripper.
    """
    def __init__(self, model, data, site_name="attachment_site"):
        self.model = model
        self.data = data
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        self.tcp_offset = np.array([0.0, 0.0, 0.145])
        self.home_q = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])

        self.waypoints = []
        self.current_wp = None
        self.wp_start_time = 0.0
        self.wp_start_q = self.home_q.copy()
        self._last_hover_q = self.home_q.copy()

    @staticmethod
    def compute_adjusted_grasp_point(brick_body, mesh_id):
        """
        1. Targets `brick_body.xipos` (true Center of Mass) so half-broken Brick 5 (95mm)
           and fractured Brick 6 are grasped at their physical balance point.
        2. Applies local grasp offset (+45mm for Brick 2) so gripper fingers avoid
           slipping into the 30x40mm center crack.
        3. Aligns gripper yaw with the brick's length axis so fingers pinch across the 90mm width.
        """
        com_world = brick_body.xipos.copy()
        R_brick = brick_body.xmat.reshape(3, 3).copy()

        local_offset = BRICK_SPECS.get(mesh_id, BRICK_SPECS[0])["grasp_offset"]
        grasp_pos = com_world + R_brick @ local_offset

        brick_x_axis = R_brick[:, 0]
        yaw = np.arctan2(brick_x_axis[1], brick_x_axis[0])

        half_yaw = 0.5 * yaw
        grasp_quat = np.array([0.0, np.cos(half_yaw), np.sin(half_yaw), 0.0])
        grasp_quat /= np.linalg.norm(grasp_quat)

        return grasp_pos, grasp_quat

    def solve_ik(
        self,
        target_tcp_pos,
        target_quat=np.array([0.0, 1.0, 0.0, 0.0]),
        q_init=None,
        max_iters=150,
        tol=1e-3,
        damping=1e-2,
        step_size=0.5
    ):
        """Solves 6-DOF Inverse Kinematics for the UR10e using Damped Least-Squares."""
        ik_data = mujoco.MjData(self.model)
        ik_data.qpos[:6] = self.data.qpos[:6].copy() if q_init is None else q_init.copy()

        R_target = np.zeros(9)
        mujoco.mju_quat2Mat(R_target, np.asarray(target_quat, dtype=float))
        R_target = R_target.reshape(3, 3)

        target_site_pos = np.asarray(target_tcp_pos, dtype=float) - R_target @ self.tcp_offset

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        site_quat = np.zeros(4)
        neg_site_quat = np.zeros(4)
        err_quat = np.zeros(4)
        err_rot = np.zeros(3)

        for _ in range(max_iters):
            mujoco.mj_kinematics(self.model, ik_data)
            mujoco.mj_comPos(self.model, ik_data)

            curr_pos = ik_data.site(self.site_id).xpos
            curr_mat = ik_data.site(self.site_id).xmat

            err_pos = target_site_pos - curr_pos

            mujoco.mju_mat2Quat(site_quat, curr_mat)
            mujoco.mju_negQuat(neg_site_quat, site_quat)
            mujoco.mju_mulQuat(err_quat, target_quat, neg_site_quat)
            mujoco.mju_quat2Vel(err_rot, err_quat, 1.0)

            error = np.concatenate([err_pos, err_rot])
            if np.linalg.norm(error) < tol:
                break

            mujoco.mj_jacSite(self.model, ik_data, jacp, jacr, self.site_id)
            J = np.vstack([jacp[:, :6], jacr[:, :6]])

            JJT = J @ J.T + (damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJT, error)

            ik_data.qpos[:6] += step_size * dq
            ik_data.qpos[:6] = np.clip(ik_data.qpos[:6], -2 * np.pi, 2 * np.pi)

        return ik_data.qpos[:6].copy()

    def add_waypoint(self, q_target, gripper_val, duration=1.2, label=""):
        self.waypoints.append((np.asarray(q_target, dtype=float), float(gripper_val), float(duration), label))

    def plan_pick_and_inspect(self, brick_body, mesh_id):
        """
        STAGE 1:
        Hover above brick (wrist_cam scans top face) -> Descend & Grasp at CoM/offset ->
        Lift vertically -> Flip wrist toward overview camera to inspect underside.
        """
        OPEN_GRIPPER = 0.0
        CLOSE_GRIPPER = 225.0
        HOVER_Z = 0.22

        grasp_pos, grasp_quat = self.compute_adjusted_grasp_point(brick_body, mesh_id)
        grasp_pos[2] = max(grasp_pos[2], 0.025)

        hover_pick_pos = np.array([grasp_pos[0], grasp_pos[1], grasp_pos[2] + HOVER_Z])
        q_hover_pick = self.solve_ik(hover_pick_pos, grasp_quat, q_init=self.home_q)
        q_grasp = self.solve_ik(grasp_pos, grasp_quat, q_init=q_hover_pick)

        self.add_waypoint(q_hover_pick, OPEN_GRIPPER, duration=1.3, label="Hover & wrist_cam scan")
        self.add_waypoint(q_grasp, OPEN_GRIPPER, duration=0.9, label="Descend to CoM/offset grasp")
        self.add_waypoint(q_grasp, CLOSE_GRIPPER, duration=0.7, label="Close gripper")
        self.add_waypoint(q_hover_pick, CLOSE_GRIPPER, duration=1.1, label="Lift brick clear of pile")

        # Flip wrist to expose underside to overview camera (catches upside-down Bricks 2, 3, 4)
        q_inspect = q_hover_pick.copy()
        q_inspect[3] -= 1.75
        q_inspect[5] += 0.55
        self.add_waypoint(q_inspect, CLOSE_GRIPPER, duration=1.0, label="Flip brick for underside check")

        self._last_hover_q = q_hover_pick

    def plan_sort_and_place(self, is_good, stacker: BrickStacker):
        """
        STAGE 2:
        - If GOOD: aligns brick by length & depth and stacks it on the multi-layer pallet.
        - If DAMAGED: moves over the reject zone and drops it into the crushed/landfill pile.
        """
        OPEN_GRIPPER = 0.0
        CLOSE_GRIPPER = 225.0
        HOVER_Z = 0.22

        self.add_waypoint(self._last_hover_q, CLOSE_GRIPPER, duration=0.8, label="Un-flip wrist")
        self.add_waypoint(self.home_q, CLOSE_GRIPPER, duration=1.1, label="Transit safe height")

        if is_good:
            place_pos, place_quat, layer_num = stacker.next_good_stack_pose()
            hover_place_pos = np.array([place_pos[0], place_pos[1], place_pos[2] + HOVER_Z])

            q_hover_place = self.solve_ik(hover_place_pos, place_quat, q_init=self.home_q)
            q_place = self.solve_ik(place_pos, place_quat, q_init=q_hover_place)

            self.add_waypoint(q_hover_place, CLOSE_GRIPPER, duration=1.3,
                              label=f"Align length/depth above Pallet Layer {layer_num} (#{stacker.good_count})")
            self.add_waypoint(q_place, CLOSE_GRIPPER, duration=1.0,
                              label=f"Stack gently on Layer {layer_num} (z={place_pos[2]:.3f}m)")
            self.add_waypoint(q_place, OPEN_GRIPPER, duration=0.6, label="Release good brick on pallet")
            self.add_waypoint(q_hover_place, OPEN_GRIPPER, duration=0.9, label="Retract vertically from pallet")
        else:
            drop_pos, drop_quat = stacker.next_reject_pose()
            q_drop = self.solve_ik(drop_pos, drop_quat, q_init=self.home_q)

            self.add_waypoint(q_drop, CLOSE_GRIPPER, duration=1.2,
                              label=f"Move over Damaged Crusher Pile (#{stacker.broken_count})")
            self.add_waypoint(q_drop, OPEN_GRIPPER, duration=0.5,
                              label="Drop damaged brick into reject pile")

        self.add_waypoint(self.home_q, OPEN_GRIPPER, duration=1.1, label="Return Home")

    def step(self, sim_time):
        if self.current_wp is None:
            if not self.waypoints:
                return False
            self.current_wp = self.waypoints.pop(0)
            self.wp_start_time = sim_time
            self.wp_start_q = self.data.qpos[:6].copy()
            _, _, _, label = self.current_wp
            if label:
                print(f"  [Planner t={sim_time:6.2f}s] {label}")

        q_goal, grip_cmd, duration, _ = self.current_wp
        elapsed = sim_time - self.wp_start_time
        alpha = np.clip(elapsed / max(duration, 1e-3), 0.0, 1.0)

        smooth_alpha = 0.5 * (1.0 - np.cos(np.pi * alpha))
        q_cmd = (1.0 - smooth_alpha) * self.wp_start_q + smooth_alpha * q_goal

        self.data.ctrl[:6] = q_cmd
        if len(self.data.ctrl) > 6:
            self.data.ctrl[6] = grip_cmd

        if alpha >= 1.0:
            self.current_wp = None

        return True


if __name__ == "__main__":
    print("[sim/planner.py] Module loaded successfully! To run the full simulation, run 'mainYasser.py'.")
    test_stacker = BrickStacker()
    for i in range(6):
        pos, quat, layer = test_stacker.next_good_stack_pose()
        print(f"  Test Pallet Slot #{i+1}: Layer {layer} -> pos={np.round(pos, 3)}")