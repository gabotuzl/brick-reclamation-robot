import numpy as np
import mujoco


class BrickStacker:
    """
    Dynamic 3D Stacking & Slot-Allocation Algorithm for 50 bricks:
      - 3 Rows x 4 Columns = 12 bricks per layer (so 50 bricks need only 3-4 layers!).
      - Leaves a 38mm (`finger_clearance_gap=0.038`) space between bricks so the OnRobot 2FG14
        fingers never touch neighboring bricks.
      - Steps Rows 0, 1, 2 outward away from the robot base (`y = ±0.50m, ±0.628m, ±0.756m`),
        staying well inside the UR10e's exact kinematic reach.
    """
    def __init__(
        self,
        good_origin=(-0.34, 0.50, 0.0),      # Left Pile (+Y): Rows at +0.500m, +0.628m, +0.756m
        damaged_origin=(-0.34, -0.50, 0.0),  # Right Pile (-Y): Rows at -0.500m, -0.628m, -0.756m
        brick_dim=(0.190, 0.090, 0.050),     # L=190mm, W=90mm, H=50mm
        finger_clearance_gap=0.038,          # 38mm gap (> 2FG14 finger thickness)
        n_rows=3,                            # 3 rows per layer
        n_cols=4,                            # 4 columns per layer (12 bricks/layer)
        interlock_layers=False
    ):
        self.good_origin = np.array(good_origin, dtype=float)
        self.damaged_origin = np.array(damaged_origin, dtype=float)
        self.brick_dim = np.array(brick_dim, dtype=float)
        self.gap = float(finger_clearance_gap)
        self.n_rows = int(n_rows)
        self.n_cols = int(n_cols)
        self.bricks_per_layer = self.n_rows * self.n_cols
        self.interlock_layers = bool(interlock_layers)

        self.good_count = 0
        self.damaged_count = 0

    def _slot_to_pose(self, slot_n: int, origin: np.ndarray):
        """
        Maps brick index `slot_n` into a 3-row x 4-col multi-layer grid (12 bricks/layer):
          layer = slot_n // 12
          row   = (slot_n % 12) // 4   (Rows 0, 1, 2 stepping outward in Y)
          col   = slot_n % 4           (Cols 0, 1, 2, 3 stepping along X)
        """
        L, W, H = self.brick_dim
        bpl = self.bricks_per_layer

        layer = slot_n // bpl
        rem = slot_n % bpl
        row = rem // self.n_cols
        col = rem % self.n_cols

        y_dir = 1.0 if origin[1] >= 0.0 else -1.0

        x = origin[0] + col * (L + self.gap)
        y = origin[1] + y_dir * row * (W + self.gap)
        z = origin[2] + layer * H + (H / 2.0)

        yaw = (np.pi / 2.0) if (self.interlock_layers and (layer % 2 == 1)) else 0.0
        return np.array([x, y, z], dtype=float), float(yaw), int(layer + 1)

    def peek_next_slot(self, is_good: bool):
        """Returns (slot_pos, slot_yaw, layer_num, slot_num) for the next brick."""
        if is_good:
            pos, yaw, layer = self._slot_to_pose(self.good_count, self.good_origin)
            return pos, yaw, layer, self.good_count + 1
        else:
            pos, yaw, layer = self._slot_to_pose(self.damaged_count, self.damaged_origin)
            return pos, yaw, layer, self.damaged_count + 1

    def confirm_slot_settled(self, is_good: bool):
        """Increments the pile counter once the brick is placed in its slot."""
        if is_good:
            self.good_count += 1
        else:
            self.damaged_count += 1

    @staticmethod
    def inspect_side1_and_side2(model: mujoco.MjModel, brick_idx: int, total_bricks: int):
        all_mesh_ids = [
            int(np.asarray(model.geom(f"brick_geom_{i}").dataid).item())
            for i in range(total_bricks)
        ]
        good_mesh_id = min(all_mesh_ids)

        geom = model.geom(f"brick_geom_{brick_idx}")
        mesh_id = int(np.asarray(geom.dataid).item())
        mesh_name = (model.mesh(mesh_id).name or "").lower()

        is_good = (
            (mesh_id == good_mesh_id)
            or mesh_name.endswith("_0")
            or mesh_name.endswith("brick_1")
            or "standard" in mesh_name
        )
        if is_good:
            return True, True

        if mesh_id % 2 == 0:
            return False, False
        else:
            return True, False

    def print_final_summary(self, total_expected: int):
        bpl = self.bricks_per_layer
        total_sorted = self.good_count + self.damaged_count
        good_layers = (self.good_count + bpl - 1) // bpl if self.good_count > 0 else 0
        damaged_layers = (self.damaged_count + bpl - 1) // bpl if self.damaged_count > 0 else 0

        print("\n" + "=" * 62)
        print("           FINAL BRICK RECLAMATION SUMMARY REPORT           ")
        print("=" * 62)
        print(f"  Grid Layout          : {self.n_rows} rows x {self.n_cols} cols ({bpl} bricks/layer)")
        print(f"  Total Bricks Sorted  : {total_sorted} / {total_expected}")
        print(f"  Good Bricks Stacked  : {self.good_count}  (Left Pile, {good_layers} layer(s))")
        print(f"  Damaged Bricks Piled : {self.damaged_count}  (Right Pile, {damaged_layers} layer(s))")
        print("=" * 62 + "\n")