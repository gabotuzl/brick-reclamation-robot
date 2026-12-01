import numpy as np
import mujoco


class BrickStacker:
    """
    Dynamic 3D Slot & Bin Allocation:
      - GOOD Pallet (Left side, +Y): 3 rows x 4 cols grid (12 bricks/layer) on wooden pallet.
      - DAMAGED Bin (Behind robot, -X): 11 staggered drop points across the 0.68m x 0.86m x 0.30m
        reject bin, with extra points along the +Y (lower/pallet-side) strip at 0° yaw so the
        entire bin floor fills evenly without clipping walls.
    """
    def __init__(
        self,
        good_origin=(-0.34, 0.50, 0.10),
        damaged_origin=(-0.68, -0.19, 0.40),
        bin_center=(-0.68, -0.19),
        bin_size=(0.68, 0.86, 0.30),
        brick_dim=(0.190, 0.090, 0.050),
        finger_clearance_gap=0.038,
        n_rows=3,
        n_cols=4,
        interlock_layers=False
    ):
        self.good_origin = np.array(good_origin, dtype=float)
        self.damaged_origin = np.array(damaged_origin, dtype=float)
        self.bin_center = np.array(bin_center, dtype=float)
        self.bin_size = np.array(bin_size, dtype=float)
        self.brick_dim = np.array(brick_dim, dtype=float)
        self.gap = float(finger_clearance_gap)

        self.good_rows = int(n_rows)
        self.good_cols = int(n_cols)
        self.good_bpl = self.good_rows * self.good_cols

        self.interlock_layers = bool(interlock_layers)
        self.good_count = 0
        self.damaged_count = 0

    def _good_slot_to_pose(self, slot_n: int):
        L, W, H = self.brick_dim
        layer = slot_n // self.good_bpl
        rem = slot_n % self.good_bpl
        row = rem // self.good_cols
        col = rem % self.good_cols

        x = self.good_origin[0] + col * (L + self.gap)
        y = self.good_origin[1] + row * (W + self.gap)
        z = self.good_origin[2] + layer * H + (H / 2.0)

        yaw = (np.pi / 2.0) if (self.interlock_layers and (layer % 2 == 1)) else 0.0
        return np.array([x, y, z], dtype=float), float(yaw), int(layer + 1)

    def _damaged_bin_drop_pose(self, bin_n: int):
        """
        Spreads drops across 11 staggered points inside the 0.68m x 0.86m x 0.30m reject bin
        (inner bounds X in [-0.995, -0.365], Y in [-0.595, +0.215]).
        Lower (+Y) points use yaw=0.0 so bricks sit parallel to the lower wall with >=4cm clearance.
        """
        half_pi = np.pi / 2.0

        # (x, y, yaw) — staggered across the whole bin with extra coverage on the +Y (lower) side
        drop_points = [
            (-0.50,  0.13, 0.0),      # 1. Lower-Left  (+X, +Y)
            (-0.85, -0.46, 0.0),      # 2. Upper-Right (-X, -Y)
            (-0.74,  0.13, 0.0),      # 3. Lower-Mid-Back (+Y, extra point 1)
            (-0.50, -0.46, half_pi),  # 4. Upper-Left  (+X, -Y)
            (-0.68, -0.19, 0.0),      # 5. Center
            (-0.60,  0.13, 0.0),      # 6. Lower-Mid-Front (+Y, extra point 2)
            (-0.85, -0.19, half_pi),  # 7. Mid-Back
            (-0.50, -0.19, half_pi),  # 8. Mid-Front
            (-0.86,  0.13, 0.0),      # 9. Lower-Right (-X, +Y)
            (-0.68, -0.46, half_pi),  # 10. Upper-Mid
            (-0.52,  0.02, 0.0),      # 11. Lower-Front bridge (+X, near +Y)
        ]
        x, y, yaw = drop_points[bin_n % len(drop_points)]

        # Release 10cm above the 0.30m rim and step up 2cm every 11 bricks (capped at 0.46m)
        round_idx = bin_n // len(drop_points)
        z = min(max(float(self.damaged_origin[2]), 0.40) + 0.02 * round_idx, 0.46)
        return np.array([x, y, z], dtype=float), float(yaw), 1

    def peek_next_slot(self, is_good: bool):
        """Returns (target_pos, target_yaw, layer_num, item_num) for the next brick."""
        if is_good:
            pos, yaw, layer = self._good_slot_to_pose(self.good_count)
            return pos, yaw, layer, self.good_count + 1
        else:
            pos, yaw, layer = self._damaged_bin_drop_pose(self.damaged_count)
            return pos, yaw, layer, self.damaged_count + 1

    def confirm_slot_settled(self, is_good: bool):
        """Increments the counter once the brick is placed or dropped."""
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
        total_sorted = self.good_count + self.damaged_count
        good_layers = (self.good_count + self.good_bpl - 1) // self.good_bpl if self.good_count > 0 else 0

        print("\n" + "=" * 62)
        print("           FINAL BRICK RECLAMATION SUMMARY REPORT           ")
        print("=" * 62)
        print(f"  Total Bricks Sorted  : {total_sorted} / {total_expected}")
        print(f"  Good Bricks Stacked  : {self.good_count}  (Left Pallet, {good_layers} layer(s))")
        print(f"  Damaged Bricks Binned: {self.damaged_count}  (Rear Reject Bin)")
        print("=" * 62 + "\n")