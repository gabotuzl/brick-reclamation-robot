import numpy as np
import mujoco


class BrickStacker:
    """
    Dynamic 3D Slot & Bin Allocation:
      - GOOD Pallet (Left side, +Y): 3 rows x 4 cols grid (12 bricks/layer) on wooden pallet.
      - DAMAGED Bin (Behind robot, -X): non-overlapping drop points worked out from bin_center /
        bin_size (Dec 2: bricks turned 90 deg, side by side), each >= 4 cm from every wall.
    """
    def __init__(
        self,
        good_origin=(-0.34, 0.50, 0.10),
        damaged_origin=(-0.59, -0.19, 0.40),
        bin_center=(-0.59, -0.19),
        bin_size=(0.50, 0.56, 0.30),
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
        Drop points inside the reject bin, worked out from bin_center / bin_size (Dec 1: bin made smaller).
        Dec 2: bricks are turned 90 deg (long side along Y) and laid out side by side so none overlap:
        as many columns across X as fit (brick width + gap) and as many rows along Y as fit (brick length + gap),
        each brick >= 4 cm from every wall. Only after the floor is covered does the next layer go on top.
        Order spreads consecutive drops apart (alternating rows, outside columns first).
        """
        wall, margin, gap = 0.025, 0.04, 0.01
        L, W = float(self.brick_dim[0]), float(self.brick_dim[1])             # brick length, width
        span_x = self.bin_size[0] - 2 * (wall + margin)                       # room for brick centres+widths across X
        span_y = self.bin_size[1] - 2 * (wall + margin)
        nx = max(1, int((span_x + gap) // (W + gap)))                         # columns of bricks (width along X)
        ny = max(1, int((span_y + gap) // (L + gap)))                         # rows of bricks (length along Y)
        xs = [self.bin_center[0] + (i - (nx - 1) / 2.0) * (span_x - W) / max(nx - 1, 1) for i in range(nx)] if nx > 1 else [self.bin_center[0]]
        ys = [self.bin_center[1] + (j - (ny - 1) / 2.0) * (span_y - L) / max(ny - 1, 1) for j in range(ny)] if ny > 1 else [self.bin_center[1]]
        col_order = sorted(range(nx), key=lambda i: -abs(i - (nx - 1) / 2.0))  # outside columns first
        spots = []
        for k, i in enumerate(col_order):
            rows = range(ny) if k % 2 == 0 else range(ny - 1, -1, -1)       # snake through the rows
            spots += [(xs[i], ys[j]) for j in rows]
        x, y = spots[bin_n % len(spots)]

        # Release 10cm above the rim and step up 2cm every layer (at most 16cm above the rim)
        rim = float(self.bin_size[2])
        layer = bin_n // len(spots)
        z = min(max(float(self.damaged_origin[2]), rim + 0.10) + 0.02 * layer, rim + 0.16)
        return np.array([x, y, z], dtype=float), float(np.pi / 2.0), 1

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