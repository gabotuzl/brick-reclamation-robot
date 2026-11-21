import os
import sys
import inspect
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "yasser" else CURRENT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np

# Use Gabriel's untouched sim modules
from sim.viewer import run_viewer
from sim.objects import add_bricks, drop_brick, add_camera, add_gripper
from sim.camera import overview_camera_snapshot, wrist_camera_snapshot

# Import our 2 separated modules: path.py and stacking.py
from yasser.path import UR10ePathPlanner
from yasser.stacking import BrickStacker
from yasser.classifier import BrickConditionClassifier

SCENE = str(PROJECT_ROOT / "assets" / "universal_robots_ur10e" / "scene.xml")


def find_gripper_xml() -> str:
    """Auto-detects the OnRobot 2FG14 XML from Gabriel's git pull (with fallback to 2f85)."""
    candidates = list((PROJECT_ROOT / "assets").rglob("*2fg14*.xml"))
    if not candidates:
        candidates = [
            p for p in (PROJECT_ROOT / "assets").rglob("*.xml")
            if "universal_robots" not in str(p).lower() and "scene" not in p.name.lower()
        ]
    if candidates:
        return str(candidates[0])
    return str(PROJECT_ROOT / "assets" / "robotiq_2f85" / "2f85.xml")


def add_wooden_pallet(
    spec: mujoco.MjSpec,
    name: str,
    center_xy: tuple,
    size_xyz: tuple = (0.96, 0.44, 0.10)
):
    """
    Adds a realistic, raised 3D wooden industrial pallet (or loads `assets/pallet.stl` if present)
    at `center_xy`.
      - Acts as a physical barrier so scattered floor bricks NEVER roll into the sorting zones!
      - Elevates the stacking surface by `size_xyz[2]` (10 cm) off the floor.
    """
    lx, ly, hz = size_xyz
    cx, cy = center_xy

    pallet_body = spec.worldbody.add_body(name=name, pos=[cx, cy, 0.0])

    # Solid collision barrier box (keeps stray falling bricks from entering the pallet footprint!)
    pallet_body.add_geom(
        name=f"{name}_collision_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[lx / 2.0, ly / 2.0, hz / 2.0],
        pos=[0.0, 0.0, hz / 2.0],
        rgba=[0.58, 0.41, 0.24, 0.0],  # Invisible solid collision volume
        contype=1,
        conaffinity=1
    )

    # Visual 3D Wooden Pallet: 3 longitudinal stringer beams + 7 top deck slats
    beam_h = 0.075
    slat_h = hz - beam_h
    wood_dark = [0.55, 0.38, 0.21, 1.0]
    wood_light = [0.76, 0.57, 0.35, 1.0]

    # 3 Support Stringers along X
    for i, y_off in enumerate([-ly * 0.42, 0.0, ly * 0.42]):
        pallet_body.add_geom(
            name=f"{name}_beam_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[lx / 2.0, 0.025, beam_h / 2.0],
            pos=[0.0, y_off, beam_h / 2.0],
            rgba=wood_dark,
            contype=0,
            conaffinity=0
        )

    # 7 Top Deck Boards along X (forming the slatted pallet surface at z = hz)
    n_slats = 7
    slat_w = (ly / n_slats) * 0.78
    y_positions = np.linspace(-ly / 2.0 + slat_w / 2.0, ly / 2.0 - slat_w / 2.0, n_slats)
    for j, y_slat in enumerate(y_positions):
        pallet_body.add_geom(
            name=f"{name}_slat_{j}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[lx / 2.0, slat_w / 2.0, slat_h / 2.0],
            pos=[0.0, float(y_slat), beam_h + slat_h / 2.0],
            rgba=wood_light if (j % 2 == 0) else [0.70, 0.51, 0.30, 1.0],
            contype=0,
            conaffinity=0
        )


GRIPPER = find_gripper_xml()
N_BRICKS = 50
PILE_CENTER = [0.68, 0.0]  # Shifted slightly forward (+0.68m) to keep pile even cleaner
PALLET_HEIGHT = 0.10       # 10 cm tall raised wooden pallets


class Every:
    def __init__(self, hz):
        self.period = 1.0 / hz
        self.next = 0.0

    def __call__(self, t):
        if t >= self.next:
            self.next += self.period
            return True
        return False


def select_nearest_brick(data: mujoco.MjData, candidates: list) -> int:
    """Selects the highest/nearest brick on top of the pile."""
    return max(candidates, key=lambda idx: data.body(f"brick_body_{idx}").xipos[2])


if __name__ == '__main__':
    os.makedirs(PROJECT_ROOT / "data" / "inspection_views", exist_ok=True)

    spec = mujoco.MjSpec.from_file(SCENE)
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10

    # 1. Add Left (GOOD) and Right (DAMAGED) raised wooden pallets to the scene!
    #    Grid X spans col 0..3: [-0.34, +0.344] -> center X = 0.00, length = 0.96m
    #    Grid Y spans row 0..2: [±0.50, ±0.756] -> center Y = ±0.628, width = 0.44m
    add_wooden_pallet(spec, "good_pallet", center_xy=(0.00, 0.628), size_xyz=(0.96, 0.44, PALLET_HEIGHT))
    add_wooden_pallet(spec, "damaged_pallet", center_xy=(0.00, -0.628), size_xyz=(0.96, 0.44, PALLET_HEIGHT))

    add_bricks(spec, n_bricks=N_BRICKS, perfect_bricks=False)
    add_camera(spec, "overview", pos=[0.5, -1.0, 1.5], target=[0.5, 0.0, 0.0])
    add_camera(spec, "wrist_cam", pos=[0, 0.1, 0], target=[0, 0.3, 0], parent="wrist_3_link")

    sig = inspect.signature(add_gripper)
    if len(sig.parameters) >= 2:
        add_gripper(spec, GRIPPER)
    else:
        add_gripper(spec)

    model = spec.compile()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)

    path_planner = UR10ePathPlanner(model, data)

    # 2. Initialize BrickStacker at z = PALLET_HEIGHT (0.10m) so bricks stack on top of the pallets!
    stacker = BrickStacker(
        good_origin=(-0.34, 0.50, PALLET_HEIGHT),      # Left Pallet (+Y), elevated at z = 0.10m
        damaged_origin=(-0.34, -0.50, PALLET_HEIGHT),  # Right Pallet (-Y), elevated at z = 0.10m
        brick_dim=(0.190, 0.090, 0.050),
        finger_clearance_gap=0.038,                    # 38mm clearance (> 2FG14 finger width)
        n_rows=3,                                      # 3 rows x 4 cols = 12 bricks/layer
        n_cols=4
    )

    classifier = BrickConditionClassifier(pretrained=True)
    weights_ready = classifier.load_weights_if_available()

    # 3. Start at PARKING POSITION while bricks drop
    data.qpos[:6] = path_planner.PARKING_Q
    data.ctrl[:6] = path_planner.PARKING_Q
    mujoco.mj_forward(model, data)

    drop_brick_tick = Every(8)
    next_brick = 0
    sorted_bricks = set()
    pile_settled_time = None

    robot_state = "PARKING_TO_HOME"
    active_brick_idx = None
    side2_pass_cached = False
    summary_printed = False

    print(f"[main_yasser.py] Added dual wooden pallets (height={PALLET_HEIGHT*100:.0f}cm) for GOOD & DAMAGED stacks.")
    print(f"[main_yasser.py] Robot waiting at PARKING POSITION. Dropping {N_BRICKS} bricks...")

    for _ in run_viewer(model, data):
        # PHASE 1: Drop bricks into pile while robot waits at PARKING_Q
        if next_brick < N_BRICKS and drop_brick_tick(data.time):
            drop_brick(
                data,
                next_brick,
                brick_dim=[0.190, 0.090, 0.050],
                pile_center=PILE_CENTER
            )
            next_brick += 1
            if next_brick == N_BRICKS:
                pile_settled_time = data.time + 1.5
                print(f"[main_yasser.py] All {N_BRICKS} bricks dropped. Moving from PARKING to HOME POSITION...")

        # PHASE 2: Execute Sorting Loop onto the Raised Wooden Pallets
        if pile_settled_time is not None and data.time >= pile_settled_time:
            is_busy = path_planner.step(data.time)

            if not is_busy:
                # STEP 1 (Once at start): Move from PARKING POSITION to HOME POSITION
                if robot_state == "PARKING_TO_HOME":
                    path_planner.plan_parking_to_home()
                    robot_state = "AT_HOME_CHECK_1_THEN_TELEPORT"

                # STEP 2 (At HOME POSITION above pile):
                elif robot_state == "AT_HOME_CHECK_1_THEN_TELEPORT":
                    if len(sorted_bricks) < N_BRICKS:
                        candidates = [i for i in range(N_BRICKS) if i not in sorted_bricks]
                        active_brick_idx = select_nearest_brick(data, candidates)
                        sorted_bricks.add(active_brick_idx)

                        # 1. Take Check 1 snapshot at the pile BEFORE grasping
                        if weights_ready:
                            pile_rgb = wrist_camera_snapshot(data, renderer)
                            check1_good, _ = classifier.predict_image(pile_rgb)
                            side2_pass_cached = True
                        else:
                            check1_good, side2_pass_cached = stacker.inspect_side1_and_side2(
                                model, active_brick_idx, N_BRICKS
                            )

                        # 2. Attach brick to the 2FG14 gripper at HOME POSITION
                        path_planner.teleport_brick_to_gripper(active_brick_idx)
                        print(f"\n=======================================================")
                        print(
                            f"[Brick {len(sorted_bricks)}/{N_BRICKS}] Checked Brick #{active_brick_idx} "
                            f"on pile BEFORE grasp, then attached to 2FG14 gripper at HOME POSITION."
                        )

                        # 3a. If DAMAGED on Check 1 -> Calculate next DAMAGED pallet slot & sort immediately!
                        if not check1_good:
                            slot_pos, slot_yaw, layer_num, slot_num = stacker.peek_next_slot(is_good=False)
                            pile_label = f"DAMAGED Pallet (Layer {layer_num}, Slot #{slot_num})"
                            print(f"  -> [Pre-Grasp Check 1: DAMAGED] Skipping 180-deg rotation -> Sorting to {pile_label}")
                            path_planner.plan_sort_brick_and_return_home(
                                slot_pos,
                                slot_yaw,
                                is_good=False,
                                pile_label=pile_label,
                                on_release_callback=lambda: stacker.confirm_slot_settled(False)
                            )
                            robot_state = "AT_HOME_CHECK_1_THEN_TELEPORT"

                        # 3b. If GOOD on Check 1 -> Rotate gripper 180 deg to check bottom side!
                        else:
                            print("  -> [Pre-Grasp Check 1: GOOD] Rotating gripper 180 deg to check bottom side...")
                            path_planner.plan_rotate_gripper_180()
                            robot_state = "CHECK_2_AND_SORT"

                    else:
                        # All 50 bricks sorted! Move from HOME POSITION back to PARKING POSITION
                        path_planner.plan_home_to_parking()
                        robot_state = "FINISHED_AT_PARKING"

                # STEP 3 (After 180-deg rotation): Run Check 2, calculate pallet slot coordinates, and stack
                elif robot_state == "CHECK_2_AND_SORT":
                    face2_rgb, _ = overview_camera_snapshot(data, renderer)
                    if weights_ready:
                        is_good, _ = classifier.predict_image(face2_rgb)
                    else:
                        is_good = bool(side2_pass_cached)

                    slot_pos, slot_yaw, layer_num, slot_num = stacker.peek_next_slot(is_good=is_good)
                    pile_name = "GOOD Pallet" if is_good else "DAMAGED Pallet"
                    pile_label = f"{pile_name} (Layer {layer_num}, Slot #{slot_num})"

                    print(
                        f"  -> [Check 2 (after 180° flip): {'GOOD' if is_good else 'DAMAGED'}] "
                        f"-> Sorting to {pile_label}"
                    )
                    path_planner.plan_sort_brick_and_return_home(
                        slot_pos,
                        slot_yaw,
                        is_good=is_good,
                        pile_label=pile_label,
                        on_release_callback=lambda g=is_good: stacker.confirm_slot_settled(g)
                    )
                    robot_state = "AT_HOME_CHECK_1_THEN_TELEPORT"

                # STEP 4 (At PARKING POSITION at the end): Print final summary
                elif robot_state == "FINISHED_AT_PARKING" and not summary_printed:
                    stacker.print_final_summary(N_BRICKS)
                    summary_printed = True