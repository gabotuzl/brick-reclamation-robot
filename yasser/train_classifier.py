import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np
from PIL import Image

from sim.objects import add_bricks, add_camera, add_gripper, random_tilt
from sim.camera import wrist_camera_snapshot
from yasser.classifier import BrickConditionClassifier, TORCH_AVAILABLE

SCENE = str(PROJECT_ROOT / "assets" / "universal_robots_ur10e" / "scene.xml")
GRIPPER = str(PROJECT_ROOT / "assets" / "robotiq_2f85" / "2f85.xml")


def generate_wrist_cam_dataset_and_train(num_samples=200, epochs=8):
    good_dir = PROJECT_ROOT / "data" / "classifier_dataset" / "good"
    damaged_dir = PROJECT_ROOT / "data" / "classifier_dataset" / "damaged"
    os.makedirs(good_dir, exist_ok=True)
    os.makedirs(damaged_dir, exist_ok=True)

    spec = mujoco.MjSpec.from_file(SCENE)
    add_bricks(spec, n_bricks=12, perfect_bricks=False)
    add_camera(spec, "wrist_cam", pos=[0, 0.1, 0], target=[0, 0.3, 0], parent="wrist_3_link")
    add_gripper(spec, GRIPPER)

    model = spec.compile()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=240, width=320)

    # Position UR10e wrist camera looking straight down
    inspect_q = np.array([0.0, -1.35, 1.65, -1.87, -1.57, 0.0])
    data.qpos[:6] = inspect_q
    data.ctrl[:6] = inspect_q
    mujoco.mj_forward(model, data)

    cam = data.camera("wrist_cam")
    focal_xy = cam.xpos[:2].copy()

    print(f"[Dataset Gen] Generating {num_samples} wrist_cam images around XY={np.round(focal_xy, 2)}...")

    for sample_idx in range(num_samples):
        for b in range(12):
            data.joint(f"brick_joint_{b}").qpos[:3] = [-4.0, -0.4 + 0.4 * b, 0.3]

        b_idx = sample_idx % 12
        geom_model = model.geom(f"brick_geom_{b_idx}")
        mesh_name = model.mesh(geom_model.dataid).name
        is_good = (mesh_name == "brick_mesh_0")

        jitter = np.random.uniform(-0.04, 0.04, size=2)
        brick_joint = data.joint(f"brick_joint_{b_idx}")
        brick_joint.qpos[:] = [
            focal_xy[0] + jitter[0],
            focal_xy[1] + jitter[1],
            0.035,
            *random_tilt(max_tilt=35)
        ]
        mujoco.mj_forward(model, data)

        rgb = wrist_camera_snapshot(data, renderer)
        out_folder = good_dir if is_good else damaged_dir
        Image.fromarray(rgb).save(out_folder / f"sample_{sample_idx:04d}_{mesh_name}.png")

    if TORCH_AVAILABLE:
        classifier = BrickConditionClassifier(pretrained=True, freeze_backbone=True)
        classifier.fine_tune(epochs=epochs)
    else:
        print("[Dataset Gen] Images saved! Install torch & torchvision to run ResNet-18 fine-tuning.")


if __name__ == "__main__":
    generate_wrist_cam_dataset_and_train(num_samples=200, epochs=8)
    