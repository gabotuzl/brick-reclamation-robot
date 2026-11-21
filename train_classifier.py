import os
import mujoco
import numpy as np
from PIL import Image

from sim.objects import add_bricks, add_camera, add_gripper, random_tilt
from sim.camera import wrist_camera_snapshot
from sim.classifier import BrickConditionClassifier

SCENE = "assets/universal_robots_ur10e/scene.xml"
GRIPPER = "assets/robotiq_2f85/2f85.xml"


def generate_wrist_cam_dataset_and_train(num_samples=200, epochs=8):
    """
    Implements the 'wrist camera training scene' TODO from main.py:
    1. Positions the UR10e wrist camera looking straight down at [0.55, 0.0, 0.30].
    2. Cycles through all 6 brick meshes (50% Brick 1 Good, 50% Bricks 2..6 Damaged).
    3. Captures close-up wrist_cam RGB snapshots and saves them to:
         - data/classifier_dataset/good/
         - data/classifier_dataset/damaged/
    4. Fine-tunes the pre-trained ResNet-18 model and saves 'data/classifier_weights.pth'.
    """
    good_dir = "data/classifier_dataset/good"
    damaged_dir = "data/classifier_dataset/damaged"
    os.makedirs(good_dir, exist_ok=True)
    os.makedirs(damaged_dir, exist_ok=True)

    spec = mujoco.MjSpec.from_file(SCENE)
    add_bricks(spec, n_bricks=12, perfect_bricks=False)
    add_camera(spec, "wrist_cam", pos=[0, 0.1, 0], target=[0, 0.3, 0], parent="wrist_3_link")
    add_gripper(spec, GRIPPER)

    model = spec.compile()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=240, width=320)

    # Set UR10e arm to a fixed inspection pose overlooking [0.55, 0.0, 0.05]
    inspect_q = np.array([0.0, -1.35, 1.65, -1.87, -1.57, 0.0])
    data.qpos[:6] = inspect_q
    data.ctrl[:6] = inspect_q
    mujoco.mj_forward(model, data)

    # Find where the wrist_cam is looking on the table
    cam = data.camera("wrist_cam")
    focal_xy = cam.xpos[:2].copy()

    print(f"[Dataset Gen] Generating {num_samples} wrist_cam images around XY={np.round(focal_xy, 2)}...")

    for sample_idx in range(num_samples):
        # Park all bricks away first
        for b in range(12):
            data.joint(f"brick_joint_{b}").qpos[:3] = [-4.0, -0.4 + 0.4 * b, 0.3]

        # Pick one brick to place under the wrist camera
        b_idx = sample_idx % 12
        geom_model = model.geom(f"brick_geom_{b_idx}")
        mesh_name = model.mesh(geom_model.dataid).name
        is_good = (mesh_name == "brick_mesh_0")

        # Randomize XY jitter and yaw/tilt under the wrist camera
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
        Image.fromarray(rgb).save(f"{out_folder}/sample_{sample_idx:04d}_{mesh_name}.png")

    # Fine-tune pre-trained ResNet-18 on the newly collected wrist camera images
    classifier = BrickConditionClassifier(pretrained=True, freeze_backbone=True)
    classifier.fine_tune(
        dataset_dir="data/classifier_dataset",
        save_path="data/classifier_weights.pth",
        epochs=epochs
    )


if __name__ == "__main__":
    generate_wrist_cam_dataset_and_train(num_samples=200, epochs=8)