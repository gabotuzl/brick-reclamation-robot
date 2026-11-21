"""
Brick perception for the brick-reclamation robot (MIE1075 tasks 2.2 + 2.3).

    from perception import load_brick_model, perceive, choose_pick
    model = load_brick_model("perception/model_epoch6.pt")
    bricks = perceive(model, rgb, depth, cam_to_world)    # every detected brick, with pose + confidence
    target = choose_pick(bricks)                          # next brick to pick, or None

segmentation.py = task 2.2 (Mask R-CNN, needs PyTorch); pose.py = task 2.3 (numpy/scipy only).
PyTorch is only imported when the model is used, so estimate_poses() works without it.
See README.md.
"""
from .pose import (estimate_poses, perceive, choose_pick, depth_to_points, project,  # noqa: F401
                   MASK_THRESH, MIN_PIXELS_FULL, MIN_PIXELS_RELAXED, BRICK, H, W, F, CX, CY)

__version__ = "2.1"


def load_brick_model(weights_path, device=None):
    """Task 2.2: build Mask R-CNN (background + brick) and load the trained weights (model_epoch6.pt)."""
    from .segmentation import load_brick_model as _load
    return _load(weights_path, device)


def detect_bricks(model, rgb, score_thresh=0.5, mask_thresh=MASK_THRESH, min_pixels=200):
    """Task 2.2 alone: RGB photo -> (bricks, inst_map). perceive() calls this for you."""
    from .segmentation import detect_bricks as _detect
    return _detect(model, rgb, score_thresh=score_thresh, mask_thresh=mask_thresh, min_pixels=min_pixels)
