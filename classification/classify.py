"""
Brick damage classification for the robot (tasks 2.4 + 2.5): two checks, then one decision.

    from classification import load_classifiers, classify_wrist, classify_spin, decide

    models = load_classifiers("classification/wrist_best.pt", "classification/spin_best.pt")   # once
    w = classify_wrist(models, wrist_rgb)          # stage 1: wrist photo at the pre-grasp pose
    if w["damaged"]:
        ...                                        # reject: no need to spin it
    else:
        s = classify_spin(models, spin_rgbs)       # stage 2: 12 overview photos while the wrist turns it
    result = decide(w, s)                          # "reject" or "keep"

Both models are ResNet-18s that answer "is damage visible in this image?" with a score from 0 to 1.
The thresholds below were chosen on the validation bricks and frozen; they only hold for the camera
poses described in README.md (wrist pre-grasp photo, 70 deg spin pose, 12 views 30 deg apart).
"""
import numpy as np

# ---------------------------------------------------------------- frozen settings (see README.md)
IMAGE_SHAPE = (480, 640)                     # both cameras render 640 x 480
CROPS = {"wrist": (210, 73, 224, 320),       # (left, top, width, height) in pixels, from crops.json (v3)
         "spin": (160, 109, 320, 256)}       # v3: taller than v2 (160,142,320,192): a swung brick reaches further
# Version 3 (Nov 29): spin model retrained on realistic grasps: brick 5-35 mm deep in the gripper (v2) and swung up to
# 25 deg about the jaw axis (v3), as Gabriel's policy really holds it. Wrist model unchanged since v1. Thresholds
# re-picked on the v3 validation bricks (Drive classification/v3/thresholds.json), same rules as before.
WRIST_THRESHOLD = 0.685                      # rejects 1% of good val bricks (v1: 0.705, v2: 0.685)
SPIN_THRESHOLD = 0.388                       # rejects 4% of good val bricks, 12 views, mean of top 2 (v1 0.307, v2 0.300)
N_VIEWS = 12                                 # spin views, 30 deg apart (one full turn)
TOP_K = 2                                    # spin score = mean of the 2 highest view scores

_MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255     # ImageNet normalization (as in training)
_STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def load_classifiers(wrist_weights, spin_weights, device=None):
    """Build both ResNet-18s and load the trained weights (wrist_best.pt, spin_best.pt). Call once."""
    import torch, torch.nn as nn, torchvision
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    models = {"device": device}
    for cam, path in (("wrist", wrist_weights), ("spin", spin_weights)):
        net = torchvision.models.resnet18(weights=None)
        net.fc = nn.Linear(net.fc.in_features, 1)
        net.load_state_dict(torch.load(path, map_location=device))
        models[cam] = net.to(device).eval()
    return models


def _crop(rgb, cam):
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[:2] != IMAGE_SHAPE or rgb.shape[2] not in (3, 4):
        raise ValueError(f"{cam} image must be 480 x 640 x 3 (RGB) or x 4 (RGBA), got {rgb.shape}")
    if rgb.dtype != np.uint8:      # e.g. a 0-1 float image would be scored silently wrong
        raise ValueError(f"{cam} image must be uint8 (0-255), as MuJoCo's Renderer returns, got {rgb.dtype}")
    left, top, w, h = CROPS[cam]
    return rgb[top:top + h, left:left + w, :3]


def scores(models, cam, images):
    """Raw damage scores (0-1), one per image, for camera "wrist" or "spin"."""
    import torch
    x = np.stack([_crop(im, cam) for im in images]).astype(np.float32)
    x = (x - _MEAN) / _STD
    x = torch.from_numpy(x).permute(0, 3, 1, 2).to(models["device"])
    with torch.no_grad():
        return torch.sigmoid(models[cam](x).squeeze(1)).cpu().numpy()


def classify_wrist(models, rgb):
    """Stage 1. rgb: the wrist camera photo at the pre-grasp pose (480 x 640 x 3 uint8).
    Returns {"score", "damaged"}; damaged = the brick can be rejected without picking it for the spin."""
    s = float(scores(models, "wrist", [rgb])[0])
    return {"score": s, "damaged": s >= WRIST_THRESHOLD}


def classify_spin(models, rgbs):
    """Stage 2. rgbs: the 12 overview camera photos of the held brick, 30 deg apart (any order).
    Returns {"score", "view_scores", "damaged"}; score = mean of the 2 highest view scores."""
    if len(rgbs) != N_VIEWS:
        raise ValueError(f"the spin check needs exactly {N_VIEWS} views (30 deg apart), got {len(rgbs)}; "
                         "the threshold is only valid for 12 views")
    v = scores(models, "spin", rgbs)
    s = float(np.sort(v)[-TOP_K:].mean())
    return {"score": s, "view_scores": v.tolist(), "damaged": s >= SPIN_THRESHOLD}


def decide(wrist, spin=None):
    """The system rule: the wrist check rejects on its own; otherwise the spin decides.
    Returns "reject" or "keep". Raises if the wrist passed the brick but no spin result is given."""
    if wrist["damaged"]:
        return "reject"
    if spin is None:
        raise ValueError("the wrist check passed this brick, so it needs the spin check before deciding")
    return "reject" if spin["damaged"] else "keep"
