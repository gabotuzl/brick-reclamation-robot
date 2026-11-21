"""
Brick segmentation (task 2.2) - trained Mask R-CNN that finds every brick in a photo.

Usage:
    from perception import load_brick_model, detect_bricks
    model = load_brick_model("model_epoch6.pt")
    bricks, inst_map = detect_bricks(model, rgb)     # rgb: HxWx3 uint8 image (e.g. MuJoCo renderer output)

bricks:   list of dicts, most confident first:
            {"mask": HxW bool array, "box": [x1, y1, x2, y2] in pixels, "score": 0-1 confidence}
inst_map: HxW int16 array, same format as the dataset labels:
            pixel value i = bricks[i], -1 = no brick
"""
import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


def load_brick_model(weights_path, device=None):
    """Build Mask R-CNN with 2 classes (background + brick) and load the trained weights."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(model.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def detect_bricks(model, rgb, score_thresh=0.5, mask_thresh=0.7, min_pixels=200):
    """Find the bricks in one RGB image (HxWx3 uint8). Returns (bricks, inst_map)."""
    device = next(model.parameters()).device
    image = torch.from_numpy(np.ascontiguousarray(rgb[..., :3])).permute(2, 0, 1).float().div(255).to(device)
    pred = model([image])[0]

    keep = pred["scores"] > score_thresh                          # only confident detections
    masks = (pred["masks"][keep, 0] > mask_thresh).cpu().numpy()  # per-pixel probability -> True/False
    boxes = pred["boxes"][keep].cpu().numpy()
    scores = pred["scores"][keep].cpu().numpy()                   # already sorted, most confident first

    # Build a one-brick-per-pixel map; where masks overlap, the more confident brick wins
    inst_map = np.full(rgb.shape[:2], -1, dtype=np.int16)
    bricks = []
    for m, b, s in zip(masks, boxes, scores):
        m = m & (inst_map == -1)                                   # drop pixels already taken by a more confident brick
        if m.sum() < min_pixels:                                   # too small after overlap removal: skip
            continue
        inst_map[m] = len(bricks)
        bricks.append({"mask": m, "box": b.tolist(), "score": float(s)})
    return bricks, inst_map
