"""
Quick check that the perception package works, on one photo from the simulator's overview camera
(the robot's fixed camera in main.py, 50-brick pile).

    python -m perception.example                       # full pipeline: 2.2 model + 2.3 poses
    python -m perception.example --answer-masks        # 2.3 only, on the simulator's true outlines (no PyTorch)
    python -m perception.example --weights path/to/model_epoch6.pt

Run it from the repo's top folder. It prints the confident bricks (world frame) and how far each one is
from the simulator's answer key, then the brick choose_pick() would pick next.
Expected with the real model: ~10-15 confident bricks, nearly all within 10 mm / 5 degrees.
"""
import argparse
import os
import time

import numpy as np

import perception as P

HERE = os.path.dirname(os.path.abspath(__file__))


def rot_err_deg(Ra, Rb):
    """Angle between two brick rotations, ignoring the brick's 180-degree symmetries."""
    best = 180.0
    for d in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
        c = (np.trace(Ra.T @ Rb @ np.diag(d)) - 1) / 2
        best = min(best, np.degrees(np.arccos(np.clip(c, -1, 1))))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "model_epoch6.pt"))
    ap.add_argument("--answer-masks", action="store_true", help="skip the 2.2 model, use the true outlines")
    args = ap.parse_args()

    z = np.load(os.path.join(HERE, "sample", "scene.npz"))
    depth, T = z["depth"], z["cam_to_world"]
    t0 = time.time()
    if args.answer_masks:
        inst = z["answer_inst_map"]
        bricks = P.estimate_poses(depth, inst, cam_to_world=T)
        print(f"2.3 on the simulator's true outlines: {len(bricks)} bricks, {time.time() - t0:.1f} s")
    else:
        from PIL import Image
        if not os.path.exists(args.weights):
            raise SystemExit(f"Model not found: {args.weights}\nDownload model_epoch6.pt (see README.md) "
                             f"or run with --answer-masks to test 2.3 without it.")
        rgb = np.array(Image.open(os.path.join(HERE, "sample", "rgb.png")))[..., :3]
        model = P.load_brick_model(args.weights)
        print(f"model loaded on {next(model.parameters()).device}")
        t0 = time.time()
        bricks = P.perceive(model, rgb, depth, cam_to_world=T)
        print(f"2.2 + 2.3: {len(bricks)} bricks detected, {time.time() - t0:.1f} s")

    conf = [b for b in bricks if b["confident"]]
    print(f"{len(conf)} confident (level 2), {sum(b['level'] == 1 for b in bricks)} level 1, "
          f"{sum(b['level'] == 0 for b in bricks)} not yet\n")
    print(" id   x (m)   y (m)   z (m)  length  |  error vs answer key")
    good = 0
    for b in conf:
        d = np.linalg.norm(z["true_pos"] - b["pos"], axis=1)
        k = int(np.argmin(d))
        re = rot_err_deg(b["rot"], z["true_rot"][k])
        ok = d[k] <= 0.010 and re <= 5
        good += ok
        print(f"{b['id']:3d}  {b['pos'][0]:6.3f}  {b['pos'][1]:6.3f}  {b['pos'][2]:6.3f}  {1000 * b['length']:4.0f} mm"
              f"  |  {1000 * d[k]:5.1f} mm  {re:4.1f} deg  {z['true_defect'][k]:<10s} {'ok' if ok else 'OFF'}")
    print(f"\n{good} of {len(conf)} confident poses within 10 mm / 5 deg")
    pick = P.choose_pick(bricks)                 # world frame, so the default up = +z is right
    if pick is not None:
        print(f"choose_pick -> brick {pick['id']} (level {pick['level']}) at {np.round(pick['pos'], 3)}")


if __name__ == "__main__":
    main()
