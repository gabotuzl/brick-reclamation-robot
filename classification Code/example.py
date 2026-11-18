"""
End-to-end example in Gabriel's simulator: drop a pile, inspect bricks exactly as the robot would, print the decisions.

    python -m classification.example              # 1 pile (5 bricks), from the repo's top folder
    python -m classification.example --piles 4    # more piles
    (or open this file in IDLE and press F5)

Needs wrist_best.pt and spin_best.pt in this folder (see README.md), plus: pip install -r classification/requirements.txt
On Linux without a screen: MUJOCO_GL=osmesa python -m classification.example

For each brick:
  1. wrist photo at the pre-grasp pose            -> classify_wrist()
  2. if the wrist didn't reject it: the brick is grasped from the pile (top face against the palm), held in front
     of the overview camera tilted 70 deg, and photographed at 12 wrist angles 30 deg apart -> classify_spin()
  3. decide() -> "reject" or "keep", printed next to the truth from the simulator
Only test bricks are used (library bricks the models never saw), in new piles (seed not used for any dataset).
In the simulator the arm is placed directly into each pose (no motion planning), as in the training data.
"""
import argparse, json, os, sys

import torch, torchvision  # noqa: F401  (import before mujoco: on some Linux setups the other order crashes)
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo folder: lets F5 in IDLE work
from classification import load_classifiers, classify_wrist, classify_spin, decide, N_VIEWS
from classification import generate_data as G       # Gabriel's sim + the camera poses used for the training data

S = G.S                                               # data_collection/spin_classification.py (Gabriel's)
HERE = os.path.dirname(os.path.abspath(__file__))
SPIN_STEP = 30                                        # degrees between spin views (12 x 30 = one full turn)


def spin_rgbs(model, data, renderer, brick, settled, q_present, rng):
    """The 12 spin photos: brick grasped from the pile, arm at the 70 deg presentation pose, wrist turned 30 deg
    between photos (same as generate_data.spin_photos, without writing labels)."""
    data.qpos[:] = settled
    mujoco.mj_forward(model, data)
    pos, rot, finger = G.grasp_from_pile(model, data, brick, rng)
    qadr, fingers = G.arm_indices(model)
    start = rng.uniform(0, SPIN_STEP)                 # the starting angle doesn't matter
    photos = []
    for v in range(N_VIEWS):
        data.qpos[:] = settled
        data.qpos[qadr] = q_present
        data.qpos[qadr[5]] += np.radians(start + v * SPIN_STEP)     # last wrist joint
        data.qpos[fingers] = finger
        mujoco.mj_kinematics(model, data)
        S.place_brick(model, data, brick, pos, rot)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="overview")
        photos.append(renderer.render())
    return photos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piles", type=int, default=1)
    ap.add_argument("--wrist", default=os.path.join(HERE, "wrist_best.pt"))
    ap.add_argument("--spin", default=os.path.join(HERE, "spin_best.pt"))
    args = ap.parse_args()
    for p in (args.wrist, args.spin):
        if not os.path.exists(p):
            sys.exit(f"missing {p}: download it from the team Drive (MIE1075 Project/classification/models/), see README.md")

    models = load_classifiers(args.wrist, args.spin)
    test_bricks = {n for n, s in json.load(open(os.path.join(HERE, "split.json"))).items() if s == "test"}
    right = total = 0
    print(f"{'pile':>4} {'brick':>5}  {'truth':8} {'wrist':>6} {'spin':>6}  decision")
    for ep in range(args.piles):
        rng = G.episode_seed(7, ep)                    # seed 7: not used for any training/val/test pile
        model, data, renderer = G.make_scene(50, p_damaged=0.5, names=test_bricks)
        q_present = G.presentation_q(model, data)      # 70 deg presentation pose
        G.build_pile_parked(model, data)
        settled = data.qpos.copy()
        for b in G.choose_bricks(model, data, renderer, rng):
            mesh = model.mesh(int(model.geom(f"brick_geom_{b}").dataid[0])).name
            truth = "damaged" if mesh.startswith("damaged") else "good"

            w = classify_wrist(models, G.wrist_photo(model, data, renderer, b, settled))      # stage 1
            s = None if w["damaged"] else classify_spin(models, spin_rgbs(model, data, renderer, b, settled,
                                                                          q_present, rng))  # stage 2
            result = decide(w, s)

            ok = (result == "reject") == (truth == "damaged")
            right, total = right + ok, total + 1
            spin_txt = "skip" if s is None else f"{s['score']:.3f}"
            print(f"{ep:>4} {b:>5}  {truth:8} {w['score']:6.3f} {spin_txt:>6}  {result:6} {'' if ok else '<- wrong'}")
        renderer.close()
    print(f"\n{right}/{total} bricks sorted correctly (expect ~95% over many piles; damage too small or hidden "
          f"from both cameras can't be caught)")


if __name__ == "__main__":
    main()
