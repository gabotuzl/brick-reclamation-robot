"""
Brick damage classification for the brick-reclamation robot (MIE1075 tasks 2.4 + 2.5).

    from classification import load_classifiers, classify_wrist, classify_spin, decide
    models = load_classifiers("classification/wrist_best.pt", "classification/spin_best.pt")
    w = classify_wrist(models, wrist_rgb)                       # stage 1, before picking
    s = None if w["damaged"] else classify_spin(models, spin_rgbs)   # stage 2, 12 views
    decide(w, s)                                                # "reject" or "keep"

classify.py = what the robot uses; generate_data.py = makes the training data (see README.md).
"""
from .classify import (load_classifiers, classify_wrist, classify_spin, decide, scores,  # noqa: F401
                       CROPS, WRIST_THRESHOLD, SPIN_THRESHOLD, N_VIEWS, TOP_K)

__version__ = "1.0"
