# Brick Reclamation Robot

A robot that sorts an unstructured pile of bricks: it picks every brick it can reach, checks it for damage, and stacks
good bricks on a pallet and drops damaged ones in a reject bin. It combines AI with traditional robotics:
**segmentation** (Mask R-CNN), **pose estimation**, damage **classification** (ResNet-18), **grasping** (a PPO
reinforcement-learning policy) and **path planning**. It runs entirely in simulation (MuJoCo), with a UR10e arm and an
OnRobot 2FG14 gripper.


https://github.com/user-attachments/assets/e6a5308e-0eb1-4e5c-a807-56b5eaac8752


**Final test** (5 unseen piles × 30 bricks): all 149 reachable bricks sorted, **98% to the right place**, all 66
damaged bricks caught, 3 of 83 good bricks wrongly rejected, 94% of grasps succeeded when the gripper's path was clear.

Jump to: [How it works](#how-it-works) · [Running it](#running-it) · [Dependencies](#dependencies)

---

## How it works

Each pick: **photo → find bricks → choose one → wrist check → grasp → spin check → sort**, repeated until nothing
pickable is left.

| System | What it does | Code |
|---|---|---|
| **Simulation** | MuJoCo scene with a UR10e arm, an OnRobot 2FG14 parallel gripper, an overview RGB-D camera and a wrist RGB camera. 400 procedurally generated bricks (half damaged: broken ends, chips, spalls, cracks) are dropped into random piles. | `sim/`, `config.py`, `assets/`, `make_bricks.py` |
| **Segmentation** | Mask R-CNN (ResNet-50 FPN, fine-tuned on simulated piles) outlines every brick in the overview photo. | `perception/segmentation.py` |
| **Pose estimation** | Turns each outline + the depth image into 3D points and fits a brick-sized box, giving each brick's position, orientation and a trust level (median error 1.5 mm). Then chooses the brick to pick: trusted, reachable, with a clear path for the open gripper. | `perception/pose.py`, `perception/choose.py` |
| **Classification** | Two ResNet-18 damage classifiers: one on a wrist-camera photo before the grasp (top face), one on 12 photos of the held brick spun in front of the overview camera (the other faces). | `classification/` |
| **Grasping** | A PPO policy (Stable-Baselines3) does the last 18 cm of each pick: it descends, aligns, closes and lifts, using an 84×84 wrist image and the arm's state. It is as accurate as a scripted grasp but 30% faster, and re-centres on pose errors up to twice the finger clearance. Standing bricks are first pushed over by a scripted manoeuvre. | `reinforcement_learning/` |
| **Path planning** | Smooth minimum-jerk joint paths and cylindrical arcs around the robot's base carry each brick to the next pallet slot (good) or a free drop spot in the bin (damaged). | `yasser/` |
| **Integration** | The loop that ties it all together, with retries and extra rounds for bricks that failed or were hidden. | `main.py`, `integration/` |

Each folder has its own README with the details and test results.

---

## Running it

### 1. Set up

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the trained models

The segmentation and classification models are too big for GitHub. Download them and put them here:

| File | Put it in | Download |
|---|---|---|
| `model_epoch6.pt` (segmentation, 176 MB) | `perception/` | [link](https://drive.google.com/drive/folders/1gMHCkSW29KA_rbA_YJLggvsckv72iO7H?usp=drive_link) |
| `wrist_best.pt`, `spin_best.pt` (classifiers, ~45 MB each) | `classification/` | [link](https://drive.google.com/drive/folders/1gMHCkSW29KA_rbA_YJLggvsckv72iO7H?usp=drive_link) |

The grasping policy is already in the repo (`reinforcement_learning/results/model/`).

### 3. Run the robot

```bash
python main.py                       # clears whole piles and saves the results
python -m integration.demo_final     # the same robot in the MuJoCo viewer, with a step-by-step walkthrough
```

Settings are at the top of `main.py` (`PILES`, `FIRST_SEED`, `BRICKS`, `VIEW`, `OUT_FOLDER`) and of the demo (`PILE`,
`BRICKS`, `STEP_MODE`, `SPEED`). Results go to `integration/<OUT_FOLDER>/` (`attempts.csv`, `piles.csv`). One 30-brick pile takes about 6 minutes. On Linux without
a screen, prefix with `MUJOCO_GL=egl` (the demo needs a screen).

### 4. Data collection and training (optional)

All commands run from this folder. The models above are the results; you only need this to retrain.

**Segmentation and pose estimation**
```bash
python -m data_collection.pose_estimation     # photos + depth + brick labels -> data/pose_estimation/ (1000 piles x 5 views)
python -m perception.example                  # check: full pipeline on a sample photo
python -m perception.example --answer-masks   # check pose estimation alone (no model needed)
```
Mask R-CNN was fine-tuned on this data in Google Colab (the notebook is not in this repo). Pose estimation is
geometric and needs no training.

**Classification**
```bash
python classification/generate_data.py        # wrist + spin photos and labels (a few hours on a 6-core CPU)
python -m classification.example              # check: classifies 5 bricks in a new pile
```
Training: `classification/train_models.py` runs on Google Colab (GPU, ~20 min); see `classification/README.md`.

**Grasping (reinforcement learning)**
```bash
python -m reinforcement_learning.train --stage pile                   # train from scratch
python -m reinforcement_learning.train --stage pile --resume          # continue the latest run
python -m reinforcement_learning.watch --stage pile --ramp_episodes 21502 \
    --model reinforcement_learning/results/model/pile_final_8373408_steps.zip   # watch the final policy
tensorboard --logdir runs                                             # training curves of every run
```
`python -m reinforcement_learning.results.plot_results` regenerates the result figures. See
`reinforcement_learning/README.md` for the reward design, training history and results.

**Bricks:** `python make_bricks.py` regenerates the brick meshes (the repo already includes them in `assets/bricks/`).

---

## Dependencies

Tested with Python 3.12. Everything is in `requirements.txt`.

| Package | Used for | Tested version |
|---|---|---|
| MuJoCo | physics simulation and rendering | 3.16 |
| NumPy, SciPy | everything; pose fitting | 2.5, 1.18 |
| PyTorch, torchvision | Mask R-CNN, ResNet-18 classifiers, RL networks | 2.15, 0.29 |
| Gymnasium, Stable-Baselines3 | RL environment and PPO | 1.4, 2.9 |
| TensorBoard | training logs | 2.21 |
| Pillow | images | 13.0 |
| joblib | pose estimation on all CPU cores | 1.6 |
| Matplotlib | demo walkthrough window, figures | 3.11 |
| trimesh, manifold3d | brick generation | – |
| pandas, scikit-learn | classifier training and evaluation (Colab) | – |

**Robot models:** UR10e from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause);
OnRobot 2FG14 converted from OnRobot's [ROS 2 description](https://github.com/OnRobot/onrobot-ros2) (BSD-3-Clause).
Licences are in `assets/`.

## Team

AI in Robotics I project.
- **Gabriel**: simulator and scene, brick generation, grasping policy, push manoeuvre
- **Amir**: segmentation, pose estimation, damage classification, integration
- **Yasser**: arm paths, pallet stacking, reject bin
