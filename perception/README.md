# perception: find every brick in the pile and its 3D pose (tasks 2.2 + 2.3)

One photo + depth image from the overview camera in, a list of bricks out: where each brick is (3D position and rotation), how long it is (broken bricks are shorter), and whether its pose can be trusted for picking.

```python
from perception import load_brick_model, perceive, choose_pick

model = load_brick_model("perception/model_epoch6.pt")      # once, at start-up
bricks = perceive(model, rgb, depth, cam_to_world)          # after every pick: new photo
target = choose_pick(bricks)                                # brick to pick next, or None
```

- **Task 2.2** (`segmentation.py`): Mask R-CNN (ResNet-50 FPN, COCO-pretrained, fine-tuned on Gabriel's simulated piles) outlines every brick in the photo.
- **Task 2.3** (`pose.py`): turns each outline + the depth image into 3D points, fits a 190 × 90 × 50 mm box, handles broken-end bricks, and decides whether the pose is trustworthy. Needs only numpy/scipy.

## Install

From the repo's top folder:

```bash
pip install -r perception/requirements.txt
```

**The trained model is not in the repo** (176 MB; GitHub's limit is 100 MB). Get `model_epoch6.pt` from the team Drive (`MIE1075 Project/2.2_model/model_epoch6.pt`) and put it in this folder as `perception/model_epoch6.pt` (it is listed in `.gitignore`, so it won't be committed by accident).

Check it works:

```bash
python -m perception.example                    # full pipeline on a sample photo from the simulator
python -m perception.example --answer-masks     # task 2.3 only, without the model or PyTorch
```

With the real model you should see ~10–15 confident bricks, nearly all within 10 mm / 5° of the simulator's answer key. The `--answer-masks` run gives 13 of 13.

## Inputs

| argument | what | notes |
|---|---|---|
| `rgb` | 480 × 640 × 3 uint8 (RGBA also fine) | MuJoCo `Renderer.render()` output |
| `depth` | 480 × 640 float, **metres** | MuJoCo depth rendering; missing pixels (0, NaN, inf) are ignored |
| `cam_to_world` | 4 × 4, optional | camera pose; without it, poses are in the camera frame |

The code assumes the simulator's overview camera: **640 × 480, 60° vertical field of view** (focal length 415.7 px). Any other image size is refused with an error. A different camera needs its own intrinsics (`H, W, F, CX, CY` in `pose.py`).

In Gabriel's sim, `cam_to_world` for the overview camera is:

```python
cam = data.camera("overview")
cam_to_world = np.eye(4)
cam_to_world[:3, :3] = cam.xmat.reshape(3, 3)
cam_to_world[:3, 3] = cam.xpos
```

## Output: one dict per detected brick

| key | meaning |
|---|---|
| `pos` | (3,) **centre of the piece that is actually there**, metres. For a broken-end brick this is the centre of the remaining piece, not of the original full block. |
| `rot` | (3, 3) rotation; **columns = the brick's long side, width, thickness**. The same convention as `teleport_to_brick()` in `sim/robot_movement.py`, so `teleport_to_brick(model, data, b["pos"], b["rot"])` works directly with world-frame output. |
| `length` | measured length, metres (0.190 unless judged broken) |
| `confident` | **True = pose can be trusted for picking.** False = detected but "not yet" (partly hidden or too small): re-photograph after the next pick. |
| `level` | 2 = confident; 1 = passes every check except the pixel minimum (fully visible bricks lying on their side, seen from far away); 0 = not yet |
| `pixels`, `id`, `mask`, `box`, `score` | outline size, id in the instance map, the outline itself, its bounding box, the detector's score |

**Frames:** world frame if you pass `cam_to_world`, otherwise the MuJoCo camera frame (x right, y up, camera looks along −z).

**`choose_pick(bricks)`** returns the highest confident brick; if none is confident, the highest level-1 brick; if neither, `None`. With camera-frame poses pass `up = R_cam.T @ [0, 0, 1]`.

**`choose_target(bricks, scene_points(depth, T), allowed=..., avoid=..., untrusted=False)`** (`choose.py`, added Dec 3 for the integrated robot) returns ONE brick and whether the open gripper's path down to it is clear: it keeps the bricks the robot allows (`allowed(pos)`: its reach, keep-out zones, pallets) that are not near a spot in `avoid` (spots the robot gave up on), checks each one's gripper path in the depth image (`fingers_blocked`: the 2FG14's open fingers and body, > 10 points in the way = blocked), and picks with `choose_pick()`'s rule, clear-path bricks first. `untrusted=True` (the robot's last resort): if no trusted brick is left, the highest level-0 brick. Needs world-frame poses.

## For the grasping side (2.6): must read

1. **Only pick what `choose_pick()` returns** (or `confident` bricks). Not-yet bricks are partly hidden; their poses are often wrong.
2. **Re-photograph after every pick.** The pile shifts, hidden bricks get uncovered, and not-yet bricks become confident. In the pick-loop test, most picked bricks had been "not yet" in an earlier photo, and every brick the model missed at first was detected and picked later.
3. **Handle failed grasps.** Perception has no memory: if a grasp fails and nothing moved, the next photo gives the same answer and `choose_pick()` returns the same brick again, forever. Detect the failure (e.g. the 2FG14 fingers close to ~55 mm instead of stopping at ~90 mm on a brick), skip bricks within ~5 cm of the failed spot on the next pick, and clear that list after a successful pick. If the failed brick is the last one left, fall back (another camera view, or nudge it). This happened about once per 150 picks in testing.
4. **Pose accuracy you can design for** (confident bricks, robot camera, fresh piles): median 1.4 mm; 95% within 4.2 mm, 99% within 8.4 mm, almost all of it along the brick's length; width error 95% within 1.1 mm; rotation 95% within 0.6°.
5. **Grasp geometry** (true poses, not perception errors): the 2FG14 opens 105 mm for a ~90 mm brick, so ~7.5 mm clearance per side. With a perfect pose, the open fingers touch a neighbouring brick for about half the confident bricks, and about a third of bricks have their big face tilted more than 45°. Putting the pinch point at the brick centre pushes the finger bases ~2 mm into the top face: use ~5 mm above the centre.

## How well it works (simulation, Nov 5–6 2026)

| test | result |
|---|---|
| Validation, 70 unused dataset photos | 98.6% of confident poses within 10 mm / 5°, 99.5% within 20 mm / 10° |
| Robot camera (`main.py`), 10 new piles with new brick shapes, arm in view | 99.2% / 99.6%; nothing that isn't a brick was ever confident |
| Bricks found by the model (new brick shapes) | 89% (broken-end bricks 84%) |
| Pick loop, 5 piles run to the end (photograph → pick → re-photograph) | 3 cleared completely, 2 left one brick each; 2% of picks had a wrong pose; every wrong pick traced back to the 2.2 outline, not the pose code |
| Lighting, image noise, blur, realistic depth noise | 97–98% of confident poses still correct |

## Limitations

- Tested in simulation only. A real depth camera's missing pixels cut the number of confident bricks sharply (about a third in testing) and would need hole filling.
- Speed: ~30–40 s per photo on a CPU (mostly the pose fitting); the 2.2 model takes ~0.3 s on a GPU.
- Remaining wrong poses (~1 in 100) are mostly full bricks partly covered by another brick that look like short broken pieces.
- A brick can stay "not yet" if no camera angle shows it clearly; a second camera view is the fallback.

## Files

| file | what |
|---|---|
| `__init__.py` | the public functions: `load_brick_model`, `detect_bricks`, `perceive`, `estimate_poses`, `choose_pick`, `choose_target`, `scene_points`, `fingers_blocked` |
| `segmentation.py` | task 2.2: Mask R-CNN loading + `detect_bricks()` (mask threshold 0.7) |
| `pose.py` | task 2.3: box fit, broken-end handling, confidence checks (version 2.1) |
| `choose.py` | the robot's brick choice: `choose_target()`, the clear-path check `fingers_blocked()`, `scene_points()` (version 2.2) |
| `example.py`, `sample/` | quick check on one simulator photo (`rgb.png`, `scene.npz` with depth, camera pose and answer key) |
| `requirements.txt` | Python packages |
