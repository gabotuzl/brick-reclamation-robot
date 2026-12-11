# classification: is this brick damaged? (tasks 2.4 + 2.5)

Every brick gets two checks and one decision: **keep** (goes to the wall) or **reject** (damaged pile).

1. **Wrist check**, before picking: one photo from the wrist camera at the pre-grasp pose. It sees the brick's top face.
2. **Spin check**, after picking: the brick is held in front of the overview camera and the wrist turns it through 12 views. This sees the other faces (the top face is now against the palm).

If the wrist check already says damaged, the brick is rejected and the spin is skipped. Otherwise the spin check decides.

Each check is a ResNet-18 (ImageNet-pretrained, fine-tuned on simulated bricks) that gives a damage score from 0 to 1 per photo.

> **Version 2 (Nov 28).** The first full-robot run (`integration/run.py`) showed the version 1 spin model rejecting 14 of 15 good bricks. Cause: Gabriel's grasping policy holds bricks 7–32 mm deeper in the gripper (median 17 mm) than the version 1 training data (centred, ±5 mm). `generate_data.py` now makes data with realistic grasps (depth 5–35 mm, tilt ±5°) into `classification_data_v2/`; `train_models.py` (`DATA = "v2"`) retrained only the spin model and reused the wrist model (its photo is taken before the grasp). Drive: `classification/v2/`. Test result (941 test bricks): **96.3% of damaged bricks caught (CI 94–98%), 3.8% of good bricks rejected**, ceiling 97.4% (version 1, centred grasps: 95.9% / 5.6%). The models to use are in Drive `classification/v2/models/`; thresholds and spin crop below are the version 2 ones.

> **Version 3 (Nov 29).** The 3-pile full-robot run still rejected 8 of 55 good bricks. Cause: about 1 grasp in 10 lets the brick swing 15–25° about the jaw axis (it tips like a seesaw between the pads); the v2 data only swung ±5°. Controlled test: swing 10° fine, 15° → 12 of 18 good bricks rejected (depth up to 42 mm and length offsets up to 55 mm were fine). `generate_data.py` now swings half the grasps 0–5° and half 5–25° (`classification_data_v3/`, Drive `classification/v3/`). Test result (941 test bricks, now including swung grasps, so a harder test than v2's): **96.5% of damaged bricks caught (CI 94–98%), 6.9% of good bricks rejected**, ceiling 97.6%. Models to use: Drive `classification/v3/models/`. Thresholds and spin crop below are the v3 ones.

---

## 1. Setup

**1.1 Install the packages.** From the repo's top folder:

```bash
pip install -r classification/requirements.txt
```

**1.2 Get the trained models.** They are not in the repo (~45 MB each). Download both from the team Drive, `MIE1075 Project/classification/v3/models/` (version 3; v2 in `classification/v2/models/`, v1 in `classification/models/`):

- `wrist_best.pt`
- `spin_best.pt`

and put them in this folder, so you have `classification/wrist_best.pt` and `classification/spin_best.pt`. (`.pt` files in this folder are ignored by git, so they won't be committed by accident.)

**1.3 Check it works.** From the repo's top folder:

```bash
python -m classification.example
```

(or open `classification/example.py` in IDLE and press F5). It drops a pile in Gabriel's simulator, inspects 5 bricks exactly as the robot would, and prints one line per brick, in this format (your numbers will differ):

```
pile brick  truth     wrist   spin  decision
   0    25  good      0.xxx  0.xxx  keep
   0    37  damaged   0.xxx   skip  reject
...
n/5 bricks sorted correctly
```

`wrist` and `spin` are the two scores; `skip` means the wrist check rejected the brick, so it wasn't spun. Use `--piles 10` to run more bricks; over many piles expect ~95% correct. It only uses test bricks (never seen in training). On Linux without a screen: `MUJOCO_GL=osmesa python -m classification.example`.

---

## 2. Using it in the robot code

```python
from classification import load_classifiers, classify_wrist, classify_spin, decide

# once, at start-up
models = load_classifiers("classification/wrist_best.pt", "classification/spin_best.pt")

# for every brick the robot is about to pick:
w = classify_wrist(models, wrist_rgb)            # wrist_rgb: the wrist photo at the pre-grasp pose
if w["damaged"]:
    result = decide(w)                           # "reject": move it to the damaged pile, no spin needed
else:
    # pick the brick, move to the inspection pose, take the 12 spin photos
    s = classify_spin(models, spin_rgbs)         # spin_rgbs: list of the 12 overview photos
    result = decide(w, s)                        # "reject" or "keep"
```

### 2.1 Taking the photos

The thresholds and the accuracy below **only hold if the photos are taken exactly like the training photos.**

**Wrist photo:** the arm at the pre-grasp pose over the brick, as in Gabriel's `data_collection/wrist_classification.py`: `teleport_to_brick(..., distance=PREGRASP_DISTANCE)` (0.18 m above the brick), shifted by `PHOTO_SHIFT` along the brick's length, photo from the `wrist_cam` camera.

**Spin photos (required pose):**

- The brick is grasped from the pile with **its top face against the palm** (the normal top-down grasp).
- It is held in front of the overview camera, **tilted 70°** (gripper 70° off the camera's line of sight).
- **12 photos, 30° apart:** the last wrist joint turned 0°, 30°, 60° … 330° (one full turn). The starting angle doesn't matter, and neither does the order of the photos.
- Photos from the `overview` camera.

A different tilt (e.g. Gabriel's original 45°) or a different number of views is not supported: the spin data would have to be regenerated at the new pose and the spin model retrained. `classify_spin()` refuses anything other than 12 photos.

Working code for both: `wrist_photo()` in `generate_data.py`, and `spin_rgbs()` in `example.py` (the 70° pose comes from `presentation_q()` in `generate_data.py`). In the simulator the arm is placed directly into each pose, as in the training data.

### 2.2 Functions

| function | input | returns |
|---|---|---|
| `load_classifiers(wrist_path, spin_path, device=None)` | the two `.pt` files | `models` (GPU if available, else CPU) |
| `classify_wrist(models, rgb)` | wrist photo, 480 × 640 × 3 uint8 (RGBA fine) | `{"score": float, "damaged": bool}` |
| `classify_spin(models, rgbs)` | list of exactly 12 overview photos, each 480 × 640 × 3 | `{"score": float, "view_scores": [12 floats], "damaged": bool}` |
| `decide(wrist, spin=None)` | the results above | `"reject"` or `"keep"` |

- Photos are what MuJoCo's `Renderer(model, height=480, width=640).render()` returns. Any other size is refused with an error.
- Photos must be uint8 (0–255), as the renderer returns them; a float image (e.g. 0–1) is refused with an error.
- Each check looks at a fixed region of the photo where the brick always is (wrist: x 210–434, y 73–393; spin: x 160–480, y 109–365).
- `"damaged"` = score at or above the threshold. The spin score is the mean of the 2 highest of the 12 view scores.
- `decide()` raises an error if the wrist passed the brick and no spin result is given.
- Speed: ~0.3 s per brick for both checks on a 6-thread CPU (13 photos).

### 2.3 Frozen settings (in `classify.py`)

| setting | value | how it was chosen |
|---|---|---|
| wrist threshold | 0.685 | rejects 1% of good bricks (validation bricks, v3) |
| spin threshold | 0.388 | rejects 4% of good bricks (validation bricks, v3), 12 views, mean of top 2 |

The thresholds were picked on validation bricks, never on test bricks (exact values in Drive `classification/v3/thresholds.json`: 0.684647 / 0.388271, spin combine rule "top2"). A tighter 1% spin budget gives fewer good bricks rejected (4.4% vs 6.9% on test) but catches slightly fewer damaged ones (95.9% vs 96.5%). We kept 4% because a damaged brick in a wall is worse than a good brick wasted.

---

## 3. How well it works (simulation, test bricks never used in training or tuning)

Version 3 models. 941 test bricks (461 damaged, 480 good), each through both checks:

| | damaged bricks caught | good bricks rejected |
|---|---|---|
| **wrist + spin (the system)** | **96.5%** (445 / 461, CI 94–98%) | **6.9%** (33 / 480) |
| wrist only | 35.6% (164 / 461) | 1.2% (6 / 480) |
| spin only | 82.9% (382 / 461) | 5.6% (27 / 480) |
| best possible (damage visible to either camera at all) | 97.6% (450 / 461) | – |

> **Which bricks these numbers cover.** The test piles had 1,000 test bricks; 59 of them (5.9%) are left out above because the target brick was mostly hidden in its wrist photo (fewer than 5,000 visible pixels; a typical photo shows ~40,000), so the numbers are for the 941 bricks the wrist camera saw clearly. On the robot those hidden bricks are still classified, and they are probably harder, so expect real-world numbers to be somewhat worse than the table.

- Overall 94.8% of the 941 bricks sorted correctly (892 / 941). The wrist check rejects 18.1% of bricks on its own, so they are never spun.
- The system is 1.1 points below the ceiling: most damaged bricks it misses have damage too small or hidden for either camera to see.
- Per photo: wrist AUC 0.947, spin AUC 0.973.
- 4 spin views did about as well as 12 on test (96.5% caught, 7.1% good rejected, vs 96.5% / 6.9%); we kept 12.

---

## 4. Remaking the data and retraining (only if something changes, e.g. the spin pose)

**4.1 Generate the data** on a PC (a few hours on a 6-core CPU):

```bash
python classification/generate_data.py               # all piles, 10 parallel jobs, then zips
python classification/generate_data.py --jobs 6      # fewer parallel jobs
python classification/generate_data.py --piles 2 --no-zip   # quick test
```

(or open it in IDLE and press F5). It writes `classification_data_v3/` next to the repo folder (the version is `VERSION` at the top of the file) with `wrist/` and `spin/` (images + labels) and `wrist.zip` / `spin.zip`. It's safe to stop and rerun (finished piles are skipped), and seeded (same pile number = same pile).

- Piles are dropped with the arm parked, then 5 of the 15 most visible flat bricks are photographed by the wrist and spun, exactly as the robot would.
- 1,000 train piles (train + val bricks), 80 val piles, 200 test piles. Bricks are split by library brick (`split.json`: 70/15/15, stratified by defect type), so no test brick shape is seen in training.
- Label "damage visible" = at least 20 pixels of the brick's defect visible in that photo (from the simulator).
- Uses Gabriel's sim code without changing it (`sim/`, `data_collection/`). The spin tilt is `SPIN_TILT = 70` at the top of the file.

**4.2 Train and evaluate: `train_models.py`** (Google Colab, GPU runtime, ~20 min). Upload `split.json`, `brick_index.json` (a copy of `assets/bricks/index.json`) and `classify.py` to Drive `MIE1075 Project/classification/`, and `wrist.zip` / `spin.zip` to the version's subfolder (`classification/v3/`, set by `DATA` at the top of the file; all outputs go there too). Paste the whole file into one Colab cell and run it. It does four steps in order:

| step | what | time (T4) |
|---|---|---|
| 1. load | unzips the data, drops unusable wrist photos, picks the crops (`crops.json`) | ~7 min |
| 2. train | trains the wrist model, then the spin model; saves `models/wrist_best.pt`, `models/spin_best.pt` and a score per photo (`preds_*.csv`) | 2 + 5 min |
| 3. evaluate | picks the thresholds on validation bricks, evaluates the system on test bricks (all the numbers above) | ~1 min |
| 4. check | checks `classify.py` against steps 2–3: exact thresholds, same results, same scores on real test photos | ~2 min |

`STEPS` at the top chooses which steps run (e.g. `["evaluate", "check"]` reuses saved models). The thresholds' budgets (`FR_WRIST`, `FR_SPIN`) and the training settings are also at the top. `split.json` was made once (by library brick, 70/15/15, stratified by defect type, seed 1075): don't remake it, or old and new results can't be compared.

After retraining, copy the new thresholds printed by step 3 (and the crops from `crops.json` if they changed) into `classify.py`, upload it again and rerun step 4. Version 3 exact thresholds (Nov 29, `classification/v3/thresholds.json`): 0.684647 / 0.388271, rounded to 0.685 / 0.388 in `classify.py`.

---

## 5. Limitations

- Simulation only. Real damage, lighting and camera noise will look different; the models would need real photos to fine-tune.
- The spin check needs the exact 70° / 12-view pose above.
- Damage that is too small, or sits where neither camera looks (e.g. under the fingers), can't be caught: that's the 2.4% of damaged bricks above the ceiling.
- The test numbers leave out the 5.9% of test bricks that were mostly hidden in their wrist photo (see section 3).

## 6. Files

| file | what |
|---|---|
| `__init__.py` | the public functions |
| `classify.py` | what the robot uses: model loading, both checks, `decide()`, frozen settings |
| `example.py` | end-to-end check in the simulator |
| `generate_data.py` | makes the training data |
| `split.json` | which library bricks are train / val / test |
| `train_models.py` | trains and evaluates both models (Colab) |
| `requirements.txt` | Python packages |
| `.gitignore` | keeps the `.pt` model files out of git |
| `wrist_best.pt`, `spin_best.pt` | trained models: **from the Drive, not in the repo** |
