# integration: the whole robot, end to end

This folder puts all the project's parts together into one robot, in the team's MuJoCo simulator. A UR10e arm with an OnRobot
2FG14 gripper looks at a pile of bricks, finds them, picks them up one at a time, checks each one for damage, and puts
**good bricks on a pallet** and **damaged bricks in a reject bin**, until nothing it can pick is left.

## What's in this folder

| File / folder | What it is |
|---|---|
| `run_final.py` | **The robot.** Runs whole piles from start to finish and saves the results. All settings are at the top. This is the file that produced the final results. |
| `scene.py` | The simulated scene the robot works in: builds it (the grasping environment from `reinforcement_learning/` + the pallet and bin from `yasser/` + the bricks), steps the physics, parks the arm in the photo pose, takes the overview photo and hands it to perception. Fixed values only (photo pose, gripper commands, pallet/bin layout). `run_final.py` imports it. |
| `demo_final.py` | **The demo** for presentations. Runs `run_final.py`'s robot in the MuJoCo viewer, with on-screen text and (optionally) a step-by-step window explaining what the robot is thinking. Writes no files. |
| `results_final_30/` | The final results: 5 piles × 30 bricks (piles 3011-3015), see [Final results](#final-results). |
| `README.md` | This file. |

## What it uses from the rest of the repo

| Job | Where the code is |
|---|---|
| Simulator, pile building, brick library | `sim/`, `config.py`, `data_collection/`, `assets/` |
| Finding bricks in the photo (Mask R-CNN) | `perception/segmentation.py` |
| 3D pose of each brick + choosing which one to pick | `perception/pose.py`, `perception/choose.py` |
| Damage checks (wrist photo, spin photos) | `classification/` |
| Grasping policy (reinforcement learning) and its environment | `reinforcement_learning/` |
| Push that tips a standing brick over | `reinforcement_learning/clear_pile.py` (`push_over`) |
| Arm paths, pallet stacking, reject bin | `yasser/` |

`run_final.py` calls that code; the robot's task logic (where a brick may be picked, when to push, retries, the extra
rounds, what to do after a failure) is in `run_final.py`, and perception (`perception/choose.py`) picks the brick
using the rules `run_final.py` hands it. Two things to know if you compare with the original versions:
- **Settings changed while it runs** (nothing written to the files): the path planner's joint stiffening is undone
  (the grasping policy wasn't trained with it), it aims at the gripper's real pinch point instead of an estimate, it
  uses the gripper's full-squeeze "closed" command (its own barely touched a 90 mm brick in physics), and its home pose
  is recomputed; the shared pile position (`CONFIG.pile_center`) is set to 0.70 m from the robot's base.
- **Files in this copy that were edited for the integration:** `reinforcement_learning/clear_pile.py` (the push is
  now a separate function, `push_over()`, so it can be called from here; the motion itself is unchanged) and
  `yasser/main_yasser.py`, `yasser/stacking.py`, `yasser/path.py` (smaller reject bin, bricks dropped side by side in
  it, and a fix for swings to the bin that ran into the base joint's limit and released bricks short of their spot).

## How one attempt works

The robot repeats this until no brick it can pick is left:

1. **Photo.** The arm parks out of the way (the same pose as the 2.2 training photos) and the overview camera takes a
   colour + depth photo.
2. **Perceive and choose** (`perception/`). Mask R-CNN outlines every brick; each outline + the depth image gives the
   brick's 3D position, orientation and a trust level (2 = confident, 1 = probably right, 0 = not trusted). Perception
   then chooses ONE brick, using the robot's rules passed in from `run_final.py`:
   - pickable: within 70 cm of the pile centre, 0.30-1.25 m from the robot's base, not on or next to the pallet/bin;
   - not on a spot the robot has given up on;
   - trusted bricks only; bricks with a clear path for the open gripper first; then most trusted, then highest.
3. **Push** (bricks tilted more than 60°). Standing bricks are rarely grasped well, so the closed gripper pushes it over
   instead (`push_over`, aimed from the estimated pose). Max 2 pushes; if it still stands, its spot is given up. The
   push direction is flipped if the usual one would land the brick out of reach.
4. **Wrist check.** The wrist camera photographs the brick's top face → damage score (rejects at 0.685).
5. **Grasp.** The grasping policy starts 18 cm out from the estimated pose, descends, grasps and lifts 5 cm (max 10 s;
   stops early if the brick tips over without being grasped). Success is judged from the gripper's own signals only.
6. **Spin check** (only if the wrist check passed). The arm holds the brick up at a 70° tilt in front of the overview
   camera and turns the wrist through 12 views, 30° apart → damage score = mean of the 2 worst-looking views (rejects at
   0.388).
7. **Sort.** The path planner (`yasser/`) carries the brick from there to the next pallet slot (good) or a drop spot in the bin
   (damaged), releases it, and the arm goes back to the photo pose.

A brick that fails 2 grasps has its spot given up (one the arm can't reach at all: straight away). When nothing is left, two extra rounds run once per pile:
- **second chance:** forget the given-up spots and try again (their neighbours may be gone by now);
- **last resort:** also try bricks whose pose is not trusted (standing ones are pushed, flat ones get 2 grasp tries).

Before the first photo, bricks the drop left out of the robot's reach are removed (they don't count).

### Simplifications (say so in the report)
- The arm is **placed directly** (teleported) into the wrist-photo pose, the pre-grasp pose, the push start pose and
  the 12 spin views, as in each model's training data. For the spin photos the brick sits exactly where the real grasp
  left it; the pile is restored afterwards, but the arm stays at the spin pose holding the brick as the grasp left it
  (also teleported: from the 5 cm lift to the spin pose), and the carry to the pallet / bin starts from there. After a
  failed grasp or a push, the arm is also placed directly back in the photo pose. **Everything else that touches a
  brick (grasp, lift, carry, place, push) is real physics.**
- The **"referee"** values in the results (whether a brick is truly damaged, pose error, where a brick ended up) come
  from the simulator. They are only used for scoring, never for the robot's decisions, with two exceptions: the early
  grasp stop, which reads the grasping environment's own "brick tipped over" flag (as that environment does in
  training), and the "is a brick held" check, which reads the simulator's contacts (both finger pads on a brick) to
  confirm a lift, to know which brick to spin and carry, and to skip the sort if the brick fell during the carry. A
  real robot would use the gripper's width / force for this; in the final run every lift was confirmed.
- Known limitation: the wrist check scores the brick perception chose. If the gripper lifted a different brick, that
  brick would be sorted using the chosen brick's wrist score (never happened in the final run: 0 wrong bricks picked).
- Pickable bricks come from the test split of the brick library only (shapes the damage classifiers never saw).
- `demo_final.py` animates the teleported moves on screen; the robot underneath is exactly `run_final.py`.

## How to run it

**Models** (not in git, too big; get them from the team Drive) go next to their code:
`perception/model_epoch6.pt`, `classification/wrist_best.pt`, `classification/spin_best.pt`.
The grasping policy is already in the repo (`reinforcement_learning/results/model/`).

Run everything from **this project's top folder** (the one containing `integration/`, `perception/`,
`classification/`, ...; on GitHub that is `Complete Brick Reclamation Robot Code/`), not from the top of the repo.

**Packages:** `pip install -r requirements.txt -r perception/requirements.txt -r classification/requirements.txt`, plus
`joblib` (pose estimation on all CPU cores) and `matplotlib` (only for the demo's step-by-step window).

**Run:** open the file in VS Code and press the run button, or from that top folder:

```bash
python -m integration.run_final    # the robot: piles + results files
python -m integration.demo_final   # the demo in the MuJoCo viewer
```

On Linux without a screen, set `MUJOCO_GL=egl` (the demo needs a screen).

### Settings (top of `run_final.py`)
| Setting | Meaning | Final run |
|---|---|---|
| `PILES` | how many piles | 5 |
| `FIRST_SEED` | pile numbers used: FIRST_SEED, +1, ... (same number = same pile) | 3011 |
| `BRICKS` | bricks per pile | 30 |
| `VIEW` | `True`: watch it in the MuJoCo viewer (real time, slower) | False |
| `OUT_FOLDER` | results go to `integration/<OUT_FOLDER>/`; **an existing folder is overwritten** | results_final_30 |

Below those are the robot settings (pile position, workspace, reach, tries, push settings), each with a comment
saying what it does and why it has that value. Same pile number + same files + same computer = exactly the same run.

### Settings (top of `demo_final.py`)
`PILE`, `BRICKS` (same as a `run_final.py` run = exactly the same results), `STEP_MODE` (`True`: a second window
explains every step and waits for **N / Space / →**; `False`: runs straight through), `SPEED`, `WRIST_STOP` /
`SPIN_STOP` (short pauses at the photo poses, display only), `SHOW_PANEL`, `SAFE_Z` (height the animated arm
swings across at), `SHORT_MOVE` (moves shorter than this go straight, without the lift).
In the viewer: top left = what the robot is doing now; top right = numbers (bricks found, scores, decision, and the
score so far: per pallet/bin how many right and wrong). `]` / `[` switch to the wrist or overview camera, `Esc` back to
the free view. Closing the viewer stops the demo.

## What gets saved and where

`run_final.py` writes to `integration/<OUT_FOLDER>/` while it runs (each row is saved straight away, so nothing is lost
if it stops), and prints one line per attempt plus a summary at the end.

### `attempts.csv`: one row per attempt
| Column | Meaning |
|---|---|
| `pile`, `attempt` | pile number, attempt number in that pile |
| `brick`, `truth` | which simulated brick it was and whether it is really good or damaged (referee) |
| `tilt` | estimated tilt of the brick (°) |
| `fingers_clear` | was the open gripper's path clear in the depth image |
| `pose_err_mm` | estimated vs true centre (referee) |
| `wrist`, `spin` | damage scores (`skip` = the wrist already rejected it, so no spin check) |
| `grasp` | `lifted`, `timeout`, `botched` (brick tipped without being grasped), `unreachable`, `topple_first` (pushed instead of grasped), `skipped_standing` (still standing after 2 pushes), `diverged` / `physics_reset` (the simulation became unstable) |
| `grasp_steps` | policy steps used (20 per second) |
| `topple`, `push_short_cm`, `tilt_after`, `push_flipped` | push number (1 or 2), how far short of its planned end the push stopped, the brick's true tilt afterwards, whether the direction was flipped to keep the brick in reach |
| `grasp_length_mm`, `grasp_depth_mm`, `grasp_swing_deg` | how the brick sat in the gripper during the spin check (referee) |
| `decision` | `keep` (good pallet) or `reject` (bin) |
| `placed`, `correct` | where the brick ended up, and whether the decision matched the truth |
| `wrong_brick` | the gripper lifted a different brick than the one chosen |
| `sim_s`, `wall_s` | simulated seconds / real seconds the attempt took (wall time excludes the photo + perception) |
| `knocked_out`, `pallet_lost` | other bricks knocked out of reach, or off the pallet / out of the bin, during this attempt |
| `second_chance`, `last_resort` | attempt made in one of the extra rounds |

### `piles.csv`: one row per pile
Bricks are counted once each (their last placement) and only if they are still there at the end of the pile.
Main columns: `bricks` (given to the robot, after removing those out of reach at the drop), `sorted`,
`on_correct_pallet` (right destination), `damaged_caught` / `damaged_sorted`, `good_rejected` / `good_sorted`,
`grasp_fails`, `topples` / `topples_tipped` (pushes / pushes that left the brick lying down), `left_in_pile`,
`out_of_reach_at_start`, `knocked_out`, `knocked_off_pallet`, `physics_resets`, `sorted_in_second_chance`,
`sorted_in_last_resort`, `sim_s_per_sorted_brick`, `wall_min`.

### `leftovers.csv` (only if bricks were left in a pile)
For every brick still in the pile at the end: where it is, and why perception didn't choose it (not detected, outside
the pickable area, on a given-up spot, or pose not trusted).

## Final results

`results_final_30/`: `run_final.py`, real Mask R-CNN, 5 piles × 30 bricks, piles 3011-3015 (never used to choose any
setting), about 28 minutes on the PC.

| | Result |
|---|---|
| Bricks sorted | 149 of 149 (1 of the 150 dropped landed out of reach and was removed) |
| In the right place | 146 of 149 (98.0%) |
| Damaged bricks caught | 66 of 66 (24 by the wrist check, 42 by the spin check) |
| Good bricks wrongly rejected | 3 of 83 (3.6%; all by the spin check, scores just above the threshold) |
| Grasps lifted | 149 of 161 (92.5%, counting 1 brick the arm couldn't reach); with a clear gripper path 143 of 152 (94.1%) |
| Pushes | 50, of which 39 left the brick lying down |
| Pose error (all attempts) | median 1.5 mm, 90% under 2.7 mm |
| Knocked out / off the pallet / physics resets | 0 / 0 / 0 |

Small sample (150 bricks): the 100% figures mean "about 95-100%".
Note: these CSVs have four extra columns (`from_centre_cm`, `from_base_cm`, `near_base`, `sorted_beyond_55cm`) from an
earlier workspace experiment; they were removed from the code afterwards and don't affect any result.
