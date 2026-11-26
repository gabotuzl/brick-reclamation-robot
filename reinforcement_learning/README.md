# Reinforcement learning: brick grasping

A PPO policy that grasps a chosen brick out of a pile and lifts it. It controls a UR10e with an OnRobot 2FG14 gripper in MuJoCo, using an 84×84 RGB wrist camera plus a state vector.

The policy covers only the last part of a pick:
1. The pose estimator picks a brick and gives its approximate pose.
2. The arm moves to a pre-grasp pose 18 cm above the estimated brick, along its face normal.
3. The policy takes over. It descends, aligns, closes the gripper and lifts the brick.
4. Classification and sorting follow as a separate phase.

Bricks lying on their side or standing up are handled by a scripted topple manoeuvre, not by the policy.

## Files

| File | What it does |
|---|---|
| `env.py` | The Gymnasium environment (`BrickGraspEnv`) and its stage definitions |
| `train.py` | PPO training with SB3, plus resuming and checkpointing |
| `callbacks.py` | TensorBoard logging of episode outcomes, progress printing, saving the env state |
| `watch.py` | Replays a policy in the MuJoCo viewer |
| `results/` | The final model, TensorBoard runs, evaluation episodes and figures (see [Results](#results)) |

```bash
python -m reinforcement_learning.train --stage pile                         # new run
python -m reinforcement_learning.train --stage pile --resume --lr 2e-5      # continue the newest checkpoint
python -m reinforcement_learning.watch --stage pile --ramp_episodes 21502 \
    --model reinforcement_learning/results/model/pile_final_8373408_steps.zip
python -m reinforcement_learning.results.plot_results                      # regenerate the figures
```

Pass `--ramp_episodes 21502` to `watch.py` to see full-size piles. Without it, the pile ramp starts at zero and the piles are tiny (2–3 bricks).

## Stage design

`env.py` still defines three stages: `fixed`, `planar` and `pile`. The first two are single-brick warm-ups from an earlier plan, and **the final policy does not use them**. It was trained from scratch on the `pile` stage, whose own difficulty ramp (starting from 2–3 brick piles) takes the place of a curriculum.

### The pile ramp

Each environment counts its episodes (`ramp_episodes`), and the pile grows with that count:

| Episodes | Bricks per pile | Max tilt of a chosen brick |
|---|---|---|
| 0–1500 | 2–3 | 15° |
| 1500–5500 | grows linearly to 25–30 | grows linearly to 45° |
| 5500+ | 25–30 | 45° |

`train.py` saves the count in `env_state.json`, so a resumed run continues at the same pile size.

### Episode setup

- **The pile persists between episodes.** A lifted brick is removed, as it would be carried away for classification, and the pile settles. After 3 failed attempts in a row, or a simulation divergence, a new pile is built.
- **Choosing the brick.** This mimics what the real pose estimator would pick. Using the overview camera, bricks within the workspace are ranked:
  1. flat (tilt under the current maximum), visible, and passing a collision check with the open gripper at the grasp pose;
  2. visible but tilted;
  3. buried.

  Within a rank, the highest and most visible brick comes first, and only rank-1 bricks are targets. Targets must sit at least 3 cm inside the out-of-bounds line. Without that margin, a brick that drifted a few millimetres while being grasped ended the episode as out of bounds.
- **Pose-estimate noise.** It matches the accuracy of the real estimator:
  - Position: σ = 2.5 / 1.0 / 1.5 mm along the brick's length, width (the jaw axis) and thickness.
  - Rotation: σ = 0.29°.
  - Outliers: 3% of episodes get a gross 10–25 mm error along the length, like the estimator's bad-outline case.
- **Pre-grasp.** The arm is placed at the pre-grasp pose computed from the *estimated* pose.

### Observation, action, termination

- **Observation:**
  - The 84×84 RGB wrist-camera image.
  - A 39-value state vector:
    - joint angles and velocities;
    - gripper opening and a grasp flag;
    - pinch-point position and orientation;
    - position and rotation error to the *estimated* grasp pose;
    - the previous action.
  - The policy never sees the true brick pose.
- **Action (7 values, 20 Hz):**
  - A motion of the pinch point in the gripper's own frame: up to 5 mm and 0.02 rad per step. Damped least squares turns it into joint targets.
  - A gripper command: binary, with a dead band so the fingers don't chatter. The command latches closed once a grasp is detected.
- **Termination:**
  - *Success:* both pads press on the brick along the closing axis, the gripper is closed, and the brick is held 5 cm or more above its start for 3 consecutive steps.
  - *Botched grasp:* the gripper touched the brick without grasping it and the brick tipped more than 20°.
  - *Out of bounds:* the brick left the 25 cm workspace radius.
  - *Divergence:* the simulation blew up.
  - *Timeout:* 200 steps (10 s).

## Reward design

The reward combines potential-based shaping with a terminal success bonus. Potential-based shaping can't be "farmed": going up the potential and back down again pays nothing in total, which removed the reward-hacking behaviour seen in earlier versions. Those earlier versions had separate staged rewards, and the policy found ways to collect them without lifting the brick.

**Potential** (computed each step from the *true* brick pose; the policy doesn't see it):

```
phi = 2 · phi_pose  +  1 · real_grasped  +  2 · grip_closed · lift_progress

phi_pose      = aligned · depth
aligned       = jaw-offset term · length-offset term · yaw term · tilt term   (Gaussians:
                jaw 4 mm and 15 mm mixed 50/50, length 40 mm, yaw 10°, tilt 10°)
depth         = 0 at the 18 cm pre-grasp height → 1 at 10 mm above the brick centre
real_grasped  = both pads pressing on the brick along the closing axis, gripper closed
lift_progress = brick rise / 7.5 cm, clipped to [0, 1]
```

Because `aligned` multiplies `depth`, descending only pays while the gripper is aligned with the brick.

**Per-step reward:**

```
r = 5 · (γ · phi − phi_prev)                      shaping, γ = 0.99
    − 0.05   while any part of the gripper touches the floor
    − 0.2    per gripper open/close toggle after the first close
```

**At termination:**
- *Success:* a bonus equal to holding `r_hold` per step for the rest of the episode, discounted: `r_hold · (1 − γ^remaining) / (1 − γ)`. `r_hold = 1.5` for a grasp at most 10 mm above the brick centre, down to 60% of that at 30 mm or higher. This pays for deep, secure grasps, and it pays more for finishing sooner.
- *Any other termination* (botched, out of bounds, diverged): `−5 · γ · phi`. This takes back the accumulated potential, so a failure is never worth more than not trying.

**What we learned about the penalties:**
- **The floor and toggle penalties block learning from scratch.** A fresh policy closes the gripper at random spots and has to reopen to try again. With these penalties on, it learns to stop toggling and never discovers a grasp, and success stayed at 0 for over 1M steps.
- **Turn them on once the policy already grasps.** Even then, a floor penalty of 0.5 made the policy hesitate and destabilised training. The abandoned run is shown in grey in figure 1; 0.05 works.

## Training

- **PPO setup (SB3):** `MultiInputPolicy` (NatureCNN for the image plus an MLP for the state); 8 parallel environments; `n_steps` 512; batch 256; 10 epochs; `target_kl` 0.02; γ 0.99.
- **Learning rate:** 1e-4 from scratch, lowered in stages to 2e-5.
- **Initial action std:** 0.37 (`log_std_init = −1`).

**The action noise had to be lowered by hand.** SB3's PPO uses one learned std per action dimension, the same in every state. In this task the noise only hurts during the last few millimetres of alignment, so the gradient pushing the std down is weak and noisy. Over 5M steps the std only fell from 0.37 to 0.34. It was then set by hand when resuming:

| Step | std | Learning rate | Effect |
|---|---|---|---|
| 5.1M | 0.34 → 0.20 | 3e-5 | Training success 0.67 → 0.81; botches 0.22 → 0.11 |
| 6.5M | 0.20 → 0.15 | 2e-5 | Slower climb to about 0.85; botches about 0.08 |
| 8.4M | 0.15 → 0.10 | 4e-5 | No gain: the remaining botches are policy errors, not noise |

Lower the learning rate along with the std. The size of a PPO update (its KL) scales roughly with (change in mean / std)², so the same learning rate moves the policy much further once the std is small.

## Results

The kept policy is `results/model/pile_final_8373408_steps.zip` (8.37M steps). All numbers below use full piles (25–30 bricks, tilt up to 45°) and the same piles for both methods. Episodes run with deterministic actions, and the gripper command snaps to open or closed at ±0.2. Each RL number comes from 4 seeds × 60 episodes. Single points on the TensorBoard training curve scatter by about ±0.04, so don't read individual spikes.

**The baseline** is a scripted straight descent. It moves along the estimated face normal to 5 mm above the *estimated* brick centre, closes, and lifts, using the same action interface. It never looks at the camera.

### Realistic estimator noise

| | Success | Botched | Out of bounds | Timeout | Steps per pick |
|---|---|---|---|---|---|
| **RL policy** | **0.938 ± 0.016** | 0.042 | 0.013 | 0.008 | **50** (2.5 s) |
| Scripted descent | 0.946 ± 0.015 | 0.033 | 0.004 | 0.017 | 70 (3.5 s) |

The two are statistically tied on success, and the RL policy is about 30% faster. With realistic noise the jaw-axis error is small: median 0.7 mm, maximum 3.4 mm, against about 7.5 mm of finger clearance per side. So there is little for the camera to correct. All of the scripted failures were on tilted bricks.

### Robustness to pose-estimate error

A fixed error is added along the jaw axis, on top of the realistic noise. It stands in for calibration drift, a bad outline, or a brick shifted by the previous pick.

| Added jaw error | 0 mm | 4 mm | 8 mm | 12 mm | 16 mm |
|---|---|---|---|---|---|
| **RL policy** | 0.938 | 0.921 | 0.808 | 0.908 | 0.875 |
| Scripted descent | 0.946 | 0.942 | 0.433 | 0.050 | 0.008 |

- **The scripted descent fails just past the finger clearance.** It closes one finger on top of the brick.
- **The RL policy uses its wrist camera to re-centre.** It never saw errors this large in training, yet it keeps 0.81–0.94 success across the whole range. This is the main argument for the learned policy over the scripted one.
- **8 mm is the policy's weak point (17% botches).** It is probably where the open finger lands almost exactly on the brick's top edge: the image looks nearly centred, but the finger catches the corner. Adding a small fraction of jaw-axis outliers to the training noise should address this.

### Figures

`results/plot_results.py` builds these figures from `results/tensorboard/` and `results/eval/`:

| | |
|---|---|
| ![Training success](results/figures/1_training_success.png) | ![Action std vs botched grasps](results/figures/2_std_vs_botched.png) |
| ![Final comparison](results/figures/3_final_comparison.png) | ![Jaw-error robustness](results/figures/4_jaw_error_robustness.png) |

### Known limitations / next steps

- **Botches.** About 4% remain with realistic noise. These are policy errors: lowering the action noise further no longer helps.
- **Jaw-axis errors around 8 mm.** See the robustness section above.
- **Failed-grasp handling.** On the real robot, a failed grasp shows up as the fingers closing to about 55 mm instead of about 90 mm. The policy hasn't been trained to retry or recover from this.
- **Simulation only.** The estimator accuracy comes from simulation tests. Sim-to-real transfer of the wrist image (lighting, textures, camera calibration) is untested.
