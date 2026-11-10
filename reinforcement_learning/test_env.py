"""
Sanity checks for BrickGraspEnv, one curriculum stage at a time. Saves images so the results can be looked at.

Run from the repo root:
    python -m reinforcement_learning.test_env                          # all stages, 8 resets each
    python -m reinforcement_learning.test_env --stages fixed planar --resets 4

For every stage it does:
  1. resets N times: times the reset, measures how far the teleport missed the pre-grasp pose, lists
     arm/gripper-brick contacts at the start, checks the obs (shape, dtype, finite, inside obs_clip),
     and saves the wrist image (upscaled) plus one overview image
  2. zero action for 20 steps: ctrl must not change, arm drift is reported
  3. random actions for 50 steps: rewards and obs must stay finite
  4. scripted grasp with the TRUE brick pose: descend, close, lift 10 cm through env.step(),
     printing the grasp flag, the lift and the reward components, and saving the wrist frames
Output goes to reinforcement_learning/test_output/<stage>/ (contact_sheet.png is the quickest look).
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from config import CONFIG
from reinforcement_learning.env import BrickGraspEnv, CURRICULUM
from sim.robot_movement import solve_ik

OUT = Path(__file__).resolve().parent / "test_output"
UPSCALE = 4  # 84 px -> 336 px, nearest neighbour so the real pixels stay visible


def save_wrist(img, path):
    Image.fromarray(img).resize((84 * UPSCALE, 84 * UPSCALE), Image.NEAREST).save(path)


def contact_sheet(images, path, cols=4):
    """Grid of wrist images (upscaled) in one PNG."""
    s = 84 * UPSCALE
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * s, rows * s))
    for k, img in enumerate(images):
        sheet.paste(Image.fromarray(img).resize((s, s), Image.NEAREST), ((k % cols) * s, (k // cols) * s))
    sheet.save(path)


def check_obs(env, obs):
    """List of problems with an observation (empty if fine)."""
    problems = []
    for key, space in env.observation_space.spaces.items():
        x = obs[key]
        if x.shape != space.shape:
            problems.append(f"{key} shape {x.shape} != {space.shape}")
        if x.dtype != space.dtype:
            problems.append(f"{key} dtype {x.dtype} != {space.dtype}")
    state = obs["state"]
    if not np.isfinite(state).all():
        problems.append(f"state has NaN/inf at {np.where(~np.isfinite(state))[0].tolist()}")
    if np.abs(state).max() >= CONFIG.obs_clip:
        problems.append(f"state hits obs_clip at {np.where(np.abs(state) >= CONFIG.obs_clip)[0].tolist()}")
    return problems


def robot_brick_contacts(env):
    """Names of (robot body, brick body) pairs in contact. Robot = anything that's not a brick or the world."""
    m, d = env.model, env.data
    pairs = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        for robot, brick in ((b1, b2), (b2, b1)):
            if brick.startswith("brick_") and not robot.startswith("brick_") and robot != "world":
                pairs.add((robot, brick))
    return sorted(pairs)


def grasp_frame(R):
    """Gripper target orientation for a brick with rotation matrix R (same construction as the env)."""
    normal = R[:, 2] if R[2, 2] >= 0 else -R[:, 2]
    approach, jaw = -normal, R[:, 1]
    return np.column_stack([jaw, np.cross(approach, jaw), approach])


def drive_to(env, q_goal, gripper, max_steps=80, tol=0.002):
    """Step the env with delta actions toward joint angles q_goal. Yields (obs, reward, info) per step."""
    for _ in range(max_steps):
        delta = np.clip((q_goal - env.data.ctrl[:6]) / CONFIG.dq_max, -1, 1)
        action = np.append(delta, gripper).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        yield obs, reward, info
        if terminated or truncated:
            return
        if np.abs(q_goal - env.data.qpos[env.joint_angle_slices]).max() < tol:
            return


def test_stage(env, stage, n_resets, out):
    out.mkdir(parents=True, exist_ok=True)
    pile_stage = stage.name in ("small_pile", "medium_pile", "full_pile")
    print(f"\n=== stage '{stage.name}' (pos_noise {stage.pos_noise} m, rot_noise {stage.rot_noise} rad) ===")

    # 1. Resets. In pile stages each previous brick is marked as lifted, so reset() parks it and the pile gets cleared
    images, times, misses = [], [], []
    rebuilds = [0]
    fresh_scene = env._fresh_scene              # count pile rebuilds by wrapping _fresh_scene (test only)
    def counted_fresh_scene():
        rebuilds[0] += 1
        fresh_scene()
    env._fresh_scene = counted_fresh_scene

    for k in range(n_resets):
        if pile_stage and k > 0:
            env.lifted = True
        rebuilds_before = rebuilds[0]
        t0 = time.perf_counter()
        obs, _ = env.reset(seed=k)
        times.append(time.perf_counter() - t0)
        new_pile = rebuilds[0] > rebuilds_before

        approach = env.R_brick_grasp[:, 2]
        target = env.p_brick_est - approach * CONFIG.pregrasp_distance  # where the pinch site should be
        miss = np.linalg.norm(env.data.site_xpos[env.pinch_id] - target)
        misses.append(miss)

        flags = []
        if miss > 0.002:
            flags.append(f"teleport missed by {miss * 1000:.1f} mm")
        if contacts := robot_brick_contacts(env):
            flags.append(f"starts in contact: {contacts}")
        flags += check_obs(env, obs)
        brick = env.bricks[env.chosen_brick_id]
        pile_info = ""
        if pile_stage:
            tier0_left = sum(1 for _, tier in env._choose_brick_from_pile() if tier == 0)
            pile_info = f", {tier0_left} tier-0 bricks in pile" + (" (NEW PILE)" if new_pile else "")
        print(f"  reset {k}: brick {env.chosen_brick_id} ({'damaged' if brick['damaged'] else 'good'}), "
              f"{times[-1]:.2f} s{pile_info}" + ("".join(f"\n      ! {f}" for f in flags)))

        images.append(obs["image"])
        save_wrist(obs["image"], out / f"reset_{k:02d}_wrist.png")
        if k == 0:
            env.overview_cam.update_scene(env.data, camera="overview")
            Image.fromarray(env.overview_cam.render()).save(out / "reset_00_overview.png")

    contact_sheet(images, out / "contact_sheet.png")
    print(f"  reset time: mean {np.mean(times):.2f} s, max {np.max(times):.2f} s | "
          f"teleport miss: mean {np.mean(misses) * 1000:.2f} mm, max {np.max(misses) * 1000:.2f} mm")

    # 2. Zero action: delta actions mean 'hold still', so ctrl must not move
    env.reset(seed=100)
    ctrl0 = env.data.ctrl[:6].copy()
    q0 = env.data.qpos[env.joint_angle_slices].copy()
    pinch0 = env.data.site_xpos[env.pinch_id].copy()
    zero = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    for _ in range(20):
        env.step(zero)
    print(f"  zero action x20: max |d ctrl| {np.abs(env.data.ctrl[:6] - ctrl0).max():.2e} rad (should be 0), "
          f"max |d q| {np.abs(env.data.qpos[env.joint_angle_slices] - q0).max():.2e} rad, "
          f"pinch drift {np.linalg.norm(env.data.site_xpos[env.pinch_id] - pinch0) * 1000:.1f} mm")

    # 3. Random actions
    env.reset(seed=200)
    rewards, bad = [], set()
    for _ in range(50):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        rewards.append(reward)
        bad.update(check_obs(env, obs))
        if terminated or truncated:
            print(f"  random actions: episode ended early (terminated={terminated}, truncated={truncated}, "
                  f"diverged={info['diverged']})")
            break
    print(f"  random actions: reward mean {np.mean(rewards):.3f}, min {np.min(rewards):.3f}, "
          f"max {np.max(rewards):.3f}, finite: {np.isfinite(rewards).all()}")
    for b in sorted(bad):
        print(f"      ! {b}")

    # 4. Scripted grasp using the TRUE brick pose (checks grasp flag, lift reward, termination; not the policy)
    env.reset(seed=300)
    body = env.data.body(f"brick_body_{env.chosen_brick_id}")
    p_true, R_grasp = body.xpos.copy(), grasp_frame(body.xmat.reshape(3, 3))
    approach = R_grasp[:, 2]

    def ik(pos):
        return solve_ik(env.model, env.data.qpos[env.joint_angle_slices].copy(), pos, R_grasp, site="gripper/pinch")

    frames = []
    phases = [("descend to 5 cm", ik(p_true - approach * 0.05), 1.0),
              ("descend to brick", ik(p_true), 1.0),
              ("close", None, -1.0),
              ("lift 10 cm", ik(p_true + [0, 0, 0.10]), -1.0)]
    for name, q_goal, gripper in phases:
        if q_goal is None:  # hold the joints, only the gripper acts
            steps = (env.step(np.array([0] * 6 + [gripper], dtype=np.float32)) for _ in range(20))
            steps = ((o, r, i) for o, r, _, _, i in steps)
        else:
            steps = drive_to(env, q_goal, gripper)
        n, info, reward = 0, {}, 0.0
        for obs, reward, info in steps:
            n += 1
            if env.step_count % 5 == 0:
                frames.append(obs["image"])
        if not info:
            continue
        lift = env.data.body(f"brick_body_{env.chosen_brick_id}").xpos[2] - env.init_brick_pose[2]
        comps = {k: round(float(v), 3) for k, v in (info["reward components"] or {}).items()}
        print(f"  scripted '{name}': {n} steps, grasped={info['grasped']}, lift {lift * 100:.1f} cm, "
              f"reward {reward:.3f} {comps}")
    if frames:
        contact_sheet(frames, out / "scripted_grasp.png", cols=6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="*", default=[s.name for s in CURRICULUM])
    parser.add_argument("--resets", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    stages = [s for s in CURRICULUM if s.name in args.stages]
    try:  # optional: SB3's checker catches space/dtype mismatches
        from stable_baselines3.common.env_checker import check_env
    except ImportError:
        check_env = None
        print("SB3 not installed, skipping check_env")

    for stage in stages:
        env = BrickGraspEnv(stage=stage, seed=args.seed)  # separate env (own compile, own pile) per stage
        if check_env is not None:
            check_env(env, warn=True)
            env.pile_needs_rebuild = True  # check_env already ran resets/steps; start the test from a fresh pile
            print(f"SB3 check_env ({stage.name}): passed")
        test_stage(env, stage, args.resets, OUT / stage.name)
        env.renderer.close()
        env.overview_cam.close()
    print(f"\nImages saved in {OUT}")


if __name__ == "__main__":
    main()
