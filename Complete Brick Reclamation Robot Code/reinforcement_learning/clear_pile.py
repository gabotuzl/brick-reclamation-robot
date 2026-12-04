"""
Deploy the pile policy on ONE pile until no grasp-ready brick is left, in the MuJoCo viewer.
Each lifted brick is teleported away and the arm goes home before the next grasp. No pile rebuilds:
a brick that fails twice is skipped. When nothing is grasp-ready, the highest visible brick tilted past --max_tilt
is toppled (closed gripper pushes its top edge sideways so it falls onto a big face) and the pile is re-scanned;
the run stops when nothing is grasp-ready and nothing is left to topple (2 topples max per brick).

Run from the repo root:
    python -m reinforcement_learning.clear_pile
    python -m reinforcement_learning.clear_pile --seed 3 --speed 0.5
    python -m reinforcement_learning.clear_pile --target_radius 0.5 --max_tilt 80

Close the viewer window to stop.

Dec 3 (Amir): the push manoeuvre is now the module-level function push_over(), so the integrated robot
(integration/run_final.py) uses this same code, aimed from its pose estimate instead of the simulator's truth.
Moved out of main() unchanged; this demo behaves exactly as before.

When it gets stuck, a marker over each remaining brick shows why it isn't grasp-ready:
    green  = grasp-ready, but skipped after failing twice (or its pre-grasp pose wasn't reachable)
    yellow = flat, visible and clear, but outside --target_radius
    orange = flat and visible, but the open gripper collides with a neighbour (or can't reach it)
    red    = tilted past the limit        purple = fewer than --min_pixels visible from the overview camera
    blue   = closer than --base_clearance to the robot base (the arm folds into itself there): never grasped or toppled
"""

# suggested: --target_radius 0.5 --max_tilt 80 --base_clearance 0.35

import argparse
import collections
import contextlib
import io
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
from stable_baselines3 import PPO

from data_collection.wrist_classification import overview_pixels
from reinforcement_learning.env import CONFIG, CURRICULUM, BrickGraspEnv
from reinforcement_learning.train import RUNS
from sim.robot_movement import ready_pose_facing, solve_ik


torch.backends.nnpack.set_flags(False)
COLORS = {"ready": [0.1, 0.9, 0.1, 1], "outside": [1, 0.9, 0, 1], "blocked": [1, 0.5, 0, 1],
          "tilted": [0.9, 0.1, 0.1, 1], "hidden": [0.6, 0.2, 0.9, 1]}
COLORS["near base"] = [0.1, 0.4, 1, 1]
COLOR_NAMES = {"ready": "green", "outside": "yellow", "blocked": "orange", "tilted": "red", "hidden": "purple", "near base": "blue"}


class PileStuck(Exception):
    pass


def push_over(env, centre, axes, half_sizes, push, settle, control_step, lock=contextlib.nullcontext,
              choose_dir=None, stop=lambda: False, place_arm=None):
    """Topple a steep brick so it lands on a big face (Gabriel's push manoeuvre).
    Closed gripper pointing down: start beside the brick near its top edge, push horizontally along its thickness
    axis (10 cm/s), so it tips onto a big face; then lift 15 cm. Alone, a standing brick always tips; in the pile a
    neighbour can stop it, so a 2nd push of the same brick goes from the other side.
      centre, axes (3x3, columns = the brick's axes), half_sizes: where the brick is. This demo passes the
        simulator's true values; the integrated robot (integration/run_final.py) passes its pose estimate.
      push: 1 = first push (away from the pile centre), 2 = second push (towards it)
      settle(seconds): run the simulation with the current controls; control_step(): one control step
      lock: viewer lock, if a viewer is open; stop(): True = abort the motion (e.g. the physics blew up)
      choose_dir(centre, direction) -> direction: optional last say on the push direction
      place_arm(q): optional way to get the arm to the start pose q (e.g. a driven move); default: placed directly
    Returns (how far short of the planned end the push stopped in m: a few cm = blocked or out of reach,
             the horizontal push direction used). The caller sends the arm home afterwards."""
    Rg, h, c = np.asarray(axes, float), np.asarray(half_sizes, float), np.asarray(centre, float)
    ext = lambda v: np.abs(Rg.T @ v) @ h                                       # half extent along world direction v
    t = Rg[:, np.argmin(h)]                                                    # thickness axis
    d = np.array([t[0], t[1], 0.0]) / max(np.hypot(t[0], t[1]), 1e-6)
    if (d[:2] @ (c[:2] - np.asarray(CONFIG.pile_center)) < 0) != (push > 1):   # 1st try away from the pile center, 2nd towards it
        d = -d
    if choose_dir is not None:
        d = choose_dir(c, d)
    # Pads (±23 mm around the pinch) cover the top ~25 mm. Pushing at the top 15-20 mm only tipped fewer bricks
    # in the pile (52% vs 82% at the top 35 mm), so this is a middle ground.
    z = c[2] + ext(np.array([0, 0, 1.0])) - 0.002
    start = np.array([*(c[:2] - d[:2] * (ext(d) + 0.04)), z])
    end = np.array([*(c[:2] + d[:2] * 0.06), z])
    above = np.array([*start[:2], max(z + 0.15, 0.35)])
    jaw, approach = np.array([-d[1], d[0], 0.0]), np.array([0, 0, -1.0])
    mat = np.column_stack([jaw, np.cross(approach, jaw), approach])

    q = solve_ik(env.model, ready_pose_facing(env.model, above), above, mat, site="gripper/pinch")
    if place_arm is not None:
        place_arm(q)
    else:
        with lock():                                 # "go over there" (teleport, like the env's pre-grasp)
            env.data.qpos[env.joint_angle_slices], env.data.qvel[env.joint_velocity_slices] = q, 0
            env.data.ctrl[:6], env.data.ctrl[6] = q, 0.055
            mujoco.mj_forward(env.model, env.data)
    settle(0.3)

    def move_line(a, b, step=0.005):
        # Pinch point along a straight line a -> b at 10 cm/s (5 mm per control step), IK warm-started from the current pose
        q = env.data.qpos[env.joint_angle_slices].copy()
        n = max(1, int(np.linalg.norm(b - a) / step))
        for i in range(1, n + 1):
            q = solve_ik(env.model, q, a + (b - a) * i / n, mat, site="gripper/pinch", iters=50)
            env.data.ctrl[:6] = q
            control_step()
            if stop():
                return
    move_line(above, start)
    move_line(start, end)
    miss = float(np.linalg.norm(env.data.site_xpos[env.pinch_id] - end))
    move_line(end, end + [0, 0, 0.15])
    return miss, d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(RUNS / "pile" / "best_model.zip"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ramp_episodes", type=int, default=5500, help=">= 5500 is the full 25-30 brick pile")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--target_radius", type=float, default=CONFIG.workspace_radius - 0.03,
                        help="bricks this far from the pile center (m) get targeted; the training default is 0.22")
    parser.add_argument("--min_pixels", type=int, default=500,
                        help="overview-camera pixels a brick needs to be chosen (env default 1; fully visible flat brick ~1200-1500)")
    parser.add_argument("--max_tilt", type=float, default=CONFIG.max_brick_tilt,
                        help="degrees of tilt a brick may have to be targeted (training used 45; needs --ramp_episodes >= 5500)")
    parser.add_argument("--base_clearance", type=float, default=0.35,
                        help="bricks closer than this (m, horizontal) to the robot base are left alone; straight-down reach "
                             "is collision-free from 0.30, training bricks were >= 0.38")
    parser.add_argument("--no_topple", dest="topple", action="store_false",
                        help="stop when stuck instead of toppling tilted bricks")
    args = parser.parse_args()
    type(CONFIG).workspace_radius = args.target_radius + 0.03   # env targets within radius - 3 cm, out of bounds past radius
    type(CONFIG).max_brick_tilt = args.max_tilt                 # only read by the brick ranking (and the markers below)

    model = PPO.load(args.model, device="cpu")
    env = BrickGraspEnv(stage=next(s for s in CURRICULUM if s.name == "pile"), seed=args.seed)
    env.ramp_episodes = args.ramp_episodes
    env.min_pixels = args.min_pixels

    # Hooks into env.reset(): never rebuild the pile once grasping started, and rank twice-failed bricks out of tier 0
    fails, started = {}, [False]
    fresh_scene, choose = env._fresh_scene, env._choose_brick_from_pile
    def no_rebuild():
        if started[0]:
            raise PileStuck
        fresh_scene()
    seen = {}                                        # overview pixels per brick at the last choice, for the attempt printout
    def near_base(b):
        return np.hypot(*env.data.body(f"brick_body_{b}").xpos[:2]) < args.base_clearance   # robot base at the world origin

    def choose_skipping_failed():
        ranked = [(b, max(tier, 1) if fails.get(b, 0) >= 2 or near_base(b) else tier) for b, tier in choose()]
        seen.update(enumerate(overview_pixels(env.model, env.data, env.overview_cam)))
        return sorted(ranked, key=lambda r: r[1])   # stable: keeps the env's order within a tier
    env._fresh_scene, env._choose_brick_from_pile = no_rebuild, choose_skipping_failed

    def in_workspace():
        return sum(np.hypot(*(env.data.body(f"brick_body_{b}").xpos[:2] - CONFIG.pile_center)) <= CONFIG.workspace_radius - 0.03
                   for b in range(len(env.bricks)))

    def tilt_limit():
        return 15 + np.clip((env.ramp_episodes - 1500) / 4000, 0, 1) * (CONFIG.max_brick_tilt - 15)   # as in the env ranking

    def mark_bricks(scn):
        # Same checks as env._choose_brick_from_pile, but labelled, and also run on bricks outside the target radius
        pixels = overview_pixels(env.model, env.data, env.overview_cam)
        tilt_max = tilt_limit()
        counts, scn.ngeom = collections.Counter(), 0
        for b in range(len(pixels)):
            body = env.data.body(f"brick_body_{b}")
            r = np.hypot(*(body.xpos[:2] - CONFIG.pile_center))
            if r > 1.0:                                  # parked / picked
                continue
            with contextlib.redirect_stdout(io.StringIO()):   # silences teleport's "out of reach" prints
                clear = env._grasp_clear(b)
            kind = ("near base" if near_base(b) else "tilted" if abs(body.xmat[8]) < np.cos(np.radians(tilt_max)) else "hidden" if pixels[b] < args.min_pixels
                    else "blocked" if not clear else "outside" if r > args.target_radius else "ready")
            counts[kind] += 1
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.015, 0, 0],
                                body.xpos + [0, 0, 0.07], np.eye(3).flatten(), np.array(COLORS[kind], dtype=np.float32))
            scn.ngeom += 1
        return counts

    def tilt_of(b):
        return np.degrees(np.arccos(min(1, abs(env.data.body(f"brick_body_{b}").xmat[8]))))

    topples = {}
    def topple_target():
        # Highest visible brick inside the target radius that is only out because it's tilted past the limit (2 topples max each)
        pixels = overview_pixels(env.model, env.data, env.overview_cam)
        cands = [(-env.data.body(f"brick_body_{b}").xpos[2], b) for b in range(len(pixels))
                 if np.hypot(*(env.data.body(f"brick_body_{b}").xpos[:2] - CONFIG.pile_center)) <= args.target_radius
                 and pixels[b] >= args.min_pixels and tilt_of(b) > tilt_limit() and topples.get(b, 0) < 2 and not near_base(b)]
        return min(cands)[1] if cands else None

    def run(viewer, seconds):
        # Steps the sim in real time with the current ctrl
        for _ in range(max(1, round(seconds / env.dt))):
            start = time.time()
            with viewer.lock():
                for _ in range(env.n_substeps):
                    mujoco.mj_step(env.model, env.data)
            viewer.sync()
            time.sleep(max(0.0, env.dt / args.speed - (time.time() - start)))

    def topple(viewer, b):
        # The brick's true pose (this demo uses the simulator's answer key), then push_over(), then home
        g = env.model.geom(f"brick_geom_{b}").id
        Rg, h = env.data.geom_xmat[g].reshape(3, 3), env.model.geom_aabb[g][3:]   # brick axes and half sizes
        c = env.data.geom_xpos[g] + Rg @ env.model.geom_aabb[g][:3]
        miss, _ = push_over(env, c, Rg, h, topples[b], settle=lambda s: run(viewer, s),
                            control_step=lambda: run(viewer, env.dt), lock=viewer.lock)
        with viewer.lock():
            env.data.qpos[env.joint_angle_slices], env.data.qvel[env.joint_velocity_slices] = CONFIG.home_config[:6], 0
            env.data.ctrl[:7] = CONFIG.home_config
            mujoco.mj_forward(env.model, env.data)
        run(viewer, 1.0)                                 # let it settle in view before the re-scan
        return miss, np.hypot(*(c[:2] - CONFIG.pile_center))

    picked = attempts = 0
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            env.failed_attempts = 0                  # disables the env's 3-strikes rebuild
            try:
                with viewer.lock():
                    obs, _ = env.reset(seed=None if started[0] else args.seed)   # seeds the pile size too
            except PileStuck:                        # no grasp-ready brick: topple a tilted one and re-scan
                b = topple_target() if args.topple else None
                if b is None:
                    break
                tilt = tilt_of(b)
                topples[b] = topples.get(b, 0) + 1
                miss, r = topple(viewer, b)
                print(f"Topple    : brick {b:2d} ({tilt:4.1f} -> {tilt_of(b):4.1f} deg tilt, {100 * r:4.1f} cm from center, "
                      f"push ended {100 * miss:3.1f} cm short)", flush=True)
                continue
            if not started[0]:
                started[0] = True
                print(f"Pile built: {in_workspace()} bricks inside the workspace\n")
            viewer.sync()

            done = False
            while not done and viewer.is_running():
                start = time.time()
                action, _ = model.predict(obs, deterministic=True)
                g = action[-1]
                action[-1] = -1.0 if g < -0.2 else 1.0 if g > 0.2 else (-1.0 if env.grip_closed else 1.0)
                with viewer.lock():
                    obs, reward, terminated, truncated, info = env.step(action)
                viewer.sync()
                done = terminated or truncated
                time.sleep(max(0.0, env.dt / args.speed - (time.time() - start)))

            b = env.chosen_brick_id
            attempts += 1
            end = "diverged" if info["diverged"] else "success" if info["success"] else "botched" if info["botched_grasp"] else "out of bounds" if terminated else "time limit"
            if info["success"]:
                picked += 1
            else:
                fails[b] = fails.get(b, 0) + 1
            print(f"Attempt {attempts:2d}: brick {b:2d} ({seen[b]:4d} px, {100 * env.init_brick_pose[2]:4.1f} cm high, "
                  f"{np.degrees(np.arccos(min(1, abs(env.init_brick_R[2, 2])))):4.1f} deg tilt) -> {end}", flush=True)
            time.sleep(0.5 / args.speed)              # a moment to see the result

            if info["success"]:                         # brick away, arm home, so it's visible before the next grasp
                with viewer.lock():
                    j = env.model.joint(f"brick_joint_{b}")
                    env.data.qpos[j.qposadr[0]:j.qposadr[0] + 7] = env.model.qpos0[j.qposadr[0]:j.qposadr[0] + 7]
                    env.data.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
                    env.data.qpos[env.joint_angle_slices] = CONFIG.home_config[:6]
                    mujoco.mj_forward(env.model, env.data)
                viewer.sync()
                time.sleep(0.5 / args.speed)
        if viewer.is_running():
            print(f"\nNo grasp-ready brick left: picked {picked} in {attempts} attempts, {sum(topples.values())} topples, "
                  f"{in_workspace()} bricks still inside the target radius ({args.target_radius:.2f} m).")
            with viewer.lock():
                counts = mark_bricks(viewer.user_scn)
            print("Remaining bricks:", ", ".join(f"{k} ({COLOR_NAMES[k]}) {n}" for k, n in counts.most_common()))
            print("Close the viewer to exit.")
            viewer.sync()
            while viewer.is_running():
                time.sleep(0.1)

    env.renderer.close()
    env.overview_cam.close()


if __name__ == "__main__":
    main()
