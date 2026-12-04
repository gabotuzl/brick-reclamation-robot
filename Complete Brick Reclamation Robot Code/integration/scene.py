"""
The simulated scene for the integrated robot (integration/run_final.py): building it, stepping it, the arm's photo
pose, and the overview photo handed to perception.

Built on Gabriel's grasping env (reinforcement_learning/env.py), exactly as the policy was trained, plus Yasser's good
pallet and reject bin and test-split bricks only. Only fixed values live here (photo pose, gripper commands,
pallet/bin layout); everything you tune is at the top of run_final.py.
"""
import json, os

import torch  # noqa: F401  (import before mujoco: on some Linux setups the other order crashes)
import numpy as np
import mujoco

import reinforcement_learning.env as E             # Gabriel: the grasping env (scene + policy interface)
from sim.objects import build_pile                 # Gabriel: drops the pile
from classification import generate_data as G     # test-split bricks
from perception import perceive, scene_points
from yasser.main_yasser import add_wooden_pallet, PALLET_HEIGHT, add_reject_bin, BIN_CENTER, BIN_SIZE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PHOTO_Q = [0.0, -1.3, 0.0, 0.0, 0.0, 0.0]          # arm parked while photographing (as in the 2.2 training photos)
GRIP_CLOSED = 0.055                                 # 2FG14 commands used by the policy (closed = force-limited squeeze)
GRIP_OPEN = 0.105
TRAINED_BRICKS = 50                                 # every model was trained in 50-brick scenes (lighting, see build_env)

# Destinations: Yasser's good pallet and reject bin, both behind the robot
GOOD_PALLET = (-0.65, 0.50)                         # centre xy
PALLET_SIZE = (0.48, 0.44, PALLET_HEIGHT)
DESTINATIONS = {"good": (GOOD_PALLET, PALLET_SIZE[:2], PALLET_HEIGHT),   # name: (centre xy, size xy, counts above z)
                "damaged": (BIN_CENTER, BIN_SIZE[:2], 0.0)}
STACK = dict(good_origin=(-0.764, 0.372, PALLET_HEIGHT),                 # 2 cols x 3 rows per layer on the pallet
             damaged_origin=(BIN_CENTER[0], BIN_CENTER[1], BIN_SIZE[2] + 0.10),   # released 10 cm above the rim
             bin_center=BIN_CENTER, bin_size=BIN_SIZE,
             brick_dim=(0.190, 0.090, 0.050), finger_clearance_gap=0.038, n_rows=3, n_cols=2)

VIEWER = None                                       # the MuJoCo viewer, if one is open (run_final sets it)


# ================================================================== building and stepping
def build_env(seed, n_bricks, _stat_only=False):
    """Gabriel's BrickGraspEnv, built exactly as in training, plus Yasser's good pallet and reject bin, with test-split
    bricks only. Then the pile is dropped.

    Lighting fix: MuJoCo bakes the scene's size and centre (model.stat) into each camera renderer's lighting and
    shadows. Adding the pallet and bin changes them, and so does the brick count (unused bricks are parked far away).
    That changed every photo compared with the training scenes and made good bricks look damaged to the spin model.
    So the renderers use the stat of the training scene: same seed, no pallet/bin, 50 bricks (display only, no
    physics change). _stat_only: just return that stat."""
    test = {n for n, s in json.load(open(os.path.join(ROOT, "classification", "split.json"))).items() if s == "test"}
    orig_bricks, orig_gripper = E.add_bricks, E.add_gripper
    no_pallets = {}

    def bricks_test_only(spec, perfect_bricks=False, n_bricks=50, p_damaged=0.5):
        G.add_bricks_from(spec, n_wanted, p_damaged, names=test)
        return [{"index": i, "damaged": spec.geom(f"brick_geom_{i}").meshname.startswith("damaged")}
                for i in range(n_wanted)]

    def gripper_and_destinations(spec, path):
        orig_gripper(spec, path)                        # the last thing Gabriel's env adds before compiling
        ref = spec.compile()                            # the scene as trained, before the pallet and bin go in
        no_pallets["stat"] = (float(ref.stat.extent), ref.stat.center.copy())
        add_wooden_pallet(spec, "good_pallet", center_xy=GOOD_PALLET, size_xyz=PALLET_SIZE)
        add_reject_bin(spec, "damaged_bin", center_xy=BIN_CENTER, size_xyz=BIN_SIZE)

    n_wanted = n_bricks
    E.add_bricks, E.add_gripper = bricks_test_only, gripper_and_destinations
    try:
        env = E.BrickGraspEnv(E.CURRICULUM[2], seed=seed)       # the "pile" stage the policy was trained on
    finally:
        E.add_bricks, E.add_gripper = orig_bricks, orig_gripper
    if _stat_only:
        return no_pallets["stat"]

    m, d = env.model, env.data
    if n_bricks != TRAINED_BRICKS:                      # take the lighting from the same pile built with 50 bricks
        import random as _random
        np_state, py_state = np.random.get_state(), _random.getstate()      # the extra build must not change the run
        no_pallets["stat"] = build_env(seed, TRAINED_BRICKS, _stat_only=True)
        np.random.set_state(np_state); _random.setstate(py_state)
    m.stat.extent, m.stat.center[:] = no_pallets["stat"]
    m.vis.map.znear = 0.02 / m.stat.extent              # as Gabriel's env sets it
    env.renderer.close(); env.overview_cam.close()
    env.renderer = mujoco.Renderer(m, height=84, width=84)          # the policy's wrist camera
    env.overview_cam = mujoco.Renderer(m, height=480, width=640)    # perception, wrist and spin photos

    mujoco.mj_resetData(m, d)
    d.qpos[env.joint_angle_slices] = PHOTO_Q
    d.ctrl[:6] = PHOTO_Q
    d.ctrl[env.gripper_id] = GRIP_OPEN
    build_pile(m, d, n_bricks)
    return env


def step_sim(env, n=1):
    for _ in range(n):
        t = env.data.time
        mujoco.mj_step(env.model, env.data)
        if env.data.time < t:                    # MuJoCo resets the whole scene (clock to 0) if the physics blows up
            env.physics_reset = True
            return
        if VIEWER is not None and env.data.time % 0.02 < env.model.opt.timestep:
            VIEWER.sync()


def remove_bricks(env, bricks):
    """Take bricks out of the scene (a row on the floor far behind the robot, out of every camera's view), like a
    person clearing strays the drop left out of reach before the robot starts."""
    m, d = env.model, env.data
    for k, b in enumerate(bricks):
        a = m.jnt_qposadr[m.joint(f"brick_joint_{b}").id]
        d.qpos[a:a + 7] = [-6.0, -3.0 + 0.3 * k, 0.06, 1, 0, 0, 0]
        v = m.jnt_dofadr[m.joint(f"brick_joint_{b}").id]
        d.qvel[v:v + 6] = 0
    mujoco.mj_forward(m, d)
    step_sim(env, int(0.5 / m.opt.timestep))


def park_arm(env, settle=0.5):
    """Arm back to the photo pose (placed directly), gripper open, then let things settle."""
    d = env.data
    d.qpos[env.joint_angle_slices] = PHOTO_Q
    d.qvel[env.joint_velocity_slices] = 0
    d.ctrl[:6] = PHOTO_Q; d.ctrl[env.gripper_id] = GRIP_OPEN
    step_sim(env, int(settle / env.model.opt.timestep))


# ================================================================== the overview photo -> perception
def overview_photo(env):
    r = env.overview_cam
    mujoco.mj_forward(env.model, env.data)
    r.update_scene(env.data, camera="overview")
    rgb = r.render()
    r.enable_depth_rendering(); depth = r.render(); r.disable_depth_rendering()
    cam = env.data.camera("overview")
    T = np.eye(4); T[:3, :3] = cam.xmat.reshape(3, 3); T[:3, 3] = cam.xpos
    return rgb, depth, T


def find_bricks(env, seg_model, n_jobs=-1):
    """Photo -> (bricks, scene). Each brick: pos, rot, level (trust), mask. scene = every depth pixel as a world
    point plus a valid flag (perception's clear-path check uses it)."""
    rgb, depth, T = overview_photo(env)
    bricks = perceive(seg_model, rgb, depth, cam_to_world=T, n_jobs=n_jobs)
    return bricks, scene_points(depth, T)
