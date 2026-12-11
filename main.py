"""
The whole robot, end to end, in the team's MuJoCo simulator: clear a pile of bricks, sorting good bricks onto a
pallet and damaged bricks into a reject bin.

How to run: open this file in VS Code and press the run button (or `python main.py` from the repo's top folder). Change RUN SETTINGS below first.
Needs, from the team Drive: perception/model_epoch6.pt, classification/wrist_best.pt, classification/spin_best.pt.
Gabriel's grasping policy is in the repo. On Linux without a screen: MUJOCO_GL=egl.

Who did what: Gabriel - simulator, scene, grasping policy (2.6), push manoeuvre; Amir - segmentation (2.2), pose
estimation (2.3), damage classification (2.4/2.5), this integration; Yasser - arm paths, pallet stacking, reject bin.

One attempt (the robot repeats this until nothing pickable is left):
  1. Photo     overview camera, arm parked out of the way (same pose as the 2.2 training photos)
  2. Perceive  Mask R-CNN outlines (2.2) + a 3D pose and a trust level for every visible brick (2.3), then
               perception chooses ONE brick (perception/choose.py) using the robot's rules passed in here: pickable
               (within 70 cm of the pile centre, 0.30-1.25 m from the robot's base, not on the pallet or bin) and not
               on a given-up spot. Trusted bricks only; a clear path for the open gripper first, then blocked ones;
               most trusted, then highest.
  3. Push      a brick tilted more than 60 deg is pushed over instead of grasped (max 2 pushes; if it still stands,
               its spot is given up)
  4. Wrist     wrist-camera photo over the estimated pose -> wrist damage check
  5. Grasp     Gabriel's PPO policy starts 18 cm out from the estimated pose, descends, grasps and lifts (10 s max;
               stops early if the brick tips over without being grasped, as in Gabriel's env)
  6. Spin      only if the wrist check passed: 12 photos of the held brick, turned 30 deg apart -> spin damage check
  7. Sort      Yasser's planner carries the brick to the next pallet slot (good) or drops it in the bin (damaged)
A brick that fails 2 grasps has its spot given up. When nothing is left, two extra rounds run once each:
  - second chance: forget the given-up spots, tries and pushes, and try again (neighbours may be gone by now)
  - last resort:   also try bricks whose pose is NOT trusted (standing ones pushed, flat ones get 2 grasp tries)

Simplifications (say so in the report): the arm is placed directly (teleported) into the wrist-photo pose, the
pre-grasp pose, the push start and the 12 spin views, as in each model's training data; the spin photos use the
brick exactly where the real grasp left it, then the pile is restored but the arm stays at the spin pose holding the
brick (teleported there from the 5 cm lift) and the carry starts from there. After a failed grasp or a push the arm is
placed directly back in the photo pose. Everything else that touches a brick (grasp, lift, carry, place, push) is
real physics. The "referee" values in the results (truth, pose error, where a brick ended up) come from the simulator
and are only used for scoring, never for the robot's decisions, except: the early grasp stop reads the env's own
tipped-brick flag (simulator truth, as in Gabriel's env), and held_brick() reads the simulator's contacts to confirm
a lift, to know which brick to spin and carry, and to skip the sort if the brick fell during the carry.
Known limitation: if the gripper lifts a different brick than the one chosen, it is sorted using the chosen brick's
wrist score (0 times in the final run).

Nobody's files are changed at runtime: Gabriel's env builds the scene exactly as in training, with the pallet, the
bin and test-split bricks (never seen by the classifiers) swapped in at build time.
Scene set-up, stepping, the photo pose and the overview photo -> perception: integration/scene.py.
"""
import csv, json, os, sys, time

import torch, torchvision  # noqa: F401  (import before mujoco: on some Linux setups the other order crashes)
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.abspath(__file__))   # the repo's top folder (this file lives there)
sys.path.insert(0, ROOT)
os.chdir(ROOT)                                     # config.py's asset paths are relative to the repo folder

from stable_baselines3 import PPO
from config import CONFIG
from reinforcement_learning.clear_pile import push_over   # Gabriel: the push that topples a standing brick
from sim.robot_movement import teleport_to_brick, solve_ik
import data_collection.spin_classification as S   # Gabriel: place_brick
import data_collection.wrist_classification as W  # Gabriel: PHOTO_SHIFT, PREGRASP_DISTANCE
from perception import load_brick_model, choose_target
from classification import load_classifiers, classify_wrist, classify_spin, decide, N_VIEWS
from classification import generate_data as G     # 70 deg spin pose and helpers
from yasser.path import UR10ePathPlanner           # Yasser: arm paths
from yasser.stacking import BrickStacker           # Yasser: pallet slots and bin drop spots
import integration.scene as scene                  # the simulated scene: build, step, park, photo -> perception
from integration.scene import (build_env, step_sim, remove_bricks, park_arm, find_bricks, PHOTO_Q, GRIP_CLOSED,
                               GRIP_OPEN, DESTINATIONS, STACK)

# ================================================================== RUN SETTINGS: change these, then press run
PILES = 5                   # how many piles (about 6 min each on the PC with 30 bricks)
FIRST_SEED = 3011           # piles used: FIRST_SEED, FIRST_SEED + 1, ... (same number = same pile)
BRICKS = 30                 # bricks per pile
VIEW = True                # True: watch it in the MuJoCo viewer (real time)
OUT_FOLDER = "results_final_30"   # results go to integration/<OUT_FOLDER>/; an existing folder is overwritten

# ================================================================== robot settings
PILE_CENTER = 0.70          # m from the robot's base where the pile is dropped (config.py's team default is 0.6;
                            # set here only, so teammates' scripts are unaffected). Closer = fewer bricks out of reach
POSE_JOBS = -1              # CPU cores for pose estimation: -1 = all (same poses as 1 core, much faster)

# Where a brick may be picked
WORKSPACE = 0.70            # m from the pile centre (tested: single bricks grasped 9-10/10 out to 0.70 m)
MAX_REACH = 1.25            # m from the robot's base (the arm's limit)
BASE_KEEPOUT = 0.30         # m from the robot's base (closer: the folded-up arm fails, 0.25 m 2/9 grasped)
PALLET_MARGIN = 0.05        # m: detections on or this close to the pallet / bin are ignored

# Grasping
MAX_TRIES = 2               # failed grasps before a spot is given up (as in Gabriel's clear_pile.py)
LAST_RESORT_TRIES = 2       # the same, for untrusted bricks in the last-resort round
GRASP_STEPS = CONFIG.max_steps   # 200 policy steps = 10 s, as in training
LIFT = CONFIG.brick_lift    # 5 cm: "lifted" = still grasped with the pinch point 5 cm above where it closed
SKIP_RADIUS = 0.05          # m: bricks this close to a given-up spot are skipped
TRACK_RADIUS = 0.08         # m: a failed brick found again this close is the same brick (failed grasps nudge it)

# Pushing steep bricks over (Gabriel's manoeuvre, aimed from our pose estimate)
PUSH_TILT = 60              # deg: steeper bricks are pushed over instead of grasped (grasps above 60 deg: 4/18)
MAX_PUSHES = 2              # per brick: 1st away from the pile centre, 2nd towards it; then its spot is given up
PUSH_LANDS = 0.12           # m: a pushed brick's centre lands about this far along the push (measured 0.11-0.13)
PUSH_TRACK = 0.15           # m: a brick found this close to a pushed spot may be the same brick (pushes move it more)
PUSH_SAME_DIR = 30          # deg: ...and only if its thickness axis points the same way (a neighbour usually doesn't)

# Carrying
DROP_CLEARANCE = 0.01       # m: a good brick is released this far above its slot

# Fixed
POLICY = os.path.join(ROOT, "reinforcement_learning", "results", "model", "pile_final_8373408_steps.zip")
SEG_MODEL = os.path.join(ROOT, "perception", "model_epoch6.pt")
WRIST_MODEL = os.path.join(ROOT, "classification", "wrist_best.pt")
SPIN_MODEL = os.path.join(ROOT, "classification", "spin_best.pt")
LEFTOVERS = []              # why each brick was left in its pile (filled by why_left, saved as leftovers.csv)


# ================================================================== referee (simulator truth, scoring only)
def where_is(env, brick):
    """"good" (on the pallet), "damaged" (in the bin), "pile" (pickable area), "near_base" or "floor"."""
    x, y, z = env.data.body(f"brick_body_{brick}").xipos
    for name, ((cx, cy), (sx, sy), z_min) in DESTINATIONS.items():
        if abs(x - cx) <= sx / 2 and abs(y - cy) <= sy / 2 and z > z_min:
            return name
    if np.hypot(x - CONFIG.pile_center[0], y - CONFIG.pile_center[1]) <= WORKSPACE and np.hypot(x, y) <= MAX_REACH:
        return "pile" if np.hypot(x, y) >= BASE_KEEPOUT else "near_base"
    return "floor"


def true_tilt(env, brick):
    return round(float(np.degrees(np.arccos(min(1, abs(env.data.body(f"brick_body_{brick}").xmat[8]))))), 1)


def true_brick_near(env, pos):
    """Which simulated brick an estimated pose belongs to."""
    d = [np.linalg.norm(env.data.body(f"brick_body_{b}").xipos - pos) for b in range(len(env.bricks))]
    return int(np.argmin(d))


# ================================================================== 2: where the robot may pick (rules handed to perception)
def tilt_deg(rot):
    return float(np.degrees(np.arccos(np.clip(abs(rot[2, 2]), 0, 1))))


def pickable_spot(p):
    """Inside the workspace, not too close to or too far from the robot's base, not on or next to the pallet/bin."""
    x, y = p[0], p[1]
    if (np.hypot(x - CONFIG.pile_center[0], y - CONFIG.pile_center[1]) > WORKSPACE or np.hypot(x, y) < BASE_KEEPOUT
            or np.hypot(x, y) > MAX_REACH):
        return False
    return not any(abs(x - cx) <= sx / 2 + PALLET_MARGIN and abs(y - cy) <= sy / 2 + PALLET_MARGIN
                   for (cx, cy), (sx, sy), _ in DESTINATIONS.values())


def why_left(env, bricks, scene_pts, skip_spots, seed, truth, log):
    """When a pile ends: for every brick still in the pile (referee), what the last photo showed and why
    perception's choose_target() did not choose it. Report only, changes nothing."""
    out = []
    for b in truth:
        if where_is(env, b) != "pile":
            continue
        p = env.data.body(f"brick_body_{b}").xipos
        det = min(bricks, key=lambda x: np.linalg.norm(x["pos"] - p), default=None)
        row = dict(pile=seed, brick=b, base_cm=round(100 * np.hypot(*p[:2]), 1),
                   centre_cm=round(100 * np.hypot(*(p[:2] - np.array(CONFIG.pile_center))), 1), tilt=true_tilt(env, b))
        if det is None or np.linalg.norm(det["pos"] - p) > 0.08:
            row["why"] = "not detected in the photo"
        else:
            row.update(level=det.get("level", 0), pose_err_mm=round(1000 * np.linalg.norm(det["pos"] - p), 1),
                       est_base_cm=round(100 * np.hypot(*det["pos"][:2]), 1))
            if not pickable_spot(det["pos"]):
                row["why"] = "estimated outside the pickable area"
            elif any(np.linalg.norm(det["pos"] - s) <= SKIP_RADIUS for s in skip_spots):
                row["why"] = "on a given-up spot"
            elif det.get("level", 0) == 0:
                row["why"] = "pose not trusted (level 0)"
            else:
                row["why"] = "?"
        log(f"  left in pile: brick {b} ({row['base_cm']} cm from base, tilt {row['tilt']}): {row['why']}"
            + (f", level {row['level']}" if "level" in row else ""))
        out.append(row)
    return out


# ================================================================== 3: push a steep brick over (Gabriel's push)
def safe_push_dir(c, dvec):
    """Keep the usual push direction unless the brick would land where the robot can't pick it (past the arm's reach,
    next to the base, outside the workspace, on the pallet/bin) and the opposite direction lands somewhere it can.
    A pushed brick's centre lands about PUSH_LANDS along the push."""
    def lands_ok(p):                                # still pickable there, with a margin?
        x, y = p[0], p[1]
        return (np.hypot(x - CONFIG.pile_center[0], y - CONFIG.pile_center[1]) <= WORKSPACE - 0.05
                and BASE_KEEPOUT + 0.05 <= np.hypot(x, y) <= MAX_REACH - 0.08 and pickable_spot(p))
    if not lands_ok(c[:2] + dvec[:2] * PUSH_LANDS) and lands_ok(c[:2] - dvec[:2] * PUSH_LANDS):
        return -dvec
    return dvec


def topple(env, target, push):
    """Push a steep brick over with Gabriel's push_over() (reinforcement_learning/clear_pile.py), aimed from OUR pose
    estimate (2.3) instead of the simulator's truth, with the safe-direction check; then park for the next photo.
    push = 1: away from the pile centre, 2: towards it. Returns how far short of the planned end the push stopped (m)."""
    ts = env.model.opt.timestep
    length = float(target.get("length") or 0.190)
    flipped = []

    def safe_dir(c, d):
        s = safe_push_dir(c, d)
        flipped.append(bool(s @ d < 0))
        return s
    miss, _ = push_over(env, target["pos"], target["rot"], [length / 2, 0.045, 0.025], push,
                        settle=lambda sec: step_sim(env, int(sec / ts)),
                        control_step=lambda: step_sim(env, env.n_substeps),
                        choose_dir=safe_dir, stop=lambda: env.physics_reset)
    env.push_flipped = flipped[0]
    if not env.physics_reset:
        park_arm(env, settle=1.0)
    return miss


def thickness_dir(rot):
    """Horizontal direction of a brick's thickness axis (the way a push moves it)."""
    t = np.asarray(rot, float)[:, 2]
    return np.array([t[0], t[1]]) / max(np.hypot(t[0], t[1]), 1e-6)


def same_pushed_brick(pushed, target):
    """The record of an earlier push on this brick, or None. Bricks have no ID, so a record matches only if it is the
    NEAREST one within PUSH_TRACK and the brick's thickness axis points the same way (+-PUSH_SAME_DIR, either sign);
    otherwise a never-pushed standing neighbour could inherit another brick's pushes."""
    near = [r for r in pushed if np.linalg.norm(target["pos"] - r[0]) <= PUSH_TRACK
            and abs(thickness_dir(target["rot"]) @ r[2]) >= np.cos(np.radians(PUSH_SAME_DIR))]
    return min(near, key=lambda r: np.linalg.norm(target["pos"] - r[0]), default=None)


def note_push(pushed, rec, target, pushes):
    if rec:
        rec[0], rec[1], rec[2] = np.asarray(target["pos"], float), pushes, thickness_dir(target["rot"])
    else:
        pushed.append([np.asarray(target["pos"], float), pushes, thickness_dir(target["rot"])])


# ================================================================== 4: wrist check
def wrist_photo(env, target):
    """Arm at the wrist-photo pose over the ESTIMATED pose (the training data used the same pose over the true one)."""
    rot = target["rot"]
    away = np.sign(rot[2, 2]) * rot[:, 0]
    teleport_to_brick(env.model, env.data, target["pos"] + W.PHOTO_SHIFT * away, rot, distance=W.PREGRASP_DISTANCE)
    r = env.overview_cam                                          # 640 x 480 renderer, any camera
    r.update_scene(env.data, camera="wrist_cam")
    return r.render()


# ================================================================== 5: grasp with Gabriel's policy
def start_episode(env, target, true_id):
    """What BrickGraspEnv.reset() does after choosing a brick, but with OUR estimated pose instead of truth + noise.
    true_id only feeds the env's reward bookkeeping, which the policy never sees."""
    env.chosen_brick_id = true_id
    env.target_body_id = env.model.body(f"brick_body_{true_id}").id
    env.init_brick_pose = env.data.joint(f"brick_joint_{true_id}").qpos.copy()
    env.init_brick_R = env.data.body(f"brick_body_{true_id}").xmat.reshape(3, 3).copy()
    env.p_brick_est = np.asarray(target["pos"], float)
    R = np.asarray(target["rot"], float)
    normal = R[:, 2] if R[2, 2] >= 0 else -R[:, 2]
    approach, jaw = -normal, R[:, 1]
    env.R_brick_grasp = np.column_stack([jaw, np.cross(approach, jaw), approach])
    teleport_to_brick(env.model, env.data, env.p_brick_est, R, distance=CONFIG.pregrasp_distance)
    miss = np.linalg.norm(env.data.site_xpos[env.pinch_id] - (env.p_brick_est + normal * CONFIG.pregrasp_distance))

    env.touched_target = False
    env.step_count = 0
    env.previous_action[:6] = 0; env.previous_action[6] = 1.0
    env.data.ctrl[:6] = env.data.qpos[env.joint_angle_slices]
    env.data.ctrl[6] = GRIP_OPEN
    env.prev_grip_width = CONFIG.home_config[-1]
    env.close_steps, env.grip_closed, env.lifted_counter = 0, False, 0
    env.phi = env.prev_phi = 0.0
    env.botched_grasp, env.grasp_h, env.prev_grip_closed, env.n_toggles = False, None, False, 0
    env.lifted, env.real_grasped = False, False
    env.action = env.previous_action.copy()
    env.obs = env._get_obs(); env.prev_obs = env.obs
    return env.obs, miss


def held_brick(env):
    """The brick both finger pads are pressing on, or None."""
    touch = {}
    for c in env.data.contact[:env.data.ncon]:
        for pad in (env.left_pad_id, env.right_pad_id):
            if pad in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == pad else c.geom1
                name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if name.startswith("brick_geom_"):
                    touch.setdefault(int(name.split("_")[-1]), set()).add(pad)
    both = [b for b, pads in touch.items() if len(pads) == 2]
    return both[0] if both else None


def grasp(env, policy, target, true_id):
    """Run the policy until it holds a brick 5 cm up (robot-side signals: the gripper's grasp flag and the pinch
    height), the grasp is botched (gripper touched the brick without grasping it and the brick tipped > 20 deg: where
    Gabriel's env ends an episode), or GRASP_STEPS pass. Returns (outcome, steps)."""
    obs, miss = start_episode(env, target, true_id)
    if miss > 0.005:
        return "unreachable", 0
    z_grasp, up_steps = None, 0
    for k in range(GRASP_STEPS):
        action, _ = policy.predict(obs, deterministic=True)
        g = action[-1]                                            # gripper snap, as in Gabriel's evaluation
        action[-1] = -1.0 if g < -0.2 else 1.0 if g > 0.2 else (-1.0 if env.grip_closed else 1.0)
        t = env.data.time
        obs, _, _, _, info = env.step(action)
        if scene.VIEWER is not None:
            scene.VIEWER.sync()
        if env.data.time < t:
            env.physics_reset = True
            return "physics_reset", k + 1
        if info["diverged"]:
            return "diverged", k + 1
        if info["botched_grasp"]:
            return "botched", k + 1
        if env.grasped:
            z_grasp = env.p_gripper[2] if z_grasp is None else z_grasp
            up_steps = up_steps + 1 if env.p_gripper[2] - z_grasp >= LIFT else 0
            if up_steps >= 3:
                return "lifted", k + 1
        else:
            z_grasp, up_steps = None, 0
    return "timeout", GRASP_STEPS


# ================================================================== 6: spin check
def spin_photos(env, brick, q_present, rng):
    """12 overview photos at the 70 deg pose, wrist turned 30 deg apart, with the brick where the real grasp left it.
    Placed directly (as in the training data). Afterwards everything is as before the photos, except that the arm stays
    at the spin pose holding the brick: the carry starts from there (it doesn't go back down to the pile).
    Also returns how the brick sits in the gripper (referee, for the results table): its centre's offset from the
    pinch point along its length and in depth (mm), and how far it has swung about the jaw axis (deg)."""
    m, d = env.model, env.data
    saved = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.act.copy(), d.time)
    body = d.body(f"brick_body_{brick}")
    verts = G.mesh_verts(m, f"brick_geom_{brick}")
    centre = body.xpos + body.xmat.reshape(3, 3) @ ((verts.min(0) + verts.max(0)) / 2)
    Rp = d.site_xmat[env.pinch_id].reshape(3, 3)
    off = Rp.T @ (centre - d.site_xpos[env.pinch_id])                 # x jaw, y along the length, z depth
    L = Rp.T @ body.xmat.reshape(3, 3)[:, 0]                           # brick's length axis in the gripper's frame
    swing = float(np.degrees(np.arctan2(abs(L[2]), abs(L[1]))))
    base = d.body("gripper/base_link")
    Rb = base.xmat.reshape(3, 3).copy()
    pos, rot = Rb.T @ (body.xpos - base.xpos), Rb.T @ body.xmat.reshape(3, 3)   # brick in the gripper's frame
    qadr, fingers = G.arm_indices(m)
    finger = d.qpos[fingers].copy()
    start = rng.uniform(0, 30)
    photos = []
    for v in range(N_VIEWS):
        d.qpos[:] = saved[0]
        d.qpos[qadr] = q_present
        d.qpos[qadr[5]] += np.radians(start + 30 * v)
        d.qpos[fingers] = finger
        mujoco.mj_kinematics(m, d)
        S.place_brick(m, d, brick, pos, rot)
        mujoco.mj_forward(m, d)
        env.overview_cam.update_scene(d, camera="overview")
        photos.append(env.overview_cam.render())
    d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:], d.time = saved       # the pile and the rest as before the photos ...
    d.qpos[qadr] = q_present                                            # ... but the arm stays at the spin pose,
    d.qpos[fingers] = finger                                            # holding the brick as the grasp left it
    mujoco.mj_kinematics(m, d)
    S.place_brick(m, d, brick, pos, rot)
    d.qvel[env.joint_velocity_slices] = 0
    d.ctrl[:6] = q_present
    mujoco.mj_forward(m, d)
    env.at_spin_pose = True                                             # carry_and_place starts from here
    return photos, (round(1000 * off[1], 1), round(1000 * off[2], 1), round(swing, 1))


# ================================================================== 7: carry and place with Yasser's planner
def make_planner(env):
    """Yasser's planner, aimed at the gripper's real pinch point, without changing the arm's physics."""
    m, d = env.model, env.data
    damping, armature = m.dof_damping.copy(), m.dof_armature.copy()
    p = UR10ePathPlanner(m, d)
    m.dof_damping[:], m.dof_armature[:] = damping, armature      # his __init__ stiffens the joints; the policy wasn't trained that way
    mujoco.mj_forward(m, d)
    w3 = d.body("wrist_3_link")
    p.local_pinch_offset = w3.xmat.reshape(3, 3).T @ (d.site_xpos[env.pinch_id] - w3.xpos)   # his 0.258 m guess -> real pinch
    p.CLOSE_GRIPPER, p.OPEN_GRIPPER = GRIP_CLOSED, GRIP_OPEN     # his 91 mm "close" would barely touch a 90 mm brick
    p.HOME_Q = p.solve_IK(p.HOME_POS, yaw_rad=0.0, q_seed=np.array([-1.5708, -1.22, 1.55, -1.9008, -1.5708, 0.0]))
    return p


def run_path(env, planner, max_time=15.0):
    """Follow Yasser's planned segments. Limited by physics steps, not the sim clock (MuJoCo resets the clock to 0 if
    the physics blows up, which once made this loop run forever)."""
    planner.q_cmd_prev = env.data.qpos[env.joint_angle_slices].copy()
    planner.current_seg = None
    for _ in range(int(max_time / env.model.opt.timestep)):
        if not planner.step(env.data.time):
            return True
        step_sim(env)
        if env.physics_reset:
            return False
    return False


def carry_and_place(env, planner, stacker, brick, keep):
    """To Yasser's home above the pile (from the spin pose after a spin check; otherwise straight up 20 cm first, to
    clear the neighbours, as his planner assumes a straight-down gripper), then his swing to the next pallet slot /
    bin drop spot, release, back; then park for the next photo.
    Returns where the brick ended up (where_is(), or "physics_reset")."""
    m, d = env.model, env.data
    planner.segments = []
    if getattr(env, "at_spin_pose", False):                         # after a spin check: one move from the spin pose
        env.at_spin_pose = False
        planner.add_joint_move(planner.HOME_Q, GRIP_CLOSED, duration=2.0, label="")
    else:                                                           # wrist check rejected it: no spin, still at the pile
        q_now = d.qpos[env.joint_angle_slices].copy()
        pinch, R_now = d.site_xpos[env.pinch_id].copy(), d.site_xmat[env.pinch_id].reshape(3, 3).copy()
        q_up = solve_ik(m, q_now, pinch + [0, 0, 0.20], R_now, site="gripper/pinch")
        planner.add_joint_move(q_up, GRIP_CLOSED, duration=1.0, label="")
        planner.add_joint_move(planner.HOME_Q, GRIP_CLOSED, duration=1.2, label="")
    run_path(env, planner)
    if env.physics_reset:
        return "physics_reset"
    dropped = held_brick(env) is None

    pinch = d.site_xpos[env.pinch_id].copy()
    hang = pinch[2] - d.body(f"brick_body_{brick}").xipos[2]        # how far the brick's centre hangs below the pinch
    slot_pos, slot_yaw, layer, slot_n = stacker.peek_next_slot(is_good=keep)
    target = slot_pos + np.array([0.0, 0.0, hang + DROP_CLEARANCE])
    label = f"GOOD pallet slot {slot_n}" if keep else f"DAMAGED bin drop {slot_n}"
    planner.segments = []
    if not dropped:
        planner.plan_sort_brick_and_return_home(target, slot_yaw, is_good=keep, pile_label=label)
    planner.add_joint_move(np.array(PHOTO_Q), GRIP_OPEN, duration=1.2, label="")
    run_path(env, planner, max_time=25.0)
    if env.physics_reset:
        return "physics_reset"
    d.ctrl[env.gripper_id] = GRIP_OPEN
    step_sim(env, int(0.5 / m.opt.timestep))                        # let the pile and the stack settle
    if not dropped:
        stacker.confirm_slot_settled(keep)
    return where_is(env, brick)


# ================================================================== one pile
ATTEMPT_COLUMNS = ["pile", "attempt", "brick", "truth", "tilt", "fingers_clear", "pose_err_mm", "wrist", "grasp",
                   "grasp_steps", "topple", "push_short_cm", "tilt_after", "push_flipped", "spin", "grasp_length_mm",
                   "grasp_depth_mm", "grasp_swing_deg", "decision", "placed", "correct", "wrong_brick", "sim_s",
                   "knocked_out", "pallet_lost", "wall_s", "second_chance", "last_resort"]


def run_pile(seed, models, n_bricks, log=print, on_row=None):
    """Clear one pile. Returns (rows, summary): one row per attempt, and the pile's totals.
    on_row(row) is called after every attempt (main() saves each row straight away)."""
    seg_model, cls_models, policy = models
    env = build_env(seed, n_bricks)
    if VIEW:
        if scene.VIEWER is not None:
            scene.VIEWER.close()
        from mujoco import viewer as mj_viewer
        scene.VIEWER = mj_viewer.launch_passive(env.model, env.data)
    planner = make_planner(env)
    stacker = BrickStacker(**STACK)
    q_present = G.presentation_q(env.model, env.data)
    rng = np.random.default_rng(seed)
    truth = {b["index"]: b["damaged"] for b in env.bricks}
    env.physics_reset = False
    start_out = [b for b in truth if where_is(env, b) != "pile"]      # the drop left these out of reach
    if start_out:
        remove_bricks(env, start_out)
        log(f"  removed {len(start_out)} brick(s) the drop left out of reach: {start_out}")

    rows, t0 = [], time.time()
    tries = {}               # spot -> failed grasps there
    skip_spots = []          # given-up spots
    pushed = []              # [position, pushes so far, thickness direction] per pushed brick
    on_dest = {}             # brick -> where it was placed (to notice bricks knocked off later)
    second = last = False    # in the second-chance / last-resort round?
    while len(rows) < 3 * n_bricks:
        bricks, scene_pts = find_bricks(env, seg_model, POSE_JOBS)
        target, clear = choose_target(bricks, scene_pts, allowed=pickable_spot, avoid=skip_spots, avoid_radius=SKIP_RADIUS,
                                      untrusted=last)
        if target is None and not second and skip_spots:
            # Second chance (once per pile): bricks given up on earlier may be reachable now that their neighbours are
            # gone. Forget the given-up spots, grasp counts and push records, and try again with the same rules.
            second = True
            skip_spots.clear(); tries.clear(); pushed.clear()
            log("  second chance: retrying the bricks that were given up on")
            target, clear = choose_target(bricks, scene_pts, allowed=pickable_spot, avoid=skip_spots,
                                          avoid_radius=SKIP_RADIUS)
        if target is None and not last:
            # Last resort (once per pile, after the second chance): no trusted brick is left, so also try bricks
            # whose pose is not trusted. Untrusted bricks can block each other forever otherwise; one push on a
            # standing brick usually frees the cluster. Given-up spots stay given up.
            last = True
            log("  last resort: trying bricks whose pose is not trusted")
            target, clear = choose_target(bricks, scene_pts, allowed=pickable_spot, avoid=skip_spots,
                                          avoid_radius=SKIP_RADIUS, untrusted=True)
        if target is None:
            LEFTOVERS.extend(why_left(env, bricks, scene_pts, skip_spots, seed, truth, log))
            break

        true_id = true_brick_near(env, target["pos"])
        # Perception has no memory, so a failed brick is recognised by position: follow its tries to where it is now
        # (failed grasps nudge it a few cm; steep bricks move further).
        track = PUSH_TRACK if tilt_deg(target["rot"]) > PUSH_TILT else TRACK_RADIUS
        old = next((s for s in tries if np.linalg.norm(target["pos"] - np.array(s)) <= track), None)
        spot = tuple(target["pos"])
        if old is not None:
            tries[spot] = tries.pop(old)
        t_sim, t_wall = env.data.time, time.time()
        env.physics_reset = False
        d = env.data
        snapshot = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.act.copy(), d.time)
        before = {b for b in truth if where_is(env, b) == "pile"}
        row = {"pile": seed, "attempt": len(rows) + 1, "brick": true_id,
               "truth": "damaged" if truth[true_id] else "good", "tilt": round(tilt_deg(target["rot"]), 1),
               "fingers_clear": clear,
               "pose_err_mm": round(1000 * np.linalg.norm(target["pos"] - d.body(f"brick_body_{true_id}").xipos), 1),
               "second_chance": second, "last_resort": last and target.get("level", 0) == 0}
        rec = same_pushed_brick(pushed, target)
        pushes = rec[1] if rec else 0

        if row["tilt"] > PUSH_TILT and pushes < MAX_PUSHES:
            # Steep brick: grasping it rarely works and knocks neighbours away, so push it over instead.
            outcome = "topple_first"
            park_arm(env)
            miss = topple(env, target, pushes + 1)
            note_push(pushed, rec, target, pushes + 1)
            tries.pop(spot, None)
            row.update(wrist="", grasp=outcome, grasp_steps="", spin="", decision="", placed="", correct="",
                       topple=pushes + 1, push_flipped=env.push_flipped, push_short_cm=round(100 * miss, 1),
                       tilt_after=true_tilt(env, true_id))
        elif row["tilt"] > PUSH_TILT:
            # Still standing after MAX_PUSHES pushes: give its spot up (the second-chance round may push it again).
            outcome = "skipped_standing"
            tries.pop(spot, None)
            skip_spots.append(np.array(spot))
            row.update(wrist="", grasp=outcome, grasp_steps="", spin="", decision="", placed="", correct="")
        else:
            w = classify_wrist(cls_models, wrist_photo(env, target))
            outcome, steps = grasp(env, policy, target, true_id)
            held = held_brick(env) if outcome == "lifted" else None
            row.update(wrist=round(w["score"], 3), grasp=outcome, grasp_steps=steps)
            if held is None:                                                # failed: count it, maybe give the spot up
                tries[spot] = tries.get(spot, 0) + 1
                park_arm(env)
                row.update(spin="", decision="", placed="", correct="")
                if outcome == "unreachable" or tries[spot] >= (LAST_RESORT_TRIES if row["last_resort"] else MAX_TRIES):
                    skip_spots.append(np.array(spot))
            else:                                                           # lifted: check, carry, place
                tries.pop(spot, None)
                rec = same_pushed_brick(pushed, target)                     # it's gone: forget its push record
                pushed[:] = [r for r in pushed if r is not rec]
                if held != true_id:                                         # picked a different brick than the one chosen
                    row.update(brick=held, truth="damaged" if truth[held] else "good", wrong_brick=True)
                s = None
                if not w["damaged"]:                                        # the wrist check passed: spin check
                    photos, (row["grasp_length_mm"], row["grasp_depth_mm"], row["grasp_swing_deg"]) = \
                        spin_photos(env, held, q_present, rng)
                    s = classify_spin(cls_models, photos)
                decision = decide(w, s)
                placed = carry_and_place(env, planner, stacker, held, keep=(decision == "keep"))
                want = "good" if decision == "keep" else "damaged"
                row.update(spin="skip" if s is None else round(s["score"], 3), decision=decision,
                           placed=placed if placed == want else f"{placed} (wanted {want})",
                           correct=(decision == "reject") == (row["truth"] == "damaged"))
        if env.physics_reset:
            # The simulation blew up and MuJoCo reset the whole scene: undo the attempt (state from just before it)
            # and give this spot up, so the rest of the pile can still be cleared. Counted in the summary.
            d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:], d.time = snapshot
            mujoco.mj_forward(env.model, d)
            skip_spots.append(np.array(spot))
            row.update(grasp="physics_reset", spin="", decision="", placed="attempt undone", correct="", topple="",
                       push_short_cm="", tilt_after="")
            log("  physics became unstable; attempt undone and this brick skipped")

        # Referee bookkeeping for this attempt
        row["sim_s"] = round(env.data.time - t_sim, 1)
        row["knocked_out"] = sum(1 for b in before if b != row["brick"] and where_is(env, b) in ("floor", "near_base"))
        if row.get("placed") in ("good", "damaged"):
            on_dest[row["brick"]] = row["placed"]
        lost = [b for b, dest in on_dest.items() if where_is(env, b) != dest]
        for b in lost:
            del on_dest[b]
        row["pallet_lost"] = len(lost)
        if lost:
            log(f"  !! {len(lost)} brick(s) knocked off the pallet / out of the bin during this attempt: {lost}")
        row["wall_s"] = round(time.time() - t_wall, 1)
        rows.append(row)
        if on_row is not None:
            on_row(row)
        push_txt = f"  | push {row['topple']}: tilt now {row['tilt_after']}" if row.get("topple") else ""
        log(f"{row['attempt']:>3}  brick {row['brick']:>2} {row['truth']:7}  tilt {row['tilt']:4.1f}  "
            f"wrist {str(row['wrist']):>5}  spin {str(row['spin']):>5}  grasp {outcome:11} {str(row['decision']):6} "
            f"-> {row['placed'] or '-'}{'' if row['correct'] in ('', True) else '  <- wrong sort'}{push_txt}")

    # Pile totals. Bricks are counted once each, by their LAST decision and placement, and only if they are still
    # there at the end (a brick that fell back on the pile during a carry and was picked again has two rows).
    left = [b for b in truth if where_is(env, b) == "pile"]
    final = {}
    for r in rows:
        if r["decision"]:
            final[r["brick"]] = r
    done = [r for b, r in final.items() if r["placed"] in ("good", "damaged") and where_is(env, b) == r["placed"]]
    summary = {
        "pile": seed, "bricks": n_bricks - len(start_out), "attempts": len(rows),
        "sorted": len(done),
        "on_correct_pallet": sum(1 for r in done if r["correct"]),
        "damaged_sorted": sum(1 for r in done if r["truth"] == "damaged"),
        "damaged_caught": sum(1 for r in done if r["truth"] == "damaged" and r["decision"] == "reject"),
        "good_sorted": sum(1 for r in done if r["truth"] == "good"),
        "good_rejected": sum(1 for r in done if r["truth"] == "good" and r["decision"] == "reject"),
        "placed_off_target": sum(1 for r in rows if "wanted" in str(r["placed"])),
        "grasp_fails": sum(1 for r in rows if not r["decision"]
                           and r["grasp"] not in ("physics_reset", "topple_first", "skipped_standing")),
        "skipped_standing": sum(1 for r in rows if r["grasp"] == "skipped_standing"),
        "topples_first": sum(1 for r in rows if r["grasp"] == "topple_first"),
        "physics_resets": sum(1 for r in rows if r["grasp"] == "physics_reset"),
        "topples": sum(1 for r in rows if r.get("topple")),
        "topples_tipped": sum(1 for r in rows if r.get("topple") and r.get("tilt_after", 90) <= PUSH_TILT),
        "wrong_brick_picked": sum(1 for r in rows if r.get("wrong_brick")),
        "left_in_pile": len(left),
        "out_of_reach_at_start": len(start_out),
        "knocked_out": sum(r["knocked_out"] for r in rows),
        "knocked_off_pallet": sum(r["pallet_lost"] for r in rows),
        "pushes_flipped": sum(1 for r in rows if r.get("push_flipped")),
        "flipped_bricks_sorted": len({r["brick"] for r in rows if r.get("push_flipped")} & {r["brick"] for r in done}),
        "skipped_spots": len(skip_spots),
        "sorted_in_second_chance": sum(1 for r in done if r.get("second_chance")),
        "sorted_in_last_resort": sum(1 for r in done if r.get("last_resort")),
        "sim_s_per_sorted_brick": round(sum(r["sim_s"] for r in rows) / max(1, len(done)), 1),
        "wall_min": round((time.time() - t0) / 60, 1),
    }
    env.renderer.close(); env.overview_cam.close()
    return rows, summary


# ================================================================== main
def main():
    global POSE_JOBS
    out = os.path.join(ROOT, "integration", OUT_FOLDER)
    if POSE_JOBS != 1:
        try:
            import joblib  # noqa: F401
        except ImportError:
            print("joblib not installed (pip install joblib): pose estimation runs on one core")
            POSE_JOBS = 1
    CONFIG.pile_center[0] = PILE_CENTER                 # in place: everyone's code holds this same list

    need = [WRIST_MODEL, SPIN_MODEL, SEG_MODEL]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        sys.exit("missing: " + ", ".join(missing) + "\nget them from the team Drive (see perception/ and classification/ READMEs)")
    torch.backends.nnpack.set_flags(False)
    seg_model = load_brick_model(SEG_MODEL)
    models = (seg_model, load_classifiers(WRIST_MODEL, SPIN_MODEL), PPO.load(POLICY, device="cpu"))

    os.makedirs(out, exist_ok=True)
    summaries = []
    # Results are saved as the run goes (one row per attempt, one per finished pile), so nothing is lost if it stops.
    with open(os.path.join(out, "attempts.csv"), "w", newline="") as fa:
        wa = csv.DictWriter(fa, ATTEMPT_COLUMNS, restval="", extrasaction="ignore"); wa.writeheader(); fa.flush()

        def save_row(row):
            wa.writerow(row); fa.flush()
        for p in range(PILES):
            seed = FIRST_SEED + p
            print(f"\n=== pile {seed} ({BRICKS} bricks) ===")
            rows, summary = run_pile(seed, models, BRICKS, on_row=save_row)
            summaries.append(summary)
            print(json.dumps(summary, indent=1))
            if LEFTOVERS:
                cols = ["pile", "brick", "base_cm", "centre_cm", "tilt", "why", "level", "pose_err_mm", "est_base_cm"]
                with open(os.path.join(out, "leftovers.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, cols, restval=""); w.writeheader(); w.writerows(LEFTOVERS)
            with open(os.path.join(out, "piles.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, list(summaries[0])); w.writeheader(); w.writerows(summaries)

    tot = {k: sum(s[k] for s in summaries) for k in summaries[0] if isinstance(summaries[0][k], int) and k != "pile"}
    print(f"\n=== {PILES} pile(s), {tot['bricks']} bricks (after removing {tot['out_of_reach_at_start']} "
          f"the drop left out of reach) ===")
    print(f"sorted                   {tot['sorted']}/{tot['bricks']}  (left in pile {tot['left_in_pile']}; knocked out "
          f"by the robot {tot['knocked_out']})")
    print(f"in the right place       {tot['on_correct_pallet']}/{tot['sorted']}")
    print(f"damaged caught           {tot['damaged_caught']}/{tot['damaged_sorted']}")
    print(f"good rejected            {tot['good_rejected']}/{tot['good_sorted']}")
    print(f"failed grasp attempts    {tot['grasp_fails']} (wrong brick picked: {tot['wrong_brick_picked']})")
    print(f"placed off target        {tot['placed_off_target']}; knocked off the pallet / out of the bin later: "
          f"{tot['knocked_off_pallet']}")
    print(f"physics resets           {tot['physics_resets']} (attempt undone, brick skipped)")
    print(f"pushes                   {tot['topples']} (brick ended at <= {PUSH_TILT} deg: {tot['topples_tipped']}; "
          f"standing bricks given up after {MAX_PUSHES} pushes: {tot['skipped_standing']}; direction flipped to keep "
          f"the brick in reach: {tot['pushes_flipped']}, those bricks later sorted: {tot['flipped_bricks_sorted']})")
    print(f"extra rounds             second chance sorted {tot['sorted_in_second_chance']}; last resort sorted "
          f"{tot['sorted_in_last_resort']} bricks whose pose was not trusted")
    print(f"results: {out}/attempts.csv, piles.csv" + (", leftovers.csv" if LEFTOVERS else ""))


if __name__ == "__main__":
    main()
