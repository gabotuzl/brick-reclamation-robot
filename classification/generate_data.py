"""All data for the brick damage classifiers (tasks 2.4/2.5), in one file.

Two inspection stages, as on the robot:
  1. WRIST: photo from the wrist camera at the pre-grasp pose, just before picking the brick
  2. SPIN:  the brick is held in front of the overview camera, gripper 70 degrees off the camera's line of sight,
            12 photos as the wrist turns 30 degrees between them

Output: two folders, one per camera
  classification_data_v3/wrist/{images,labels}/   e.g. train12_brick3.png, val4_brick1.png, test7_brick2.png
  classification_data_v3/spin/{images,labels}/    e.g. train12_brick0_view4.png, test7_brick2_view0.png
  (+ wrist.zip and spin.zip for upload)

Three kinds of pile (scene: pile dropped with the arm parked, bricks grasped out of it, as on the robot):
  train piles (1,000): train/val bricks. 5 bricks per pile get a wrist photo; the first of them is also spun.
                       -> 5,000 wrist photos, 1,000 spun bricks (12,000 spin photos)
  val piles     (80):  val bricks only, all 5 bricks wrist + spin -> 400 bricks to set the decision thresholds on
                       -> 400 wrist photos, 4,800 spin photos
  test piles   (200):  test bricks only. All 5 bricks get a wrist photo AND are spun, so the same physical brick is
                       in both folders (same name) -> the whole two-stage system can be tested per brick.
                       -> 1,000 wrist photos, 12,000 spin photos
Which bricks are train / val / test: split.json (by library brick), next to this file.

Version 2 (Nov 27, after the first full-robot run): the brick sits in the gripper the way Gabriel's grasping policy
actually leaves it. Measured on 80 of his grasps: the brick's centre is 7-32 mm further from the palm than the pinch
point (median 17 mm), turned up to ~5 deg. Version 1 held it centred (+-5 mm), and the spin model trained on that
rejected 14 of 15 good bricks in the full-robot run. Now: depth 5-35 mm, tilt +-5 deg about the jaw axis, length
offset unchanged (+-30 mm; real grasps: -11 to +23 mm). Everything else (piles, bricks, seeds, camera) is identical.
Version 3 (Nov 28, after the 3-pile run): in the full robot, about 1 grasp in 10 lets the brick swing 15-25 deg
about the jaw axis (it tips like a seesaw between the pads), and those good bricks were the ones the v2 spin model
rejected (controlled test: swing 10 deg fine, 15 deg -> 12 of 18 good bricks rejected; depth up to 42 mm and length
offsets up to 55 mm were fine). Now half the grasps swing 0-5 deg (like most real grasps) and half 5-25 deg.
Output goes to classification_data_v3/ so the earlier data is kept.

Fixes compared with the first data (data_collection/wrist_classification.py, spin_classification.py):
  - a new random set of library bricks every pile (the wrist script reused the same 46 bricks for all 1,000 piles)
  - bricks chosen at random among the 15 most visible flat ones (the 5 most visible almost never include the
    shorter broken-end bricks)
  - 70 degree presentation tilt instead of 45: damage visible to wrist + spin rises from 91.6% to 96.9% of damaged
    bricks
  - realistic scene for spin: pile dropped with the arm parked and the brick grasped out of it with the face that was
    on top against the palm (a spin model trained on Gabriel's spin background rejected ~43% of good bricks here)
  - train/test split by library brick: test bricks only ever appear in test piles

Usage (needs: pip install mujoco pillow). Easiest: open this file in IDLE and press F5. Or from a terminal:
  python generate_data.py                      # train, val and test piles, 10 jobs in parallel, then zips
  python generate_data.py --jobs 6             # fewer parallel jobs
  python generate_data.py --piles 2 --no-zip   # quick test: 2 piles of each kind
Safe to stop and rerun: finished piles are skipped. Seeded: the same pile number gives the same pile.
This folder must sit inside the repo folder (next to sim/, config.py); its name doesn't matter.
Labels: same keys as Gabriel's (sim/camera.py brick_labels_wrist_classifier): mask, name, mesh, damaged,
defect_pixels, defect_visible (= defect_pixels >= 20).
Gabriel's files are imported, never changed. On Linux without a screen set MUJOCO_GL=osmesa.
"""
import argparse, glob, json, os, subprocess, sys, time, zipfile

# Works however it is started (F5 in IDLE, "python path/to/generate_data.py") and whatever this folder is called:
# Gabriel's code (sim/, config.py, data_collection/) is in the repo folder one level up, and config.py's paths
# (assets/...) are relative to the repo folder.
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # repo root
THIS = os.path.abspath(__file__)
sys.path.insert(0, HERE)
os.chdir(HERE)

import mujoco
import numpy as np
from PIL import Image

from sim.objects import BRICK_DIR, add_camera, add_gripper, build_pile
from sim.robot_movement import teleport_to_brick, ARM_JOINTS
from sim.camera import brick_labels_wrist_classifier
from config import CONFIG
import data_collection.spin_classification as S    # presentation_pose, place_brick, grasp offsets
import data_collection.wrist_classification as W   # overview_pixels, PHOTO_SHIFT, PREGRASP_DISTANCE, MAX_FACE_TILT

VERSION = "v3"
OUT = os.path.abspath(os.path.join(HERE, "..", f"classification_data_{VERSION}"))
SPLIT = os.path.join(os.path.dirname(THIS), "split.json")                     # next to this file
LIBRARY = json.loads((BRICK_DIR / "index.json").read_text())
GOOD = [b["name"] for b in LIBRARY if not b["damaged"]]
DAMAGED = [b["name"] for b in LIBRARY if b["damaged"]]
SPIN_TILT, N_VIEWS, SPIN_STEP = 70, 12, 30
PER_PILE, CANDIDATES = 5, 15
GRASP_DEPTH = (0.005, 0.035)   # m: brick centre this much further from the palm than the pinch point (real grasps 7-32 mm)
GRASP_TILT = (5.0, 25.0)       # deg: swing about the jaw axis: half the grasps within +-5 (most real grasps), half
                               # 5-25 either way (about 1 real grasp in 10 swings 15-25 deg)

# kind: (number of piles, piles per job, seed, bricks from these splits, how many of the 5 bricks are spun)
PILES = {
    "train": (1000, 50, 1, {"train", "val"}, 1),
    "val": (80, 20, 2, {"val"}, PER_PILE),
    "test": (200, 20, 3, {"test"}, PER_PILE),
}


# ------------------------------------------------------------------ scene
def add_bricks_from(spec, n_bricks, p_damaged=0.5, names=None):
    """Same as sim.objects.add_bricks, but the bricks can be limited to `names` (library brick names)."""
    good = [n for n in GOOD if names is None or n in names]
    damaged = [n for n in DAMAGED if names is None or n in names]
    loaded = set()
    for i in range(n_bricks):
        is_damaged = np.random.random() < p_damaged
        name = np.random.choice(damaged if is_damaged else good)
        if name not in loaded:
            folder = BRICK_DIR / name
            spec.add_mesh(name=f"{name}_full", file=str(folder / "full.obj"),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT)
            spec.add_mesh(name=f"{name}_body", file=str(folder / "body.obj"),
                          inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            if (folder / "defect.obj").exists():
                spec.add_mesh(name=f"{name}_defect", file=str(folder / "defect.obj"),
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
            loaded.add(name)
        body = spec.worldbody.add_body(name=f"brick_body_{i}", pos=[-4, -0.4 + 0.4 * i, 0.3])
        body.add_freejoint(name=f"brick_joint_{i}")
        body.add_geom(name=f"brick_geom_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_full",
                      density=2092.95, condim=4, friction=[1.2, 0.02, 0.0001], group=3, rgba=[1, 1, 1, 0])
        color = np.clip(np.array([188, 74, 60]) / 255 * np.random.uniform(0.8, 1.2, 3), 0, 1)
        body.add_geom(name=f"brick_vis_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_body",
                      contype=0, conaffinity=0, density=0, group=2, rgba=[*color, 1])
        if is_damaged:
            body.add_geom(name=f"brick_defect_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_defect",
                          contype=0, conaffinity=0, density=0, group=2, rgba=[*color, 1])


def make_scene(n_bricks, p_damaged=0.5, names=None):
    """Freshly compiled scene: new random bricks, overview + wrist cameras and the gripper (as Gabriel's scripts)."""
    spec = mujoco.MjSpec.from_file(CONFIG.scene_path)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    add_bricks_from(spec, n_bricks, p_damaged, names)
    add_camera(spec, "overview", pos=[0.5, -1.0, 1.5], target=[0.5, 0.0, 0.0])
    add_camera(spec, "wrist_cam", pos=[0, 0.17, 0.085], target=[0, 0.36, 0], parent="wrist_3_link")
    add_gripper(spec, CONFIG.gripper_path)
    model = spec.compile()
    data = mujoco.MjData(model)
    model.vis.map.znear = 0.02 / model.stat.extent
    return model, data, mujoco.Renderer(model, height=480, width=640)


def arm_indices(model):
    qadr = [model.joint(j).qposadr[0] for j in ARM_JOINTS]
    fingers = [model.joint(f"gripper/{s}_finger_joint").qposadr[0] for s in ("right", "left")]
    return qadr, fingers


def build_pile_parked(model, data, n_bricks=50):
    """Pile dropped with the arm parked out of the way (as on the robot and in wrist_classification.py)."""
    data.ctrl[:6] = [0, -1.3, 0, 0, 0, 0]
    data.ctrl[model.actuator("gripper/fingers_actuator").id] = 0.105
    build_pile(model, data, n_bricks)


def choose_bricks(model, data, renderer, rng, n_bricks=50):
    """PER_PILE bricks at random among the CANDIDATES most-visible roughly flat bricks (what the robot could pick)."""
    pixels = W.overview_pixels(model, data, renderer, n_bricks)
    flat = [b for b in range(n_bricks)
            if abs(data.body(f"brick_body_{b}").xmat[8]) >= np.cos(np.radians(W.MAX_FACE_TILT)) and pixels[b] > 0]
    cands = sorted(flat, key=lambda b: -pixels[b])[:CANDIDATES]
    return [int(b) for b in rng.choice(cands, size=min(PER_PILE, len(cands)), replace=False)]


def presentation_q(model, data, tilt=SPIN_TILT):
    """Arm joint angles holding the brick in front of the overview camera at `tilt` degrees (Gabriel's
    presentation_pose, other tilt)."""
    old, S.PRESENT_TILT = S.PRESENT_TILT, tilt
    try:
        mujoco.mj_forward(model, data)
        q, _ = S.presentation_pose(model, data)
    finally:
        S.PRESENT_TILT = old
    return q


# ------------------------------------------------------------------ the two inspection stages
def wrist_photo(model, data, renderer, brick, settled):
    """Stage 1: arm at the pre-grasp pose over `brick`, exactly as wrist_classification.py. Returns the RGB image."""
    data.qpos[:] = settled
    mujoco.mj_forward(model, data)
    body = data.body(f"brick_body_{brick}")
    away = np.sign(body.xmat[8]) * body.xmat.reshape(3, 3)[:, 0]
    teleport_to_brick(model, data, body.xpos + W.PHOTO_SHIFT * away, body.xmat.copy(), distance=W.PREGRASP_DISTANCE)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="wrist_cam")
    return renderer.render()


def mesh_verts(model, geom_name):
    g = model.geom(geom_name)
    m = model.mesh(int(g.dataid[0]))
    v = model.mesh_vert[m.vertadr[0]: m.vertadr[0] + m.vertnum[0]]
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, model.geom_quat[g.id])
    return model.geom_pos[g.id] + v @ r.reshape(3, 3).T


def grasp_from_pile(model, data, brick, rng):
    """How the brick sits in the gripper after the grasping policy picks it: jaws across its width, the face that was
    on top in the pile towards the palm, centre 5-35 mm further from the palm than the pinch point, swung about the
    jaw axis (see GRASP_TILT), random offset along its length (see GRASP_DEPTH)."""
    full = mesh_verts(model, f"brick_geom_{brick}")
    lo, hi = full.min(0), full.max(0)
    up = 1.0 if data.body(f"brick_body_{brick}").xmat[8] >= 0 else -1.0
    y, z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -up])
    rot = np.column_stack([np.cross(y, z), y, z])
    small, large = GRASP_TILT                                            # swing about the jaw axis (gripper x)
    swing = rng.uniform(-small, small) if rng.random() < 0.5 else rng.choice([-1, 1]) * rng.uniform(small, large)
    a = np.radians(swing)
    rot = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ rot
    pinch = model.site_pos[model.site("gripper/pinch").id]
    # rot's z column is -up in the gripper's frame (the gripper's z points from the palm towards the brick), so
    # "further from the palm" is -up along the brick's own z
    offset = [rng.uniform(-S.MAX_LENGTH_OFFSET, S.MAX_LENGTH_OFFSET), 0.0, -up * rng.uniform(*GRASP_DEPTH)]
    pos = pinch + rot @ offset - rot @ ((lo + hi) / 2)
    finger = np.clip(((hi - lo)[1] - 0.055) / 2, 0.0, 0.025)
    return pos, rot, finger


def spin_photos(model, data, renderer, brick, grasp, q_present, base_qpos, rng, label_stem):
    """Stage 2: hold `brick` in front of the overview camera and turn the wrist N_VIEWS times.
    Writes the labels for every view and yields (view, rgb)."""
    pos, rot, finger = grasp
    qadr, fingers = arm_indices(model)
    start = rng.uniform(0, SPIN_STEP)
    for v in range(N_VIEWS):
        data.qpos[:] = base_qpos
        data.qpos[qadr] = q_present
        data.qpos[qadr[5]] += np.radians(start + v * SPIN_STEP)
        data.qpos[fingers] = finger
        mujoco.mj_kinematics(model, data)
        S.place_brick(model, data, brick, pos, rot)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="overview")
        rgb = renderer.render()
        brick_labels_wrist_classifier(model, data, renderer, brick, f"{label_stem}_view{v}", camera="overview")
        yield v, rgb


def episode_seed(seed, episode):
    s = seed * 1_000_003 + episode
    np.random.seed(s % (2**32))            # sim.objects uses np.random
    return np.random.default_rng(s)


# ------------------------------------------------------------------ one pile
def pile(kind, ep):
    """One pile of `kind` ("train" or "test"): wrist photos of 5 bricks, spin photos of the first n_spin of them."""
    _, _, seed, splits, n_spin = PILES[kind]
    rng = episode_seed(seed, ep)
    names = {n for n, s in json.load(open(SPLIT)).items() if s in splits}
    model, data, renderer = make_scene(50, p_damaged=0.5, names=names)
    q_present = presentation_q(model, data)
    build_pile_parked(model, data)
    settled = data.qpos.copy()
    for i, b in enumerate(choose_bricks(model, data, renderer, rng)):
        stem = f"{kind}{ep}_brick{i}"
        Image.fromarray(wrist_photo(model, data, renderer, b, settled)).save(f"{OUT}/wrist/images/{stem}.png")
        brick_labels_wrist_classifier(model, data, renderer, b, f"{OUT}/wrist/labels/{stem}")
        if i < n_spin:
            data.qpos[:] = settled
            mujoco.mj_forward(model, data)
            grasp = grasp_from_pile(model, data, b, rng)
            for v, img in spin_photos(model, data, renderer, b, grasp, q_present, settled, rng,
                                      f"{OUT}/spin/labels/{stem}"):
                Image.fromarray(img).save(f"{OUT}/spin/images/{stem}_view{v}.png")
    renderer.close()


def done_marker(kind, ep):
    return f"{OUT}/logs/done/{kind}{ep}"


def worker(kind, start, n):
    """Generate piles start .. start+n-1 of one kind (run by the parallel runner below)."""
    for cam in ("wrist", "spin"):
        for sub in ("images", "labels"):
            os.makedirs(f"{OUT}/{cam}/{sub}", exist_ok=True)
    os.makedirs(f"{OUT}/logs/done", exist_ok=True)
    t0 = time.time()
    for ep in range(start, start + n):
        if os.path.exists(done_marker(kind, ep)):
            continue
        pile(kind, ep)
        open(done_marker(kind, ep), "w").close()          # written last: the pile is complete
        print(f"{kind} pile {ep} done ({time.time() - t0:.0f} s)", flush=True)
    print(f"{kind} piles {start}-{start + n - 1} finished", flush=True)


# ------------------------------------------------------------------ parallel runner
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # Windows: don't open a console window per job


def python_exe():
    """The Python running this file; under IDLE on Windows that is pythonw.exe, use python.exe next to it."""
    exe = sys.executable
    alt = os.path.join(os.path.dirname(exe), "python.exe")
    return alt if os.path.basename(exe).lower() == "pythonw.exe" and os.path.exists(alt) else exe


def progress(n_piles):
    done = {k: len(glob.glob(f"{OUT}/logs/done/{k}*")) for k in PILES}
    parts = [f"{k} piles {done[k]}/{n_piles[k]}" for k in PILES]
    parts += [f"{cam} images {len(glob.glob(f'{OUT}/{cam}/images/*.png'))}" for cam in ("wrist", "spin")]
    return " | ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=10, help="parallel jobs")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--piles", type=int, default=None, help="only the first N piles of each kind (quick test)")
    ap.add_argument("--worker", nargs=3, metavar=("KIND", "START", "N"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        kind, start, n = a.worker
        return worker(kind, int(start), int(n))

    os.makedirs(f"{OUT}/logs", exist_ok=True)
    print("Quick self-test (makes test pile 0)...", flush=True)
    t = time.time()
    r = subprocess.run([python_exe(), THIS, "--worker", "test", "0", "1"], cwd=HERE, capture_output=True, text=True,
                       creationflags=NO_WINDOW)
    if r.returncode != 0:
        print("Self-test FAILED. Copy everything below and send it to Claude:\n", r.stdout[-3000:], r.stderr[-3000:])
        sys.exit(1)
    print(f"Self-test OK ({time.time() - t:.0f} s). Starting {a.jobs} parallel jobs.", flush=True)

    n_piles = {k: min(v[0], a.piles) if a.piles else v[0] for k, v in PILES.items()}
    todo = [(f"{k}_{s}", ["--worker", k, str(s), str(min(PILES[k][1], n_piles[k] - s))])
            for k in ("test", "val", "train") for s in range(0, n_piles[k], PILES[k][1])]
    running, t0 = [], time.time()
    while todo or running:
        while todo and len(running) < a.jobs:
            name, args = todo.pop(0)
            log = open(f"{OUT}/logs/{name}.txt", "a")
            running.append((name, subprocess.Popen([python_exe(), THIS, *args], cwd=HERE, stdout=log,
                                                   stderr=subprocess.STDOUT, creationflags=NO_WINDOW), log))
        time.sleep(30)
        still = []
        for name, p, log in running:
            if p.poll() is None:
                still.append((name, p, log))
            else:
                log.close()
                if p.returncode != 0:
                    print(f"  job {name} FAILED (see classification_data_{VERSION}/logs/{name}.txt)", flush=True)
        running = still
        print(f"[{(time.time() - t0) / 60:5.1f} min] {progress(n_piles)}", flush=True)

    if not a.no_zip:
        print("Zipping for upload...", flush=True)
        for cam in ("wrist", "spin"):
            with zipfile.ZipFile(f"{OUT}/{cam}.zip", "w", zipfile.ZIP_STORED) as z:   # PNGs are already compressed
                for f in glob.glob(f"{OUT}/{cam}/**/*.*", recursive=True):
                    z.write(f, os.path.relpath(f, OUT))
            print(f"  {cam}.zip: {os.path.getsize(f'{OUT}/{cam}.zip') / 1e6:.0f} MB", flush=True)
    print(f"All done in {(time.time() - t0) / 60:.0f} min. Upload wrist.zip and spin.zip from {OUT} "
          f"to Drive 'MIE1075 Project/classification/{VERSION}/' (a new folder; keeps the earlier zips).")


if __name__ == "__main__":
    main()
