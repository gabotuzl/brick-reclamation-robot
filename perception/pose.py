"""
Brick perception (tasks 2.2 + 2.3): photo + depth image -> each brick's 3D pose and whether to trust it.

Usage (on the robot / in the simulator):
    from perception import load_brick_model, perceive, choose_pick
    model = load_brick_model("model_epoch6.pt")
    bricks = perceive(model, rgb, depth)                 # rgb: HxWx3 uint8, depth: HxW metres
    target = choose_pick(bricks, up=R_cam.T @ [0, 0, 1])  # brick to pick next, or None; with cam_to_world
                                                         # (world-frame poses) use the default up = [0, 0, 1]

Testing 2.3 alone (answer-sheet masks instead of the model; needs no PyTorch):
    from perception import estimate_poses
    poses = estimate_poses(depth, lab["inst_map"])

Each brick is a dict:
    "id"         index in inst_map (pixels == id belong to this brick)
    "pos"        (3,) centre of the piece that is actually there, metres
                 (for a broken-end brick: the centre of the remaining piece, not of the original block)
    "rot"        (3, 3) rotation; columns = brick's long side, width, thickness directions
    "length"     measured length in metres (0.190 unless the brick was judged broken)
    "pixels"     number of mask pixels with a depth reading
    "confident"  True = pose can be trusted for picking. False = detected, but "not yet":
                 partly hidden or too small; re-photograph after the next pick.
    "level"      2 = confident; 1 = passes every check except the 800-pixel minimum (>= 400 px): use only
                 when no brick is confident (choose_pick does this); 0 = not yet.
    perceive() also adds "mask" (HxW bool), "box" [x1, y1, x2, y2] and "score" (detector confidence).

Frames: pos/rot are in the MuJoCo camera frame (x right, y up, camera looks along -z), the same frame
as the dataset's pos/rot labels. Pass cam_to_world (4x4) to get them in the world frame instead.

Pipeline (settings validated on 70 unused test photos: 98.6% of confident poses within 10 mm / 5°,
99.5% within 20 mm / 10°):
    1. 2.2 model: detect_bricks(mask_thresh=0.7)
    2. mask pixels + depth -> 3D points
    3. drop stray points (> 8 mm from the fitted box, up to 2 rounds)
    4. fixed-size box fit + broken-end handling + coverage/end-check confidence
    5. confident only if step 4 says so AND the mask has >= 800 x (measured length / 190 mm) pixels

The geometry below is copied from the 2.3 notebook (Cells 1, 3, 4, 6, 14, 24), with the v2 changes below.

v2 (Nov 5, from the final end-to-end check in the simulator; end_check="v1" reproduces v1 exactly):
    - depth pixels with no reading (NaN, inf, <= 0) are ignored instead of crashing the fit
    - refuses depth / instance maps of another size than the 640x480 camera the intrinsics are for
    - end check: the brick's own end face seen through the empty space past an end counts as evidence that
      the end is real (v1 needed other pixels there, so ends facing the camera could never be confirmed:
      isolated broken bricks were never confident and the robot left them behind); retry 30 mm out when a
      rough broken end hides the 15 mm samples
    v2.1 (Nov 5, after the Colab final check): shortest broken piece back to 105 mm (95 mm caused a wrong pick)
    - "level" + choose_pick(): when no brick is confident, a brick that passes every check except the
      800-pixel minimum (>= 400 px) may be picked (fully visible bricks lying on their side show fewer
      pixels from the robot's overview camera than the 800 rule needs)
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------- camera (Cell 1)
# Simulator overview camera: 640x480, 60° vertical field of view. A real camera needs its own values.
H, W = 480, 640
F = (H / 2) / np.tan(np.deg2rad(60 / 2))   # focal length in pixels (415.7)
CX, CY = W / 2, H / 2                       # image centre

# ---------------------------------------------------------------- final settings
MASK_THRESH = 0.7          # 2.2: pixel counts as brick if the model is > 70% sure (trims soft edges)
DROP_MM = 8                # step 3: drop points farther than this from the fitted box
MIN_PIXELS_FULL = 800      # step 5: pixels needed for a full 190 mm brick (scaled down for broken ones)
MIN_PIXELS_RELAXED = 400   # "level 1": only used when no brick passes the 800 rule (see choose_pick)

BRICK = np.array([0.190, 0.090, 0.050])    # brick size in metres
HALF = BRICK / 2


# ---------------------------------------------------------------- projection (Cells 3, 4)
def project(p):
    """3D camera-frame points (..., 3) -> pixel column u, row v."""
    z = -p[..., 2]
    return CX + F * p[..., 0] / z, CY - F * p[..., 1] / z


def depth_to_points(depth):
    """(H, W) depth in metres -> (H, W, 3) points in the camera frame."""
    v, u = np.indices(depth.shape)
    z = depth
    x = (u + 0.5 - CX) * z / F
    y = -(v + 0.5 - CY) * z / F
    return np.stack([x, y, -z], axis=-1)


def to_brick_frame(points, p, R):
    """Camera-frame points -> brick's own frame (x = long side)."""
    return (points - p) @ R


# ---------------------------------------------------------------- box fit (Cell 6)
def box_distance(q):
    """Distance from points q (in the brick's own frame) to the box surface."""
    d = np.abs(q) - HALF
    outside = np.linalg.norm(np.maximum(d, 0), axis=1)
    inside = np.minimum(d.max(axis=1), 0)
    return outside + inside


def fit_brick_pose(points, max_points=600):
    """3D points of one brick -> estimated rotation R (3x3) and centre t (3,)."""
    if len(points) > max_points:
        points = points[np.random.default_rng(0).choice(len(points), max_points, replace=False)]
    c = points.mean(axis=0)
    t0 = c + 0.025 * c / np.linalg.norm(c)               # centre: half a thickness behind the surface
    _, _, Vt = np.linalg.svd(points - c, full_matrices=False)   # orientation guess: PCA

    best = None
    for perm in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        R0 = Vt[list(perm)].T.copy()
        if np.linalg.det(R0) < 0:
            R0[:, 2] *= -1

        def residuals(x):
            R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
            return box_distance((points - x[3:]) @ R)

        sol = least_squares(residuals, np.r_[0, 0, 0, t0], loss="soft_l1", f_scale=0.003)
        if best is None or sol.cost < best[0]:
            best = (sol.cost, Rotation.from_rotvec(sol.x[:3]).as_matrix() @ R0, sol.x[3:])
    return best[1], best[2]


# ---------------------------------------------------------------- broken ends + confidence (Cell 14)
MIN_BROKEN_LEN = 0.105       # shortest visible length accepted as a broken piece (case 2). v2 tried 95 mm; the
                             # final check (real model) showed it let a partly covered full brick through as a
                             # "broken" 102 mm piece (wrong pick), for little gain, so v2.1 is back to 105 mm
END_CHECK_OWN_PIXELS = True   # v2: the brick's own pixels seen BEHIND a sample point count as evidence too


def _end_samples(R, t, x_end, depth, inst, i, gap, margin, own_pixels):
    """(usable, blocked) sample counts just past the end at x_end."""
    H_, W_ = depth.shape
    s = np.sign(R[:, 2] @ -t)
    ys, zs = np.meshgrid(np.linspace(-0.035, 0.035, 5), s * np.array([0.010, 0.020]))
    local = np.c_[np.full(ys.size, x_end + np.sign(x_end) * gap), ys.ravel(), zs.ravel()]
    p = t + local @ R.T
    u, v = project(p)
    u, v = np.floor(u).astype(int), np.floor(v).astype(int)
    inside = (u >= 0) & (u < W_) & (v >= 0) & (v < H_)
    u, v, p = u[inside], v[inside], p[inside]
    d = depth[v, u]
    ok = np.isfinite(d) & (d > 0)                             # pixels with no depth reading are unusable
    mine = inst[v, u] == i
    in_front = d < -p[:, 2] - margin                          # something between the camera and the sample point
    blocked = ok & ~mine & in_front
    if own_pixels:
        # The sample point is 15 mm past the end, inside where the brick would be if it continued. If the
        # pixel there shows the brick's OWN surface behind the point (typically its end face, seen through the
        # empty space past the end), that space is empty: evidence for a real end. Own surface in front of the
        # point says nothing (the brick hides the point), so it is not used.
        usable = ok & ~(mine & in_front)
    else:
        usable = ok & ~mine                                   # v1 behaviour
    return int(usable.sum()), int(blocked.sum())


def end_is_real(R, t, x_end, depth, inst, i, gap=0.015, margin=0.010, own_pixels=None):
    """Is the brick's visible end at x_end (along its length, own frame) a real end?
    Something closer to the camera just past it -> the brick may continue underneath -> not real.
    v2: if too few samples are usable at 15 mm (rough broken ends can hide them), try again at 30 mm."""
    own = END_CHECK_OWN_PIXELS if own_pixels is None else own_pixels
    n, nb = _end_samples(R, t, x_end, depth, inst, i, gap, margin, own)
    if own and n < 3:
        n, nb = _end_samples(R, t, x_end, depth, inst, i, 2 * gap, margin, own)
    return bool(n >= 3 and nb <= 0.2 * n)


def estimate_pose_with_ends(points, depth, inst, i, end_check="v2"):
    """Fixed-size fit, then measure the real length if both ends are visible.
    Returns R, t, L (m), confident (bool). end_check="v1" reproduces the Nov 4 validated version exactly."""
    own_pixels = end_check == "v2"
    min_broken = MIN_BROKEN_LEN if end_check == "v2" else 0.105
    R, t = fit_brick_pose(points)
    q = to_brick_frame(points, t, R)
    lo, hi = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0)
    x_min, x_max = lo[0], hi[0]
    width_cov = (hi[1] - lo[1]) / BRICK[1]
    L = x_max - x_min
    width_ok = 0.9 <= width_cov <= 1.1

    # Case 1: (almost) the full length is visible
    if L >= 0.9 * BRICK[0]:
        if end_is_real(R, t, x_min, depth, inst, i, own_pixels=own_pixels) and end_is_real(R, t, x_max, depth, inst, i, own_pixels=own_pixels):
            t = t + R[:, 0] * (x_min + x_max) / 2
            return R, t, min(L, BRICK[0]), width_ok
        return R, t, BRICK[0], width_ok

    # Case 2: shorter, both ends real -> a broken brick: use the measured length and piece centre
    if L >= min_broken and end_is_real(R, t, x_min, depth, inst, i, own_pixels=own_pixels) and end_is_real(R, t, x_max, depth, inst, i, own_pixels=own_pixels):
        t = t + R[:, 0] * (x_min + x_max) / 2
        return R, t, L, width_ok

    # Case 3: an end may be hidden -> full-size fit, not confident
    return R, t, BRICK[0], False


# ---------------------------------------------------------------- stray points (Cell 24)
def drop_outliers(points, max_mm=DROP_MM, rounds=2):
    """Fit, drop points more than max_mm from the fitted box surface, refit. Returns the kept points."""
    for _ in range(rounds):
        if len(points) < 50:
            break
        R, t = fit_brick_pose(points)
        keep = np.abs(box_distance(to_brick_frame(points, t, R))) < max_mm / 1000
        if keep.all() or keep.sum() < 50:
            break
        points = points[keep]
    return points


# ---------------------------------------------------------------- public API
def _to_world(pos, rot, cam_to_world):
    if cam_to_world is None:
        return pos, rot
    T = np.asarray(cam_to_world, dtype=float)
    return T[:3, :3] @ pos + T[:3, 3], T[:3, :3] @ rot


def _one_brick(points, depth, inst_map, i, n_pixels, min_pixels_full, min_pixels_relaxed=MIN_PIXELS_RELAXED,
               end_check="v2"):
    R, t, L, conf = estimate_pose_with_ends(drop_outliers(points), depth, inst_map, i, end_check)
    scale = min(L, BRICK[0]) / BRICK[0]
    level = 2 if (conf and n_pixels >= min_pixels_full * scale) else \
            1 if (conf and n_pixels >= min_pixels_relaxed * scale) else 0
    return R, t, L, level


def estimate_poses(depth, inst_map, cam_to_world=None, min_pixels_full=MIN_PIXELS_FULL, n_jobs=1,
                   min_pixels=200, end_check="v2"):
    """Task 2.3: depth image + instance map -> list of brick dicts (see module docstring), in id order.

    inst_map:   HxW int, pixel = brick id, -1 = no brick (detect_bricks() output or the dataset labels).
    min_pixels: bricks with fewer mask pixels are skipped (same 200 as the dataset's "visible" flag and
                detect_bricks, so it only matters for answer-sheet masks).
    n_jobs:     bricks to process in parallel (joblib); -1 = all CPU cores. Results are identical.
    end_check:  "v2" (default) or "v1" (the validated Nov 4 end check, kept for comparison).
    """
    if end_check not in ("v1", "v2"):
        raise ValueError("end_check must be 'v1' or 'v2'")
    depth = np.asarray(depth, dtype=np.float32)
    inst_map = np.asarray(inst_map).astype(int)
    if depth.shape != (H, W) or inst_map.shape != (H, W):
        raise ValueError(f"expected {W}x{H} depth and instance map (the camera these intrinsics are for), "
                         f"got depth {depth.shape[::-1]} and inst_map {inst_map.shape[::-1]}")
    valid = np.isfinite(depth) & (depth > 0)                  # real depth cameras leave holes (0 / NaN)
    P = depth_to_points(np.where(valid, depth, 1.0))
    counts = np.bincount(inst_map[(inst_map >= 0) & valid], minlength=1)
    ids = [i for i in range(len(counts)) if counts[i] >= min_pixels]
    jobs = [(P[(inst_map == i) & valid], i) for i in ids]

    if n_jobs == 1:
        fits = [_one_brick(pts, depth, inst_map, i, len(pts), min_pixels_full, end_check=end_check) for pts, i in jobs]
    else:
        from joblib import Parallel, delayed
        fits = Parallel(n_jobs=n_jobs)(
            delayed(_one_brick)(pts, depth, inst_map, i, len(pts), min_pixels_full, end_check=end_check) for pts, i in jobs)

    bricks = []
    for (pts, i), (R, t, L, level) in zip(jobs, fits):
        pos, rot = _to_world(t, R, cam_to_world)
        bricks.append({"id": i, "pos": pos, "rot": rot, "length": float(L),
                       "pixels": int(len(pts)), "confident": level == 2, "level": level})
    return bricks


def choose_pick(bricks, up=(0.0, 0.0, 1.0)):
    """Which brick to pick next: a confident (level 2) brick if there is one, otherwise a level-1 brick
    (passes every check except the 800-pixel minimum; only happens when the pile is nearly cleared and the
    last bricks show few pixels from the overview camera), otherwise None (re-photograph / other view).
    Among those, the highest brick along `up` (world z if poses are in the world frame; in the camera frame
    pass up = R_cam.T @ [0, 0, 1])."""
    for level in (2, 1):
        cands = [b for b in bricks if b.get("level", 2 if b["confident"] else 0) == level]
        if cands:
            return max(cands, key=lambda b: float(np.dot(b["pos"], up)))
    return None


def perceive(model, rgb, depth, cam_to_world=None, mask_thresh=MASK_THRESH, n_jobs=1):
    """Tasks 2.2 + 2.3: RGB photo + depth image -> list of brick dicts (see module docstring),
    most confident detection first. model = load_brick_model(...)."""
    from .segmentation import detect_bricks
    detections, inst_map = detect_bricks(model, rgb, mask_thresh=mask_thresh)
    bricks = estimate_poses(depth, inst_map, cam_to_world=cam_to_world, n_jobs=n_jobs)
    for b in bricks:                                     # ids match detect_bricks' list order
        d = detections[b["id"]]
        b.update(mask=d["mask"], box=d["box"], score=d["score"])
    return bricks
