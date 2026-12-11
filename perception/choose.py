"""
Choosing the brick to pick (end of perception, added Dec 3 for the integrated robot).

perceive() describes every visible brick (pose + trust level); choose_target() turns that into ONE brick for the
robot: it drops bricks the robot says it can't or won't touch, checks in the depth image whether the open gripper's
path down to each brick is clear, and picks with choose_pick()'s rule (most trusted, then highest).

    from perception import perceive, scene_points, choose_target
    bricks = perceive(model, rgb, depth, cam_to_world=T)
    scene = scene_points(depth, T)
    target, clear = choose_target(bricks, scene, allowed=robot_can_reach, avoid=given_up_spots)

The robot-specific rules are passed in, not built in: `allowed(pos)` (the robot's reach, keep-out zones, where
its pallets are), `avoid` (spots the robot has given up on: perception itself has no memory) and `untrusted`
(the robot's last-resort round). Needs world-frame poses (pass cam_to_world to perceive / scene_points).
"""
import numpy as np
from scipy.ndimage import binary_dilation

from .pose import choose_pick, depth_to_points

BLOCKED_POINTS = 10        # depth points inside the open gripper's path that make a brick "blocked" (~2 cm^2)


def scene_points(depth, cam_to_world):
    """Every depth pixel as a world point, plus a valid flag (False where the camera got no reading).
    Returns (points HxWx3, valid HxW): the `scene` the clear-path check needs."""
    valid = np.isfinite(depth) & (depth > 0)
    T = np.asarray(cam_to_world)
    pts = depth_to_points(np.where(valid, depth, 1.0)) @ T[:3, :3].T + T[:3, 3]
    return pts, valid


def fingers_blocked(brick, scene, max_points=BLOCKED_POINTS):
    """Would the open gripper hit something on its way down to this brick? Counts depth points (anything the camera
    sees except this brick) inside the space the gripper sweeps in its final descent, in the gripper's frame at the
    grasp (pinch point 5 mm above the brick's centre, jaws across the width):
      - the two finger pads: 48-64 mm either side along the jaw axis, +-27 mm along the length, from 10 cm above the
        grasp to 25 mm past the pinch point
      - the gripper body: +-62 mm x +-39 mm, from 26 mm to 20 cm above the pinch point
    (the OnRobot 2FG14's collision boxes, open, plus ~4 mm). Needs the brick's "mask" (from perceive())."""
    pts, valid = scene
    R = np.asarray(brick["rot"])
    normal = R[:, 2] if R[2, 2] >= 0 else -R[:, 2]
    approach, jaw = -normal, R[:, 1]
    G_ = np.column_stack([jaw, np.cross(approach, jaw), approach])
    pinch = np.asarray(brick["pos"]) + 0.005 * normal
    use = valid & ~binary_dilation(brick["mask"], iterations=2)        # own outline (+2 px for ragged edges) excluded
    world = pts[use]
    x, y, z = ((world - pinch) @ G_).T                                # z > 0 = deeper than the pinch point
    pads = (np.abs(x) >= 0.048) & (np.abs(x) <= 0.064) & (np.abs(y) <= 0.027) & (z >= -0.10) & (z <= 0.025)
    body = (np.abs(x) <= 0.062) & (np.abs(y) <= 0.039) & (z >= -0.20) & (z <= -0.026)
    return int(((pads | body) & (world[:, 2] > 0.005)).sum()) > max_points     # floor points don't count


def choose_target(bricks, scene, allowed=None, avoid=(), avoid_radius=0.05, untrusted=False):
    """The one brick the robot should pick next, and whether its gripper path is clear.
    Order: trusted bricks (level >= 1) with a clear path, then trusted blocked ones (choose_pick's rule within each:
    level 2 before 1, then the highest). untrusted=True (last resort): if no trusted brick is left, the highest
    untrusted (level 0) brick, clear path first.
      allowed(pos) -> bool: the robot's rule for where it may pick (None = anywhere)
      avoid: spots to skip (bricks within avoid_radius of one are ignored)
    Returns (brick or None, fingers_clear)."""
    ok = [b for b in bricks
          if (allowed is None or allowed(b["pos"]))
          and all(np.linalg.norm(b["pos"] - s) > avoid_radius for s in avoid)]
    clear = [b for b in ok if b.get("level", 0) >= 1 and not fingers_blocked(b, scene)]
    t = choose_pick(clear)
    if t is not None:
        return t, True
    t = choose_pick(ok)
    if t is not None or not untrusted:
        return t, False
    low = [b for b in ok if b.get("level", 0) == 0]
    for want_clear in (True, False):
        c = [b for b in low if (not fingers_blocked(b, scene)) == want_clear]
        if c:
            return max(c, key=lambda b: float(b["pos"][2])), want_clear
    return None, False
