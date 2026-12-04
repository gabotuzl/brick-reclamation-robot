"""
DEMO: the final robot (run_final.py) in the MuJoCo viewer, with a step-by-step walkthrough of what it is thinking.

    Open this file in VS Code and press the run button. Settings are in DEMO SETTINGS below.
    Closing the viewer window stops the demo.

This runs run_final.py's own pile, unchanged, so a pile gives EXACTLY the same attempts, scores and sorting as
run_final.py (same pile number and brick count = same results). Everything the demo adds is display only.

Two ways to run it (STEP_MODE):
  True   - step by step, for presenting. A second window, "What the robot is thinking", explains every step: what
           just happened, what the robot will do next, and why (perception's choice and its outlines, the wrist photo
           and score, the 12 spin photos and scores, grasp results, pushes, given-up spots, the extra rounds). The
           robot waits until you press N, Space or the right arrow (in either window), then does that next step.
  False  - runs straight through, no second window.
In both modes the MuJoCo viewer shows a status line (top left) and a numbers panel (top right).
Arm moves: run_final.py places the arm instantly in a few poses (as each model's training data did); here those moves
are animated on screen (up out of the pile, across, down). Grasping, lifting, carrying, placing and pushing are shown
as they really happen.
To look through the scene's cameras (wrist camera, overview camera), use the viewer's own controls: ] and [ cycle
through them, Esc goes back to the free view (or the Camera menu at the top of the viewer's Rendering panel).
No result files are written. The walkthrough window needs matplotlib (pip install matplotlib).
"""
import os, sys, textwrap, time

# ------------------------------------------------------------------ DEMO SETTINGS: change these, then press the run button
PILE = 3001            # which pile (same number = same pile; same PILE/BRICKS as a run_final.py run = same results)
BRICKS = 15            # bricks in the pile (30 = the full product pile)
STEP_MODE = False      # True: step by step with the walkthrough window (press N / Space / right arrow)
                       # False: runs straight through, viewer only
SPEED = 1.0            # 1.0 = real time, 2.0 = twice as fast (the "finding bricks" pauses are real computing time)
WRIST_STOP = 0.5       # s: the arm stops at the wrist-photo pose, as a real robot would (arm settles, camera captures,
                       # damage check ~0.03 s). The simulation places the arm exactly, so it needs no stop itself
SPIN_STOP = 0.2        # s: the same stop at each of the 12 spin views (settle + photo; spin check ~0.3 s for all 12)
SHOW_PANEL = True      # numbers panel in the viewer (top right)
SAFE_Z = 0.45          # m: height of the gripper when an animated move swings across, above the pile and the stacks
SHORT_MOVE = 0.10      # m: shorter animated moves (e.g. wrist-photo pose -> pre-grasp pose, 3 cm) go straight there
# ------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import integration.run_final as R                # run_final's code and settings (its main() is not run)
import numpy as np
import mujoco
import mujoco.viewer
from classification.classify import CROPS, WRIST_THRESHOLD, SPIN_THRESHOLD
from perception import fingers_blocked

STATUS = ["", ""]
VIEW = {"v": None}
WALK = {"w": None}
START_VIEW = dict(lookat=[0.05, 0.0, 0.2], distance=2.4, azimuth=-90.0, elevation=-35.0)   # pile, arm, pallet, bin
NEXT_KEYS = {78, 32, 262}                        # N, Space, right arrow (GLFW key codes)
GO = [False]                                     # set by a key press
COLOURS = {"trusted": (0.1, 0.85, 0.1), "blocked": (1.0, 0.8, 0.0), "untrusted": (0.9, 0.1, 0.1),
           "outside": (0.55, 0.55, 0.55)}


# ------------------------------------------------------------------ numbers panel (viewer, top right)
INFO = {"attempt": "-", "round": "main", "found": "-", "levels": "-", "pickable": "-", "chosen": "-",
        "wrist": "-", "spin": "-", "decision": "-", "grasp": "-", "placed": "-"}
TOTALS = {"pallet_right": 0, "pallet_wrong": 0, "bin_right": 0, "bin_wrong": 0, "fails": 0, "pushes": 0}


def score_rows():
    """The sorting score: per destination right / wrong, the total, and the two classification measures of the
    report (damaged caught, good wrongly rejected). Right / wrong comes from the simulator's truth (referee only)."""
    pr, pw, br, bw = (TOTALS[k] for k in ("pallet_right", "pallet_wrong", "bin_right", "bin_wrong"))
    n = pr + pw + br + bw
    total = f"{n} sorted:  {pr + br} right ({100 * (pr + br) / n:.0f}%),  {pw + bw} wrong" if n else "0 sorted"
    return [("GOOD PALLET", f"{pr + pw} bricks:  {pr} right,  {pw} wrong (damaged)"),
            ("REJECT BIN", f"{br + bw} bricks:  {br} right,  {bw} wrong (good)"),
            ("TOTAL", total),
            ("", ""),
            ("Damaged bricks caught", f"{br} of {br + pw}"),
            ("Good bricks wrongly rejected", f"{bw} of {pr + bw}")]


def panel_text():
    rows = [("Pile / attempt", f"{PILE} / {INFO['attempt']}   ({INFO['round']} round)"),
            ("Bricks found", INFO["found"]),
            ("Trust 2 / 1 / 0", INFO["levels"]),
            ("Pickable", INFO["pickable"]),
            ("Chosen brick", INFO["chosen"]),
            ("Wrist check", INFO["wrist"]),
            ("Spin check", INFO["spin"]),
            ("Decision", INFO["decision"]),
            ("Grasp", INFO["grasp"]),
            ("Placed", INFO["placed"]),
            ("", ""),
            *score_rows(),
            ("", ""),
            ("Failed grasps / pushes", f"{TOTALS['fails']} / {TOTALS['pushes']}")]
    return "\n".join(r[0] for r in rows), "\n".join(str(r[1]) for r in rows)


# ------------------------------------------------------------------ the viewer shows a copy of the simulation
class DemoViewer:
    """MuJoCo's viewer on a display copy of the scene. sync() copies the real simulation into it, at real-time speed;
    animations change only the copy. The real simulation is never touched."""
    def __init__(self, model, data):
        self.m, self.real = model, data
        self.show = mujoco.MjData(model)
        self.copy_real()
        self.h = _launch(model, self.show, key_callback=on_key)
        self.t_sim, self.t_wall = data.time, time.time()
        self.text_ok = True
        self.t_win = 0.0
        self.free_view()

    def copy_real(self):
        self.show.qpos[:] = self.real.qpos
        self.show.time = self.real.time
        mujoco.mj_forward(self.m, self.show)

    def free_view(self):
        with self.h.lock():
            self.h.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.h.cam.lookat[:] = START_VIEW["lookat"]
            self.h.cam.distance, self.h.cam.azimuth, self.h.cam.elevation = (
                START_VIEW["distance"], START_VIEW["azimuth"], START_VIEW["elevation"])

    def show_text(self):
        if not self.text_ok:
            return
        font = mujoco.mjtFontScale.mjFONTSCALE_150
        texts = [(font, mujoco.mjtGridPos.mjGRID_TOPLEFT, STATUS[0], STATUS[1])]
        if SHOW_PANEL:
            texts.append((font, mujoco.mjtGridPos.mjGRID_TOPRIGHT, *panel_text()))
        try:
            self.h.set_texts(texts)
        except Exception:
            try:                                 # older MuJoCo: one text block only
                self.h.set_texts(texts[0])
            except Exception:                    # no text overlay at all -> terminal only
                self.text_ok = False

    def draw(self):
        if not self.h.is_running():
            raise SystemExit("viewer closed: demo stopped")
        self.show_text()
        self.h.sync()
        if WALK["w"] is not None and time.time() - self.t_win > 0.2:   # keep the walkthrough window responsive
            WALK["w"].events()                                          # (events only: a full redraw stalls the viewer)
            self.t_win = time.time()

    def restart_clock(self):
        self.t_sim, self.t_wall = self.real.time, time.time()

    def sync(self):
        """Called by run_final while the real simulation runs: show it at real-time speed."""
        t, now = self.real.time, time.time()
        if t < self.t_sim:                       # physics reset (clock back to 0)
            self.t_sim, self.t_wall = t, now
        target = self.t_wall + (t - self.t_sim) / SPEED
        if target > now:
            time.sleep(target - now)
        self.t_sim, self.t_wall = t, max(now, target)
        self.copy_real()
        self.draw()

    def close(self):
        self.h.close()

    def animate_arm(self, arm, waypoints, seconds, held=None):
        """Move the copy's arm (qpos indices `arm`) through joint-angle waypoints, smooth start and stop on each leg.
        held = (brick, pos, rot): a brick kept in the gripper during the move, as the real grasp left it."""
        for q0, q1, dur in zip(waypoints[:-1], waypoints[1:], seconds):
            q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
            n = max(1, int(dur * 60))                                # ~60 frames per second
            t0 = time.time()
            for i in range(1, n + 1):
                s = i / n
                s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5        # minimum-jerk profile
                self.show.qpos[arm] = q0 + (q1 - q0) * s
                mujoco.mj_kinematics(self.m, self.show)
                if held is not None:
                    R.S.place_brick(self.m, self.show, *held)
                mujoco.mj_forward(self.m, self.show)
                self.draw()
                wait = t0 + i * dur / n / SPEED - time.time()        # on a fixed schedule: delays don't add up
                if wait > 0:
                    time.sleep(wait)
        self.restart_clock()


_launch = mujoco.viewer.launch_passive


def launch_demo(model, data, **kw):
    v = DemoViewer(model, data)
    VIEW["v"] = v
    return v


mujoco.viewer.launch_passive = launch_demo      # run_final's run_pile() opens the viewer through this


def on_key(keycode):
    if keycode in NEXT_KEYS:
        GO[0] = True


# ------------------------------------------------------------------ the walkthrough window (STEP_MODE True)
class Walkthrough:
    """A matplotlib window: on the left the picture that goes with the step (perception's outlines, the wrist photo,
    or the 12 spin photos), on the right what just happened, what's next and why, with the earlier steps below."""
    def __init__(self):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.fig = plt.figure("What the robot is thinking", figsize=(15, 8))
        self.ax_big = self.fig.add_axes([0.01, 0.02, 0.52, 0.80])
        self.ax_spin = [self.fig.add_axes([0.01 + (k % 4) * 0.13, 0.57 - (k // 4) * 0.27, 0.125, 0.22])
                        for k in range(12)]
        self.pic_title = self.fig.text(0.27, 0.98, "", ha="center", va="top", fontsize=11)
        self.t_title = self.fig.text(0.56, 0.93, "", fontsize=17, weight="bold", va="top")
        self.t_body = self.fig.text(0.56, 0.86, "", fontsize=12, va="top", family="sans-serif")
        self.t_hist = self.fig.text(0.56, 0.30, "", fontsize=9.5, va="top", color="0.45")
        self.t_key = self.fig.text(0.56, 0.03, "", fontsize=11, color="tab:blue", weight="bold")
        self.history = []
        self.fig.canvas.mpl_connect("key_press_event",
                                    lambda e: on_key({"n": 78, " ": 32, "right": 262}.get(e.key, 0)))
        self.picture(None)
        plt.show(block=False)
        plt.pause(0.3)

    def refresh(self):
        """Redraw the window (only when its content changed: a redraw takes a noticeable fraction of a second)."""
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def events(self):
        """Let the window handle clicks and key presses, without redrawing it."""
        self.fig.canvas.flush_events()

    # --- pictures
    def picture(self, kind, *args):
        for ax in [self.ax_big] + self.ax_spin:
            ax.clear(); ax.axis("off"); ax.set_visible(False)
        self.pic_title.set_text("")
        if kind == "overview":
            self._overview(*args)
        elif kind == "wrist":
            self._wrist(*args)
        elif kind == "spin":
            self._spin(*args)

    def _overview(self, rgb, bricks, kinds, chosen_id):
        img = rgb[:, :, :3].astype(float) / 255
        rows, cols = [], []
        for b in bricks:
            mask = b.get("mask")
            if mask is None:
                continue
            a = 0.8 if b["id"] == chosen_id else 0.5
            img[mask] = (1 - a) * img[mask] + a * np.array(COLOURS[kinds[b["id"]]])
            r, q = np.nonzero(mask)
            rows += [r.min(), r.max()]; cols += [q.min(), q.max()]
        h, w = img.shape[:2]
        r0, r1 = (max(0, min(rows) - 50), min(h, max(rows) + 50)) if rows else (0, h)
        c0, c1 = (max(0, min(cols) - 70), min(w, max(cols) + 70)) if cols else (0, w)
        self.ax_big.set_visible(True)
        self.ax_big.imshow(img[r0:r1, c0:c1])
        for b in bricks:                                              # white ring on the chosen brick
            if b["id"] == chosen_id and b.get("mask") is not None:
                r, q = np.nonzero(b["mask"])
                self.ax_big.plot(q.mean() - c0, r.mean() - r0, "o", ms=24, mfc="none", mec="white", mew=3)
        n = {k: sum(1 for v in kinds.values() if v == k) for k in COLOURS}
        self.pic_title.set_text(f"Perception (Mask R-CNN outlines + 3D pose of each brick): {len(bricks)} bricks\n"
                                f"green {n['trusted']} trusted + clear gripper path,  yellow {n['blocked']} trusted + "
                                f"path blocked,\nred {n['untrusted']} pose not trusted,  grey {n['outside']} can't be "
                                f"picked here.   White ring = chosen brick")

    def _wrist(self, rgb, score):
        left, top, w, h = CROPS["wrist"]
        self.ax_big.set_visible(True)
        self.ax_big.imshow(rgb[top:top + h, left:left + w, :3])
        bad = score >= WRIST_THRESHOLD
        self.pic_title.set_text(f"Wrist camera photo (what the wrist damage check sees)\nscore {score:.2f}, "
                                f"reject at {WRIST_THRESHOLD} -> " + ("DAMAGED" if bad else "looks good"))
        self.pic_title.set_color("red" if bad else "green")

    def _spin(self, photos, view_scores, score):
        left, top, w, h = CROPS["spin"]
        for ax, ph, s in zip(self.ax_spin, photos, view_scores):
            ax.set_visible(True)
            ax.imshow(ph[top:top + h, left:left + w, :3])
            ax.set_title(f"{s:.2f}", color="red" if s >= SPIN_THRESHOLD else "green", fontsize=10)
        bad = score >= SPIN_THRESHOLD
        self.pic_title.set_text(f"Spin check: the held brick from 12 sides, each view scored (red = looks damaged)\n"
                                f"brick score = mean of the 2 highest views = {score:.2f}, reject at {SPIN_THRESHOLD} "
                                "-> " + ("DAMAGED" if bad else "good"))
        self.pic_title.set_color("red" if bad else "green")

    # --- text
    def step(self, title, lines):
        self.t_title.set_text(title)
        self.t_body.set_text("\n\n".join("\n".join(textwrap.fill(x, 62) for x in s.split("\n")) for s in lines))
        self.t_hist.set_text("Earlier steps:\n" + "\n".join(self.history[-9:][::-1]))
        self.history.append(f"- {title}")
        self.t_key.set_text("Press N, Space or the right arrow to continue")
        self.refresh()

    def busy(self):
        self.t_key.set_text("... robot working (watch the MuJoCo viewer)")
        self.refresh()


# ------------------------------------------------------------------ status line and the step pauses
def status(title, detail=""):
    """Show what the robot is doing now (viewer text + terminal)."""
    STATUS[0], STATUS[1] = title, detail
    print(f"  >> {title}{'   ' + detail if detail else ''}", flush=True)
    v = VIEW["v"]
    if v is not None:
        v.show_text(); v.h.sync()
        v.restart_clock()                        # thinking time is real time: don't rush to catch up afterwards


def explain(title, lines, picture=None):
    """A step of the walkthrough: with STEP_MODE on, show it and wait for the key; otherwise just the status line."""
    first = lines[0] if lines else ""
    status(title, first if len(first) <= 100 else first[:97] + "...")
    w = WALK["w"]
    if w is None:
        return
    if picture is not None:
        w.picture(*picture)
    w.step(title, lines)
    GO[0] = False
    v = VIEW["v"]
    while not GO[0]:
        if v is not None:
            v.draw()
        w.events()
        time.sleep(0.05)
    w.busy()
    if v is not None:
        v.restart_clock()


def robot_stop(seconds):
    """The arm stands still on screen for `seconds` (display only: the simulation itself doesn't move meanwhile)."""
    v = VIEW["v"]
    if v is None or seconds <= 0:
        return
    end = time.time() + seconds / SPEED
    while time.time() < end:
        v.draw()
        time.sleep(0.02)
    v.restart_clock()


# ------------------------------------------------------------------ animated moves (display only)
def _pinch_at(env, q):
    """The gripper's pinch point and orientation with the arm at joint angles q (worked out on a scratch copy)."""
    s = mujoco.MjData(env.model)
    s.qpos[:] = env.data.qpos
    s.qpos[env.joint_angle_slices] = q
    mujoco.mj_kinematics(env.model, s)
    return s.site_xpos[env.pinch_id].copy(), s.site_xmat[env.pinch_id].reshape(3, 3).copy()


FULL_TURN_JOINTS = (0, 1, 3, 4, 5)                # UR10e joints with a +-2 pi range (the elbow, 2, has +-pi)


def _leg_time(qa, qb, speed=1.2):
    return float(np.clip(np.abs(np.asarray(qb) - np.asarray(qa)).max() / speed, 0.4, 3.0))


def glide(env, q_to, held=None):
    """Animate the arm from where the viewer shows it to joint angles q_to: straight up out of the pile, across at
    SAFE_Z, then straight down; a move shorter than SHORT_MOVE goes straight there (display only)."""
    v = VIEW["v"]
    if v is None:
        return
    q_from = v.show.qpos[env.joint_angle_slices].copy()
    p0, R0 = _pinch_at(env, q_from)
    p1, R1 = _pinch_at(env, q_to)
    pts = [q_from]
    short = np.linalg.norm(p1 - p0) < SHORT_MOVE
    if not short and p0[2] < SAFE_Z - 0.02:
        pts.append(R.solve_ik(env.model, q_from, np.array([p0[0], p0[1], SAFE_Z]), R0, site="gripper/pinch"))
    if not short and p1[2] < SAFE_Z - 0.02:
        pts.append(R.solve_ik(env.model, q_to, np.array([p1[0], p1[1], SAFE_Z]), R1, site="gripper/pinch"))
    pts.append(np.asarray(q_to, float))
    for i in range(1, len(pts)):                 # each joint turns the short way: a full turn (2 pi) looks the same, so
        pts[i] = np.array(pts[i], float)         # skip it (all joints but the elbow can turn more than a full circle)
        for j in FULL_TURN_JOINTS:
            pts[i][j] += 2 * np.pi * np.round((pts[i - 1][j] - pts[i][j]) / (2 * np.pi))
    if np.abs(pts[-1] - pts[0]).max() < 1e-3:    # already there: nothing to show
        return
    v.animate_arm(env.joint_angle_slices, pts, [_leg_time(a, b) for a, b in zip(pts[:-1], pts[1:])], held=held)


# ------------------------------------------------------------------ run_final's steps, with the walkthrough added
RF = dict(park=R.park_arm, wrist=R.wrist_photo, start=R.start_episode, spin=R.spin_photos, push=R.push_over,
          photo=R.scene.overview_photo, find=R.find_bricks, choose=R.choose_target, cwrist=R.classify_wrist,
          cspin=R.classify_spin, decide=R.decide, grasp=R.grasp, topple=R.topple, carry=R.carry_and_place,
          remove=R.remove_bricks, note=R.note_push)
CTX = {"round_note": None, "pushed": [], "skips": None, "n_skips": 0, "spin": None, "left": []}


def overview_photo(env):
    out = RF["photo"](env)
    CTX["rgb"] = out[0]
    return out


def remove_bricks(env, bricks):
    out = RF["remove"](env, bricks)
    explain("The pile is ready",
            [f"Done: {BRICKS} bricks were dropped into a pile. {len(bricks)} of them rolled out of the robot's reach "
             "and were cleared away (they don't count).",
             "Next: take a photo with the overview camera and look for bricks."])
    return out


def find_bricks(env, seg_model, *a, **k):
    status("Overview photo", "finding bricks: Mask R-CNN outlines + pose estimation ...")
    out = RF["find"](env, seg_model, *a, **k)
    bricks = out[0]
    lv = [b.get("level", 0) for b in bricks]
    INFO.update(found=len(bricks), levels=f"{lv.count(2)} / {lv.count(1)} / {lv.count(0)}",
                pickable=sum(R.pickable_spot(b["pos"]) for b in bricks), chosen="-", wrist="-", spin="-",
                decision="-", grasp="-", placed="-")
    return out


def choose_target(bricks, scene_pts, allowed=None, avoid=(), avoid_radius=0.05, untrusted=False):
    target, clear = RF["choose"](bricks, scene_pts, allowed=allowed, avoid=avoid, avoid_radius=avoid_radius,
                                 untrusted=untrusted)
    CTX["skips"], CTX["n_skips"] = avoid, len(avoid)                  # run_final's list of given-up spots
    if target is None:
        return target, clear                                          # run_final moves on (extra round or done)
    kinds = {}
    for b in bricks:
        if not (allowed is None or allowed(b["pos"])) or any(np.linalg.norm(b["pos"] - s) <= avoid_radius for s in avoid):
            kinds[b["id"]] = "outside"
        elif b.get("level", 0) == 0:
            kinds[b["id"]] = "untrusted"
        else:
            kinds[b["id"]] = "blocked" if fingers_blocked(b, scene_pts) else "trusted"
    n = {k: sum(1 for v in kinds.values() if v == k) for k in COLOURS}
    tilt = R.tilt_deg(target["rot"])
    level = target.get("level", 0)
    dist = 100 * np.hypot(*target["pos"][:2])
    INFO["chosen"] = f"tilt {tilt:.0f} deg, trust {level}, path {'clear' if clear else 'blocked'}, {dist:.0f} cm from base"
    if level == 0:
        why = ("Why this brick: no brick with a trusted pose is left, so as a last resort the robot tries the highest "
               "brick whose pose is NOT trusted (clear gripper path first).")
    elif clear:
        why = (f"Why this brick: of the {n['trusted']} bricks that are trusted AND have a clear path for the open "
               "gripper, perception picks the most trusted, then the highest (top bricks are free to lift)."
               + (" Its trust level is 1 (seen by fewer pixels than the 'confident' rule wants), used only because "
                  "no level-2 brick is clear." if level == 1 else ""))
    else:
        why = ("Why this brick: no trusted brick has a clear gripper path, so perception takes the highest trusted "
               "brick anyway (the fingers may touch a neighbour).")
    rec = R.same_pushed_brick(CTX["pushed"], target)                   # exactly the check run_final makes next
    pushes = rec[1] if rec else 0
    if round(tilt, 1) > R.PUSH_TILT and pushes < R.MAX_PUSHES:
        nxt = [f"Next: push it over (push {pushes + 1} of {R.MAX_PUSHES}).",
               f"Why push: it is standing (tilt {tilt:.0f} deg > {R.PUSH_TILT}). Grasps on standing bricks rarely "
               "work and knock neighbours away; once it lies flat it is easy to grasp."]
    elif round(tilt, 1) > R.PUSH_TILT:
        nxt = [f"Next: give up this spot for now. It has been pushed {pushes} times and still stands; grasping it "
               "sideways almost never works. (The second-chance round at the end may push it again.)"]
    else:
        nxt = ["Next: move the wrist camera over it and check it for damage before grasping."]
    lines = ([CTX["round_note"]] if CTX["round_note"] else []) + [
        f"Done: perception found {len(bricks)} bricks: {n['trusted']} trusted + clear path, {n['blocked']} trusted + "
        f"blocked, {n['untrusted']} not trusted, {n['outside']} can't be picked here.",
        f"Chosen: tilt {tilt:.0f} deg, trust level {level}, gripper path {'clear' if clear else 'blocked'}, "
        f"{dist:.0f} cm from the robot's base.", why] + nxt
    CTX["round_note"] = None
    explain("Perception chose a brick", lines, ("overview", CTX.get("rgb"), bricks, kinds, target["id"])
            if CTX.get("rgb") is not None else None)
    return target, clear


def note_push(pushed, rec, target, pushes):
    CTX["pushed"] = pushed                                            # run_final's push records (read only)
    return RF["note"](pushed, rec, target, pushes)


def topple(env, target, push):
    status("Pushing a standing brick over", f"push {push}")
    CTX["push_n"] = push
    out = RF["topple"](env, target, push)
    TOTALS["pushes"] += 1
    return out


def push_over(env, *a, **k):
    """The push (push_over in reinforcement_learning/clear_pile.py), as run_final calls it; the direction is explained
    and the move to the start animated."""
    first_dir = {}

    def choose_dir(c, d):                                             # run_final's safe-direction check, recorded
        first_dir["d"] = d
        out = k["choose_dir"](c, d)
        first_dir["flipped"] = bool(out @ d < 0)
        return out

    def place_arm(q):                                                 # exactly what push_over does by default, after
        n = CTX.get("push_n", 1)                                      # explaining and showing the move
        lines = [f"Next: push {n}: the closed gripper starts beside the brick near its top edge and pushes "
                 "sideways along its thin side, so it tips onto a big face. It is aimed from the estimated pose."]
        if first_dir.get("flipped"):
            lines.append("Direction: the usual push would land it out of the robot's reach (it lands about 12 cm "
                         "along the push), so the robot pushes it the other way instead.")
        else:
            lines.append("Direction: " + ("away from the pile centre (1st push)." if n == 1 else
                                          "towards the pile centre (2nd push, from the other side)."))
        explain("Pushing a standing brick over", lines)
        glide(env, q)
        # the next three lines must stay the same as push_over's own default placement in clear_pile.py
        env.data.qpos[env.joint_angle_slices], env.data.qvel[env.joint_velocity_slices] = q, 0
        env.data.ctrl[:6], env.data.ctrl[6] = q, 0.055
        mujoco.mj_forward(env.model, env.data)
    k2 = dict(k, choose_dir=choose_dir) if "choose_dir" in k else k
    miss, d = RF["push"](env, *a, place_arm=place_arm, **k2)
    INFO["grasp"] = f"push {CTX.get('push_n', 1)}"
    explain("Push done",
            [f"Done: pushed. The gripper stopped {100 * miss:.0f} cm short of the planned end "
             + ("(something was in the way)." if miss > 0.03 else "(it went all the way)."),
             "The robot doesn't know yet whether the brick fell over: it will see that in the next photo.",
             "Next: back to the photo pose, take a new photo."])
    return miss, d


def park_arm(env, settle=0.5):
    glide(env, R.PHOTO_Q)
    return RF["park"](env, settle)


def wrist_photo(env, target):
    status("Wrist camera photo", "arm moves over the chosen brick")
    out = RF["wrist"](env, target)                                    # run_final places the arm and takes the photo
    glide(env, env.data.qpos[env.joint_angle_slices].copy())          # show the move there
    status("Wrist camera photo", "arm settles, photo, damage check")
    robot_stop(WRIST_STOP)
    return out


def classify_wrist(models, rgb):
    out = RF["cwrist"](models, rgb)
    bad = out["damaged"]
    INFO["wrist"] = f"{out['score']:.2f} (reject at {WRIST_THRESHOLD}) -> " + ("DAMAGED" if bad else "good")
    explain("Wrist check", [
        f"Done: wrist-camera photo of the brick's top face, scored by the wrist classifier: {out['score']:.2f} "
        f"(rejects at {WRIST_THRESHOLD}) -> " + ("DAMAGED." if bad else "looks good."),
        ("Why it matters: the brick is already known to be damaged, so it will go straight to the reject bin "
         "(no spin check needed)." if bad else
         "Why it matters: the top face looks fine, but damage can be on a side or underneath, so after grasping, "
         "the spin check will look at it from 12 sides."),
        "Next: the RL grasping policy grasps it, starting 18 cm out from the estimated pose (it uses perception's pose "
        "and its own wrist camera on the way down)."],
        ("wrist", rgb, out["score"]))
    return out


def start_episode(env, target, true_id):
    out = RF["start"](env, target, true_id)                           # run_final places the arm at the pre-grasp pose
    if out[1] <= 0.005:                                               # reachable: show the move there
        status("Moving to the pre-grasp pose", "18 cm out from the brick, along its face")
        glide(env, env.data.qpos[env.joint_angle_slices].copy())
        status("Grasping", "RL policy: descend, align, close, lift")
    return out


def grasp(env, policy, target, true_id):
    out = RF["grasp"](env, policy, target, true_id)
    what, steps = out
    INFO["grasp"] = {"lifted": f"lifted ({steps} steps)", "unreachable": "pose not reachable"}.get(what, f"failed: {what}")
    if what == "lifted":
        nxt = ("Next: lift it in front of the overview camera and turn it through 12 views (spin check)."
               if INFO["wrist"].endswith("good") else
               "Next: carry it to the reject bin (the wrist check already said damaged).")
        explain("Grasp succeeded", [f"Done: the policy grasped the brick and lifted it 5 cm "
                                    f"({steps} steps, {steps * 0.05:.1f} s). Success is judged only from the "
                                    "gripper's own signals: holding something, and 5 cm higher than where it closed.",
                                    nxt])
    else:
        TOTALS["fails"] += 1
        reason = {"timeout": "the policy didn't get a firm hold within 10 s",
                  "botched": "the gripper touched the brick and it tipped over without being grasped, so the "
                             "attempt is stopped there",
                  "unreachable": "the arm can't reach the starting pose for this brick (too far, or at an awkward "
                                 "angle)",
                  "diverged": "the simulation became unstable",
                  "physics_reset": "the simulation became unstable"}.get(what, what)
        explain("Grasp failed", [f"Done: grasp failed: {reason}.",
                                 "Next: open the gripper and go back to the photo pose, then decide whether to try "
                                 "this spot again."])
    return out


def spin_photos(env, brick, q_present, rng):
    used = []

    class Rec:                                                        # run_final draws the start angle once: remember it
        def uniform(self, a, b):
            used.append(rng.uniform(a, b))
            return used[-1]
    out = RF["spin"](env, brick, q_present, Rec())                    # run_final's spin photos (physics restored)
    v = VIEW["v"]
    if v is None:
        return out
    d, arm = env.data, env.joint_angle_slices
    base, body = d.body("gripper/base_link"), d.body(f"brick_body_{brick}")
    Rb = base.xmat.reshape(3, 3)
    held = (brick, Rb.T @ (body.xpos - base.xpos), Rb.T @ body.xmat.reshape(3, 3))   # the brick in the gripper's frame
    q_back = d.qpos[arm].copy()
    status("Spin check", "lifting the brick in front of the overview camera (70 deg tilt), 12 views")
    glide(env, q_present, held=held)
    views = []
    for k in range(R.N_VIEWS):
        q = np.array(q_present, float)
        q[5] += np.radians(used[0] + 30 * k)                          # the same 12 views as run_final's photos
        views.append(q)
    pts, secs = [np.array(q_present, float), views[0]], [0.5]
    for k in range(1, R.N_VIEWS):
        pts += [views[k - 1], views[k]]                               # stop at each view (settle + photo), then turn
        secs += [SPIN_STOP, 0.6]
    pts.append(views[-1]); secs.append(SPIN_STOP)
    v.animate_arm(arm, pts, secs, held=held)
    status("Spin check", "turning the wrist back; the carry starts from here")
    v.animate_arm(arm, [views[-1], q_back], [0.6], held=held)        # to where the real arm is (the spin pose)
    v.copy_real()
    return out


def classify_spin(models, rgbs):
    out = RF["cspin"](models, rgbs)
    INFO["spin"] = f"{out['score']:.2f} (reject at {SPIN_THRESHOLD}) -> " + ("DAMAGED" if out["damaged"] else "good")
    CTX["spin"] = (rgbs, out["view_scores"], out["score"])
    return out


def decide(wrist, spin=None):
    out = RF["decide"](wrist, spin)
    keep = out == "keep"
    INFO["decision"] = "KEEP -> good pallet" if keep else "REJECT -> damaged bin"
    if spin is None:
        lines = ["Decision: REJECT. The wrist check already found damage, so no spin check was needed.",
                 "Next: carry it to the reject bin."]
        picture = None
    else:
        lines = [f"Done: spin check: 12 views of the held brick, each scored by the spin classifier. The brick's "
                 f"score is the mean of its 2 worst-looking views: {spin['score']:.2f} (rejects at {SPIN_THRESHOLD}).",
                 "Why the 2 worst views: damage is usually visible from only a few sides, so an average over all 12 "
                 "would hide it.",
                 f"Decision: {'KEEP (no damage found)' if keep else 'REJECT (damage found)'}.",
                 f"Next: carry it to the {'good pallet' if keep else 'reject bin'}."]
        picture = ("spin", *CTX["spin"]) if CTX["spin"] else None
    explain("Decision", lines, picture)
    return out


def carry_and_place(env, planner, stacker, brick, keep=True):
    status("Carrying", "to the GOOD pallet" if keep else "to the DAMAGED reject bin")
    out = RF["carry"](env, planner, stacker, brick, keep)
    INFO["placed"] = {"good": "on the GOOD pallet", "damaged": "in the reject bin"}.get(out, f"ended up: {out}")
    return out


def on_row(row):
    """After every attempt (run_final's result row): totals, and what happened to the spot."""
    INFO["attempt"] = row["attempt"] + 1
    if row["placed"] in ("good", "damaged"):
        where = "pallet" if row["placed"] == "good" else "bin"
        TOTALS[f"{where}_{'right' if row['correct'] else 'wrong'}"] += 1
    gave_up = CTX["skips"] is not None and len(CTX["skips"]) > CTX["n_skips"]
    if gave_up:
        CTX["n_skips"] = len(CTX["skips"])
    if row["grasp"] in ("topple_first", "skipped_standing"):
        return                                                        # already explained (push done / given up)
    if row["decision"]:
        ok = row["correct"] in ("", True)
        explain("Brick sorted", [
            f"Done: placed {INFO['placed']}. The simulator says this brick was truly {row['truth']}: "
            + ("the sort was RIGHT." if ok else "the sort was WRONG."),
            "So far: " + ";  ".join(f"{k.lower()} {v}" for k, v in score_rows()[:3]) + ".",
            "Next: back at the photo pose (the carry ends there), take a new photo."])
    elif row["grasp"] == "physics_reset":
        explain("Attempt undone", ["Done: the simulation became unstable, so this attempt was undone and the spot "
                                   "given up.", "Next: take a new photo."])
    else:
        explain("Back at the photo pose", [
            ("Done: this spot has now failed too often (or can't be reached), so it is given up for now. The "
             "second-chance round at the end of the pile tries it again (its neighbours may be gone by then)."
             if gave_up else
             f"Done: the brick stays on the list: the robot tries each spot up to {R.MAX_TRIES} times. A failed "
             "grasp often nudges the brick, so the next try can work."),
            "Next: take a new photo (perception has no memory, so it looks again from scratch)."])


def log(line):
    if "second chance" in line:
        INFO["round"] = "second-chance"
        CTX["round_note"] = ("Round change: nothing pickable was left, so the SECOND-CHANCE round starts: the robot "
                             "forgets the spots it gave up on and tries them again (their neighbours may be gone).")
    elif "last resort" in line:
        INFO["round"] = "last-resort"
        CTX["round_note"] = ("Round change: no brick with a trusted pose is left, so the LAST-RESORT round starts: it "
                             "also tries bricks whose pose is not trusted (standing ones are pushed, flat ones get "
                             f"{R.LAST_RESORT_TRIES} grasp tries). Untrusted bricks can otherwise block each other "
                             "forever.")
    elif "left in pile" in line:
        CTX["left"].append(line.strip())
    status("Result", line.strip())


R.scene.overview_photo = overview_photo
R.find_bricks, R.choose_target, R.note_push = find_bricks, choose_target, note_push
R.park_arm, R.wrist_photo, R.start_episode, R.grasp = park_arm, wrist_photo, start_episode, grasp
R.spin_photos, R.push_over, R.topple = spin_photos, push_over, topple
R.classify_wrist, R.classify_spin, R.decide = classify_wrist, classify_spin, decide
R.carry_and_place, R.remove_bricks = carry_and_place, remove_bricks


def main():
    R.CONFIG.pile_center[0] = R.PILE_CENTER               # as run_final's main() does
    try:
        import joblib  # noqa: F401
        R.POSE_JOBS = -1
    except ImportError:
        R.POSE_JOBS = 1
    need = [R.WRIST_MODEL, R.SPIN_MODEL, R.SEG_MODEL]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        sys.exit("missing: " + ", ".join(missing))
    R.torch.backends.nnpack.set_flags(False)
    seg = R.load_brick_model(R.SEG_MODEL)
    models = (seg, R.load_classifiers(R.WRIST_MODEL, R.SPIN_MODEL), R.PPO.load(R.POLICY, device="cpu"))
    if STEP_MODE:
        try:
            WALK["w"] = Walkthrough()
        except Exception as e:                            # e.g. matplotlib not installed
            print(f"walkthrough window off ({e}); pip install matplotlib to see it. Running without pauses.")
    R.VIEW = True                                         # run_pile() opens the demo viewer
    INFO["attempt"] = 1
    print(f"\n=== DEMO: pile {PILE}, {BRICKS} bricks, {SPEED}x real time, step mode {'on' if STEP_MODE else 'off'} ===")
    rows, s = R.run_pile(PILE, models, BRICKS, log=log, on_row=on_row)
    INFO["attempt"] = s["attempts"]                       # on_row shows the next attempt's number; the pile is done
    left = s["left_in_pile"]
    # final score from run_final's own pile summary (each brick counted once, still in place at the end)
    TOTALS.update(pallet_right=s["good_sorted"] - s["good_rejected"], pallet_wrong=s["damaged_sorted"] - s["damaged_caught"],
                  bin_right=s["damaged_caught"], bin_wrong=s["good_rejected"])
    explain("Pile finished", [
        "Done: no brick is left that the robot can pick.",
        f"Result: {s['sorted']} of {s['bricks']} bricks sorted, {s['attempts']} attempts, {s['grasp_fails']} failed "
        f"grasps, {s['topples']} pushes.",
        "\n".join(f"{k}: {v}" for k, v in score_rows() if k),
        f"Left in the pile: {left}." + (" " + " ".join(CTX["left"]) if CTX["left"] else "")])
    print(f"\n=== DEMO finished: {s['sorted']}/{s['bricks']} bricks sorted "
          f"({s['on_correct_pallet']} in the right place), {s['attempts']} attempts, "
          f"{s['grasp_fails']} failed grasps, {s['topples']} pushes ===")
    print("Close the viewer window to exit.")
    v = VIEW["v"]
    while v is not None and v.h.is_running():
        time.sleep(0.2)
    return rows, s


if __name__ == "__main__":
    main()
