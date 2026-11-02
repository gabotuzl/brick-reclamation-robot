import mujoco
import numpy as np

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

# Elbow up, wrist pointing down. The IK always starts from this pose (turned to face the
# brick), so it always finds the elbow-up solution instead of one with the elbow in the pile.
READY = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])


def solve_ik(model, start_q, target_pos, target_mat, camera="wrist_cam", iters=500):
    """Joint angles q that put the camera at target_pos with orientation target_mat (3x3),
    starting the search from start_q. Works on a scratch copy, so nothing in the scene moves."""
    d = mujoco.MjData(model)
    qadr = [model.joint(j).qposadr[0] for j in ARM_JOINTS]
    dadr = [model.joint(j).dofadr[0] for j in ARM_JOINTS]
    d.qpos[qadr] = start_q
    cam = model.camera(camera).id
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    q_target, q_cam, q_diff, rot_err = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q_target, target_mat.flatten())

    for _ in range(iters):
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        mujoco.mj_camlight(model, d)                         # cameras aren't updated by mj_kinematics
        pos_err = target_pos - d.cam_xpos[cam]
        mujoco.mju_mat2Quat(q_cam, d.cam_xmat[cam])
        mujoco.mju_negQuat(q_cam, q_cam)
        mujoco.mju_mulQuat(q_diff, q_target, q_cam)          # rotation still needed
        mujoco.mju_quat2Vel(rot_err, q_diff, 1.0)
        err = np.concatenate([pos_err, rot_err])
        if np.linalg.norm(err) < 1e-5:
            break
        mujoco.mj_jac(model, d, jacp, jacr, d.cam_xpos[cam], model.cam_bodyid[cam])
        J = np.vstack([jacp, jacr])[:, dadr]                 # only the 6 arm joints
        step = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
        d.qpos[qadr] += step * min(1.0, 0.2 / np.linalg.norm(step))   # small steps, no wild jumps
    return d.qpos[qadr].copy()


def ready_pose_facing(model, target_pos, camera="wrist_cam"):
    """READY, with the base turned so the camera is on the same side as the target."""
    d = mujoco.MjData(model)
    for name, qi in zip(ARM_JOINTS, READY):
        d.qpos[model.joint(name).qposadr[0]] = qi
    mujoco.mj_kinematics(model, d)
    mujoco.mj_camlight(model, d)
    base = d.xpos[model.body("shoulder_link").id]           # on the base's rotation axis
    cam = d.cam_xpos[model.camera(camera).id]
    turn = np.arctan2(*(target_pos - base)[1::-1]) - np.arctan2(*(cam - base)[1::-1])
    q = READY.copy()
    q[0] += (turn + np.pi) % (2 * np.pi) - np.pi            # shortest way round
    return q

def teleport_to_brick(model, data, brick_pos, distance=0.40, camera="wrist_cam"):
    """Put the arm so the wrist camera is `distance` above brick_pos, looking straight down.
    brick_pos: the true position (data.body(f"brick_body_{i}").xpos) or the pose estimator's estimate."""
    target_pos = np.asarray(brick_pos) + [0, 0, distance]
    target_mat = np.eye(3)        # camera axes = world axes: it looks along -z, i.e. straight down
    q = solve_ik(model, ready_pose_facing(model, target_pos, camera), target_pos, target_mat, camera)

    for name, qi in zip(ARM_JOINTS, q):
        j = model.joint(name)
        data.qpos[j.qposadr[0]] = qi
        data.qvel[j.dofadr[0]] = 0
    for a in range(model.nu):                                # motors hold the new pose
        if model.joint(model.actuator_trnid[a, 0]).name in ARM_JOINTS:
            data.ctrl[a] = data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]]
    mujoco.mj_forward(model, data)

    miss = np.linalg.norm(data.cam_xpos[model.camera(camera).id] - target_pos)
    if miss > 0.001:
        print(f"teleport_to_brick: camera {miss * 1000:.0f} mm from target, brick probably out of reach")
    return q

def enable_gravity_compensation(spec, base="base"):
    """Cancel gravity on the arm so the motors don't sag (about 1 cm otherwise). Only needed for
    driving. Must be called on the spec before compiling: MuJoCo ignores it if switched on later."""
    arm = spec.body(base)
    for body in [arm] + list(arm.find_all(mujoco.mjtObj.mjOBJ_BODY)):
        body.gravcomp = 1.0
 
 
def move_arm(model, data, q, duration=1.5, settle=0.3):
    """Drive the arm's motors from where they are now to joint angles q, smoothly."""
    acts = [a for a in range(model.nu) if model.joint(model.actuator_trnid[a, 0]).name in ARM_JOINTS]
    start = data.ctrl[acts].copy()
    n = int(duration / model.opt.timestep)
    for k in range(1, n + 1):
        s = k / n
        s = s * s * (3 - 2 * s)                              # smooth start and stop
        data.ctrl[acts] = start + s * (np.asarray(q) - start)
        mujoco.mj_step(model, data)
    mujoco.mj_step(model, data, nstep=int(settle / model.opt.timestep))
 
 
def drive_to_brick(model, data, brick_pos, distance=0.40, camera="wrist", safe_z=0.8, duration=1.5):
    """Like teleport_to_brick, but drives there with the motors along a path that stays clear of
    the pile: up to safe_z, across at that height, then straight down. Ends in the same pose."""
    down = np.eye(3)                                         # camera looking straight down
    cam = data.cam_xpos[model.camera(camera).id].copy()
    target = np.asarray(brick_pos) + [0, 0, distance]
    waypoints = [[cam[0], cam[1], max(cam[2], safe_z)],      # 1. lift
                 [target[0], target[1], safe_z],              # 2. travel above the brick
                 target]                                      # 3. descend
    for wp in waypoints:
        wp = np.asarray(wp, float)
        q = solve_ik(model, ready_pose_facing(model, wp, camera), wp, down, camera)
        move_arm(model, data, q, duration)
 
    miss = np.linalg.norm(data.cam_xpos[model.camera(camera).id] - target)
    if miss > 0.002:
        print(f"drive_to_brick: camera {miss * 1000:.0f} mm from target, brick probably out of reach")
    return q