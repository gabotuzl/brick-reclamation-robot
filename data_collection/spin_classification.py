import os
import mujoco
import numpy as np
from PIL import Image

from sim.objects import add_bricks, add_camera, add_gripper, drop_brick
from sim.camera import brick_labels_wrist_classifier
from sim.robot_movement import solve_ik, ready_pose_facing, ARM_JOINTS

SCENE = "assets/universal_robots_ur10e/scene.xml"
GRIPPER = "assets/onrobot_2fg14/2fg14.xml"
OUT = "data/classification/overview"

N_EPISODES = 10             # Each episode loads a new random set of library bricks
N_PILE = 50                 # Bricks dropped into a pile, only there as the background behind the presented brick
N_PRESENTED = 50            # Other bricks per episode; every one of them is presented to the overview camera
N_VIEWS = 12                # Pictures per brick, one after every SPIN_STEP of the wrist
SPIN_STEP = 30              # Degrees the wrist turns between pictures

PRESENT_DISTANCE = 0.4      # Metres from the overview camera to the presented brick, along the camera's line of sight
                            # (0.3 is just out of the UR10e's reach; at 0.4 the brick is ~170 x 190 px of the 640 x 480 image)
PRESENT_TILT = 45           # Degrees between the gripper's axis and the line of sight: the brick's far big face and its
                            # sides come past the camera as the wrist turns (the face against the palm is never seen)
MAX_LENGTH_OFFSET = 0.03    # Grasp not exactly at the brick's centre: up to this many metres along its length...
MAX_DEPTH_OFFSET = 0.005    # ...and this many metres deeper/shallower between the pads


def build_pile(model, data, n, interval=0.2, settle=1.0):
    """Drop bricks 0..n-1 into the pile one at a time, every `interval` seconds, then let it settle."""
    for i in range(n):
        while data.time < i * interval:
            mujoco.mj_step(model, data)
        drop_brick(data, i)
    mujoco.mj_step(model, data, nstep=int((interval + settle) / model.opt.timestep))


def presentation_pose(model, data):
    """Arm joint angles that hold the gripper's pinch point PRESENT_DISTANCE in front of the overview camera, with the
    gripper's axis PRESENT_TILT degrees off the line of sight (tilted down) and the jaws horizontal."""
    cam = data.camera("overview")
    look = -cam.xmat.reshape(3, 3)[:, 2]                     # cameras look along their -z
    target = cam.xpos + PRESENT_DISTANCE * look
    to_cam = -look
    down = np.array([0.0, 0.0, -1.0])
    down = down - to_cam * (down @ to_cam)
    down /= np.linalg.norm(down)
    tilt = np.radians(PRESENT_TILT)
    approach = np.cos(tilt) * to_cam + np.sin(tilt) * down   # fingertips point roughly at the camera
    jaw = np.cross(approach, [0.0, 0.0, 1.0])
    jaw /= np.linalg.norm(jaw)
    target_mat = np.column_stack([jaw, np.cross(approach, jaw), approach])   # gripper: x = jaws, z = approach
    q = solve_ik(model, ready_pose_facing(model, target), target, target_mat, site="gripper/pinch")
    return q, target


def random_grasp(model, brick, rng):
    """How brick number `brick` sits in the gripper, flat across its width: its position and orientation in the
    gripper's base frame, and the finger joint position that puts the pads on its sides. Random: which big face is
    against the palm, which end points which way, and a small offset from the brick's centre."""
    g = model.geom(f"brick_geom_{brick}")
    mesh = model.mesh(int(g.dataid[0]))
    verts = model.mesh_vert[mesh.vertadr[0]: mesh.vertadr[0] + mesh.vertnum[0]]
    geom_rot = np.zeros(9)
    mujoco.mju_quat2Mat(geom_rot, model.geom_quat[g.id])
    verts = model.geom_pos[g.id] + verts @ geom_rot.reshape(3, 3).T   # in the brick body's frame
    lo, hi = verts.min(0), verts.max(0)                      # brick axes: x = length, y = width, z = thickness

    # Brick axes in the gripper frame (x = jaw axis, z = approach): width across the jaws, thickness along the approach
    y = rng.choice([-1, 1]) * np.array([1.0, 0.0, 0.0])
    z = rng.choice([-1, 1]) * np.array([0.0, 0.0, 1.0])
    rot = np.column_stack([np.cross(y, z), y, z])

    pinch = model.site_pos[model.site("gripper/pinch").id]  # pinch point in the gripper's base frame
    offset = [rng.uniform(-MAX_LENGTH_OFFSET, MAX_LENGTH_OFFSET), 0.0, rng.uniform(-MAX_DEPTH_OFFSET, MAX_DEPTH_OFFSET)]
    pos = pinch + rot @ offset - rot @ ((lo + hi) / 2)       # brick body origin, so its centre lands at pinch + offset

    finger = np.clip(((hi - lo)[1] - 0.055) / 2, 0.0, 0.025) # 2FG14 opening = 55 mm + 2 x finger travel
    return pos, rot, finger


def place_brick(model, data, brick, pos, rot):
    """Put brick number `brick` in the gripper, at pos/rot in the gripper's base frame."""
    base = data.body("gripper/base_link")
    base_rot = base.xmat.reshape(3, 3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (base_rot @ rot).flatten())
    joint = data.joint(f"brick_joint_{brick}")
    joint.qpos[:] = [*(base.xpos + base_rot @ pos), *quat]
    joint.qvel[:] = 0


if __name__ == '__main__':
    os.makedirs(f"{OUT}/images", exist_ok=True)
    os.makedirs(f"{OUT}/labels", exist_ok=True)
    rng = np.random.default_rng()

    for episode in range(N_EPISODES):
        # A new random set of library bricks every episode (add_bricks picks them when building the model)
        spec = mujoco.MjSpec.from_file(SCENE)
        add_bricks(spec, n_bricks=N_PILE + N_PRESENTED, perfect_bricks=False)   # 0..N_PILE-1: pile, the rest: presented
        add_camera(spec, "overview", pos=[0.5, -1.0, 1.5], target=[0.5, 0.0, 0.0])
        add_camera(spec, "wrist_cam", pos=[0, 0.17, 0.085], target=[0, 0.36, 0], parent="wrist_3_link")   # same robot as classification.py (the IK's start pose uses it)
        add_gripper(spec, GRIPPER)
        model = spec.compile()
        data = mujoco.MjData(model)
        model.vis.map.znear = 0.02 / model.stat.extent       # parked bricks make the default near clip ~0.2 m
        renderer = mujoco.Renderer(model, height=480, width=640)

        mujoco.mj_forward(model, data)
        q_present, target = presentation_pose(model, data)
        qadr = [model.joint(j).qposadr[0] for j in ARM_JOINTS]
        fingers = [model.joint(f"gripper/{s}_finger_joint").qposadr[0] for s in ("right", "left")]

        # Pile in the background: the arm waits in the presentation pose (out of the way) while the pile is built
        data.qpos[qadr] = q_present
        arm_acts = [a for a in range(model.nu) if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                    and model.joint(model.actuator_trnid[a, 0]).name in ARM_JOINTS]   # (the gripper's actuator drives a tendon)
        data.ctrl[arm_acts] = q_present
        build_pile(model, data, N_PILE)
        parked = data.qpos.copy()                             # pile settled, presented bricks still parked
        data.qpos[qadr] = q_present
        mujoco.mj_kinematics(model, data)
        miss = np.linalg.norm(data.site("gripper/pinch").xpos - target)
        if miss > 0.001:
            print(f"presentation pose is {miss * 1000:.0f} mm off: PRESENT_DISTANCE is probably out of the arm's reach")

        for k in range(N_PRESENTED):
            brick = N_PILE + k
            pos, rot, finger = random_grasp(model, brick, rng)
            start = rng.uniform(0, SPIN_STEP)                # so the views aren't always at the same angles

            for view in range(N_VIEWS):
                # Teleport: arm in front of the camera, wrist turned, fingers on the brick, brick in the gripper.
                # Nothing is simulated from here on: the pile stays as it settled, the other presented bricks parked.
                data.qpos[:] = parked
                data.qpos[qadr] = q_present
                data.qpos[qadr[5]] += np.radians(start + view * SPIN_STEP)   # wrist_3 spins about the gripper's axis
                data.qpos[fingers] = finger
                mujoco.mj_kinematics(model, data)
                place_brick(model, data, brick, pos, rot)
                mujoco.mj_forward(model, data)

                renderer.update_scene(data, camera='overview')
                Image.fromarray(renderer.render()).save(f"{OUT}/images/ep{episode}_brick{k}_view{view}.png")
                brick_labels_wrist_classifier(model, data, renderer, brick, f"{OUT}/labels/ep{episode}_brick{k}_view{view}",
                                              camera='overview')

        renderer.close()
        print(f"episode {episode}: {N_PRESENTED} bricks x {N_VIEWS} views, total: {N_PRESENTED * N_VIEWS * (episode + 1)}")
