import mujoco
import mujoco.viewer
import numpy as np
import time
import json

from pathlib import Path

from config import CONFIG

PROJECT_DIR = Path(__file__).resolve().parents[1]   # sim/ -> repo root
BRICK_DIR = Path(__file__).resolve().parents[1] / "assets" / "bricks"

class Every:
    """True once per period of simulated time. This is to have control over the cycles of every separate component in the simulator"""
    def __init__(self, hz):
        self.period = 1.0 / hz
        self.next = 0.0

    def __call__(self, t):
        if t >= self.next:
            self.next += self.period
            return True
        return False

def add_bricks(spec, perfect_bricks=False, n_bricks=50, p_damaged=0.5):
    """Creates bricks in the scene and places them away from the center, so the model
    doesn't have to be recompiled when creating the pile.
 
    Each brick is one body with three geoms:
      brick_geom_{i}    collision (full.obj): invisible, carries the mass and friction
      brick_vis_{i}     visual, original surface (body.obj): no collision, no mass
      brick_defect_{i}  visual, damaged surface (defect.obj): damaged bricks only
    The whole point of separating the geoms is to be able to label the bricks when it comes to the brick classification task
 
    Returns a list with one entry per spawned brick: which library brick it is and
    whether it's damaged. This would basically be the ground truth for labelling
    """
    library = json.loads((BRICK_DIR / "index.json").read_text())
    good = [b["name"] for b in library if not b["damaged"]]
    damaged = [b["name"] for b in library if b["damaged"]]
 
    loaded = set()   # each library brick's meshes are added only once, even if reused
 
    def load_meshes(name):
        if name in loaded:
            return
        folder = BRICK_DIR / name
        # exact: mass and inertia from the real (dented) shape, not an approximation
        spec.add_mesh(name=f"{name}_full", file=str(folder / "full.obj"),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_EXACT)
        # body.obj / defect.obj are open surfaces: they need shell inertia to compile
        spec.add_mesh(name=f"{name}_body", file=str(folder / "body.obj"),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        if (folder / "defect.obj").exists():
            spec.add_mesh(name=f"{name}_defect", file=str(folder / "defect.obj"),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        loaded.add(name)
 
    spawned = []
    for i in range(n_bricks):
        # 50% of the time a good brick (always good if perfect_bricks)
        is_damaged = (not perfect_bricks) and np.random.random() < p_damaged
        name = np.random.choice(damaged if is_damaged else good) # Chooses a random brick from the assets/bricks/ folder
        load_meshes(name)
 
        body = spec.worldbody.add_body(name=f"brick_body_{i}", pos=[-4, -0.4 + 0.4 * i, 0.3])
        body.add_freejoint(name=f"brick_joint_{i}")
 
        # Physics of the brick, this is using the full.obj (group 3 to hide it visually, alpha 0 to reduce opacity to zero (transparent))
        body.add_geom(
            name=f"brick_geom_{i}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{name}_full",
            density=2092.95,
            condim=4,
            friction=[1.2, 0.02, 0.0001],
            group=3,
            rgba=[1, 1, 1, 0])
 
        # Visual part of the brick: random clay colour per brick, no collision, no mass
        color = np.clip(np.array([188, 74, 60]) / 255 * np.random.uniform(0.8, 1.2, 3), 0, 1)
        body.add_geom(
            name=f"brick_vis_{i}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{name}_body",
            contype=0, conaffinity=0, density=0, group=2,
            rgba=[*color, 1])
        if is_damaged:
            body.add_geom(
                name=f"brick_defect_{i}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=f"{name}_defect",
                contype=0, conaffinity=0, density=0, group=2,
                rgba=[*color, 1])          # same colour: looks like one brick on camera
 
        # Info per brick
        spawned.append({"index": i, "library_brick": str(name), "damaged": bool(is_damaged)})
 
    return spawned


def random_tilt(max_tilt=180):
    """ Gets a random tilt for the brick and returns it in quaternions because MuJoCo uses them."""
    # Getting a random axis and normalizing it
    axis = np.random.randn(3)
    axis /= np.linalg.norm(axis)
    # Getting a random angle for the brick tilt
    angle = np.deg2rad(np.random.uniform(0, max_tilt))
    return [np.cos(angle / 2), *(np.sin(angle / 2) * axis)] # Converting axis-angle into quaaternions and returning

def drop_brick(data, i, brick_dim=[0.190, 0.090, 0.057], pile_center=CONFIG.pile_center, max_offset=0.1):
    """ Moves brick to the pile's center and drops it with a random pose """ 
    top = max([data.body(f"brick_body_{j}").xpos[2] for j in range(i)], default=0) # Checks every brick's Z position and finds which one is the highest in the pile
    xy = np.array(pile_center) + np.random.uniform(-max_offset, max_offset, 2) # Chooses a random XY position offset from the pile's center

    brick_joint = data.joint(f"brick_joint_{i}")      # Selecting the i brick's joint
    
    # Setting the brick's position (qpos) and setting its velocities (qvel, set to 0)
    brick_joint.qpos[:] = [*xy, top + max(brick_dim), *random_tilt()] # x y z qw qx qy qz
    brick_joint.qvel[:] = 0 #vx vy vz wx wy wz

def build_pile(model, data, n_bricks=50):
    # Drops bricks in pile
    drop_brick_tick = Every(5)
    for i in range(n_bricks):
        while not drop_brick_tick(data.time):
            mujoco.mj_step(model, data)

        drop_brick(data, i)
    
    for _ in range(int(1 / model.opt.timestep)):
        mujoco.mj_step(model, data) # allows time for the pile to settle

def look_at(pos, target, up=(0, 0, 1)):
    """Quaternion that points a camera at pos toward target. This is used after the camera is spawned into the scene"""
    pos, target, up = map(np.asarray, (pos, target, up))
    z = pos - target                          # camera looks along -z
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:              # looking straight up/down
        x = np.cross((0, 1, 0), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, y, z]).flatten())
    return quat


def add_camera(spec, name, pos, target, fovy=60, parent=None):
    """Add a camera. parent=None fixes it in the world. The orientation and position of the camera will be dealth with using look_at()"""
    body = spec.worldbody if parent is None else spec.body(parent)
    return body.add_camera(name=name, pos=pos, quat=look_at(pos, target), fovy=fovy)

def add_gripper(spec, gripper_path):
    """Attach the OnRobot 2FG14 to the UR10e flange. Its actuator is 'gripper/fingers_actuator':
    ctrl = target opening between the fingertips in metres, 0.055 (closed) to 0.105 (open)."""
    gripper = mujoco.MjSpec.from_file(gripper_path)
    site = spec.site("attachment_site")     # The UR10e flange attachment site
    site.attach_body(gripper.body("base_link"), "gripper/", "")