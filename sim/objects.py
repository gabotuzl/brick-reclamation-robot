import mujoco
import mujoco.viewer
import numpy as np
import time

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]   # sim/ -> repo root
BRICK_DIR = PROJECT_DIR / "assets" / "objects" / "brick_mesh"

def add_bricks(spec, perfect_bricks=False, n_bricks=50):
    """ Creates bricks into the scene and places them away from the center, this is so that the model doesn't have to be recompiled when creating the pile."""
    # Loads all of the meshes to be used in spawning the bricks
    for i in range(6): # Amount of meshes available
        spec.add_mesh(name=f'brick_mesh_{i}', file=f'{BRICK_DIR}/brick_mesh_{i}.obj')

    # Creating the bricks (all perfect) in the scene. The brick's position is set so they are born away from the scene, and later they will be teleported
    if perfect_bricks:
        for i in range(n_bricks):
            # Creating the child body under the parent worldbody. 
            body = spec.worldbody.add_body(name=f'brick_body_{i}', pos=[-4, -0.4 + 0.4 * i, 0.3]) 
            body.add_freejoint(name=f"brick_joint_{i}") # Setting their degrees of freedom to be 6 (free joint)
            body.add_geom(        
                name=f'brick_geom_{i}',
                type=mujoco.mjtGeom.mjGEOM_MESH, 
                meshname='brick_mesh_0',
                density=2092.95, 
                condim=4, 
                friction=[1.2, 0.02, 0.0001], # High friction (sliding, torsional, rolling)
                rgba=[188/255, 74/255, 60/255, 1]) 
    else:
        for i in range(n_bricks):
            
            # Chooses a random brick mesh to load in, 50% of the time it will be a standard unbroken brick
            k = np.random.choice([0, 1, 2, 3, 4, 5], p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.1])

            body = spec.worldbody.add_body(name=f'brick_body_{i}', pos=[-4, -0.4 + 0.4 * i, 0.3]) 
            body.add_freejoint(name=f"brick_joint_{i}")
            body.add_geom(
                name=f'brick_geom_{i}',
                type=mujoco.mjtGeom.mjGEOM_MESH, 
                meshname=f'brick_mesh_{k}',
                density=2092.95, 
                condim=4, 
                friction=[1.2, 0.02, 0.0001],
                rgba=[188/255, 74/255, 60/255, 1]) 

    return body


def random_tilt(max_tilt=180):
    """ Gets a random tilt for the brick and returns it in quaternions because MuJoCo uses them."""
    # Getting a random axis and normalizing it
    axis = np.random.randn(3)
    axis /= np.linalg.norm(axis)
    # Getting a random angle for the brick tilt
    angle = np.deg2rad(np.random.uniform(0, max_tilt))
    return [np.cos(angle / 2), *(np.sin(angle / 2) * axis)] # Converting axis-angle into quaaternions and returning

def drop_brick(data, i, brick_dim=[0.190, 0.090, 0.057], pile_center=[0.6, 0.0], max_offset=0.1):
    """ Moves brick to the pile's center and drops it with a random pose """ 
    top = max([data.body(f"brick_body_{j}").xpos[2] for j in range(i)], default=0) # Checks every brick's Z position and finds which one is the highest in the pile
    xy = np.array(pile_center) + np.random.uniform(-max_offset, max_offset, 2) # Chooses a random XY position offset from the pile's center

    brick_joint = data.joint(f"brick_joint_{i}")      # Selecting the i brick's joint
    
    # Setting the brick's position (qpos) and setting its velocities (qvel, set to 0)
    brick_joint.qpos[:] = [*xy, top + max(brick_dim), *random_tilt()] # x y z qw qx qy qz
    brick_joint.qvel[:] = 0 #vx vy vz wx wy wz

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
    gripper = mujoco.MjSpec.from_file(gripper_path)
    site = spec.site("attachment_site")     # The UR10e flange attachment site
    site.attach_body(gripper.body("base_mount"), "gripper/", "")