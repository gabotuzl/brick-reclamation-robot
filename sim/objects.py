import mujoco
import mujoco.viewer
import numpy as np
import time


def add_blocks(spec, n_blocks=20, brick_dim=[0.190, 0.090, 0.057], brick_mass=2.04):
    """ Creates blocks into the scene and places them away from the center, this is so that the model doesn't have to be recompiled when creating the pile."""
    # Creating the blocks in the scene. The block's position is set so they are born away from the scene, and later they will be teleported
    for i in range(n_blocks):
        # Creating the child body under the parent worldbody. 
        body = spec.worldbody.add_body(name=f'block_{i}', pos=[-4, -0.4 + 0.4 * i, max(brick_dim)]) 
        body.add_freejoint(name=f"block_{i}") # Setting their degrees of freedom to be 6 (free joint)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=brick_dim, mass=brick_mass, condim=4, rgba=[*np.random.rand(3), 1]) # Giving them a brick shape and properties

def random_tilt(max_tilt=180):
    """ Gets a random tilt for the block and returns it in quaternions because MuJoCo uses them."""
    # Getting a random axis and normalizing it
    axis = np.random.randn(3)
    axis /= np.linalg.norm(axis)
    # Getting a random angle for the block tilt
    angle = np.deg2rad(np.random.uniform(0, max_tilt))
    return [np.cos(angle / 2), *(np.sin(angle / 2) * axis)] # Converting axis-angle into quaaternions and returning

def drop_block(data, i, brick_dim=[0.190, 0.090, 0.057], pile_center=[0.6, 0.0], max_offset=0.1):
    """ Moves block to the pile's center and drops it with a random pose """ 
    top = max([data.body(f"block_{j}").xpos[2] for j in range(i)], default=0) # Checks every block's Z position and finds which one is the highest in the pile
    xy = np.array(pile_center) + np.random.uniform(-max_offset, max_offset, 2) # Chooses a random XY position offset from the pile's center

    block_joint = data.joint(f"block_{i}")      # Selecting the i block's joint
    
    # Setting the block's position (qpos) and setting its velocities (qvel, set to 0)
    block_joint.qpos[:] = [*xy, top + max(brick_dim), *random_tilt()] # x y z qw qx qy qz
    block_joint.qvel[:] = 0 #vx vy vz wx wy wz

