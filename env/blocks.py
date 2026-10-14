import mujoco
import mujoco.viewer
import numpy as np
import time

SCENE = "models/universal_robots_ur10e/scene.xml" # Robot arm scene
N_BLOCKS = 20               # Number of blocks in total
HALF = 0.02                 # Half size of blocks 
PILE_CENTER = [0.6, 0.0]    # Position where the block pile will form
MAX_TILT = 180               # Max degrees of tilt allowed for each block
MAX_OFFSET = 0.1           # Max meters of XY offset for each block
DROP_EVERY = 0.1            # Sim time in seconds in between drops. This is to not spawn a whole pile at once.
BRICK_DIM = [0.190, 0.090, 0.057] # Standard modular brick dimensions in meters, for Canada 
BRICK_MASS = 2.04           # Standard mass of a brick


def random_tilt():
    """ Gets a random tilt for the block and returns it in quaternions because MuJoCo uses them."""
    # Getting a random axis and normalizing it
    axis = np.random.randn(3)
    axis /= np.linalg.norm(axis)
    # Getting a random angle for the block tilt
    angle = np.deg2rad(np.random.uniform(0, MAX_TILT))
    return [np.cos(angle / 2), *(np.sin(angle / 2) * axis)] # Converting axis-angle into quaaternions and returning

def drop(i):
    """ Moves block to the pile's center and drops it with a random pose """ 
    top = max([data.body(f"block_{j}").xpos[2] for j in range(i)], default=0) # Checks every block's Z position and finds which one is the highest in the pile
    xy = np.array(PILE_CENTER) + np.random.uniform(-MAX_OFFSET, MAX_OFFSET, 2) # Chooses a random XY position offset from the pile's center

    block_joint = data.joint(f"block_{i}")      # Selecting the i block's joint
    
    # Setting the block's position (qpos) and setting its velocities (qvel, set to 0)
    block_joint.qpos[:] = [*xy, top + max(BRICK_DIM), *random_tilt()] # x y z qw qx qy qz
    block_joint.qvel[:] = 0 #vx vy vz wx wy wz


# Loading the scene
spec = mujoco.MjSpec.from_file(SCENE)

# Creating the blocks in the scene. The block's position is set so they are born away from the scene, and later they will be teleported
for i in range(N_BLOCKS):
    # Creating the child body under the parent worldbody. 
    body = spec.worldbody.add_body(name=f'block_{i}', pos=[-1, -0.4 + 0.1 * i, max(BRICK_DIM)]) 
    body.add_freejoint(name=f"block_{i}") # Setting their degrees of freedom to be 6 (free joint)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=BRICK_DIM, mass=BRICK_MASS, condim=4, rgba=[*np.random.rand(3), 1]) # Giving them a brick shape and properties

# Compiling and setting up the data object
model = spec.compile()
data = mujoco.MjData(model)

# Setting the arm in a position that is out of the way, just in case. UR10e has 6 joints
data.ctrl[:6] = [0, -1.3, 0, 0, 0, 0]

# Running the simulator to see the arm with the blocks
dt = 1.0 / 60.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    next_block = 0
    first_drop = 1.0
    while viewer.is_running():
        start = time.perf_counter()

        if next_block < N_BLOCKS and data.time >= first_drop + next_block * DROP_EVERY:
            drop(next_block)
            next_block += 1

        mujoco.mj_step(model, data)
        viewer.sync()

        remaining = dt - (time.perf_counter() - start)
        if remaining > 0:
            time.sleep(remaining)