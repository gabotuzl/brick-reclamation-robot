import mujoco
import time
from sim.viewer import run_viewer
from sim.objects import add_blocks, drop_block

SCENE = "assets/universal_robots_ur10e/scene.xml" # Robot arm scene
N_BLOCKS = 20               # Number of blocks in total
PILE_CENTER = [0.6, 0.0]    # Position where the block pile will form
MAX_TILT = 180               # Max degrees of tilt allowed for each block
MAX_OFFSET = 0.1           # Max meters of XY offset for each block
BRICK_DIM = [0.190, 0.090, 0.057] # Standard modular brick dimensions in meters, for Canada 
BRICK_MASS = 2.04           # Standard mass of a brick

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


if __name__ == '__main__':
    # Loading the scene
    spec = mujoco.MjSpec.from_file(SCENE)

    # Adds the objects into the scene
    add_blocks(spec, n_blocks=N_BLOCKS, brick_dim=BRICK_DIM, brick_mass=BRICK_MASS)

    # Compiling the model and setting up the data object
    model = spec.compile()
    data = mujoco.MjData(model)

    # Setting the arm in a position that is out of the way, just in case. UR10e has 6 joints
    data.ctrl[:6] = [0, -1.3, 0, 0, 0, 0]

    # Setting up the ticks for the components in the simulator
    drop_block_tick = Every(10)
    next_block = 0 

    control_tick = Every(100)

    for _ in run_viewer(model,data):

        if next_block < N_BLOCKS and drop_block_tick(data.time):
            drop_block(data, next_block)
            next_block += 1
