import mujoco
import time
from sim.viewer import run_viewer
from sim.objects import add_blocks, drop_block, add_camera
from PIL import Image

SCENE = "assets/universal_robots_ur10e/scene.xml" 
N_BLOCKS = 50               # Number of blocks in total
PILE_CENTER = [0.6, 0.0]    # Position where the block pile will form
MAX_TILT = 180               # Max degrees of tilt allowed for each block
MAX_OFFSET = 0.1           # Max meters of XY offset for each block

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
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC      # true round friction cone instead of the default pyramid approximation
    spec.option.impratio = 10                              # friction 10x stiffer than normal contact, so bricks resist sliding

    # Adds the objects into the scene
    add_blocks(spec, n_blocks=N_BLOCKS, perfect_bricks=False)
    add_camera(spec, "overview", pos=[0.5, -1.0, 2.0], target=[0.5, 0.0, 0.0])
    add_camera(spec, "wrist_cam", pos=[0, 0.1, 0], target=[0, 0.3, 0], parent="wrist_3_link")

    import os
    print("cwd:         ", os.getcwd())
    print("modelfiledir:", spec.modelfiledir)
    print("meshdir:     ", spec.meshdir)

    # Compiling the model and setting up the data object
    model = spec.compile()
    data = mujoco.MjData(model)

    # Loading the renderer, this is to be able to take pictures later on
    renderer = mujoco.Renderer(model, height=480, width=640)

    # Setting the arm in a position that is out of the way, just in case. UR10e has 6 joints
    data.ctrl[:6] = [0, -1.3, 0, 0, 0, 0]

    # Setting up the ticks for the components in the simulator
    drop_block_tick = Every(5)
    next_block = 0 

    control_tick = Every(100)
    picture_tick = Every(2)
    
    c=0 # TODO DELETE THIS LATER, it's for testing

    for _ in run_viewer(model,data):

        if next_block < N_BLOCKS and drop_block_tick(data.time):
            drop_block(data, next_block)
            next_block += 1

        if picture_tick(data.time):
            renderer.update_scene(data, camera='overview')
            rgb_overview = renderer.render()
            Image.fromarray(rgb_overview).save(f"images/overview_{c}.png")

            renderer.update_scene(data, camera='wrist_cam')
            rgb_wrist = renderer.render()
            Image.fromarray(rgb_wrist).save(f"images/wrist_cam_{c}.png")

            c+=1

        
