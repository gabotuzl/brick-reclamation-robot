import mujoco
import time
import numpy as np
from PIL import Image

from sim.viewer import run_viewer
from sim.objects import add_bricks, drop_brick, add_camera, add_gripper

from sim.camera import overview_camera_snapshot, wrist_camera_snapshot
from sim.robot_movement import teleport_to_brick

SCENE = "assets/universal_robots_ur10e/scene.xml" 
GRIPPER = "assets/onrobot_2fg14/2fg14.xml"
N_BRICKS = 50               # Number of bricks in total
PILE_CENTER = [0.6, 0.0]    # Position where the brick pile will form
MAX_TILT = 180               # Max degrees of tilt allowed for each brick
MAX_OFFSET = 0.1           # Max meters of XY offset for each brick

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
    add_bricks(spec, perfect_bricks=False, n_bricks=50, p_damaged=0.9)
    add_camera(spec, "overview", pos=[0.5, -1.0, 1.5], target=[*PILE_CENTER, 0.0])
    add_camera(spec, "wrist_cam", pos=[0, 0.1, 0], target=[0, 0.3, 0], parent="wrist_3_link")
    add_gripper(spec, GRIPPER)

    # Compiling the model and setting up the data object
    model = spec.compile()
    data = mujoco.MjData(model)

    # Loading the renderer, this is to be able to take pictures later on
    renderer = mujoco.Renderer(model, height=480, width=640)

    # Setting the arm in a position that is out of the way, just in case. UR10e has 6 joints
    data.ctrl[:6] = [0, -1.3, 0, 0, 0, 0]
    data.ctrl[model.actuator("gripper/fingers_actuator").id] = 0.105     # 2FG14: target opening in metres, 0.055 (closed) to 0.105 (open)

    # Setting up the ticks for the components in the simulator
    drop_brick_tick = Every(5)
    next_brick = 0 

    control_tick = Every(100)
    picture_tick = Every(1)
    
    counter=0 # TODO DELETE THIS LATER, it's for testing

    # TODO get a dataset for 
    # TODO Implement wrist camera training scene
    c=1

    for _ in run_viewer(model,data):

        # Drops bricks in pile
        if next_brick < N_BRICKS and drop_brick_tick(data.time):
            drop_brick(data, next_brick)
            next_brick += 1
        
        if next_brick == N_BRICKS and c == 1:

            q = teleport_to_brick(model, data, data.camera('overview').xpos) # Teleports arm to wherever it needs to be to take the picture

            # Wrist camera takes a picture and saves
            mujoco.mj_forward(model, data)
            rgb = wrist_camera_snapshot(data, renderer)
            Image.fromarray(rgb).save(f"wrist_pic.png")

            mujoco.mj_forward(model, data)
            rgb, depth = overview_camera_snapshot(data, renderer)
            Image.fromarray(rgb).save(f"overview_pic.png")
            c+=1


        
