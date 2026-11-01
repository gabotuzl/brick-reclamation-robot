import mujoco
import time
import numpy as np
from PIL import Image

from sim.viewer import run_viewer
from sim.objects import add_bricks, drop_brick, add_camera, add_gripper, look_at
from sim.camera import wrist_camera_snapshot, brick_labels_wrist_classifier
from sim.robot_movement import teleport_to_brick

SCENE = "assets/universal_robots_ur10e/scene.xml" 
GRIPPER = "assets/robotiq_2f85/2f85.xml"
N_BRICKS = 50               # Number of bricks in total
PILE_CENTER = [0.6, 0.0]    # Position where the brick pile will form
MAX_TILT = 180               # Max degrees of tilt allowed for each brick
MAX_OFFSET = 0.1           # Max meters of XY offset for each brick

N_EPISODES = 5              # Number of episodes to collect data from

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

def randomize_camera(model, cam_id, target=(*PILE_CENTER, 0.0)):
    pos = np.array(target) + [np.random.uniform(-0.2, 0.2), np.random.uniform(-1.0, 1.0), np.random.uniform(1.3, 1.8)]
    model.cam_pos[cam_id] = pos
    model.cam_quat[cam_id] = look_at(pos, target)

def build_pile(model, data):
    # Drops bricks in pile
    drop_brick_tick = Every(5)
    for i in range(N_BRICKS):
        while not drop_brick_tick(data.time):
            mujoco.mj_step(model, data)

        drop_brick(data, i)
    
    for _ in range(int(1 / model.opt.timestep)):
        mujoco.mj_step(model, data) # allows time for the pile to settle
        

if __name__ == '__main__':
    # Loading the scene
    spec = mujoco.MjSpec.from_file(SCENE)
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC      # true round friction cone instead of the default pyramid approximation
    spec.option.impratio = 10                              # friction 10x stiffer than normal contact, so bricks resist sliding

    # Adds the objects into the scene
    add_bricks(spec, n_bricks=N_BRICKS, perfect_bricks=False)
    add_camera(spec, "overview", pos=[0.5, -1.0, 1.5], target=[0.5, 0.0, 0.0])
    add_camera(spec, "wrist_cam", pos=[0, 0.1, 0], target=[0, 0.3, 0], parent="wrist_3_link")
    add_gripper(spec, GRIPPER)

    # Compiling the model and setting up the data object
    model = spec.compile()
    data = mujoco.MjData(model)

    # Loading the renderer, this is to be able to take pictures later on
    renderer = mujoco.Renderer(model, height=480, width=640)

    # Setting the arm in a position that is out of the way, just in case. UR10e has 6 joints
    data.ctrl[:6] = [0, -1.3, 0, 0, 0, 0]

    # Setting up the ticks for the components in the simulator
    drop_brick_tick = Every(5)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
    
    
    for episode in range(N_EPISODES):
        mujoco.mj_resetData(model, data)        # bricks back to their parked spots, time = 0

        # Builds the pile of bricks
        build_pile(model, data)

        # Chooses 5 brick in the pile and moves towards them, pointing the wrist camera at the current brick

        chosen = [np.random.choice(np.arange(N_BRICKS - 10, N_BRICKS)) for _ in range(5)]  # Picks from 10 bricks which were dropped the last (better chance of being visible in the pile)

        for i, brick_number in enumerate(chosen):
            q = teleport_to_brick(model, data, data.body(f"brick_body_{brick_number}").xpos) # Teleports arm to wherever it needs to be to take the picture

            # Wrist camera takes a picture and saves
            mujoco.mj_forward(model, data)
            rgb = wrist_camera_snapshot(data, renderer)
            Image.fromarray(rgb).save(f"data/classification/wrist/images/ep{episode}_brick{i}.png")

            # Bricks are labeled from the wrist camera's picture, and saved
            save_path = f'data/classification/wrist/labels/ep{episode}_brick{i}'
            brick_labels_wrist_classifier(model, data, renderer, brick_number, save_path)

        if episode % 10 == 0:
            print(f"episode: {episode}, data collected: {episode * 5}")

