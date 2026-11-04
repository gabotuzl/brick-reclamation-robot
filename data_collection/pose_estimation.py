import mujoco
import time
import numpy as np
from PIL import Image

from sim.viewer import run_viewer
from sim.objects import add_bricks, drop_brick, add_camera, add_gripper, look_at
from sim.camera import overview_camera_snapshot, brick_labels_pose_estimator

SCENE = "assets/universal_robots_ur10e/scene.xml" 
GRIPPER = "assets/onrobot_2fg14/2fg14.xml"
N_BRICKS = 50               # Number of bricks in total
PILE_CENTER = [0.6, 0.0]    # Position where the brick pile will form
MAX_TILT = 180               # Max degrees of tilt allowed for each brick
MAX_OFFSET = 0.1           # Max meters of XY offset for each brick

N_EPISODES = 1000              # Number of episodes to collect data from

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
        data.ctrl[model.actuator("gripper/fingers_actuator").id] = 0.105     # reset zeroes ctrl: open the 2FG14 fully (opening in metres)

        # Builds the pile of bricks
        build_pile(model, data)

        # Takes pictures with overview camera. The position of the camera is changed to increase amount of data with less compute
        for view in range(5):
            randomize_camera(model, cam_id)

            # Overview camera takes a picture and saves the depth as well
            mujoco.mj_forward(model, data)
            rgb, depth = overview_camera_snapshot(data, renderer)
            Image.fromarray(rgb).save(f"data/pose_estimation/overview_camera/rgb_overview_{episode}_{view}.png")
            np.save(f"data/pose_estimation/depth/depth_overview_{episode}_{view}", depth)

            # Bricks are labeled from the overview camera's picture, and saved
            save_path = f'data/pose_estimation/brick_labels/labels_{episode}_{view}'
            brick_labels_pose_estimator(model, data, renderer, N_BRICKS, save_path)

        if episode % 10 == 0:
            print(f"episode: {episode}, data collected: {episode * 5}")

