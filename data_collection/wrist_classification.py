import mujoco
import time
import numpy as np
from PIL import Image

from sim.viewer import run_viewer
from sim.objects import add_bricks, drop_brick, add_camera, add_gripper, look_at
from sim.camera import wrist_camera_snapshot, brick_labels_wrist_classifier
from sim.robot_movement import teleport_to_brick
from config import CONFIG

SCENE = CONFIG.scene_path
GRIPPER = CONFIG.gripper_path
N_BRICKS = 50               # Number of bricks in total
PILE_CENTER = [0.6, 0.0]    # Position where the brick pile will form
MAX_TILT = 180               # Max degrees of tilt allowed for each brick
MAX_OFFSET = 0.1           # Max meters of XY offset for each brick

N_EPISODES = 1000           # Number of episodes to collect data from
PREGRASP_DISTANCE = CONFIG.pregrasp_distance    # Metres from the brick's centre to the gripper's pinch point when the wrist picture is taken
PHOTO_SHIFT = -0.03         # Metres the photo pose is shifted along the brick's length, away from the camera's side
                            # (negative: toward it). Positive moves the brick up in the image, negative down. With
                            # PREGRASP_DISTANCE these centre the brick's face vertically while keeping it clear of the gripper
MAX_FACE_TILT = 60          # Max degrees between the brick's big face normal and straight up for it to count as flat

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

def overview_pixels(model, data, renderer):
    """How many pixels of each brick the overview camera sees (its visual geoms, defect included), indexed by brick number."""
    renderer.update_scene(data, camera='overview')
    renderer.enable_segmentation_rendering()
    seg = renderer.render()[:, :, 0]
    renderer.disable_segmentation_rendering()
    ids, counts = np.unique(seg, return_counts=True)
    per_geom = dict(zip(ids.tolist(), counts.tolist()))
    pixels = []
    for b in range(N_BRICKS):
        vis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"brick_vis_{b}")
        defect = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"brick_defect_{b}")   # -1 for good bricks
        pixels.append(per_geom.get(vis, 0) + (per_geom.get(defect, 0) if defect >= 0 else 0))
    return pixels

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
    # Off-axis, beside the 2FG14 body (8.5 cm from the tool axis, 7 cm out from the flange), aimed past the fingertips:
    # the fingertips show at the bottom corners, and it clears a brick held flat by ~5 cm
    add_camera(spec, "wrist_cam", pos=[0, 0.17, 0.085], target=[0, 0.36, 0], parent="wrist_3_link")
    add_gripper(spec, GRIPPER)

    # Compiling the model and setting up the data object
    model = spec.compile()
    data = mujoco.MjData(model)

    # Near clip is znear * model extent, and the parked bricks make the extent ~20 m (a 0.2 m near clip, which hides
    # the gripper). This pins it to 2 cm so the gripper always renders.
    model.vis.map.znear = 0.02 / model.stat.extent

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

        # The 5 bricks the overview camera sees best (most pixels), as the real robot would pick the bricks the pose
        # estimator sees clearly: these are the exposed ones on top of the pile. Only bricks lying roughly flat (big face
        # within MAX_FACE_TILT of straight up): in the real procedure the photo is taken once the brick is ready to grasp,
        # so a brick on its side would already have been knocked flat; this stands in for that step.
        pixels = overview_pixels(model, data, renderer)
        flat = [b for b in range(N_BRICKS)
                if abs(data.body(f"brick_body_{b}").xmat[8]) >= np.cos(np.radians(MAX_FACE_TILT))]   # xmat[8]: z of the brick's z axis
        chosen = sorted((b for b in flat if pixels[b] > 0), key=lambda b: -pixels[b])[:5]

        for i, brick_number in enumerate(chosen):
            # Gripper approaches along the normal of the brick's upward big face, jaws across its width. The wrist camera
            # sits on the side of the brick's -x axis (+x if the brick is upside down); shifting the pose along the other way
            # moves the brick up in the image, toward it moves the brick down (see PHOTO_SHIFT).
            body = data.body(f"brick_body_{brick_number}")
            away_from_camera = np.sign(body.xmat[8]) * body.xmat.reshape(3, 3)[:, 0]
            q = teleport_to_brick(model, data, body.xpos + PHOTO_SHIFT * away_from_camera, body.xmat, distance=PREGRASP_DISTANCE)

            # Wrist camera takes a picture and saves
            mujoco.mj_forward(model, data)
            rgb = wrist_camera_snapshot(data, renderer)
            Image.fromarray(rgb).save(f"data/classification/wrist/images/ep{episode}_brick{i}.png")

            # Bricks are labeled from the wrist camera's picture, and saved
            save_path = f'data/classification/wrist/labels/ep{episode}_brick{i}'
            brick_labels_wrist_classifier(model, data, renderer, brick_number, save_path)

        if episode % 10 == 0:
            print(f"episode: {episode}, data collected: {episode * 5}")

