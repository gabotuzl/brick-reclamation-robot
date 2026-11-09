from dataclasses import dataclass, replace
import gymnasium as gym

from objects import add_bricks, add_camera, add_gripper, build_pile
from data_collection.wrist_classification import overview_pixels

@dataclass(frozen=True)
class Stage:
    n_bricks: int = 1
    pose_mode: str = "fixed"      # "fixed" | "planar" | "full6d"
    pose_noise_pos: float = 0.0   # metres
    pose_noise_rot: float = 0.0   # radians
    damaged_frac: float = 0.0
    w_reach: float = 1.0          # same terms every stage, weights vary
    w_lift: float = 1.0

STAGES = [
    Stage(),
    Stage(pose_mode="planar"),
    Stage(pose_mode="full6d", pose_noise_pos=0.003, damaged_frac=0.3),
    Stage(n_bricks=6, pose_mode="full6d", pose_noise_pos=0.005, damaged_frac=0.3, w_reach=0.5),
    Stage(n_bricks=20, pose_mode="full6d", pose_noise_pos=0.008, damaged_frac=0.4, w_reach=0.3),
]


class BrickGraspEnv(gym.Env):

    def __init__(self, seed=None):
        super().__init__()
        np.random.seed(seed) # To make sure every parallel env has a different global np.random seed since some functions don't use self.np_random

        
        # State consists of: 
        # 6 Joint angles --> Normalized by q/ctrlrange to [-1,1]
        # 6 Joint velocities --> Normalized by v/2.09 rad/s for base & shoulder, 3.14 for the rest
        # 1 Gripper opening --> Normalized by mapping [0.055, 0.105] to [-1, 1]
        # 1 Grasp flag --> No need to normalize, it's 1 or 0
        # 3 XYZ of gripper's pinch site --> Normalized by the arm's reach (~1.3m)
        # 6 2 vectors of the gripper's Rot Matrix --> Already normalized
        # 3 Position error gripper vs brick (R_gripper^T @ (p_gripper - p_brick)) --> Normalized by the initial computed pre-grasp offset
        # 6 Rotation error gripper vs brick ((R_gripper^T @ R_grasp)[:, [0, 2]] )--> Already normalized
        # 7 Previous action vector --> Already normalized
        # State values will all be normalized before being handed in as obs 
        self.obs_size = 6 + 6 + 1 + 1 + 3 + 6 + 3 + 6 + 7

        # Setting up the observation space
        self.observation_space = gym.spaces.Dict({
            "image": spaces.Box(0, 255, (84, 84, 3), np.uint8),
            "state": spaces.Box(-CONFIG.obs_clip, CONFIG.obs_clip, (self.obs_size,), np.float32),
        })

        # Will get scaled in step()
        self.action_space = space.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)

        # Setting up the MuJoCo environment and options
        self.spec = mujoco.MjSpec.from_file(SCENE)
        self.spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC      # true round friction cone instead of the default pyramid approximation
        self.spec.option.impratio = 10                              # friction 10x stiffer than normal contact, so bricks resist sliding

        # Adding the objects into the scene
        self.bricks = add_bricks(self.spec, perfect_bricks=False, n_bricks=50, p_damaged=0.5) # self.bricks is a dict of the bricks and their flags
        add_camera(self.spec, "wrist_cam", pos=[0, 0.1, 0], target=[0, 0.3, 0], parent="wrist_3_link")
        add_gripper(self.spec, CONFIG.gripper_path)

        # Compiling the model and setting up the data object
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        # Loading the renderer, this is to be able to take pictures later on. Pics are 84x84 RGB
        self.renderer = mujoco.Renderer(self.model, height=84, width=84)

        # The overview cam renderer is only used to choose the bricks for grasping to emulate the pose estimation choosing
        self.overview_cam = mujoco.Renderer(self.model, height=480, width=640)

        # Setting the arm in a position that is out of the way, and elbow up with wrist down, and gripper open
        self.data.ctrl[:7] = CONFIG.home_config
        self.previous_action = self.data.ctrl[:7].copy()

        # Setting up values to be used later
        self.ctrl_range = self.model.actuator_ctrlrange # The ranges given to every actuator
        self.n_substeps = round((1 / CONFIG.control_hz) / self.model.opt.timestep)
        self.dt = self.n_substeps * self.model.opt.timestep
        self.joint_angle_slices = [model.joint(j).qposadr[0] for j in CONFIG.arm_joints]   # Collect the addresses of joint angles and velocities
        self.joint_velocity_slices = [model.joint(j).dofadr[0]  for j in CONFIG.arm_joints]# (in qpos and qvel, respectively) for easier lookup later
        self.gripper_id = self.model.actuator("gripper/fingeres_actuator").id
        self.pregrasp_distance = CONFIG.pregrasp_distance

        def _get_state(self):
            # State consists of: 
                # 6 Joint angles --> Normalized by q/ctrlrange to [-1,1]
                # 6 Joint velocities --> Normalized by v/2.09 rad/s for base & shoulder, 3.14 for the rest
                # 1 Gripper width --> Normalized by mapping [0.055, 0.105] to [-1, 1]
                # 1 Grasp flag --> No need to normalize, it's 1 or 0
                # 3 XYZ of gripper's pinch site --> Normalized by the arm's reach (~1.3m)
                # 6 2 vectors of the gripper's Rot Matrix --> Already normalized
                # 3 Position error gripper vs brick (R_gripper^T @ (p_gripper - p_brick)) --> Normalized by the initial computed pre-grasp offset
                # 6 Rotation error gripper vs brick ((R_gripper^T @ R_grasp)[:, [0, 2]] )--> Already normalized
                # 7 Previous action vector --> Already normalized
                # State values will all be normalized before being handed in as obs 

            # Joint angles and velocities are readily available
            joint_angles = [self.data.qpos(self.joint_angle_slices)] / self.ctrl_range[:6, 1]
            joint_velocities = [self.data.qpos(self.joint_velocity_slices)] / [2.09, 2.09, 3.14, 3.14, 3.14, 3.14]

            # Gripper opening and force are also readily available
            grip_width =  0.055 + 2 * self.data.actuator_length[self.gripper_id] / self.ctrl_range[-1, 1]
            grip_force = self.data.actuator_force[self.gripper_id] / 200
            grip_velocity = data.actuator_velocity[self.gripper_id] 

            grip_width_normed = -1 + 2 * (grip_width - self.ctrl_range[-1, 0]) / (self.ctrl_range[-1, 1] - self.ctrl_range[-1, 1]) # Linear mapping

            # Grasping can be flagged if:
            # - closing is commanded, fingers are stopped, width is betwee fully open and cloosed [0.060, 0.100], and the abs(force) is above a threshold
            self.grasped = 1 if grip_width > self.action[6] and abs(grip_velocity) < 1e-3 and grip_width < 0.100 and grip_width > 0.060 and abs(grip_force) > 150.0 else 0
            
            # XYZ and Rot matrix of the gripper's pinch site. Readily available by forward kinematics of the joint angles
            p_gripper = data.site_xpos[pinch_id] / 1.3
            R_gripper = data.site_xmat[pinch_id].reshape(3, 3) 
            rot_gripper = R_gripper[:, [0, 2]]

            # Position and Rotation error of gripper vs brick. Known gripper pose vs estimated brick pose
            p_brick = self.estimated_brick_pose[:3]
            pos_error = R_gripper.T @ (p_gripper - p_brick) / self.pregrasp_distance
            rot_error = (R_gripper.T @ R_grasp)[:, [0, 2]] 

            return np.concatenate(joint_angles, joint_velocities, grip_width_normed, self.grasped, p_gripper, rot_gripper, self.pos_error, rot_error, self.action)

            pass

        def _scale_action(self, action):
            # action is normalized, so have to map it back to original coordinates
            # This is linear mapping, from a scale of [-1,1] to the ctrlrange scale (Not the same for all actuators)
            for i, a in enumerate(action):
                low = self.ctrl_range[i][0]
                high = self.ctrl_range[i][1]
                mapped.append(low + (a-(-1))/(1-(-1)) * (high-low))

                # For the case of the gripper, it is a binary action. Either 0.055 (close) or 0.105 (open)
                # Gripper modulation is not needed b/c brick's aren't delicate
                if i == len(action):
                    mapped[-1] = 0.055 if action[-1] <= 0 else 0.105

            return mapped

        def _choose__brick_from_pile(self):
            # All bricks inside the workspace, best candidates first.
            # Ranking: (1) flat and visible, (2) visible but tilted/on its side (needs a topple first),
            # (3) not visible from the overview camera (buried). Within each tier: highest first, then most visible pixels.
            pixels = overview_pixels(self.model, self.data, self.overview_cam)
            cx, cy = CONFIG.pile_center

            ranked = []
            for b in range(len(pixels)):
                body = self.data.body(f"brick_body_{b}")
                x, y, z = body.xpos
                if np.hypot(x - cx, y - cy) > CONFIG.workspace_radius:       # outside the workspace: never chosen
                    continue                                                 # (parked bricks at x = -4 also fail this)
                flat = abs(body.xmat[8]) >= np.cos(np.radians(60))
                visible = pixels[b] > 0
                tier = 0 if (flat and visible) else 1 if visible else 2
                ranked.append((tier, -z, -pixels[b], b))

            ranked.sort()
            return [b for *_, b in ranked]

        def _brick_handling(self, stage):
            # Handles stage setting with the bricks in the scene

            if stage == 'fixed' or 1:
                # A random brick is placed in the pile center at a fixed position and orientation
                self.chosen_brick_id = self.np_random.choice(self.bricks['index'])
                brick_joint = self.data.joint(f"brick_joint_{self.chosen_brick_id}")
                xyz = [*CONFIG.pile_center, 0.03] # Pile center, and z being approximately half the thickness of a brick
                brick_joint.qpos[:] = [*xyz, 1, 0, 0, 0] # x y z qw qx qy qz
                brick_joint.qvel[:] = 0 #vx vy vz wx wy wz

            if stage == 'planar' or 2:
                # A random brick is placed at a random planar position and orientation
                self.chosen_brick_id = self.np_random.choice(self.bricks['index'])
                brick_joint = self.data.joint(f"brick_joint_{self.chosen_brick_id}")
                yaw = self.np_random.uniform(-np.pi, np.pi)     # Random yaw for the brick
                x = CONFIG.pile_center[0] + self.np_random(uniform(-0.3, 0.3)) # Offset from the pile center
                y = CONFIG.pile_center[1] + self.np_random(uniform(-0.3, 0.3))
                z = 0.03 # Approximately half the thickness of a brick
                brick_joint.qpos[:] = [x, y, z, np.cos(yaw/2), 0, 0, np.sin(yaw/2)] # x y z qw qx qy qz
                brick_joint.qvel[:] = 0 #vx vy vz wx wy wz

            if stage == 'small_pile' or 3:
                # A small pile of random bricks (3-6) is created
                # The chosen brick is done in reset() since there are many bricks and logic from _choose__brick_from_pile() needs to happen
                n_bricks = self.np_random.int(3, 7)
                build_pile(self.model, self.data, n_bricks=n_bricks)
               

            if stage == 'medium_pile' or 4:
                # A small pile of random bricks (8-12) is created
                # The chosen brick is done in reset() since there are many bricks and logic from _choose__brick_from_pile() needs to happen
                n_bricks = self.np_random.integers(8, 13)
                build_pile(self.model, self.data, n_bricks=n_bricks)

            if stage == 'full_pile' or 5:
                # A small pile of random bricks (15-25) is created 
                # The chosen brick is done in reset() since there are many bricks and logic from _choose__brick_from_pile() needs to happen
                n_bricks = self.np_random.integers(15, 26)
                build_pile(self.model, self.data, n_bricks=n_bricks)
               

            pass

        def _get_reward(self):
            pos_dist = np.linalg.norm(self.pos_err)
            
            # Phase 1: Reaching the brick and being close enough to be able to grip it. Maximum value is 1. Tanh is to give higher reward gradient near the target to encourage precision
            dist_reward = (1 - np.tanh(10 * pos_dist))

            # Phase 2: Closing the gripper on the brick, only possible if the pos_error is below a grasping threshold
            if self.pos_dist < 0.02 and self.grasped:
                grasp_reward = 1.0
            else:
                grasp_reward = 0.0
            
            # Phase 3: Bringing the grasped brick up by 5 cm means the brick is grasped. The episode will continue going until truncated
            delta_z = self.data.joint(f'brick_joint_{self.chosen_brick_id}')[2] - self.init_brick_pose[2]
            lift_reward = self.grasped * np.clip(delta_z / 0.5, 0, 1)

            # TODO Finish this

            pass

        def step(self, action):

            terminated = False
            truncated = False

            info = {
            'reward components': None,
            'current vels': None,
            'grasped': False,
            'diverged': False,
            'grip_force': 0.0,
            'target': self.desired_velocities,
            'truncated': False,
            'action rate': 0.0
            }

            # Stores action, scales it to the original range, and applies it to the system
            self.action = action
            self.scaled_action = _scale_action(action)
            self.data.ctrl[:] = self.scaled_action

            for _ in range(self.n_substeps): 
                # Steps the simulation for a number of substeps before applying any control logic
                mujoco.mj_step(self.model, self.data)

            self.state = self._get_state() # Normalized state

            reward, components = self._get_reward()
            

        def reset(self):

            _brick_handling
            mj_resetData
            _choose__brick_from_pile

            # Initial pose of the chosen brick
            self.init_brick_pose = self.data.joint(f"brick_joint_{self.chosen_brick_id}").qpos

            # Estimated brick pose (initial brick pose + some noise)
            p_true = self.init_brick_pose[:3]
            q_true = self.init_brick_pose[3:]

            p_est = p_true + self.np_random.normal(0, self.stage.pose_noise_pos, 3)

            delta = self.np_random.normal(0, self.stage.pose_noise_rot, 3)     # small rotation vector, radians
            angle = np.linalg.norm(delta)
            q_noise = np.array([1.0, 0, 0, 0])
            if angle > 0:
                mujoco.mju_axisAngle2Quat(q_noise, delta / angle, angle)
            q_est = np.zeros(4)
            mujoco.mju_mulQuat(q_est, q_noise, q_true)

            self.estimated_brick_pose = np.concatenate([p_est, q_est])

            # TODO Verify that the noise added here is enough
            # TODO Set up the Stages object
            # TODO Set up the reset()
            


            # Putting robot arm facing the brick


