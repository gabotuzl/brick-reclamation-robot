from dataclasses import dataclass
import gymnasium as gym
import numpy as np
import mujoco
from config import CONFIG



from sim.objects import add_bricks, add_camera, add_gripper, build_pile
from data_collection.wrist_classification import overview_pixels
from sim.robot_movement import teleport_to_brick, enable_gravity_compensation

@dataclass(frozen=True)
class Stage:
    name: str = 'fixed'
    pos_noise: float | tuple = 0.0   # m; scalar = same on every axis, or (length, width, thickness) in the brick frame
    rot_noise: float = 0.0           # rad, per axis
    pos_outlier: float = 0.0         # chance of a gross 10-25 mm error along the brick length (estimator's bad-outline case)



CURRICULUM = [
    Stage(name='fixed', pos_noise=0.0, rot_noise=0.0),
    Stage(name='planar', pos_noise=0.005, rot_noise=0.005),
    Stage(name='pile', pos_noise=(0.0025, 0.001, 0.0015), rot_noise=0.005, pos_outlier=0.03),
]


class BrickGraspEnv(gym.Env):

    def __init__(self, stage, seed=None):
        super().__init__()
        np.random.seed(seed) # To make sure every parallel env has a different global np.random seed since some functions don't use self.np_random


        # This is the object that has the info on the stages, their parameters, etc
        self.stage = stage
        
        # State consists of: 
        # 6 Joint angles --> Normalized by workspace joint angle ranges to [-1,1]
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
            "image": gym.spaces.Box(0, 255, (84, 84, 3), np.uint8),
            "state": gym.spaces.Box(-CONFIG.obs_clip, CONFIG.obs_clip, (self.obs_size,), np.float32),
        })

        # Will get scaled in step()
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)

        # Setting up the MuJoCo environment and options
        self.spec = mujoco.MjSpec.from_file(CONFIG.scene_path)
        self.spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC      # true round friction cone instead of the default pyramid approximation
        self.spec.option.impratio = 10                              # friction 10x stiffer than normal contact, so bricks resist sliding
        


        # Adding the objects into the scene
        self.bricks = add_bricks(self.spec, perfect_bricks=False, n_bricks=50, p_damaged=0.5) # self.bricks is a dict of the bricks and their flags
        add_camera(self.spec, "wrist_cam", pos=[0, 0.17, 0.085], target=[0, 0.36, 0], parent="wrist_3_link")
        add_camera(self.spec, "overview", pos=[0.5, -1.0, 1.5], target=[0.5, 0.0, 0.0])
        add_gripper(self.spec, CONFIG.gripper_path)

        # Compiling the model and setting up the data object
        enable_gravity_compensation(self.spec)                      # Correcting for the gravity sag of the arm
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.model.vis.map.znear = 0.02 / self.model.stat.extent# This is for the wrist camera to be able to see the gripper
        self.model.actuator_biasprm[:6, 2] = [-100, -100, -100, -50, -50, -50]   # arm kv: 500 overdamps the big joints and makes the wrists chatter

        # Loading the renderer, this is to be able to take pictures later on. Pics are 84x84 RGB
        self.renderer = mujoco.Renderer(self.model, height=84, width=84)
        

        # The overview cam renderer is only used to choose the bricks for grasping to emulate the pose estimation choosing
        self.overview_cam = mujoco.Renderer(self.model, height=480, width=640)

        # Setting the arm in a position that is out of the way, and elbow up with wrist down, and gripper open
        self.data.ctrl[:7] = CONFIG.home_config

        # Used to tell whether the chosen brick is clear to grasp
        base_root = self.model.body_rootid[self.model.body("base").id]
        self.robot_body_ids = {b for b in range(self.model.nbody) if self.model.body_rootid[b] == base_root}

        # Setting up values to be used later
        self.ctrl_range = self.model.actuator_ctrlrange # The ranges given to every actuator
        self.n_substeps = round((1 / CONFIG.control_hz) / self.model.opt.timestep)
        self.dt = self.n_substeps * self.model.opt.timestep
        self.joint_angle_slices = [self.model.joint(j).qposadr[0] for j in CONFIG.arm_joints]   # Collect the addresses of joint angles and velocities
        self.joint_velocity_slices = [self.model.joint(j).dofadr[0]  for j in CONFIG.arm_joints]# (in qpos and qvel, respectively) for easier lookup later
        self.gripper_id = self.model.actuator("gripper/fingers_actuator").id
        self.pinch_id = self.model.site("gripper/pinch").id
        self.left_pad_id = self.model.geom("gripper/left_pad").id
        self.right_pad_id = self.model.geom("gripper/right_pad").id
        self.floor_id = self.model.geom("floor").id
        self.gripper_body_ids = {self.model.body(f"gripper/{b}").id for b in ("base_link", "left_finger", "right_finger")}
        self.pregrasp_distance = CONFIG.pregrasp_distance
        self.previous_action = np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32) # No change to the current pose and gripper is open
        self.pile_needs_rebuild = True # Sets up the pile on the first run
        self.lifted = False
        self.step_count = 0
        self.ramp_episodes = 0    # Drives the planar stage's spread ramp in _brick_handling()
        self.failed_attempts = 0  # failed episodes in a row on the current pile; 3 triggers a rebuild in reset()
        self.min_pixels = 1       # overview-camera pixels a brick needs to count as visible (a fully visible flat brick is ~1200-1500)




    def _get_state(self):

        # Joint angles and velocities are readily available
        joint_angles = (self.data.qpos[self.joint_angle_slices] - CONFIG.q_mid) / CONFIG.q_scale
        joint_velocities = self.data.qvel[self.joint_velocity_slices] / [2.09, 2.09, 3.14, 3.14, 3.14, 3.14]

        # Gripper opening and force are also readily available
        grip_width =  0.055 + 2 * self.data.actuator_length[self.gripper_id] 
        grip_force = self.data.actuator_force[self.gripper_id] 

        grip_width_normed = -1 + 2 * (grip_width - self.ctrl_range[-1, 0]) / (self.ctrl_range[-1, 1] - self.ctrl_range[-1, 0]) # Linear mapping

        # Grasping can be flagged if:
        # - closing is commanded, width is betwee fully open and cloosed [0.060, 0.100], and the abs(force) is above a threshold
        # closing held for ~0.25 s at 20 Hz, fingers settled (< 1 mm per step), stopped on something, not fully closed
        self.close_steps = self.close_steps + 1 if self.grip_closed else 0
        width_change = abs(grip_width - self.prev_grip_width)
        self.prev_grip_width = grip_width

        self.grasped = 1 if (self.close_steps >= 5 and 0.060 < grip_width < 0.100 and abs(grip_force) > 150.0) else 0
        
        # XYZ and Rot matrix of the gripper's pinch site. Readily available by forward kinematics of the joint angles
        self.p_gripper = self.data.site_xpos[self.pinch_id]
        p_gripper_normed = self.p_gripper / 1.3 # The arms approximate reach ~1.3m
        R_gripper = self.data.site_xmat[self.pinch_id].reshape(3, 3) 
        rot_gripper = R_gripper[:, [0, 2]].T.flatten()

        # Position and Rotation error of gripper vs brick. Known gripper pose vs estimated brick pose
        pos_error = R_gripper.T @ (self.p_gripper - self.p_brick_est) / self.pregrasp_distance
        rot_error = (R_gripper.T @ self.R_brick_grasp)[:, [0, 2]].T.flatten()

        return np.clip(np.concatenate((joint_angles, 
                                joint_velocities, 
                                [grip_width_normed], 
                                [self.grasped], 
                                p_gripper_normed, 
                                rot_gripper, 
                                pos_error, 
                                rot_error, 
                                self.action)), -CONFIG.obs_clip, CONFIG.obs_clip)

        pass

    def _grasp_clear(self, b):
        # Open gripper teleported to the ground truth grasp pose on brick b: reachable, and no overlap > 2 mm with anything but b. Arm restored after.
        # Basically tests graspability before committing, attempting to check for collisions etc
        body = self.data.body(f"brick_body_{b}")
        R = body.xmat.reshape(3, 3).copy()
        goal = body.xpos + 0.01 * (R[:, 2] if R[2, 2] >= 0 else -R[:, 2])
        q, ctrl = self.data.qpos[self.joint_angle_slices].copy(), self.data.ctrl[:6].copy()
        teleport_to_brick(self.model, self.data, body.xpos.copy(), R, distance=0.01)
        clear = np.linalg.norm(self.data.site_xpos[self.pinch_id] - goal) < 0.005
        for c in self.data.contact[:self.data.ncon]:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            r1, r2 = b1 in self.robot_body_ids, b2 in self.robot_body_ids
            if r1 != r2 and (b2 if r1 else b1) != body.id and c.dist < -0.002:
                clear = False
        self.data.qpos[self.joint_angle_slices], self.data.ctrl[:6] = q, ctrl
        mujoco.mj_forward(self.model, self.data)
        return clear

    def _scale_action(self, action):
        # Action = small motion of the pinch point in the gripper's own frame (x = jaw axis, z = approach):
        # a[:3] translation, a[3:6] rotation. The same action means the same gripper motion at any arm pose / brick tilt.
        # Pure joint angles action by the policy was tried before, and it can't learn too cleanly
        R = self.data.site_xmat[self.pinch_id].reshape(3, 3)
        twist = np.concatenate([R @ action[:3] * CONFIG.dx_max, R @ action[3:6] * CONFIG.drot_max])   # world frame
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.pinch_id)
        J = np.vstack([jacp, jacr])[:, self.joint_velocity_slices]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), twist)   # damped least squares: bounded near singularities
        dq *= min(1.0, CONFIG.dq_max / (np.abs(dq).max() + 1e-9))       # capping the fastest joint, keeping the direction

        q = self.data.qpos[self.joint_angle_slices]
        target = np.clip(self.data.ctrl[:6] + dq, q - CONFIG.dq_max, q + CONFIG.dq_max)   # no windup
        target = np.clip(target, self.ctrl_range[:6, 0], self.ctrl_range[:6, 1])

        # For the case of the gripper, it is a binary action. Either 0.055 (close) or 0.105 (open)
        # Added a dead zone between open and close to avoid jittery fingers, it's a hysteresis
        # Gripper modulation is not needed b/c brick's aren't delicate
        if action[6] < -0.5:
            self.grip_closed = True
        elif action[6] > 0.5 and not self.grasped: # Latches on once a grip is detected
            self.grip_closed = False
        gripper = 0.055 if self.grip_closed else 0.105

        return np.append(target, gripper)

    def _choose_brick_from_pile(self):
        # All bricks inside the workspace, best candidates first.
        # Ranking: (1) flat and visible, (2) visible but tilted/on its side (needs a topple first),
        # (3) not visible from the overview camera (buried). Within each tier: highest first, then most visible pixels.
        pixels = overview_pixels(self.model, self.data, self.overview_cam)
        cx, cy = CONFIG.pile_center

        grow = np.clip((self.ramp_episodes - 1500) / 4000, 0, 1)                 # same expression as the pile ramp
        tilt_max = 15 + grow * (CONFIG.max_brick_tilt - 15)                       # 15 deg -> max_brick_tilt (45 deg rn)

        ranked = []
        for b in range(len(pixels)):
            body = self.data.body(f"brick_body_{b}")
            x, y, z = body.xpos
            if np.hypot(x - cx, y - cy) > CONFIG.workspace_radius-0.03: # targets keep a 3 cm margin from the out-of-bounds line      # outside the workspace: never chosen
                continue                                                 # (parked bricks at x = -4 also fail this)
            flat = abs(body.xmat[8]) >= np.cos(np.radians(tilt_max))
            visible = pixels[b] >= self.min_pixels
            tier = 0 if (flat and visible and self._grasp_clear(b)) else 1 if visible else 2
            ranked.append((tier, -z, -pixels[b], b))

        ranked.sort()
        return [(b, tier) for tier, *_, b in ranked]

    def _brick_handling(self, stage):
        # Handles stage setting with the bricks in the scene

        if stage == 'fixed':
            # A random brick is placed in the pile center at a fixed position and orientation
            self.chosen_brick_id = self.np_random.integers(len(self.bricks))
            brick_joint = self.data.joint(f"brick_joint_{self.chosen_brick_id}")
            xyz = [*CONFIG.pile_center, 0.03] # Pile center, and z being approximately half the thickness of a brick
            brick_joint.qpos[:] = [*xyz, 1, 0, 0, 0] # x y z qw qx qy qz
            brick_joint.qvel[:] = 0 #vx vy vz wx wy wz

            for _ in range(int(0.3 / self.model.opt.timestep)): 
                # Steps the simulation for some steps to allow brick to settle
                mujoco.mj_step(self.model, self.data) 

        if stage == 'planar':
            # Spread grows linearly with this env's planar episodes (200 episode fixed): from ±3 cm / ±15° (close to the fixed stage) to ±20 cm / ±180° over 1000 episodes
            spread = np.clip((self.ramp_episodes - 200) / 1000, 0, 1)
            pile_offset = 0.03 + spread * (0.2 - 0.03)
            yaw_offset = np.radians(15) + spread * (np.pi - np.radians(15))
            # A random brick is placed at a random planar position and orientation
            self.chosen_brick_id = self.np_random.integers(len(self.bricks))
            brick_joint = self.data.joint(f"brick_joint_{self.chosen_brick_id}")
            yaw = self.np_random.uniform(-yaw_offset, yaw_offset)     # Random yaw for the brick
            # Finds a random XY position inside the 0.25m radius workspace
            radius = 1.0
            while radius > pile_offset:
                x_off = self.np_random.uniform(-pile_offset, pile_offset) # Offset from the pile center
                y_off = self.np_random.uniform(-pile_offset, pile_offset)
                radius = np.hypot(x_off,y_off)
            x = CONFIG.pile_center[0] + x_off
            y = CONFIG.pile_center[1] + y_off
            z = 0.03 # Approximately half the thickness of a brick
            brick_joint.qpos[:] = [x, y, z, np.cos(yaw/2), 0, 0, np.sin(yaw/2)] # x y z qw qx qy qz
            brick_joint.qvel[:] = 0 #vx vy vz wx wy wz

            for _ in range(int(0.3 / self.model.opt.timestep)): 
                # Steps the simulation for some steps to allow brick to settle
                mujoco.mj_step(self.model, self.data) 

        if stage == 'pile':
            # Pile size grows with this env's pile episodes: 3 bricks at the start, up to 30 over ~3000 episodes
            grow = np.clip((self.ramp_episodes - 1500) / 4000, 0, 1) # 1000 episodes of only smallest pile possible
            n_max = int(round(3 + grow * (30 - 3)))
            n_bricks = self.np_random.integers(max(2, n_max - 5), n_max + 1)   # some variety around the current size
            build_pile(self.model, self.data, n_bricks=n_bricks)

        pass

    def _pads_on_brick(self):
        # Both pads must touch the brick AND press along the closing axis (not resting on top of it)
        self.brick_geom_id = self.model.geom(f"brick_geom_{self.chosen_brick_id}").id
        closing_axis = self.data.site_xmat[self.pinch_id].reshape(3, 3)[:, 0]

        touching = set()
        for c in self.data.contact[:self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if self.brick_geom_id in pair and abs(np.dot(c.frame[:3], closing_axis)) > 0.8:   # contact normal within ~37° of the closing axis
                touching |= pair & {self.left_pad_id, self.right_pad_id}
        return len(touching) == 2

    def _gripper_on_floor(self):
        # Checks if any part of the gripper touches the floor, to penalize pressing into it
        for c in self.data.contact[:self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if self.floor_id in pair and {self.model.geom_bodyid[g] for g in pair} & self.gripper_body_ids:
                return True
        return False

    def _get_reward(self):

        self.real_grasped = self._pads_on_brick() and self.grip_closed
        delta_z = self.data.joint(f'brick_joint_{self.chosen_brick_id}').qpos[2] - self.init_brick_pose[2]
        lift_progress = np.clip(delta_z / (CONFIG.brick_lift * 1.5), 0, 1) # To make sure that no lifting gets low reward
        self.lifted = self.real_grasped and delta_z >= CONFIG.brick_lift

        real_brick_pos = self.data.body(f'brick_body_{self.chosen_brick_id}').xpos

        # Pose potential: pinch at the brick's grasp pose, descent only pays when aligned
        R_b = self.data.body(f'brick_body_{self.chosen_brick_id}').xmat.reshape(3, 3)
        normal = R_b[:, 2] if R_b[2, 2] >= 0 else -R_b[:, 2]
        R_g = self.data.site_xmat[self.pinch_id].reshape(3, 3)
        d = self.p_gripper - real_brick_pos
        e_jaw, e_long, h = d @ R_b[:, 1], d @ R_b[:, 0], d @ normal
        if self.real_grasped and self.grasp_h is None: self.grasp_h = h
        e_yaw  = np.degrees(np.arccos(np.clip(abs(R_g[:, 0] @ R_b[:, 1]), 0, 1)))   # closing axis vs brick width
        e_tilt = np.degrees(np.arccos(np.clip(-R_g[:, 2] @ normal, -1, 1)))         # approach axis vs into the face
        aligned = (0.5 * np.exp(-(e_jaw / 0.004) ** 2) + 0.5 * np.exp(-(e_jaw / 0.015) ** 2)) \
                * np.exp(-(e_long / 0.04) ** 2) * np.exp(-(e_yaw / 10) ** 2) * np.exp(-(e_tilt / 10) ** 2)
        depth = np.clip((CONFIG.pregrasp_distance - h) / (CONFIG.pregrasp_distance - 0.010), 0, 1)
        phi_pose = aligned * depth
        self.phi = 2.0 * phi_pose + 1.0 * self.real_grasped + 2.0 * self.grip_closed * lift_progress

        # Potential: reach (0..1) + grasp (+1) + lift (+2) + centering (+1). Each pays out once on the way up and is taken back if lost
        dist_reward = 5 * (CONFIG.ppo_gamma * self.phi - self.prev_phi)
        reward = dist_reward                             
        self.prev_phi = self.phi

        
        # Penalty for high action rate (encourage smoothness and discourage bang-bang behavior)
        action_rate = np.sum((self.action[:6] - self.previous_action[:6]) ** 2) * CONFIG.action_rate_weight

        # Penalty for the gripper touching the floor (a clean grasp leaves the pads ~3.5 mm above it)
        floor_penalty = 0.05 * self._gripper_on_floor()
        reward -= floor_penalty

        # Penalty for knocking over / tilting the brick from a botched grasp attempt, ONLY if the robot has touched the brick
        # This keeps the two real-slip cases from the diagnostic (grasped, then the brick slipped out) counted as botches
        if not self.touched_target:
            for c in self.data.contact[:self.data.ncon]:
                b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
                if self.target_body_id in (b1, b2) and (b1 in self.robot_body_ids or b2 in self.robot_body_ids):
                    self.touched_target = True
                    break

        z0 = self.init_brick_R[:, 2]                        
        z  = self.data.body(f'brick_body_{self.chosen_brick_id}').xmat.reshape(3, 3)[:, 2]
        # No delta_z condition: tipping a brick raises its centre, which used to hide every botched grasp
        if self.touched_target and not self.real_grasped and np.dot(z, z0) < np.cos(np.radians(20)):
            self.botched_grasp = True

        # Penalty for opening and closing the gripper
        toggle_penalty = 0.2 * (self.grip_closed != self.prev_grip_closed) * (self.n_toggles > 0)
        self.n_toggles += self.grip_closed != self.prev_grip_closed 
        reward -= toggle_penalty

        components = {'dist_reward': dist_reward,
                        'real grasped':self.real_grasped,
                        'lift progress': lift_progress,
                        'action_rate': action_rate,
                        'floor_penalty': floor_penalty,
                        'toggle_penalty': toggle_penalty,
                        'phi_pose': phi_pose}


        return reward, components
    
    def _get_obs(self):
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera='wrist_cam')
        rgb_image = self.renderer.render()

        return {'image': rgb_image, 'state': self._get_state().astype(np.float32)}

    def step(self, action):

        terminated = False
        truncated = False
        out_of_bounds = False
        diverged = False
        success = False

        info = {
        'reward components': None,
        'grasped': False,
        'lifted': False,
        'diverged': False,
        'truncated': False,
        'damaged': False,
        'success':False,
        'botched_grasp': False
        }
        
        # Stores action, computes the new joint angles and gripper state, and applies it to the system
        self.prev_grip_closed = self.grip_closed
        self.action = action
        self.data.ctrl[:7] = self._scale_action(action)

        for _ in range(self.n_substeps): 
            # Steps the simulation for a number of substeps before applying any control logic
            mujoco.mj_step(self.model, self.data) 

        self.step_count += 1
        
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qacc).all()):
            diverged = True
            reward = -5
            self.pile_needs_rebuild = diverged
            info['diverged'] = diverged

            return self.prev_obs, reward, diverged, truncated, info
        
        self.obs = self._get_obs() # Normalized state and the wrist rgb image
        reward, components = self._get_reward() # Total reward and its components
        self.pile_needs_rebuild = diverged
        self.previous_action = action.copy()

        # Checking if brick is out of bounds
        cx, cy = CONFIG.pile_center
        x, y, z = self.data.body(f"brick_body_{self.chosen_brick_id}").xpos
        if np.hypot(x - cx, y - cy) > CONFIG.workspace_radius:       # brick is outside the workspace 
            out_of_bounds = True

        # Episode ends if brick is lifted for 3 consecutive steps, and a big success reward is given
        if self.lifted:
            self.lifted_counter += 1
        else:
            self.lifted_counter = 0

        # The bonus for success must be the same or greater than the possible collected reward for avoiding success
        if self.lifted_counter >= 3:
            success = True
            remaining = CONFIG.max_steps - self.step_count
            r_hold = 1.5 * (0.6 + 0.4 * np.clip((0.030 - self.grasp_h) / 0.020, 0, 1))   # full bonus at h<=10 mm, 60% at h>=30 mm
            reward += r_hold * (1 - CONFIG.ppo_gamma ** remaining) / (1 - CONFIG.ppo_gamma)
            info['success'] = True

        self.prev_obs = self.obs
        truncated = self.step_count >= CONFIG.max_steps
        terminated = success or diverged or out_of_bounds or self.botched_grasp

        if terminated and not success:
            reward -= 5 * CONFIG.ppo_gamma * self.phi    # Heavy penalty

        info['reward components'] = components
        info['grasped'] = self.real_grasped
        info['lifted'] = self.lifted
        info['diverged'] = diverged
        info['truncated'] = truncated
        info['damaged'] = self.bricks[self.chosen_brick_id]['damaged']
        info['botched_grasp'] = self.botched_grasp

        return self.obs, reward, terminated, truncated, info
        
    def _fresh_scene(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.joint_angle_slices] = CONFIG.home_config[:6]   # arm home BEFORE building
        self.data.ctrl[:7] = CONFIG.home_config
        self._brick_handling(self.stage.name)
        self.failed_attempts = 0

    def _pregrasp(self):
        self.target_body_id = self.model.body(f"brick_body_{self.chosen_brick_id}").id
        self.init_brick_pose = self.data.joint(f"brick_joint_{self.chosen_brick_id}").qpos.copy()  
        self.init_brick_R = self.data.body(f"brick_body_{self.chosen_brick_id}").xmat.reshape(3, 3).copy()  

        # Estimated brick pose (initial brick pose + some noise)
        e = self.np_random.normal(0, 1, 3) * np.asarray(self.stage.pos_noise)   # brick frame
        if self.np_random.random() < self.stage.pos_outlier:
            e[0] += self.np_random.choice([-1, 1]) * self.np_random.uniform(0.010, 0.025)
        self.p_brick_est = self.init_brick_pose[:3] + self.init_brick_R @ e

        delta = self.np_random.normal(0, self.stage.rot_noise, 3)     # small rotation vector, radians
        angle = np.linalg.norm(delta)
        q_true = self.init_brick_pose[3:]
        q_noise = np.array([1.0, 0, 0, 0])
        if angle > 0:
            mujoco.mju_axisAngle2Quat(q_noise, delta / angle, angle)
        q_est = np.zeros(4)
        mujoco.mju_mulQuat(q_est, q_noise, q_true)

        R_est = np.zeros(9); mujoco.mju_quat2Mat(R_est, q_est)
        R_brick = R_est.reshape(3, 3)
        normal = R_brick[:, 2] if R_brick[2, 2] >= 0 else -R_brick[:, 2] # Checking if the orientation of the brick's frame is facing up or down in the world frame
        approach, jaw = -normal, R_brick[:, 1]
        self.R_brick_grasp = np.column_stack([jaw, np.cross(approach, jaw), approach])

        # Teleports the arm to the pre-grasp pose
        teleport_to_brick(self.model, self.data, self.p_brick_est, R_brick, distance=CONFIG.pregrasp_distance)

        return np.linalg.norm(self.data.site_xpos[self.pinch_id] - (self.p_brick_est + normal * CONFIG.pregrasp_distance))


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.ramp_episodes += 1

        if self.stage.name != 'pile':
            self._fresh_scene()                    # single-brick stages: always fresh, brick chosen inside
            candidates = [self.chosen_brick_id]
        else:
            # A brick that isn't lifted stays put and gets chosen again; after 3 failed attempts in a row, start a new pile
            self.failed_attempts = 0 if self.lifted else self.failed_attempts + 1
            if self.failed_attempts >= 3:
                self.pile_needs_rebuild = True
                self.failed_attempts = 0

            if self.pile_needs_rebuild:            # True in __init__; step() sets it when diverged
                self._fresh_scene()
                self.pile_needs_rebuild = False
            else:
                # Removing last episode's brick if it was lifted (in deployment it's carried off to be classified)
                if self.lifted:
                    brick_joint = self.model.joint(f"brick_joint_{self.chosen_brick_id}")
                    qadr, vadr = brick_joint.qposadr[0], brick_joint.dofadr[0]
                    self.data.qpos[qadr:qadr + 7] = self.model.qpos0[qadr:qadr + 7]   # its original parking spot (x = -4)
                    self.data.qvel[vadr:vadr + 6] = 0

                # Arm home with the gripper open, so it's out of the way while the pile settles
                self.data.qpos[self.joint_angle_slices] = CONFIG.home_config[:6]
                self.data.qvel[self.joint_velocity_slices] = 0
                self.data.ctrl[:7] = CONFIG.home_config

                # Letting bricks that were resting on the removed one (or knocked by the last attempt) come to rest
                for _ in range(int(0.5 / self.model.opt.timestep)):
                    mujoco.mj_step(self.model, self.data)
            
            # Chooses a brick from the pile
            ranked = self._choose_brick_from_pile()
            while not ranked or ranked[0][1] != 0:   # no tier-0 left menas create new pile, and choose again
                self._fresh_scene()
                ranked = self._choose_brick_from_pile()
            self.chosen_brick_id = ranked[0][0]
            candidates = [b for b, tier in ranked if tier == 0]
            self.pile_needs_rebuild = False

        # Pre-grasp pose of the best candidate the arm can actually reach (an unreachable one leaves the gripper cm off target)
        for b in candidates:
            self.chosen_brick_id = b
            if self._pregrasp() < 0.005:
                break
        else:
            self.pile_needs_rebuild = True; self.ramp_episodes -= 1     # nothing reachable: new pile, choose again
            return self.reset()
        self.touched_target = False

        # Resetting some values
        self.step_count = 0
        
        # Setting the previous action
        self.previous_action[:6] = 0
        self.previous_action[6] = 1.0      # gripper open (a >= 0 means open gripper)

        # Resetting the system's ctrl values
        self.data.ctrl[:6] = self.data.qpos[self.joint_angle_slices] 
        self.data.ctrl[6] = 0.105
        self.prev_grip_width = CONFIG.home_config[-1]
        self.close_steps = 0
        self.grip_closed = False
        self.lifted_counter = 0

        # Initial values for the reward computation
        real_brick_pos = self.data.body(f'brick_body_{self.chosen_brick_id}').xpos
        self.phi = 0.0
        self.prev_phi = self.phi
        self.botched_grasp = False
        self.grasp_h = None
        self.prev_grip_closed = False
        self.n_toggles = 0


        # returning the obs in the reset() method
        self.action = self.previous_action.copy()   # needed for the self._get_obs() method
        self.obs = self._get_obs()
        self.prev_obs = self.obs

        return self.obs, {}
#

