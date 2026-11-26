"""
Setting any env parameters here, to avoid spaghetti code
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass(frozen=True)
class Config:

    scene_path: ClassVar[str] = "assets/universal_robots_ur10e/scene.xml"    # Main scene
    gripper_path: ClassVar[str] = "assets/onrobot_2fg14/2fg14.xml"           # Gripper's location in files

    obs_clip : ClassVar[float] = 5.0            # Maximum allowed obs (clipped at +- 5.0)
    control_hz: ClassVar[int] = 20              # 20 Hz how often the policy is run
    max_steps: ClassVar[int] = 200
    pregrasp_distance: ClassVar[float] = 0.18   # Distance at which the grasping policy starts 
    pile_center: ClassVar[list] = [0.6, 0.0]
    workspace_radius: ClassVar[float] = 0.25    # Allowable workspace radius from the pile center
    action_rate_weight: ClassVar[float] = 0.001 # weight to multiply the action rate penalty (encourage smoothness)
    brick_lift: ClassVar[float] = 0.05          # Distance to lift the brick up to get success flag
    max_brick_tilt: ClassVar[float] = 45        # Degrees of tilt a brick can have to be considered graspable

    dx_max: ClassVar[float] = 0.005             # m per control step (0.1 m/s at 20 Hz), pinch translation
    drot_max: ClassVar[float] = 0.02            # rad per control step (~23 deg/s), pinch rotation
    dq_max: ClassVar[float] = 0.03              # safety cap on the fastest joint per step

    ppo_gamma: ClassVar[float] = 0.99           # Gamma parameter used in the policy

    # Home arm position (elbow up, wrist down) including open 2FG14 gripper (0.105 the max opening)
    home_config: ClassVar[list] = [-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0, 0.105] 
    q_mid: ClassVar[list] = [-3.41, -1.63, 2.21, -2.22, -1.58, 0.0]        # centre of the joint angles seen at planar resets (rad)
    q_scale: ClassVar[list] = [0.8, 0.8, 0.8, 1.1, 0.8, 3.1416]            # ~half-span of the reset spread plus room to move; wrist_3 spans ±π



    # List of the arm joint of UR10e
    arm_joints: ClassVar[list] = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

 

CONFIG = Config()