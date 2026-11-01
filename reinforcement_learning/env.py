from dataclasses import dataclass, replace
import gymnasium as gym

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
