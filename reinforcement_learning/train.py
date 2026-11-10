"""
Train PPO on BrickGraspEnv, one curriculum stage per run.

Run from the repo root:
    python -m reinforcement_learning.train --stage fixed --timesteps 500000
    python -m reinforcement_learning.train --stage planar --load runs/fixed/final_model.zip   # next stage from the last one
    tensorboard --logdir runs
"""
import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from reinforcement_learning.callbacks import InfoTensorboardCallback, ProgressCallback
from reinforcement_learning.env import CURRICULUM, BrickGraspEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"


def make_env(stage, rank, base_seed=0):
    # Each worker builds its own env (own MuJoCo model and renderer) with its own seed, so the
    # functions that use the global np.random give every env different bricks and piles
    def _init():
        return BrickGraspEnv(stage=stage, seed=base_seed + rank)
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="fixed", choices=[s.name for s in CURRICULUM])
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--load", default=None, help="model .zip to continue from (e.g. the previous stage)")
    args = parser.parse_args()

    stage = next(s for s in CURRICULUM if s.name == args.stage)
    run_dir = RUNS / stage.name
    run_dir.mkdir(parents=True, exist_ok=True)

    env = VecMonitor(SubprocVecEnv([make_env(stage, i, args.seed * 1000) for i in range(args.n_envs)]))

    if args.load:
        model = PPO.load(args.load, env=env, tensorboard_log=str(RUNS))
    else:
        model = PPO(
            "MultiInputPolicy", env,      # CNN on the wrist image + MLP on the state vector
            n_steps=512,                  # per env per rollout -> 512 * n_envs transitions per update
            batch_size=256,
            n_epochs=10,
            learning_rate=3e-4,
            gamma=0.99,
            seed=args.seed,
            tensorboard_log=str(RUNS),
            verbose=0,                    # ProgressCallback prints instead
        )

    callbacks = [
        InfoTensorboardCallback(),
        ProgressCallback(args.timesteps, print_freq=10_000),
        CheckpointCallback(save_freq=max(50_000 // args.n_envs, 1), save_path=str(run_dir / "checkpoints")),
    ]

    try:
        model.learn(args.timesteps, callback=callbacks, tb_log_name=stage.name)
    finally:  # also save on Ctrl+C
        model.save(run_dir / "final_model")
        env.close()
        print(f"Saved {run_dir / 'final_model.zip'}")


if __name__ == "__main__":
    main()
