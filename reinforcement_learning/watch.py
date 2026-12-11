"""
Watch a trained policy in the MuJoCo viewer, in real time, and print how each episode went.

Run from the repo root:
    python -m reinforcement_learning.watch --stage fixed                                    # runs/fixed/best_model.zip
    python -m reinforcement_learning.watch --stage planar --model runs/fixed/final_model.zip
    python -m reinforcement_learning.watch --stage fixed --stochastic                       # with the training noise

Close the viewer window to stop.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
from stable_baselines3 import PPO

from reinforcement_learning.env import CURRICULUM, BrickGraspEnv
from reinforcement_learning.train import RUNS


torch.backends.nnpack.set_flags(False)   # silences the "Could not initialize NNPACK" warning printed on every CPU forward pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="fixed", choices=[s.name for s in CURRICULUM])
    parser.add_argument("--ramp_episodes", type=int, default=0)
    parser.add_argument("--model", default=None, help="model .zip (default: runs/<stage>/best_model.zip)")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--stochastic", action="store_true", help="sample actions like in training (default: deterministic, like eval)")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed, e.g. 0.5 for slow motion")
    args = parser.parse_args()

    stage = next(s for s in CURRICULUM if s.name == args.stage)
    model_path = args.model or str(RUNS / stage.name / "best_model.zip")
    model = PPO.load(model_path, device="cpu")
    env = BrickGraspEnv(stage=stage, seed=args.seed)
    env.ramp_episodes = args.ramp_episodes
    print(f"Model: {model_path}\nStage: {stage.name}, {'stochastic' if args.stochastic else 'deterministic'} actions\n")

    results = []
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for episode in range(args.episodes):
            obs, _ = env.reset()
            viewer.sync()
            total, ever_grasped, done = 0.0, False, False
            while not done and viewer.is_running():
                start = time.time()
                action, _ = model.predict(obs, deterministic=not args.stochastic)
                g = action[-1] # The gripper's hysteresis band narrowed a bit
                action[-1] = -1.0 if g < -0.2 else 1.0 if g > 0.2 else (-1.0 if env.grip_closed else 1.0)
                with viewer.lock():
                    obs, reward, terminated, truncated, info = env.step(action)
                viewer.sync()
                total += reward
                ever_grasped |= bool(info["grasped"])
                done = terminated or truncated
                time.sleep(max(0.0, env.dt / args.speed - (time.time() - start)))   # one step = env.dt of sim time
            if not viewer.is_running():
                break

            end = "diverged" if info["diverged"] else "success" if info["success"] else "botched" if info["botched_grasp"] else "out of bounds" if terminated else "time limit"
            print(f"Episode {episode + 1:2d}: reward {total:6.1f} | grasped {'yes' if ever_grasped else 'no ':3s} | "
                  f"{'damaged' if info['damaged'] else 'good':7s} brick | ended by {end}", flush=True)
            results.append((total, ever_grasped))

    # Free the env's offscreen renderers now rather than at interpreter exit (avoids an occasional crash on exit)
    env.renderer.close()
    env.overview_cam.close()

    if results:
        rewards, grasped = np.array(results).T
        print(f"\n{len(results)} episodes: mean reward {rewards.mean():.1f} (± {rewards.std():.1f}), "
              f"grasp rate {100 * grasped.mean():.0f}%")


if __name__ == "__main__":
    main()
