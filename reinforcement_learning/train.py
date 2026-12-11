"""
Train PPO on BrickGraspEnv, one curriculum stage per run.

Run from the repo root:
    python -m reinforcement_learning.train --stage fixed --timesteps 500000
    python -m reinforcement_learning.train --stage fixed --resume --timesteps 500000          # 500k more steps on the same run
    python -m reinforcement_learning.train --stage planar --load runs/fixed/best_model.zip   # next stage from the last one
    tensorboard --logdir runs
"""
import argparse
from pathlib import Path

import numpy as np
import json
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecTransposeImage

from reinforcement_learning.callbacks import InfoTensorboardCallback, ProgressCallback
from reinforcement_learning.env import CURRICULUM, BrickGraspEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"

def newest_model(run_dir):
    # final_model.zip is only written when a session ends; after a crash or power loss the newest checkpoint is newer
    files = [run_dir / "final_model.zip", *(run_dir / "checkpoints").glob("*.zip")]
    return max((f for f in files if f.exists()), key=lambda f: f.stat().st_mtime)

class EnvStateCallback(BaseCallback):
    # Saves the ramp position after every rollout, so even a crash resumes at the right spread / pile size
    def __init__(self, save_fn):
        super().__init__()
        self.save_fn = save_fn

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.save_fn()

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
    parser.add_argument("--load", default=None, help="model .zip to start from (e.g. the previous stage), fresh step count")
    parser.add_argument("--resume", action="store_true",
                        help="continue this stage's run from its final_model.zip: keeps the step count, "
                             "TensorBoard curve and best eval reward; --timesteps is then the number of extra steps")
    parser.add_argument("--lr", type=float, default=None, help="override the learning rate (works with --resume too)")

    args = parser.parse_args()

    if args.resume and args.load:
        parser.error("use either --resume or --load, not both")

    stage = next(s for s in CURRICULUM if s.name == args.stage)
    run_dir = RUNS / stage.name
    run_dir.mkdir(parents=True, exist_ok=True)

    # What --resume needs that the model .zip doesn't store: the ramp position and a seed offset
    state_file = run_dir / "env_state.json"
    saved = {"train": 0, "eval": 0, "resumes": -1}
    if args.resume and state_file.exists():
        saved = json.loads(state_file.read_text())
    resumes = saved["resumes"] + 1 if args.resume else 0
    seed = args.seed * 1000 + 100 * resumes            # new brick sequence after each resume

    env = VecMonitor(SubprocVecEnv([make_env(stage, i, seed) for i in range(args.n_envs)]))
    # Separate seed from the training envs. SB3 wraps the training env in VecTransposeImage (HWC -> CHW image),
    # so wrap the eval env the same way to match
    eval_env = VecTransposeImage(VecMonitor(DummyVecEnv([make_env(stage, 999, seed)])))
    env.set_attr("ramp_episodes", saved["train"])
    eval_env.set_attr("ramp_episodes", saved["eval"])

    def save_env_state():
        # VecMonitor counts finished episodes in the main process, so this still works after Ctrl+C
        state_file.write_text(json.dumps({
            "train": saved["train"] + env.episode_count // args.n_envs,
            "eval": saved["eval"] + eval_env.episode_count,
            "resumes": resumes,
        }))

    if args.resume:
        args.load = str(newest_model(run_dir))
    if not args.load:
        model = PPO(
            "MultiInputPolicy", env,      # CNN on the wrist image + MLP on the state vector
            n_steps=512,                  # per env per rollout -> 512 * n_envs transitions per update
            batch_size=256,
            n_epochs=10,
            learning_rate=1e-4,
            target_kl=0.02,
            gamma=0.99,
            seed=args.seed,
            tensorboard_log=str(RUNS),
            verbose=0,                    # ProgressCallback prints instead
            policy_kwargs=dict(log_std_init=-1.0)
        )

    # Curbs the std noise in training, stops mean action from drifting much (This is when a policy is being loaded for a next stage)
    if args.load:
        extra = {} if args.resume else {"target_kl": 0.02, "learning_rate": 3e-5}
        if args.lr:
            extra["learning_rate"] = args.lr
        model = PPO.load(args.load, env=env, tensorboard_log=str(RUNS), **extra)
        # model.policy.log_std.data.fill_(-2.3)   # std ≈ 0.2 (was ≈ 0.34)
        if not args.resume:
            model.policy.log_std.data.fill_(-1.0)



    # Every ~25k steps run 30 stochastic episodes (the deterministic mean action doesn't grasp yet while std is high);
    # saves best_model.zip when the mean reward improves
    eval_callback = EvalCallback(eval_env, n_eval_episodes=30, eval_freq=max(25_000 // args.n_envs, 1), deterministic=False,
                                 best_model_save_path=str(run_dir), log_path=str(run_dir / "eval"), verbose=0)
    callbacks = [
        InfoTensorboardCallback(),
        ProgressCallback(args.timesteps, print_freq=10_000),
        CheckpointCallback(save_freq=max(50_000 // args.n_envs, 1), save_path=str(run_dir / "checkpoints")),
        EnvStateCallback(save_env_state),
        eval_callback,
    ]

    eval_file = run_dir / "eval" / "evaluations.npz"
    if args.resume and eval_file.exists():
        # Carry over the previous evaluations so evaluations.npz keeps its history and best_model.zip
        # is only replaced by a model that beats the best one so far
        old = np.load(eval_file)
        eval_callback.evaluations_timesteps = old["timesteps"].tolist()
        eval_callback.evaluations_results = old["results"].tolist()
        eval_callback.evaluations_length = old["ep_lengths"].tolist()
        eval_callback.best_mean_reward = float(old["results"].mean(axis=1).max())

    print("----- Training started -----")
    print(f"  stage:      {stage.name} (pos_noise {stage.pos_noise} m, rot_noise {stage.rot_noise} rad)")
    print(f"  timesteps:  {args.timesteps:,}")
    print(f"  n_envs:     {args.n_envs}")
    print(f"  seed:       {args.seed}")
    print(f"  loaded:     {args.load or 'no (new model)'}" + (f" (resuming at step {model.num_timesteps:,})" if args.resume else ""))
    print(f"  PPO:        n_steps {model.n_steps}, batch_size {model.batch_size}, n_epochs {model.n_epochs}, "
          f"lr {model.learning_rate}, gamma {model.gamma}, device {model.device}")
    print(f"  output:     {run_dir}", flush=True)
    print("----------------------------\n\n")

    try:
        model.learn(args.timesteps, callback=callbacks, tb_log_name=stage.name,
                    reset_num_timesteps=not args.resume)   # resume: continue the step count and TensorBoard run
    finally:  # also save on Ctrl+C
        save_env_state()
        model.save(run_dir / "final_model")
        env.close()
        eval_env.close()
        print(f"Saved {run_dir / 'final_model.zip'} (best eval model: {run_dir / 'best_model.zip'})")


if __name__ == "__main__":
    main()
