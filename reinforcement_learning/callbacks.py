"""
Training callbacks for BrickGraspEnv.

InfoTensorboardCallback  logs what step() returns in `info` to TensorBoard:
    per step (averaged over each rollout):  reward components, grasped
    per episode:                            grasped at any point, diverged, split by good / damaged brick
ProgressCallback          prints a progress line every `print_freq` timesteps.
"""
import time
from collections import defaultdict

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class InfoTensorboardCallback(BaseCallback):

    def _on_training_start(self):
        n_envs = self.training_env.num_envs
        self.step_values = defaultdict(list)        # name -> values collected during this rollout
        self.episode_values = defaultdict(list)     # name -> one value per finished episode
        self.ep_grasped = np.zeros(n_envs, dtype=bool)  # did this env's current episode grasp at any point

    def _on_step(self):
        infos, dones = self.locals["infos"], self.locals["dones"]
        for i, (info, done) in enumerate(zip(infos, dones)):
            # Per-step values
            for name, value in (info.get("reward components") or {}).items():
                self.step_values[f"reward/{name}"].append(float(value))
            self.step_values["step/grasped"].append(float(info.get("grasped", 0)))
            self.ep_grasped[i] |= bool(info.get("grasped", 0))

            # Per-episode values, when this env's episode just ended
            if done:
                kind = "damaged" if info.get("damaged") else "good"
                self.episode_values["episode/grasp_rate"].append(float(self.ep_grasped[i]))
                self.episode_values[f"episode/grasp_rate_{kind}"].append(float(self.ep_grasped[i]))
                self.episode_values["episode/diverged_rate"].append(float(info.get("diverged", False)))
                self.episode_values["episode/success"].append(float(info.get("success", False)))
                self.episode_values["episode/botched_grasp"].append(float(info.get("botched_grasp", False)))
                self.ep_grasped[i] = False
        return True

    def _on_rollout_end(self):
        # SB3 writes the logger to TensorBoard right after each rollout, so record the averages here
        for name, values in self.step_values.items():
            self.logger.record(name, np.mean(values))
        for name, values in self.episode_values.items():
            self.logger.record(name, np.mean(values))
        self.step_values.clear()
        self.episode_values.clear()


class ProgressCallback(BaseCallback):

    def __init__(self, total_timesteps, print_freq=1_000):
        super().__init__()
        self.total = total_timesteps
        self.print_freq = print_freq
        self.next_print = print_freq

    def _on_training_start(self):
        self.start_time = time.time()
        self.start_steps = self.num_timesteps   # non-zero when continuing a loaded model
        self.next_print = self.start_steps + self.print_freq

    def _on_step(self):
        if self.num_timesteps < self.next_print:
            return True
        self.next_print += self.print_freq

        done = self.num_timesteps - self.start_steps
        elapsed = time.time() - self.start_time
        fps = done / max(elapsed, 1e-9)
        eta = (self.total - done) / max(fps, 1e-9)

        episodes = self.model.ep_info_buffer    # last 100 finished episodes (filled by VecMonitor)
        ep_text = (f"ep reward {np.mean([e['r'] for e in episodes]):.1f}, ep length {np.mean([e['l'] for e in episodes]):.0f}"
                   if episodes else "no finished episodes yet")
        print(f"[{100 * done / self.total:5.1f}%] {done:,}/{self.total:,} steps | {fps:.0f} steps/s | "
              f"elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min | {ep_text}", flush=True)
        return True
