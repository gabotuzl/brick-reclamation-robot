"""
Presentation figures for the pile-stage grasp policy.

Reads the TensorBoard runs in results/tensorboard/ and the evaluation episodes in results/eval/,
writes PNG + PDF figures to results/figures/.

Run from the repo root:
    python -m reinforcement_learning.results.plot_results
"""
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = Path(__file__).parent
FIGS = HERE / "figures"

RL_COLOR, SCRIPTED_COLOR, ABANDONED_COLOR = "#2a78d6", "#eb6834", "#9a9a95"
FINAL_STEP = 8_373_408   # the kept model (results/model/)
INTERVENTIONS = [        # (env step, label, label row above the plot) - changes made when resuming training
    (2_102_320, "rollback, floor penalty 0.5 → 0.05", 0),
    (5_104_688, "std 0.34 → 0.20", 0),
    (6_496_784, "std 0.20 → 0.15", 0),
    (7_677_504, "3 cm target margin", 1),
    (8_411_320, "std 0.15 → 0.10", 0),
]

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e4e0", "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "tight",
})


def load_scalars(run_dir, tag):
    """One (steps, values) series for `tag` across all event files of a run.
    Each resume starts a new file; where a later file overlaps an earlier one (a rollback), the later one wins."""
    files = []
    for f in sorted(glob.glob(str(run_dir / "events*"))):
        ea = EventAccumulator(f, size_guidance={"scalars": 0}); ea.Reload()
        if tag in ea.Tags()["scalars"]:
            files.append(np.array([(e.step, e.value) for e in ea.Scalars(tag)]))
    kept = [a[a[:, 0] < nxt[0, 0]] for a, nxt in zip(files, files[1:])] + files[-1:]
    a = np.concatenate(kept)
    return a[:, 0], a[:, 1]


def rolling(x, n=25):
    """Centred rolling mean; each logged point is a small batch of episodes and scatters by ~±0.04."""
    k = np.ones(n) / n
    return np.convolve(np.pad(x, n // 2, mode="edge"), k, mode="valid")[: len(x)]


def mark_interventions(ax, label=True):
    for step, text, row in INTERVENTIONS:
        ax.axvline(step / 1e6, color="#b0b0aa", lw=1, ls="--", zorder=0)
        if label:   # labels sit above the plot, in two rows so neighbours don't collide
            ax.axvline(step / 1e6, ymin=1, ymax=1.02 + 0.08 * row, color="#b0b0aa", lw=1, ls="--", clip_on=False)
            ax.text(step / 1e6, 1.03 + 0.08 * row, text, transform=ax.get_xaxis_transform(),
                    fontsize=10, color="#555555", va="bottom", ha="center")


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", FIGS / f"{name}.png")


def load_eval(pattern):
    episodes = []
    for f in sorted(HERE.glob(f"eval/{pattern}")):
        episodes += [json.loads(l) for l in open(f) if l.startswith("{")]
    return episodes


def success_stats(episodes):
    p = np.mean([e["kind"] == "success" for e in episodes])
    return p, np.sqrt(p * (1 - p) / len(episodes))   # binomial standard error


# ---------------------------------------------------------------- 1. training success with interventions
def fig_training_success():
    steps, succ = load_scalars(HERE / "tensorboard/pile_7", "episode/success")
    p_steps, p_succ = load_scalars(HERE / "tensorboard/pile_penalty05", "episode/success")

    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.plot(steps / 1e6, succ, color=RL_COLOR, lw=0.8, alpha=0.25)
    ax.plot(steps / 1e6, rolling(succ), color=RL_COLOR, lw=2, label="kept run")
    ax.plot(p_steps / 1e6, rolling(p_succ), color=ABANDONED_COLOR, lw=2, label="floor penalty 0.5 (abandoned)")
    mark_interventions(ax)
    final = np.argmin(np.abs(steps - FINAL_STEP))
    ax.plot(steps[final] / 1e6, rolling(succ)[final], "o", ms=9, color=RL_COLOR, mec="white", mew=2, zorder=5)
    ax.annotate("final model", (steps[final] / 1e6, rolling(succ)[final]), xytext=(0, -60),
                textcoords="offset points", ha="center", fontsize=11,
                bbox=dict(fc="white", ec="none", pad=1), arrowprops=dict(arrowstyle="-", color="#555555"))
    ax.set(xlabel="environment steps (millions)", ylabel="success rate (training, stochastic)",
           ylim=(0, 1.0), xlim=(0, steps[-1] / 1e6))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title("Training success on the pile stage", loc="left", pad=55)
    ax.legend(loc="lower right")
    ax.text(0, -0.2, "Piles grow from 3 to 30 bricks over the first part of training. Faint line: logged points; "
            "bold: rolling mean of 25.", transform=ax.transAxes, fontsize=10, color="#666666")
    save(fig, "1_training_success")


# ---------------------------------------------------------------- 2. action noise vs botched grasps
def fig_std_vs_botched():
    s_steps, std = load_scalars(HERE / "tensorboard/pile_7", "train/std")
    b_steps, botched = load_scalars(HERE / "tensorboard/pile_7", "episode/botched_grasp")

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"hspace": 0.15})
    top.plot(s_steps / 1e6, std, color=RL_COLOR, lw=2)
    top.set(ylabel="action std", ylim=(0, 0.4))
    top.set_title("Lowering the action noise cut the botched grasps", loc="left", pad=55)
    mark_interventions(top)
    bottom.plot(b_steps / 1e6, botched, color=RL_COLOR, lw=0.8, alpha=0.25)
    bottom.plot(b_steps / 1e6, rolling(botched), color=RL_COLOR, lw=2)
    bottom.set(xlabel="environment steps (millions)", ylabel="botched-grasp rate", ylim=(0, None),
               xlim=(0, s_steps[-1] / 1e6))
    mark_interventions(bottom, label=False)
    save(fig, "2_std_vs_botched")


# ---------------------------------------------------------------- 3. final comparison, realistic estimator noise
def fig_final_comparison():
    rl, scripted = load_eval("rl_jaw0_*.jsonl"), load_eval("scripted_jaw0_*.jsonl")
    names, colors = ["RL policy", "scripted descent"], [RL_COLOR, SCRIPTED_COLOR]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"wspace": 0.35})
    for i, (eps, c) in enumerate(zip([rl, scripted], colors)):
        p, se = success_stats(eps)
        left.bar(i, p, width=0.6, color=c, yerr=se, capsize=6, ecolor="#444444")
        left.text(i, p + se + 0.02, f"{p:.3f}", ha="center", fontsize=13)
        steps = np.mean([e["len"] for e in eps if e["kind"] == "success"])
        right.bar(i, steps, width=0.6, color=c)
        right.text(i, steps + 1.5, f"{steps:.0f}", ha="center", fontsize=13)
    left.set(xticks=[0, 1], xticklabels=names, ylim=(0, 1.1), ylabel="success rate")
    left.set_title("Success", loc="left")
    right.set(xticks=[0, 1], xticklabels=names, ylabel="steps per successful pick (20 Hz)")
    right.set_title("Speed", loc="left")
    fig.suptitle("Full piles, realistic pose-estimate noise", x=0.125, ha="left", fontsize=16, fontweight="bold", y=1.04)
    fig.text(0.125, -0.06, f"Deterministic actions, same piles, {len(rl)} episodes each. Error bars: ±1 standard error.",
             fontsize=10, color="#666666")
    save(fig, "3_final_comparison")


# ---------------------------------------------------------------- 4. robustness to pose-estimate error
def fig_jaw_error():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for name, prefix, color in [("RL policy", "rl", RL_COLOR), ("scripted descent", "scripted", SCRIPTED_COLOR)]:
        pts = []
        for f in HERE.glob(f"eval/{prefix}_jaw*_seed*.jsonl"):
            pts.append(int(f.name.split("_jaw")[1].split("_")[0]))
        errs = sorted(set(pts))
        stats = [success_stats(load_eval(f"{prefix}_jaw{j}_*.jsonl")) for j in errs]
        p, se = np.array(stats).T
        ax.errorbar(errs, p, yerr=se, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, capsize=4, label=name)
        ax.text(errs[-1] + 0.4, p[-1], name, color="#333333", va="center", fontsize=12)
    ax.axvspan(7.5, 21, color="#f3f3f0", zorder=0)
    ax.text(9.3, 0.6, "error larger than the\nfinger clearance (~7.5 mm)", fontsize=10, color="#666666", va="center")
    ax.set(xlabel="added pose-estimate error along the jaw axis (mm)", ylabel="success rate",
           ylim=(0, 1.05), xlim=(-0.5, 20.5), xticks=[0, 4, 8, 12, 16])
    ax.set_title("The RL policy corrects pose errors with its camera", loc="left")
    ax.legend(loc="lower left")
    ax.text(0, -0.2, "Full piles, deterministic actions. Error added on top of the realistic estimator noise. "
            "Error bars: ±1 standard error.", transform=ax.transAxes, fontsize=10, color="#666666")
    save(fig, "4_jaw_error_robustness")


if __name__ == "__main__":
    fig_training_success()
    fig_std_vs_botched()
    fig_final_comparison()
    fig_jaw_error()
