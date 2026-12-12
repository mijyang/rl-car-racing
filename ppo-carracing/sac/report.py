"""100-track test and graphs for SAC.   python sac/report.py"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from sac import SAC  # noqa: E402
from train_sac import evaluate  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"


def load(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def test(model="model/sac_best.pt", n=100):
    torch.set_num_threads(1)
    agent = SAC()
    w = torch.load(model, weights_only=True)
    agent.actor.load_state_dict(w["actor"])
    agent.critic.encoder.load_state_dict(w["encoder"])
    res = evaluate(agent, range(10_000, 10_000 + n))
    s = np.array([r[1] for r in res])
    with open("results/sac_test_episodes.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["seed", "return", "tiles"])
        out.writerows(res)
    summary = {"episodes": n, "mean": s.mean(), "std": s.std(), "median": np.median(s), "min": s.min(),
               "max": s.max(), "mean_tiles": np.mean([r[2] for r in res])}
    summary = {k: float(v) for k, v in summary.items()}
    with open("results/sac_test_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)


def plots():
    plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e8e8e8", "legend.frameon": False})
    ep, ev, up = (load(f"runs/sac/{n}.csv") for n in ("episodes", "evals", "updates"))
    ppo_ep, ppo_ev = load("runs/main/episodes.csv"), load("runs/main/evals.csv")
    end = ep["step"].max()

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=130)
    for data, color, name in ((ppo_ep, ORANGE, "PPO"), (ep, BLUE, "SAC")):
        data = data[data["step"] <= end]
        k = min(50, len(data))
        mean = np.convolve(data["return_"], np.ones(k) / k, mode="valid")
        ax.plot(data["step"][k - 1:] / 1e3, mean, color=color, lw=2.2, label=f"{name}, training (mean of {k})")
    ax.plot(ev["step"] / 1e3, ev["mean_return"], "o--", color=BLUE, label="SAC, test on 5 tracks")
    p = ppo_ev[ppo_ev["step"] <= end]
    ax.plot(p["step"] / 1e3, p["mean_return"], "o--", color=ORANGE, label="PPO, test on 5 tracks")
    ax.set(xlabel="agent steps (thousands)", ylabel="episode score", title="SAC vs PPO at equal experience")
    ax.legend(fontsize=13)
    fig.tight_layout()
    fig.savefig("results/sac_learning_curve.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), dpi=130, sharex=True)
    for ax, (key, title) in zip(axes.flat, [("critic_loss", "Critic loss"), ("q", "Average Q estimate"),
                                            ("entropy", "Policy entropy"), ("alpha", "Temperature alpha")]):
        ax.plot(up["step"] / 1e3, up[key], color=BLUE, lw=2)
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("agent steps (thousands)")
    fig.tight_layout()
    fig.savefig("results/sac_diagnostics.png")


if __name__ == "__main__":
    plots()
    test()
