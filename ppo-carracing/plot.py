"""Learning graphs from the CSV logs.   python plot.py runs/main results"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED, BG = "#257de0", "#f47230", "#191919", "#666666", "#ffffff"
plt.rcParams.update({
    "font.size": 17, "axes.titlesize": 18, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
    "axes.grid": True, "grid.color": "#e8e8e8", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": BG, "axes.facecolor": BG,
    "legend.frameon": False, "lines.linewidth": 2.2,
})
X = "agent steps (thousands)"


def load(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def rolling(x, n):
    n = min(n, len(x))
    return np.convolve(x, np.ones(n) / n, mode="valid"), n


def main(run="runs/main", out="results"):
    os.makedirs(out, exist_ok=True)
    ep, up, ev = (load(f"{run}/{n}.csv") for n in ("episodes", "updates", "evals"))

    fig, ax = plt.subplots(figsize=(14, 6), dpi=120)
    ax.scatter(ep["step"] / 1e3, ep["return_"], s=7, color=BLUE, alpha=0.18, label="training episode")
    mean, n = rolling(ep["return_"], 100)
    ax.plot(ep["step"][n - 1:] / 1e3, mean, color=BLUE, label=f"mean of last {n} training episodes")
    ax.plot(ev["step"] / 1e3, ev["mean_return"], "o-", color=ORANGE, ms=7,
            label="evaluation (deterministic, 5 tracks)")
    ax.axhline(900, color=MUTED, ls="--", lw=1.2)
    ax.text(0, 915, "900 = solved", color=MUTED, fontsize=14)
    ax.set(xlabel=X, ylabel="episode score")
    leg = ax.legend(loc="lower right", fontsize=14, frameon=True, framealpha=0.95, edgecolor="none")
    leg.legend_handles[0].set_alpha(1)
    leg.legend_handles[0].set_sizes([40])
    fig.tight_layout()
    fig.savefig(f"{out}/learning_curve.png")

    panels = [("entropy", "Policy entropy (lower = more decided)"),
              ("explained_variance", "Critic explained variance"),
              ("approx_kl", "Approx. KL per update"),
              ("clip_frac", "Share of samples clipped")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 6.4), dpi=120, sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot(up["step"] / 1e3, up[key], color=BLUE, lw=1, alpha=0.3)
        mean, n = rolling(up[key], 20)
        ax.plot(up["step"][n - 1:] / 1e3, mean, color=BLUE)
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel(X)
    fig.tight_layout()
    fig.savefig(f"{out}/diagnostics.png")

    fig, ax = plt.subplots(figsize=(14, 5), dpi=120)
    mean, n = rolling(ep["tiles"] * 100, 100)
    ax.plot(ep["step"][n - 1:] / 1e3, mean, color=BLUE)
    ax.set(xlabel=X, ylabel="% of track visited", ylim=(0, 100),
           title=f"Track covered per training episode (mean of last {n})")
    fig.tight_layout()
    fig.savefig(f"{out}/track_coverage.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
