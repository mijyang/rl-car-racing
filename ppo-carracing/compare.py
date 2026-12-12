"""Compare the baseline and fine-tuned models on the same 100 test tracks.
python compare.py   (reads results/ and results_finetuned/, writes results_finetuned/comparison.png)"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


base, fine = load("results/test_episodes.csv"), load("results_finetuned/test_episodes.csv")
assert (base["seed"] == fine["seed"]).all()
diff = fine["return"] - base["return"]
boot = np.random.default_rng(0).choice(diff, (10_000, len(diff))).mean(1)
stats = {
    "baseline_mean": base["return"].mean(), "finetuned_mean": fine["return"].mean(),
    "baseline_median": np.median(base["return"]), "finetuned_median": np.median(fine["return"]),
    "mean_difference": diff.mean(), "difference_95ci": np.percentile(boot, [2.5, 97.5]).tolist(),
    "tracks_improved": int((diff > 0).sum()),
    "baseline_tiles": base["tiles"].mean(), "finetuned_tiles": fine["tiles"].mean(),
    "baseline_900_plus": int((base["return"] >= 900).sum()),
    "finetuned_900_plus": int((fine["return"] >= 900).sum()),
}
print(json.dumps(stats, indent=2))
with open("results_finetuned/comparison.json", "w") as f:
    json.dump(stats, f, indent=2)

ev = load("runs/finetune/evals.csv")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].plot(ev["step"], ev["mean_return"], marker="o")
ax[0].set_title("Fine-tuning: score on 10 selection tracks")
ax[0].set_xlabel("additional agent steps")
ax[0].set_ylabel("mean return")
bins = np.linspace(min(base["return"].min(), fine["return"].min()), 950, 25)
ax[1].hist(base["return"], bins, alpha=0.6, label="baseline")
ax[1].hist(fine["return"], bins, alpha=0.6, label="fine-tuned")
ax[1].set_title("100 test tracks")
ax[1].set_xlabel("return")
ax[1].set_ylabel("tracks")
ax[1].legend()
ax[2].scatter(base["return"], fine["return"], s=12)
ax[2].plot([bins[0], 950], [bins[0], 950], "k--", lw=1)
ax[2].set_title("Same track, both models (above line = better)")
ax[2].set_xlabel("baseline return")
ax[2].set_ylabel("fine-tuned return")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results_finetuned/comparison.png", dpi=150)
