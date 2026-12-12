"""Final test on unseen tracks.   python evaluate.py --model runs/main/best.pt --gif results/drive.gif"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image

from env import RacingEnv
from ppo import ActorCritic
from train import evaluate

TEST_SEEDS = range(10_000, 10_100)  # 100 tracks never used for training or model selection


def random_baseline(seeds):
    env, rng, scores = RacingEnv(), np.random.default_rng(0), []
    for seed in seeds:
        env.reset(seed)
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(rng.random(2))
            done = terminated or truncated
        scores.append(env.ret)
    return scores


@torch.no_grad()
def record_gif(net, seed, path):
    env = RacingEnv()
    obs, done, frames = env.reset(seed), False, []
    while not done:
        dist, _ = net(torch.from_numpy(obs[None]))
        obs, _, terminated, truncated, _ = env.step(dist.mean[0].numpy())
        done = terminated or truncated
        big = env.env.unwrapped._render("rgb_array")
        frames.append(Image.fromarray(big).resize((300, 200)))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="model/best.pt")
    p.add_argument("--out", default="results")
    p.add_argument("--gif", default=None)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(1)
    net = ActorCritic()
    net.load_state_dict(torch.load(args.model, weights_only=True))
    net.eval()

    res = evaluate(net, TEST_SEEDS)
    with open(f"{args.out}/test_episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "return", "tiles"])
        w.writerows(r[:3] for r in res)
    scores = np.array([r[1] for r in res])
    rand = np.array(random_baseline(TEST_SEEDS[:20]))
    summary = {
        "episodes": len(scores),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "median": float(np.median(scores)),
        "min": float(scores.min()),
        "max": float(scores.max()),
        "share_900_plus": float((scores >= 900).mean()),
        "mean_tiles": float(np.mean([r[2] for r in res])),
        "share_95pct_tiles": float(np.mean([r[2] >= 0.95 for r in res])),
        "random_policy_mean": float(rand.mean()),
    }
    with open(f"{args.out}/test_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if args.gif:
        median_seed = res[int(np.argsort(scores)[len(scores) // 2])][0]  # a typical run, not the best
        record_gif(net, median_seed, args.gif)


if __name__ == "__main__":
    main()
