"""Train SAC on CarRacing-v3.   python sac/train_sac.py --steps 200000"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from env import RacingEnv  # noqa: E402
from replay import Replay  # noqa: E402
from sac import SAC  # noqa: E402

EVAL_SEEDS = range(1000, 1005)
REWARD_SCALE = 0.1


def shrink(obs):
    """4 x 84 x 84 -> 4 x 42 x 42 by averaging 2x2 blocks."""
    return obs.reshape(4, 42, 2, 42, 2).mean((2, 4)).astype(np.uint8)


def evaluate(agent, seeds):
    env, results = RacingEnv(), []
    for seed in seeds:
        obs, done = shrink(env.reset(seed)), False
        while not done:
            a = agent.act(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step((a + 1) / 2)
            obs, done = shrink(obs), terminated or truncated
        results.append((seed, env.ret, info["tiles"]))
    env.close()
    return results


def writer(path, header):
    f = open(path, "w", newline="")
    w = csv.writer(f)
    w.writerow(header)

    def row(*values):
        w.writerow(values)
        f.flush()
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200_000, help="agent steps (x4 = frames)")
    p.add_argument("--warmup", type=int, default=5_000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--update-every", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--minutes", type=float, default=150, help="stop early after this long")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/sac")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    new_track = lambda: int(rng.integers(1_000_000, 2**31 - 1))
    agent = SAC()
    buf = Replay(int(args.steps * 1.05) + 1000)
    episodes = writer(f"{args.out}/episodes.csv", ["step", "return", "length", "tiles"])
    updates = writer(f"{args.out}/updates.csv",
                     ["step", "critic_loss", "actor_loss", "alpha", "entropy", "q", "seconds"])
    evals = writer(f"{args.out}/evals.csv", ["step", "mean_return", "min_return", "max_return", "mean_tiles"])

    env = RacingEnv(patience=args.patience)
    obs = shrink(env.reset(new_track()))
    buf.begin_episode(obs[-1])
    start, stats, best = time.time(), [], -1e9
    for step in range(1, args.steps + 1):
        a = rng.uniform(-1, 1, 2).astype(np.float32) if step <= args.warmup else agent.act(obs)
        nxt, reward, terminated, truncated, info = env.step((a + 1) / 2)
        obs = shrink(nxt)
        buf.add(a, reward * REWARD_SCALE, float(terminated), obs[-1])
        if terminated or truncated:
            episodes(step, env.ret, env.length, info["tiles"])
            obs = shrink(env.reset(new_track()))
            buf.begin_episode(obs[-1])

        if step > args.warmup and step % args.update_every == 0:
            stats.append(agent.update(*buf.sample(args.batch, rng)))
            if len(stats) == 500:
                updates(step, *np.mean(stats, axis=0), time.time() - start)
                stats = []

        out_of_time = time.time() - start > args.minutes * 60
        if step % args.eval_every == 0 or step == args.steps or out_of_time:
            res = evaluate(agent, EVAL_SEEDS)
            scores = [r[1] for r in res]
            evals(step, np.mean(scores), min(scores), max(scores), np.mean([r[2] for r in res]))
            print(f"step {step}  eval {np.mean(scores):.0f}  t {time.time() - start:.0f}s", flush=True)
            weights = {"actor": agent.actor.state_dict(), "encoder": agent.critic.encoder.state_dict()}
            torch.save(weights, f"{args.out}/last.pt")
            if np.mean(scores) > best:
                best = float(np.mean(scores))
                torch.save(weights, f"{args.out}/best.pt")
        if out_of_time:
            break


if __name__ == "__main__":
    main()
