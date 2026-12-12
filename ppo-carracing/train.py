"""Train PPO on CarRacing-v3.   python train.py --total-steps 1000000 --out runs/main"""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from env import RacingEnv
from ppo import ActorCritic, compute_gae, ppo_update

EVAL_SEEDS = range(1000, 1005)  # for tracking progress and picking the best checkpoint
REWARD_SCALE = 0.1


def worker(pipe, seed, patience):
    env = RacingEnv(patience=patience)
    rng = np.random.default_rng(seed)
    new_track = lambda: int(rng.integers(1_000_000, 2**31 - 1))  # never an eval seed
    obs = env.reset(new_track())
    pipe.send(obs)
    while True:
        action = pipe.recv()
        if action is None:
            break
        obs, reward, terminated, truncated, info = env.step(action)
        final_obs, episode = None, None
        if terminated or truncated:
            episode = (env.ret, env.length, info["tiles"], int(info["lap_finished"]))
            if truncated and not terminated:
                final_obs = obs
            obs = env.reset(new_track())
        pipe.send((obs, reward, terminated or truncated, final_obs, episode))


@torch.no_grad()
def evaluate(net, seeds):
    """Deterministic policy (mean action), full-length episodes, unmodified score."""
    env = RacingEnv()
    results = []
    for seed in seeds:
        obs, done = env.reset(seed), False
        while not done:
            dist, _ = net(torch.from_numpy(obs[None]))
            obs, _, terminated, truncated, info = env.step(dist.mean[0].numpy())
            done = terminated or truncated
        results.append((seed, env.ret, info["tiles"], int(info["lap_finished"])))
    env.close()
    return results


class CSVLog:
    def __init__(self, path, header, append):
        new = not (append and os.path.exists(path))
        self.f = open(path, "w" if new else "a", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(header)

    def row(self, *values):
        self.w.writerow(values)
        self.f.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=int, default=1_000_000, help="agent steps (x4 = frames)")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--eval-every", type=int, default=20, help="in updates")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/main")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init", help="fine-tune: start from these network weights (fresh optimizer)")
    p.add_argument("--n-eval", type=int, default=len(EVAL_SEEDS),
                   help="tracks (seeds 1000+) used to pick the best checkpoint")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    net = ActorCritic()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    update, best = 0, -1e9
    eval_seeds = range(EVAL_SEEDS.start, EVAL_SEEDS.start + args.n_eval)
    if args.init:
        net.load_state_dict(torch.load(args.init, weights_only=True))
    ckpt = os.path.join(args.out, "checkpoint.pt")
    if args.resume:
        state = torch.load(ckpt, weights_only=True)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        update, best = state["update"], state["best"]

    episodes = CSVLog(f"{args.out}/episodes.csv",
                      ["step", "return", "length", "tiles", "lap_finished"], args.resume)
    updates = CSVLog(f"{args.out}/updates.csv",
                     ["step", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                      "explained_variance", "lr", "seconds"], args.resume)
    evals = CSVLog(f"{args.out}/evals.csv",
                   ["step", "mean_return", "min_return", "max_return", "mean_tiles"], args.resume)

    pipes, procs = [], []
    for i in range(args.n_envs):
        parent, child = mp.Pipe()
        proc = mp.Process(target=worker, daemon=True,
                          args=(child, args.seed * 1000 + i + update * 100, args.patience))
        proc.start()
        pipes.append(parent)
        procs.append(proc)
    obs = np.stack([c.recv() for c in pipes])

    T, N = args.rollout, args.n_envs
    n_updates = args.total_steps // (T * N)
    obs_buf = np.zeros((T, N, 4, 84, 84), np.uint8)
    act_buf = np.zeros((T, N, 2), np.float32)
    logp_buf, val_buf, next_val_buf, rew_buf, end_buf = (np.zeros((T, N), np.float32) for _ in range(5))
    start = time.time()

    if args.init and not args.resume:  # the starting weights are the score to beat
        res = evaluate(net, eval_seeds)
        scores = [r[1] for r in res]
        best = float(np.mean(scores))
        evals.row(0, best, min(scores), max(scores), np.mean([r[2] for r in res]))
        torch.save(net.state_dict(), f"{args.out}/best.pt")
        print(f"step 0  eval {best:.0f}", flush=True)

    while update < n_updates:
        lr = args.lr * (1 - 0.9 * update / n_updates)  # linear decay to 10%
        for g in opt.param_groups:
            g["lr"] = lr

        # 1. collect T steps from each of N environments
        for t in range(T):
            with torch.no_grad():
                dist, value = net(torch.from_numpy(obs))
                action = dist.sample().clamp(1e-5, 1 - 1e-5)
                logp = dist.log_prob(action).sum(-1)
            obs_buf[t], act_buf[t] = obs, action.numpy()
            logp_buf[t], val_buf[t] = logp.numpy(), value.numpy()
            if t > 0:
                next_val_buf[t - 1] = np.where(end_buf[t - 1], next_val_buf[t - 1], val_buf[t])
            for i, c in enumerate(pipes):
                c.send(act_buf[t, i])
            results = [c.recv() for c in pipes]
            for i, (o, reward, ended, final_obs, episode) in enumerate(results):
                obs[i] = o
                rew_buf[t, i] = reward * REWARD_SCALE
                end_buf[t, i] = ended
                next_val_buf[t, i] = 0.0
                if final_obs is not None:  # time-limit cut: bootstrap from the last state
                    with torch.no_grad():
                        next_val_buf[t, i] = net(torch.from_numpy(final_obs[None]))[1].item()
                if episode is not None:
                    episodes.row((update * T + t + 1) * N, *episode)
        with torch.no_grad():
            last_value = net(torch.from_numpy(obs))[1].numpy()
        next_val_buf[T - 1] = np.where(end_buf[T - 1], next_val_buf[T - 1], last_value)

        # 2. advantages, then K epochs of clipped updates
        adv, ret = compute_gae(rew_buf, val_buf, next_val_buf, end_buf, args.gamma, args.lam)
        flat = lambda x: torch.from_numpy(x.reshape(T * N, *x.shape[2:]))
        stats = ppo_update(net, opt, (flat(obs_buf), flat(act_buf), flat(logp_buf), flat(adv), flat(ret)),
                           clip=args.clip, epochs=args.epochs, minibatch=args.minibatch,
                           ent_coef=args.ent_coef)
        update += 1
        step = update * T * N
        explained = 1 - np.var(ret - val_buf) / (np.var(ret) + 1e-8)
        updates.row(step, *stats.values(), explained, lr, time.time() - start)

        if update % args.eval_every == 0 or update == n_updates:
            res = evaluate(net, eval_seeds)
            scores = [r[1] for r in res]
            evals.row(step, np.mean(scores), min(scores), max(scores), np.mean([r[2] for r in res]))
            print(f"step {step}  eval {np.mean(scores):.0f}  [{min(scores):.0f}, {max(scores):.0f}]", flush=True)
            if np.mean(scores) > best:
                best = float(np.mean(scores))
                torch.save(net.state_dict(), f"{args.out}/best.pt")
        state = {"net": net.state_dict(), "opt": opt.state_dict(), "update": update, "best": best}
        torch.save(state, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    for c in pipes:
        c.send(None)
    for proc in procs:
        proc.join()


if __name__ == "__main__":
    main()
