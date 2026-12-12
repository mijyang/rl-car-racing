"""One-command RL benchmark on CarRacing-v3.

    python benchmark/benchmark.py            # train DQN, A2C, PPO, SAC side by side, then plot
    python benchmark/benchmark.py --quick    # short smoke test
    python benchmark/benchmark.py --plot-only

Every algorithm gets the same environment wrapper, step budget, seed and test tracks.
The environment, actor-critic network, GAE and PPO update are reused from ../ppo-carracing.
"""
import argparse
import copy
import csv
import multiprocessing as mp
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ppo-carracing"))
from env import RacingEnv                                  # noqa: E402
from ppo import ActorCritic, compute_gae, layer, ppo_update  # noqa: E402

GAMMA = 0.99
# discrete actions for DQN, expressed as (steer, throttle) in [0,1]^2
DISCRETE = np.array([[0.5, 0.5], [0.1, 0.5], [0.9, 0.5], [0.5, 1.0], [0.5, 0.2]], np.float32)
TRAIN_EVAL_SEEDS = range(1000, 1002)
TEST_SEEDS = range(10_000, 10_010)


def cnn():
    return nn.Sequential(
        layer(nn.Conv2d(4, 16, 8, 4)), nn.ReLU(),
        layer(nn.Conv2d(16, 32, 4, 2)), nn.ReLU(),
        layer(nn.Conv2d(32, 64, 3, 1)), nn.ReLU(),
        nn.Flatten(), layer(nn.Linear(64 * 7 * 7, 256)), nn.ReLU())


def tensor(obs):
    return torch.from_numpy(np.asarray(obs))


class Replay:
    def __init__(self, size, action_dim):
        self.obs = np.zeros((size, 4, 84, 84), np.uint8)
        self.next = np.zeros_like(self.obs)
        self.act = np.zeros((size, action_dim), np.float32)
        self.rew = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.n, self.size = 0, size

    def add(self, o, a, r, o2, done):
        i = self.n % self.size
        self.obs[i], self.act[i], self.rew[i], self.next[i], self.done[i] = o, a, r, o2, done
        self.n += 1

    def sample(self, k, rng):
        i = rng.integers(0, min(self.n, self.size), k)
        return tuple(tensor(x[i]) for x in (self.obs, self.act, self.rew, self.next, self.done))


# ---------------------------------------------------------------- algorithms
# Each one provides act(obs) for training, policy(obs) for testing, and
# observe(...) which learns and returns a loss when an update happens.

class DQN:
    """Double DQN: deep Q-learning with a replay buffer and a target network."""

    def __init__(self, steps, rng):
        self.q = nn.Sequential(cnn(), layer(nn.Linear(256, len(DISCRETE)), 1.0))
        self.target = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=2.5e-4)
        self.buf, self.rng, self.steps, self.t = Replay(steps, 1), rng, steps, 0
        self.warmup = min(1000, steps // 4)

    def act(self, obs):
        eps = max(0.05, 1.0 - self.t / (0.5 * self.steps))
        if self.rng.random() < eps:
            self.last = int(self.rng.integers(len(DISCRETE)))
        else:
            with torch.no_grad():
                self.last = int(self.q(tensor(obs[None]).float() / 255).argmax())
        return DISCRETE[self.last]

    @torch.no_grad()
    def policy(self, obs):
        return DISCRETE[int(self.q(tensor(obs[None]).float() / 255).argmax())]

    def observe(self, obs, reward, next_obs, terminated, truncated):
        self.buf.add(obs, self.last, reward * 0.1, next_obs, terminated)
        self.t += 1
        if self.t % 1000 == 0:
            self.target.load_state_dict(self.q.state_dict())
        if self.t < self.warmup or self.t % 4:
            return None
        o, a, r, o2, d = self.buf.sample(64, self.rng)
        with torch.no_grad():
            best = self.q(o2.float() / 255).argmax(1, keepdim=True)
            y = r + GAMMA * (1 - d) * self.target(o2.float() / 255).gather(1, best).squeeze(1)
        pred = self.q(o.float() / 255).gather(1, a.long()).squeeze(1)
        loss = F.smooth_l1_loss(pred, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10)
        self.opt.step()
        return loss.item()


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = cnn()
        self.head = layer(nn.Linear(256, 4), 0.01)

    def forward(self, obs):
        a, b = (F.softplus(self.head(self.body(obs.float() / 255))) + 1).chunk(2, -1)
        return Beta(a, b)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = cnn()
        self.q1 = nn.Sequential(layer(nn.Linear(258, 256)), nn.ReLU(), layer(nn.Linear(256, 1), 1.0))
        self.q2 = copy.deepcopy(self.q1)

    def forward(self, obs, act):
        h = torch.cat([self.body(obs.float() / 255), act * 2 - 1], -1)
        return self.q1(h).squeeze(-1), self.q2(h).squeeze(-1)


class SAC:
    """Soft Actor-Critic with twin critics and automatic entropy tuning."""

    def __init__(self, steps, rng):
        self.actor, self.critic = Actor(), Critic()
        self.target = copy.deepcopy(self.critic)
        self.log_alpha = torch.tensor(np.log(0.1), requires_grad=True)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.opt_t = torch.optim.Adam([self.log_alpha], lr=3e-4)
        self.buf, self.rng, self.t = Replay(steps, 2), rng, 0
        self.warmup = min(1000, steps // 4)

    def act(self, obs):
        if self.t < self.warmup:
            self.last = self.rng.random(2).astype(np.float32)
        else:
            with torch.no_grad():
                self.last = self.actor(tensor(obs[None])).sample()[0].numpy()
        return self.last

    @torch.no_grad()
    def policy(self, obs):
        return self.actor(tensor(obs[None])).mean[0].numpy()

    def observe(self, obs, reward, next_obs, terminated, truncated):
        self.buf.add(obs, self.last, reward * 0.1, next_obs, terminated)
        self.t += 1
        if self.t < self.warmup or self.t % 4:
            return None
        o, a, r, o2, d = self.buf.sample(64, self.rng)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            dist = self.actor(o2)
            a2 = dist.sample().clamp(1e-5, 1 - 1e-5)
            q = torch.min(*self.target(o2, a2))
            y = r + GAMMA * (1 - d) * (q - alpha * dist.log_prob(a2).sum(-1))
        q1, q2 = self.critic(o, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_c.zero_grad()
        critic_loss.backward()
        self.opt_c.step()

        dist = self.actor(o)
        new = dist.rsample().clamp(1e-5, 1 - 1e-5)
        logp = dist.log_prob(new).sum(-1)
        actor_loss = (alpha * logp - torch.min(*self.critic(o, new))).mean()
        self.opt_a.zero_grad()
        actor_loss.backward()
        self.opt_a.step()

        alpha_loss = -(self.log_alpha * (logp.detach() - 2.0)).mean()  # target entropy -2
        self.opt_t.zero_grad()
        alpha_loss.backward()
        self.opt_t.step()
        with torch.no_grad():
            for p, t in zip(self.critic.parameters(), self.target.parameters()):
                t.lerp_(p, 0.005)
        return critic_loss.item()


class OnPolicy:
    """Shared rollout logic for A2C and PPO."""
    horizon, lr = 1024, 3e-4

    def __init__(self, steps, rng):
        self.net = ActorCritic()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, eps=1e-5)
        self.roll = []

    def act(self, obs):
        with torch.no_grad():
            dist, value = self.net(tensor(obs[None]))
            a = dist.sample().clamp(1e-5, 1 - 1e-5)
        self.last = (a[0].numpy(), dist.log_prob(a).sum().item(), value.item())
        return self.last[0]

    @torch.no_grad()
    def policy(self, obs):
        return self.net(tensor(obs[None]))[0].mean[0].numpy()

    def observe(self, obs, reward, next_obs, terminated, truncated):
        a, logp, v = self.last
        with torch.no_grad():
            nv = 0.0 if terminated else self.net(tensor(next_obs[None]))[1].item()
        self.roll.append((obs, a, logp, v, nv, reward * 0.1, terminated or truncated))
        if len(self.roll) < self.horizon:
            return None
        obs_, act, logp_, val, nval, rew, end = (np.array(x) for x in zip(*self.roll))
        self.roll = []
        col = lambda x: x.astype(np.float32)[:, None]
        adv, ret = compute_gae(col(rew), col(val), col(nval), col(end), GAMMA, self.lam)
        batch = (tensor(obs_), tensor(act), tensor(col(logp_)[:, 0]),
                 tensor(adv[:, 0]), tensor(ret[:, 0]))
        return self.update(batch)


class PPO(OnPolicy):
    """PPO-Clip: several epochs of clipped updates per rollout."""
    lam = 0.95

    def update(self, batch):
        return ppo_update(self.net, self.opt, batch, epochs=4, minibatch=128)["value_loss"]


class A2C(OnPolicy):
    """Advantage Actor-Critic: one unclipped gradient step per short rollout."""
    horizon, lr, lam = 32, 2.5e-4, 1.0

    def update(self, batch):
        obs, act, _, adv, ret = batch
        dist, value = self.net(obs)
        policy_loss = -(dist.log_prob(act).sum(-1) * adv).mean()
        value_loss = F.mse_loss(value, ret)
        loss = policy_loss + 0.5 * value_loss - 0.01 * dist.entropy().sum(-1).mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
        self.opt.step()
        return value_loss.item()


ALGOS = {"dqn": DQN, "a2c": A2C, "ppo": PPO, "sac": SAC}
LOSS_NAME = {"dqn": "TD loss", "a2c": "value loss", "ppo": "value loss", "sac": "critic loss"}


# ---------------------------------------------------------------- running
def evaluate(policy, seeds, trace_seed=None):
    """Full-length episodes, deterministic policy, unmodified environment score."""
    env, scores, actions, path = RacingEnv(), [], [], []
    for seed in seeds:
        obs, done = env.reset(seed), False
        while not done:
            a = policy(obs)
            actions.append(a)
            obs, _, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            if seed == trace_seed:
                path.append(tuple(env.env.unwrapped.car.hull.position))
        scores.append((seed, env.ret, info["tiles"]))
    track = [(t[2], t[3]) for t in env.env.unwrapped.track] if trace_seed is not None else []
    env.close()
    return scores, np.array(actions), np.array(path), np.array(track)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def run(name, steps, seed, out):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    algo = ALGOS[name](steps, rng)
    env = RacingEnv(patience=30)
    new_track = lambda: int(rng.integers(1_000_000, 2**31 - 1))
    obs, start = env.reset(new_track()), time.time()
    episodes, losses, evals = [], [], []
    every = max(1, steps // 3)
    for step in range(1, steps + 1):
        next_obs, reward, terminated, truncated, _ = env.step(algo.act(obs))
        loss = algo.observe(obs, reward, next_obs, terminated, truncated)
        obs = next_obs
        if loss is not None:
            losses.append((step, loss))
        if terminated or truncated:
            episodes.append((step, env.ret))
            obs = env.reset(new_track())
        if step % every == 0:
            score = np.mean([s[1] for s in evaluate(algo.policy, TRAIN_EVAL_SEEDS)[0]])
            evals.append((step, score))
            write_csv(f"{out}/{name}_episodes.csv", ["step", "return"], episodes)
            write_csv(f"{out}/{name}_losses.csv", ["step", "loss"], losses)
            write_csv(f"{out}/{name}_evals.csv", ["step", "mean_return"], evals)
            print(f"[{name}] step {step}/{steps}  eval {score:.0f}  {time.time() - start:.0f}s", flush=True)
    test(name, algo.policy, out, steps, time.time() - start)


def test(name, policy, out, steps, seconds):
    scores, actions, path, track = evaluate(policy, TEST_SEEDS, trace_seed=TEST_SEEDS[0])
    write_csv(f"{out}/{name}_test.csv", ["seed", "return", "tiles", "steps", "train_seconds"],
              [(*s, steps, round(seconds)) for s in scores])
    np.savez_compressed(f"{out}/{name}_policy.npz", actions=actions, path=path, track=track)
    print(f"[{name}] test mean {np.mean([s[1] for s in scores]):.0f}", flush=True)


def reference(name, weights, out):
    """Score an already-trained actor-critic (or random actions) on the same test tracks."""
    torch.set_num_threads(1)
    if weights is None:
        rng = np.random.default_rng(0)
        test(name, lambda o: rng.random(2).astype(np.float32), out, 0, 0)
        return
    net = ActorCritic()
    net.load_state_dict(torch.load(weights, weights_only=True))
    with torch.no_grad():
        test(name, lambda o: net(tensor(o[None]))[0].mean[0].numpy(), out, 0, 0)


# ---------------------------------------------------------------- graphs
def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else {}


def plot(out):
    out = Path(out)
    names = [n for n in ALGOS if (out / f"{n}_test.csv").exists()]
    tested = names + [n for n in ("random", "ppo_task8") if (out / f"{n}_test.csv").exists()]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n in names:
        ep = read_csv(out / f"{n}_episodes.csv")
        if ep:
            k = min(10, len(ep["return"]))
            ax[0].plot(ep["step"][k - 1:], np.convolve(ep["return"], np.ones(k) / k, "valid"), label=n.upper())
        ev = read_csv(out / f"{n}_evals.csv")
        ax[1].plot(ev["step"], ev["mean_return"], marker="o", label=n.upper())
    ax[0].set_title("Training reward (10-episode average)")
    ax[1].set_title("Deterministic score on 2 fixed tracks")
    for a in ax:
        a.set_xlabel("agent steps")
        a.set_ylabel("episode return")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(out / "rewards.png", dpi=150)

    fig, ax = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3), squeeze=False)
    for a, n in zip(ax[0], names):
        d = read_csv(out / f"{n}_losses.csv")
        if d:
            a.plot(d["step"], d["loss"], lw=0.8)
        a.set_title(f"{n.upper()}: {LOSS_NAME[n]}")
        a.set_xlabel("agent steps")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "losses.png", dpi=150)

    res = {n: read_csv(out / f"{n}_test.csv")["return"] for n in tested}
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar([n.upper() for n in tested], [res[n].mean() for n in tested],
                  yerr=[res[n].std() for n in tested], capsize=4)
    ax.bar_label(bars, fmt="%.0f", label_type="center")
    ax.set_title(f"Mean score on {len(TEST_SEEDS)} test tracks (bars: std across tracks)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "scores.png", dpi=150)

    fig, ax = plt.subplots(3, len(tested), figsize=(2.6 * len(tested), 7.2), squeeze=False)
    for j, n in enumerate(tested):
        d = np.load(out / f"{n}_policy.npz")
        ax[0, j].plot(*d["track"].T, color="0.8", lw=5)
        ax[0, j].plot(*d["path"].T, color="C3", lw=1.2)
        ax[0, j].set_title(n.upper())
        ax[0, j].set_aspect("equal")
        ax[0, j].axis("off")
        for i, label in ((1, "steering"), (2, "throttle / brake")):
            ax[i, j].hist(d["actions"][:, i - 1] * 2 - 1, bins=20, range=(-1, 1), density=True)
            ax[i, j].set_xlabel(label)
            ax[i, j].set_yticks([])
    fig.suptitle("Policies: path on one test track (top) and actions chosen on all test tracks")
    fig.tight_layout()
    fig.savefig(out / "policies.png", dpi=150)

    rows = []
    for n in tested:
        d = read_csv(out / f"{n}_test.csv")
        rows.append((n, round(d["return"].mean(), 1), round(d["return"].std(), 1),
                     round(100 * d["tiles"].mean(), 1), int(d["steps"][0]), int(d["train_seconds"][0])))
    write_csv(out / "summary.csv",
              ["algorithm", "mean_return", "std", "tiles_pct", "train_steps", "train_seconds"], rows)
    print((out / "summary.csv").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algos", nargs="+", default=list(ALGOS), choices=list(ALGOS))
    p.add_argument("--steps", type=int, default=12_000, help="agent steps per algorithm")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "benchmark" / "results"))
    p.add_argument("--reference", default=str(ROOT / "ppo-carracing" / "model" / "finetuned.pt"),
                   help="trained PPO weights to include for comparison, if the file exists")
    p.add_argument("--quick", action="store_true", help="2,000 steps each, to check everything runs")
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.steps, args.out = 2000, args.out + "_quick"
    Path(args.out).mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        ctx = mp.get_context("spawn")
        jobs = {n: ctx.Process(target=run, args=(n, args.steps, args.seed, args.out)) for n in args.algos}
        jobs["random"] = ctx.Process(target=reference, args=("random", None, args.out))
        if Path(args.reference).exists():
            jobs["ppo_task8"] = ctx.Process(target=reference, args=("ppo_task8", args.reference, args.out))
        for j in jobs.values():  # all at the same time
            j.start()
        for j in jobs.values():
            j.join()
        failed = [n for n, j in jobs.items() if j.exitcode != 0]
        if failed:
            sys.exit(f"these runs failed: {failed}")
    plot(args.out)


if __name__ == "__main__":
    main()
