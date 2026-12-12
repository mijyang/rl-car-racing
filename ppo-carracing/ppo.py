"""PPO-Clip written from scratch (Schulman et al., 2017, arXiv:1707.06347).

Pieces from the paper:
  * clipped surrogate objective L^CLIP            (eq. 7)
  * combined policy + value + entropy loss        (eq. 9)
  * truncated Generalized Advantage Estimation    (eqs. 11-12)
  * N actors x T steps, K epochs of minibatches   (Algorithm 1)
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Beta


def layer(m, gain=np.sqrt(2)):
    nn.init.orthogonal_(m.weight, gain)
    nn.init.zeros_(m.bias)
    return m


class ActorCritic(nn.Module):
    """Shared CNN with a Beta-distribution policy head and a value head."""

    def __init__(self, n_actions=2):
        super().__init__()
        self.body = nn.Sequential(
            layer(nn.Conv2d(4, 16, 8, 4)), nn.ReLU(),
            layer(nn.Conv2d(16, 32, 4, 2)), nn.ReLU(),
            layer(nn.Conv2d(32, 64, 3, 1)), nn.ReLU(),
            nn.Flatten(),
            layer(nn.Linear(64 * 7 * 7, 256)), nn.ReLU(),
        )
        self.alpha = layer(nn.Linear(256, n_actions), 0.01)
        self.beta = layer(nn.Linear(256, n_actions), 0.01)
        self.value = layer(nn.Linear(256, 1), 1.0)

    def forward(self, obs):
        h = self.body(obs.float() / 255.0)
        # alpha, beta > 1 keeps the distribution unimodal
        alpha = nn.functional.softplus(self.alpha(h)) + 1.0
        beta = nn.functional.softplus(self.beta(h)) + 1.0
        return Beta(alpha, beta), self.value(h).squeeze(-1)


def compute_gae(rewards, values, next_values, ends, gamma, lam):
    """All arrays are [T, N].

    next_values[t] is V(s_{t+1}) *before* any reset: 0 if the episode truly
    terminated, and V(final state) if it was cut off by a time limit.
    ends[t] marks either kind of episode boundary and stops the recursion.
    """
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1], dtype=rewards.dtype)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        last = delta + gamma * lam * (1.0 - ends[t]) * last
        adv[t] = last
    return adv, adv + values


def ppo_update(net, opt, batch, clip=0.2, epochs=4, minibatch=256,
               vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5):
    obs, actions, old_logp, adv, returns = batch
    n = len(obs)
    stats = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")}
    for _ in range(epochs):
        for idx in torch.randperm(n).split(minibatch):
            dist, value = net(obs[idx])
            logp = dist.log_prob(actions[idx]).sum(-1)
            log_ratio = logp - old_logp[idx]
            ratio = log_ratio.exp()

            a = adv[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            policy_loss = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            value_loss = (value - returns[idx]).pow(2).mean()
            entropy = dist.entropy().sum(-1).mean()

            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            opt.step()

            with torch.no_grad():
                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                stats["clip_frac"].append(((ratio - 1).abs() > clip).float().mean().item())
    return {k: float(np.mean(v)) for k, v in stats.items()}
