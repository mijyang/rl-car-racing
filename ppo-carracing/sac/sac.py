"""Soft Actor-Critic from pixels, written from scratch.

Haarnoja et al., 2018 (arXiv:1801.01290), in the authors' later form
(arXiv:1812.05905): twin soft Q-networks, no separate V-network, and an
automatically tuned temperature. Pixel tricks: the actor does not update the
shared encoder, and observations get random shifts (DrQ, arXiv:2004.13649).
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


def mlp(n_in, n_out, width=256):
    return nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, n_out))


class Encoder(nn.Module):
    """4 x 42 x 42 frames -> 50 features."""

    def __init__(self, features=50):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, 5, 2), nn.ReLU(),   # 19
            nn.Conv2d(16, 32, 3, 2), nn.ReLU(),  # 9
            nn.Conv2d(32, 32, 3, 2), nn.ReLU(),  # 4
            nn.Flatten())
        self.out = nn.Sequential(nn.Linear(32 * 4 * 4, features), nn.LayerNorm(features), nn.Tanh())

    def forward(self, obs):
        return self.out(self.conv(obs.float() / 255.0 - 0.5))


class Actor(nn.Module):
    """Tanh-squashed Gaussian policy (appendix C of the paper)."""

    def __init__(self, features=50, n_actions=2):
        super().__init__()
        self.net = mlp(features, 2 * n_actions)

    def forward(self, z, deterministic=False):
        mu, log_std = self.net(z).chunk(2, -1)
        std = log_std.clamp(-10, 2).exp()
        if deterministic:
            return torch.tanh(mu), None
        dist = Normal(mu, std)
        u = dist.rsample()
        # log-probability with the tanh change of variables, in a stable form
        logp = dist.log_prob(u) - 2 * (np.log(2) - u - F.softplus(-2 * u))
        return torch.tanh(u), logp.sum(-1)


class Critic(nn.Module):
    def __init__(self, features=50, n_actions=2):
        super().__init__()
        self.encoder = Encoder(features)
        self.q1 = mlp(features + n_actions, 1)
        self.q2 = mlp(features + n_actions, 1)

    def q(self, z, a):
        x = torch.cat([z, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


def random_shift(obs, pad=2):
    n, _, h, w = obs.shape
    big = F.pad(obs.float(), (pad,) * 4, mode="replicate")
    dy, dx = torch.randint(0, 2 * pad + 1, (2, n))
    rows = dy[:, None] + torch.arange(h)
    cols = dx[:, None] + torch.arange(w)
    return big[torch.arange(n)[:, None, None], :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)


class SAC:
    def __init__(self, n_actions=2, lr=3e-4, gamma=0.99, tau=0.01, init_alpha=0.1):
        self.critic = Critic(n_actions=n_actions)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor = Actor(n_actions=n_actions)
        self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, requires_grad=True)
        self.target_entropy = -float(n_actions)
        self.gamma, self.tau = gamma, tau
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        a, _ = self.actor(self.critic.encoder(torch.from_numpy(obs[None])), deterministic)
        return a[0].numpy()

    def update(self, obs, action, reward, next_obs, terminated):
        obs, next_obs = random_shift(obs), random_shift(next_obs)
        alpha = self.log_alpha.exp().detach()

        # soft Bellman backup
        with torch.no_grad():
            next_a, next_logp = self.actor(self.critic.encoder(next_obs))
            q1, q2 = self.target.q(self.target.encoder(next_obs), next_a)
            y = reward + self.gamma * (1 - terminated) * (torch.min(q1, q2) - alpha * next_logp)
        z = self.critic.encoder(obs)
        q1, q2 = self.critic.q(z, action)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # policy: maximise soft Q (encoder is not updated from here)
        z = z.detach()
        a, logp = self.actor(z)
        self.critic.requires_grad_(False)
        q1, q2 = self.critic.q(z, a)
        self.critic.requires_grad_(True)
        actor_loss = (alpha * logp - torch.min(q1, q2)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # temperature
        alpha_loss = -(self.log_alpha.exp() * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, t in zip(self.critic.parameters(), self.target.parameters()):
                t.lerp_(p, self.tau)

        return (critic_loss.item(), actor_loss.item(), alpha.item(),
                -logp.mean().item(), q1.mean().item())
