"""Replay buffer that stores each frame once and rebuilds the 4-frame stacks."""
import numpy as np
import torch


class Replay:
    def __init__(self, capacity, n_actions=2, size=42, stack=4):
        self.frames = np.zeros((capacity, size, size), np.uint8)
        self.action = np.zeros((capacity, n_actions), np.float32)
        self.reward = np.zeros(capacity, np.float32)
        self.terminated = np.zeros(capacity, np.float32)
        self.start = np.zeros(capacity, np.int64)  # first frame of the same episode
        self.valid = np.zeros(capacity, bool)      # has a transition leaving this frame
        self.stack, self.n = stack, 0

    def begin_episode(self, frame):
        self.frames[self.n], self.start[self.n] = frame, self.n
        self.n += 1

    def add(self, action, reward, terminated, next_frame):
        i = self.n - 1
        self.action[i], self.reward[i], self.terminated[i], self.valid[i] = action, reward, terminated, True
        self.frames[self.n], self.start[self.n] = next_frame, self.start[i]
        self.n += 1

    def stacks(self, idx):
        offsets = np.arange(1 - self.stack, 1)
        j = np.maximum(idx[:, None] + offsets, self.start[idx][:, None])
        return torch.from_numpy(self.frames[j])

    def sample(self, batch, rng):
        idx = rng.integers(0, self.n - 1, size=int(batch * 1.2) + 8)
        idx = idx[self.valid[idx]][:batch]
        return (self.stacks(idx), torch.from_numpy(self.action[idx]), torch.from_numpy(self.reward[idx]),
                self.stacks(idx + 1), torch.from_numpy(self.terminated[idx]))
