"""CarRacing-v3 wrappers: action repeat, grayscale, crop, frame stack."""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.car_racing import CarRacing

ACTION_REPEAT = 4
STACK = 4
ZOOM_FRAMES = 50  # the camera zooms in during the first second of every episode

_original_render = CarRacing._render


def _render(self, mode):
    """Skip drawing frames the agent never sees. Physics and reward are unaffected."""
    if mode == "state_pixels" and getattr(self, "skip_render", False):
        return self.state
    return _original_render(self, mode)


CarRacing._render = _render


def to_gray(rgb):
    """96x96x3 RGB -> 84x84 uint8, cropping the dashboard and side margins."""
    crop = rgb[:84, 6:90]
    return (crop @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.uint8)


def to_env_action(a):
    """Agent action in [0,1]^2 (steer, throttle) -> [steer, gas, brake]."""
    steer = 2.0 * a[0] - 1.0
    throttle = 2.0 * a[1] - 1.0
    return np.array([steer, max(throttle, 0.0), max(-throttle, 0.0)], dtype=np.float64)


class RacingEnv:
    def __init__(self, patience=None, render_every_frame=False):
        """patience: end an episode after this many agent steps without a new tile
        (training only; leave as None for evaluation)."""
        self.env = gym.make("CarRacing-v3", continuous=True)
        self.patience = patience
        self.render_every_frame = render_every_frame
        self.frames = deque(maxlen=STACK)

    def _step_frames(self, action, n):
        """Advance n simulator frames, rendering only the last one."""
        total, terminated, truncated, info = 0.0, False, False, {}
        for i in range(n):
            self.env.unwrapped.skip_render = (i < n - 1) and not self.render_every_frame
            obs, r, terminated, truncated, info = self.env.step(action)
            total += r
            if terminated or truncated:
                if self.env.unwrapped.skip_render:  # episode ended on an undrawn frame
                    self.env.unwrapped.skip_render = False
                    obs = self.env.unwrapped._render("state_pixels")
                break
        self.env.unwrapped.skip_render = False
        return obs, total, terminated, truncated, info

    def reset(self, seed=None):
        self.env.reset(seed=seed)
        # the zoom-in frames still count toward the episode score
        obs, zoom_reward, *_ = self._step_frames(np.zeros(3), ZOOM_FRAMES)
        gray = to_gray(obs)
        for _ in range(STACK):
            self.frames.append(gray)
        self.ret, self.length, self.since_reward = zoom_reward, 0, 0
        return np.stack(self.frames)

    def step(self, a):
        obs, reward, terminated, truncated, info = self._step_frames(
            to_env_action(a), ACTION_REPEAT
        )
        self.frames.append(to_gray(obs))
        self.ret += reward
        self.length += 1
        self.since_reward = 0 if reward > 0 else self.since_reward + 1
        if self.patience and self.since_reward >= self.patience:
            truncated = True
        u = self.env.unwrapped
        info = {
            "tiles": u.tile_visited_count / len(u.track),
            "lap_finished": bool(info.get("lap_finished", False)),
        }
        return np.stack(self.frames), reward, terminated, truncated, info

    def close(self):
        self.env.close()
