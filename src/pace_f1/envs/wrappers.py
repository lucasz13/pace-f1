"""Observation wrappers (README layout: envs/wrappers.py).

`HistoryStack` gives a feed-forward policy a fixed memory window: the last `k`
observations concatenated, zero-padded at episode start. It is the cheap test of
H5's premise — does memory help? — that keeps hard action masking intact, since
sb3-contrib's MaskablePPO works unchanged on the stacked observation while its
recurrent sibling has no masking at all. `action_masks()` is forwarded.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class HistoryStack(gym.Wrapper):
    def __init__(self, env: gym.Env, k: int = 8) -> None:
        super().__init__(env)
        if k < 1:
            raise ValueError("history length k must be >= 1")
        self.k = int(k)
        inner = env.observation_space
        assert isinstance(inner, spaces.Box) and len(inner.shape) == 1
        self.observation_space = spaces.Box(
            np.repeat(inner.low, self.k), np.repeat(inner.high, self.k), dtype=inner.dtype
        )
        self._buf: deque[np.ndarray] = deque(maxlen=self.k)
        self._dim = inner.shape[0]

    def _stack(self) -> np.ndarray:
        frames = list(self._buf)
        pad = [np.zeros(self._dim, dtype=self.observation_space.dtype)] * (self.k - len(frames))
        return np.concatenate(pad + frames).astype(self.observation_space.dtype)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._buf.clear()
        self._buf.append(np.asarray(obs))
        return self._stack(), info

    def step(self, action):
        obs, r, done, trunc, info = self.env.step(action)
        self._buf.append(np.asarray(obs))
        return self._stack(), r, done, trunc, info

    def action_masks(self) -> np.ndarray:
        return self.env.action_masks()
