"""HistoryStack wrapper (Step 2 arm)."""

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from pace_f1.envs.gym_env import OBS_DIM, STAY_OUT
from pace_f1.envs.wrappers import HistoryStack
from tests.unit.test_gym_env import _env


def test_stack_shape_padding_and_order():
    env = HistoryStack(_env(), k=4)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (4 * OBS_DIM,)
    assert not obs[: 3 * OBS_DIM].any()            # zero-padded history at start
    first = obs[3 * OBS_DIM:].copy()
    obs2, *_ = env.step(STAY_OUT)
    assert np.array_equal(obs2[2 * OBS_DIM: 3 * OBS_DIM], first)   # previous frame shifted back
    assert env.observation_space.contains(obs2)


def test_mask_is_forwarded_and_episode_completes_legal():
    env = HistoryStack(_env(), k=8)
    env.reset(seed=2)
    done = False
    while not done:
        m = env.action_masks()
        assert m.shape == (4,) and m.any()
        _, _, done, _, info = env.step(int(np.flatnonzero(m)[0]))
    assert info["legal"]


def test_bad_k_rejected():
    with pytest.raises(ValueError):
        HistoryStack(_env(), k=0)
