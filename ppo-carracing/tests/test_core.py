"""Run with:  python -m pytest tests"""
import numpy as np

from env import RacingEnv
from ppo import compute_gae


def test_gae_matches_hand_calculation():
    r = np.array([[1.0], [1.0], [1.0]])
    v = np.array([[0.5], [0.5], [0.5]])
    nv = np.array([[0.5], [0.0], [0.5]])  # episode terminates after step 1
    ends = np.array([[0.0], [1.0], [0.0]])
    adv, ret = compute_gae(r, v, nv, ends, gamma=0.9, lam=0.8)
    d0, d1, d2 = 1 + 0.45 - 0.5, 1 - 0.5, 1 + 0.45 - 0.5
    np.testing.assert_allclose(adv[:, 0], [d0 + 0.72 * d1, d1, d2])
    np.testing.assert_allclose(ret, adv + v)


def test_skipping_renders_changes_nothing():
    fast, slow = RacingEnv(), RacingEnv(render_every_frame=True)
    np.testing.assert_array_equal(fast.reset(5), slow.reset(5))
    rng = np.random.default_rng(0)
    for _ in range(40):
        a = rng.random(2)
        o1, r1, *_ = fast.step(a)
        o2, r2, *_ = slow.step(a)
        np.testing.assert_array_equal(o1, o2)
        assert r1 == r2
