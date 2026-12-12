import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sac"))
from replay import Replay  # noqa: E402
from sac import random_shift  # noqa: E402


def test_replay_stacks_stay_inside_their_episode():
    buf = Replay(20, size=2)
    buf.begin_episode(np.full((2, 2), 1))
    buf.add([0, 0], 0, 0, np.full((2, 2), 2))
    buf.begin_episode(np.full((2, 2), 9))
    buf.add([0, 0], 0, 0, np.full((2, 2), 10))
    s = buf.stacks(np.array([1, 3]))[:, :, 0, 0].tolist()
    assert s == [[1, 1, 1, 2], [9, 9, 9, 10]]
    assert buf.valid[:4].tolist() == [True, False, True, False]


def test_random_shift_keeps_shape_and_values():
    x = torch.full((3, 4, 42, 42), 7, dtype=torch.uint8)
    y = random_shift(x)
    assert y.shape == x.shape and torch.all(y == 7)
