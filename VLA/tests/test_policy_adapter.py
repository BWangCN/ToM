import numpy as np, torch
from feint_pi05 import policy as P


class FakePolicy:
    def __init__(self, out):
        self.out, self.calls, self._action_queue = out, [], []
    def select_action(self, batch):
        self.calls.append(batch)
        return torch.tensor([self.out], dtype=torch.float32)
    def reset(self):
        self._action_queue.clear()


def identity(x):
    return x


def _obs():
    img = np.zeros((256, 256, 3), np.uint8); img[10, 10] = (0, 0, 255)
    return {"image": img, "instruction": "go left", "state": [0.5, 0.1, 1.57, 0.0, 0.0]}


def test_to_batch_shapes_and_keys():
    b = P.to_batch(_obs())
    assert tuple(b["observation.images.top"].shape) == (1, 3, 256, 256)
    assert b["observation.images.top"].dtype == torch.float32 and float(b["observation.images.top"].max()) == 1.0
    assert tuple(b["observation.state"].shape) == (1, 5) and b["task"] == ["go left"]


def test_act_returns_two_dims_clipped():
    fp = P.FeintPolicy(FakePolicy([3.0, 4.0, 9.0]), identity, identity, device="cpu")
    a = fp.act(_obs())
    assert a.shape == (2,) and np.allclose(a, [0.6, 0.8])


def test_act_nan_becomes_zero_and_is_counted():
    fp = P.FeintPolicy(FakePolicy([float("nan"), 0.1]), identity, identity, device="cpu")
    assert np.allclose(fp.act(_obs()), [0, 0]) and fp.nan_count == 1


def test_clip_unit_keeps_inside():
    assert np.allclose(P.clip_unit(np.array([0.3, -0.4])), [0.3, -0.4])
