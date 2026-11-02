import numpy as np, torch
from feint_cr2 import action_space as A


def test_quantize_roundtrip_error_small():
    rng = np.random.default_rng(0)
    for _ in range(50):
        chunk = rng.uniform(-1, 1, size=(8, 2))
        ids = A.quantize(chunk)
        assert len(ids) == 16 and all(0 <= i < 256 for i in ids)
        assert np.abs(A.dequantize(ids) - chunk).max() <= 1 / 255 + 1e-9


def test_action_space_dims_and_roundtrip():
    sp = A.FeintVelocityActionSpace()
    assert sp.get_action_space_dims() == (8, 2)
    chunk = torch.rand(4, 8, 2) * 2 - 1
    fut_xyz = torch.cat([chunk, torch.zeros(4, 8, 1)], -1)
    act = sp.traj_to_action(None, None, fut_xyz, None)
    assert torch.allclose(act, chunk)
    xyz, rot = sp.action_to_traj(act, torch.zeros(4, 1, 3), torch.eye(3).expand(4, 1, 3, 3))
    assert torch.allclose(xyz[..., :2], chunk) and tuple(rot.shape) == (4, 8, 3, 3)


def test_bounds():
    sp = A.FeintVelocityActionSpace()
    ok = torch.tensor([[[0.6, 0.8]] * 8]); bad = torch.tensor([[[0.9, 0.9]] * 8])
    assert sp.is_within_bounds(ok).item() and not sp.is_within_bounds(bad).item()
