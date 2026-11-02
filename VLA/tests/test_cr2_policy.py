import numpy as np, torch
from feint_cr2 import policy as P


class FakeModel:
    def __init__(self, chunk, text="Decision: CUT right\nDefender: left, deceived, lag ~2, ENGAGE, cut safe\nBecause: x"):
        self.chunk, self.text, self.calls = chunk, text, 0

    def sample_trajectories_from_data_with_vlm_rollout(self, data, **kw):
        self.calls += 1
        xyz = torch.tensor(self.chunk, dtype=torch.float32)[None, None, None]       # (B=1, ns=1, nj=1, 8, 3)
        return xyz, None, {"text": np.array([[[self.text]]])}


class FakeProc:
    def apply_chat_template(self, msgs, **kw):
        return "prompt"

    def __call__(self, text, images, return_tensors):
        return {"input_ids": torch.zeros(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long),
                "pixel_values": torch.zeros(1, 3), "image_grid_thw": torch.tensor([[1, 1, 1]])}


def _obs():
    return {"image": np.zeros((256, 256, 3), np.uint8), "instruction": "go", "state": [0.5, 0.1, 1.57, 0, 0]}


def test_act_queues_and_clips():
    chunk = [[3.0, 4.0, 0.0]] * 4 + [[0.1, -0.2, 0.0]] * 4
    fm = FakeModel(chunk)
    pol = P.FeintCR2Policy(fm, FakeProc(), None, device="cpu", n_action_steps=2)
    a1, a2 = pol.act(_obs()), pol.act(_obs())
    assert np.allclose(a1, [0.6, 0.8]) and np.allclose(a2, [0.6, 0.8]) and fm.calls == 1
    a3 = pol.act(_obs())
    assert fm.calls == 2 and np.allclose(a3, [0.6, 0.8])
    assert pol.last_reasoning.startswith("Decision: CUT right")


def test_nan_replaced_and_counted():
    pol = P.FeintCR2Policy(FakeModel([[float("nan"), 0.0, 0.0]] * 8), FakeProc(), None, device="cpu", n_action_steps=1)
    assert np.allclose(pol.act(_obs()), [0, 0]) and pol.nan_count == 1
