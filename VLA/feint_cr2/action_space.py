"""(8, 2) desired-velocity chunk in the arena frame, |a| <= 1, as an alpamayo1_5 ActionSpace."""
from __future__ import annotations

import numpy as np
import torch
from alpamayo1_5.action_space.action_space import ActionSpace

N_STEPS, ACTION_DIM, NUM_BINS = 8, 2, 256


def quantize(chunk, num_bins=NUM_BINS):
    a = np.clip(np.asarray(chunk, dtype=np.float64).reshape(N_STEPS, ACTION_DIM), -1, 1)
    return [int(v) for v in np.rint((a + 1) / 2 * (num_bins - 1)).reshape(-1)]


def dequantize(ids, num_bins=NUM_BINS):
    a = np.asarray(ids, dtype=np.float64).reshape(N_STEPS, ACTION_DIM)
    return a / (num_bins - 1) * 2 - 1


class FeintVelocityActionSpace(ActionSpace):
    def __init__(self, n_steps: int = N_STEPS):
        super().__init__()
        self.n_steps = n_steps

    def get_action_space_dims(self):
        return (self.n_steps, ACTION_DIM)

    def traj_to_action(self, traj_history_xyz, traj_history_rot, traj_future_xyz, traj_future_rot, *a, **k):
        return traj_future_xyz[..., :ACTION_DIM]

    def action_to_traj(self, action, traj_history_xyz, traj_history_rot, *a, **k):
        xyz = torch.cat([action, torch.zeros_like(action[..., :1])], dim=-1)
        rot = torch.eye(3, device=action.device, dtype=action.dtype).expand(*action.shape[:-1], 3, 3)
        return xyz, rot

    def is_within_bounds(self, action):
        return (action.norm(dim=-1) <= 1 + 1e-6).all(dim=-1)
