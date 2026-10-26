"""LeRobot pi0.5 checkpoint -> callable for feint_sim.vla_env.FeintEnv."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

IMAGE_KEY = "observation.images.top"


def to_batch(obs):
    img = torch.from_numpy(np.ascontiguousarray(obs["image"])).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    state = torch.as_tensor(np.asarray(obs["state"], dtype=np.float32)).unsqueeze(0)
    return {IMAGE_KEY: img, "observation.state": state, "task": [obs["instruction"]]}


def clip_unit(a):
    a = np.asarray(a, dtype=np.float64).reshape(-1)[:2]
    n = float(np.linalg.norm(a))
    return a / n if n > 1.0 else a


class FeintPolicy:
    def __init__(self, policy, preprocessor, postprocessor, device="cuda", n_action_steps=2):
        self.policy, self.pre, self.post, self.device = policy, preprocessor, postprocessor, device
        if hasattr(policy, "config"):
            policy.config.n_action_steps = n_action_steps
        self.nan_count = 0

    def reset(self):
        self.policy.reset()

    @torch.no_grad()
    def act(self, obs):
        batch = self.pre(to_batch(obs))
        out = self.policy.select_action(batch)
        out = self.post(out)
        a = np.asarray(out.detach().cpu().numpy() if torch.is_tensor(out) else out, dtype=np.float64).reshape(-1)[:2]
        if not np.all(np.isfinite(a)):
            self.nan_count += 1
            a = np.zeros(2)
        return clip_unit(a)


def load_policy(checkpoint_dir, device="cuda", n_action_steps=2):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    d = str(Path(checkpoint_dir))
    policy = PI05Policy.from_pretrained(d).to(device).eval()
    pre, post = make_pre_post_processors(policy.config, d,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return FeintPolicy(policy, pre, post, device=device, n_action_steps=n_action_steps)
