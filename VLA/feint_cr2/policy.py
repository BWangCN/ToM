"""Stage-2 checkpoint -> act(obs) for feint_sim.vla_env.FeintEnv (VLM reasoning, then expert chunk)."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import data as D
from .action_space import N_STEPS


def clip_unit(a):
    a = np.asarray(a, dtype=np.float64).reshape(-1)[:2]
    n = float(np.linalg.norm(a))
    return a / n if n > 1.0 else a


class FeintCR2Policy:
    def __init__(self, model, processor, tokenizer, device="cuda", n_action_steps=2, temperature=0.6, top_p=0.98):
        self.model, self.proc, self.tok, self.device = model, processor, tokenizer, device
        self.n_action_steps, self.temperature, self.top_p = n_action_steps, temperature, top_p
        self.queue, self.nan_count, self.no_marker_count, self.last_reasoning = deque(), 0, 0, ""

    def reset(self):
        self.queue.clear()

    @torch.no_grad()
    def _query(self, obs):
        image = Image.fromarray(np.ascontiguousarray(obs["image"]))
        msgs = D.messages(image, obs["instruction"], obs["state"])
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        tok = self.proc(text=[text], images=[image], return_tensors="pt")
        tok = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in tok.items()}
        if "pixel_values" in tok and hasattr(self.model, "vlm"):          # flash-attn needs bf16 pixels
            tok["pixel_values"] = tok["pixel_values"].to(self.model.vlm.dtype)
        data = {"ego_history_xyz": torch.zeros(1, 1, 1, 3, device=self.device),
                "ego_history_rot": torch.eye(3, device=self.device)[None, None, None], "tokenized_data": tok}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device != "cpu"):
            xyz, _rot, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                data, num_traj_samples=1, num_traj_sets=1, temperature=self.temperature, top_p=self.top_p,
                return_extra=True, max_generation_length=96)
        texts = np.asarray(extra.get("text", extra.get("cot", ""))).reshape(-1) if isinstance(extra, dict) else []
        self.last_reasoning = str(texts[0]) if len(texts) else ""
        if not self.last_reasoning:            # no <|cot_end|> / <|traj_future_start|> in the generation
            self.no_marker_count += 1
        xyz = xyz.float().cpu()
        chunk = (xyz[0, 0, 0, :, :2] if xyz.dim() == 5 else xyz.reshape(N_STEPS, -1)[:, :2]).numpy()
        if not np.all(np.isfinite(chunk)):
            self.nan_count += 1
            chunk = np.nan_to_num(chunk)
        return [clip_unit(c) for c in chunk]

    def act(self, obs):
        if not self.queue:
            self.queue.extend(self._query(obs)[: self.n_action_steps])
        return self.queue.popleft()


def load_policy(checkpoint_dir, device="cuda", n_action_steps=2, attn="flash_attention_2", **kw):
    from .model import FeintVLA
    d = str(Path(checkpoint_dir))
    model = FeintVLA.from_pretrained(d, attn_implementation=attn).to(device=device, dtype=torch.bfloat16).eval()
    processor, tok = D.load_processor(d)
    return FeintCR2Policy(model, processor, tok, device=device, n_action_steps=n_action_steps, **kw)
