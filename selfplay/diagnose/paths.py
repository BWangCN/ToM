"""Both action paths of one role on the same input (diagnosis asked for by Beichen, brief section 15, 2026-12-03).

token path   the stage-1 checkpoint's VLM writes the 16 action tokens greedily (temperature 0)
expert path  the stage-2 checkpoint's flow-matching expert decodes a chunk from the VLM's cache of the same prefix
             (the VLM weights of the two checkpoints are identical; phase-0 report)

A prefix is a prompt plus a reasoning text up to and including <|cot_end|>. Given the same prefix, the two paths
differ only in how the action is decoded.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import grammar as G
from .. import vla


def clip_unit(c):
    """[..., 2] commands -> clipped to the unit disc, as the simulator executes them (feint_cr2.policy.clip_unit)."""
    c = np.asarray(c, dtype=np.float64)
    n = np.linalg.norm(c, axis=-1, keepdims=True)
    return np.where(n > 1.0, c / np.maximum(n, 1e-12), c)


class TwoPaths:
    def __init__(self, role, paths, cfg):
        from feint_cr2.policy import load_policy
        self.role, self.cfg = role, cfg
        self.vlm, self.proc, self.tok, self.info = vla.load_vlm(paths[f"{role}_sft_ckpt"], attn=cfg["model"]["attn"])
        self.expert = load_policy(paths[f"{role}_expert_ckpt"], attn=cfg["model"]["attn"]).model
        self.pad = self.tok.pad_token_id
        self.max_new = cfg["model"]["max_new_tokens"][role]

    # ------------------------------------------------------------------ batches
    def split(self, batch):
        """A left-padded batch -> per-example (ids without padding, pixel rows, grid)."""
        B = batch["input_ids"].shape[0]
        pv = batch["pixel_values"].reshape(B, -1, batch["pixel_values"].shape[-1])
        return [(batch["input_ids"][i][batch["attention_mask"][i].bool()], pv[i], batch["image_grid_thw"][i]) for i in range(B)]

    def join(self, items, tails=None):
        """Per-example (ids, pixels, grid), each followed by its `tails` ids -> one left-padded batch."""
        dev = self.vlm.device
        seqs = [it[0] if tails is None else torch.cat([it[0], torch.as_tensor(t, device=it[0].device)]) for it, t in
                zip(items, tails or [None] * len(items))]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long, device=dev)
        mask = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = s
            mask[i, L - len(s):] = 1
        return {"input_ids": ids, "attention_mask": mask, "pixel_values": torch.cat([it[1] for it in items], 0),
                "image_grid_thw": torch.stack([it[2] for it in items], 0)}

    # ------------------------------------------------------------------ the two decoders
    def token_full(self, batch):
        """Greedy generation from the prompt: the token path as it runs at temperature 0.
        -> per example dict(text, parse, ids (generated), cot_len (index after <|cot_end|>, or None))."""
        res = vla.generate(self.vlm, batch, self.info, 0.0, self.max_new)
        out = []
        for d, ids, n in zip(vla.decode(self.tok, res, self.role), res["ids"], res["length"]):
            ids = ids[: int(n)]
            pos = (ids == self.info["ids"]["cot_end"]).nonzero()
            out.append({"text": d["text"], "parse": d["parse"], "ids": ids,
                        "cot_len": int(pos[0]) + 1 if len(pos) else None})
        return out

    def token_chunk(self, prefix_batch):
        """Greedy action tokens after a given prefix. -> (chunks [B, 8, 2] with NaN rows where the block is not 16
        action tokens, token ids [B, 16] (-1 where missing), probability of <|traj_future_start|> as the next token)."""
        res = vla.generate(self.vlm, prefix_batch, self.info, 0.0, G.N_ACTION_TOKENS + 2)
        i0, B = self.info["i0"], res["ids"].shape[0]
        chunks, toks = np.full((B, G.N_STEPS, 2), np.nan), np.full((B, G.N_ACTION_TOKENS), -1, dtype=np.int64)
        for b in range(B):
            ids = res["ids"][b, : int(res["length"][b])].tolist()
            act = [v - i0 for v in ids if i0 <= v < i0 + G.NUM_BINS]
            if len(ids) == G.N_ACTION_TOKENS + 2 and ids[0] == self.info["ids"]["traj_start"] and len(act) == G.N_ACTION_TOKENS:
                chunks[b], toks[b] = np.asarray(G.dequantize(act)), act
        p_start = torch.where(res["ids"][:, 0] == self.info["ids"]["traj_start"], res["logp"][:, 0].exp(), torch.zeros(B))
        return chunks, toks, p_start.numpy()

    @torch.no_grad()
    def expert_chunk(self, batch, k=1, max_generation_length=4):
        """k expert samples per example. With a prefix batch the VLM only adds <|traj_future_start|> (and one token the
        expert never attends to), so the reasoning text is the prefix's; with a prompt batch and
        max_generation_length=96 this is the expert path as it runs, writing its own text. -> [B, k, 8, 2]."""
        e, B, dev = self.cfg["expert"], batch["input_ids"].shape[0], batch["input_ids"].device
        out = []
        for _ in range(k):
            data = {"ego_history_xyz": torch.zeros(B, 1, 1, 3, device=dev),
                    "ego_history_rot": torch.eye(3, device=dev).expand(B, 1, 1, 3, 3).clone(),
                    "tokenized_data": {kk: v.clone() for kk, v in batch.items()}}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xyz, _rot = self.expert.sample_trajectories_from_data_with_vlm_rollout(
                    data, num_traj_samples=1, num_traj_sets=1, temperature=e["temperature"], top_p=e["top_p"],
                    max_generation_length=max_generation_length)
            out.append(xyz.float().cpu().reshape(B, G.N_STEPS, -1)[:, :, :2].numpy())
        return np.stack(out, 1)
