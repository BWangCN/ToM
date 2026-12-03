"""A VLA acting through its action tokens (brief section 15): the VLM writes the reasoning and the 16 discrete
action tokens; the flow-matching expert is not used.

Sampling is plain temperature sampling from the full softmax (no top-k, top-p or repetition penalty), and every
generated token comes back with its log-probability under exactly that distribution.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from . import grammar as G


def load_vlm(checkpoint, device="cuda", dtype=torch.bfloat16, attn="flash_attention_2"):
    """-> (vlm, processor, tokenizer, info). Only the VLM of the FeintVLA checkpoint is kept on the device."""
    from feint_cr2 import data as D
    from feint_cr2.model import FeintVLA
    model = FeintVLA.from_pretrained(str(checkpoint), attn_implementation=attn)
    vlm = model.vlm
    shipped = vlm.generation_config.to_dict()
    eos = vlm.generation_config.eos_token_id
    # Neutral generation config: nothing the checkpoint ships (top-k, top-p, repetition penalty) may leak into sampling.
    vlm.generation_config = GenerationConfig(pad_token_id=vlm.generation_config.pad_token_id, eos_token_id=eos)
    vlm = vlm.to(device=device, dtype=dtype).eval()
    processor, tok = D.load_processor(str(checkpoint))
    info = {"shipped_generation_config": {k: shipped.get(k) for k in
                                           ("do_sample", "temperature", "top_k", "top_p", "repetition_penalty")},
            "i0": tok.convert_tokens_to_ids("<i0>"),
            "ids": {k: tok.convert_tokens_to_ids(v) for k, v in
                    (("cot_start", G.COT_START), ("cot_end", G.COT_END), ("traj_start", G.TRAJ_START),
                     ("traj_end", G.TRAJ_END), ("im_end", "<|im_end|>"))}}
    del model
    return vlm, processor, tok, info


def batch_from_obs(processor, obs_list, device, dtype):
    """Observations (image array, instruction, state) -> left-padded prompt batch ending at the assistant turn."""
    from feint_cr2 import data as D
    images = [Image.fromarray(np.ascontiguousarray(o["image"])) for o in obs_list]
    texts = [processor.apply_chat_template(D.messages(im, o["instruction"], o["state"]), tokenize=False,
                                           add_generation_prompt=True) for im, o in zip(images, obs_list)]
    b = processor(text=texts, images=images, return_tensors="pt", padding=True)
    return {"input_ids": b["input_ids"].to(device), "attention_mask": b["attention_mask"].to(device),
            "pixel_values": b["pixel_values"].to(device, dtype), "image_grid_thw": b["image_grid_thw"].to(device)}


def batch_from_cache(examples, pad_id, device, dtype):
    """Cached SFT examples (with pixels) cut back to their prompts -> the same kind of batch."""
    from feint_cr2 import data as D
    cut = []
    for e in examples:
        n = int((e["labels"] != D.IGNORE).nonzero()[0])
        cut.append({**e, "input_ids": e["input_ids"][:n], "labels": e["labels"][:n]})
    b = D.collate(cut, pad_id)
    return {"input_ids": b["input_ids"].to(device), "attention_mask": b["attention_mask"].to(device),
            "pixel_values": b["pixel_values"].to(device, dtype), "image_grid_thw": b["image_grid_thw"].to(device)}


def split_batch(batch):
    """A left-padded batch -> per-example (ids without padding, pixel rows, grid)."""
    B = batch["input_ids"].shape[0]
    pv = batch["pixel_values"].reshape(B, -1, batch["pixel_values"].shape[-1])
    return [(batch["input_ids"][i][batch["attention_mask"][i].bool()], pv[i], batch["image_grid_thw"][i]) for i in range(B)]


def join_batch(items, tails, pad_id, device):
    """Per-example (ids, pixels, grid), each followed by its `tails` ids (or None) -> one left-padded batch."""
    seqs = [it[0] if t is None else torch.cat([it[0], torch.as_tensor(t, device=it[0].device, dtype=torch.long)])
            for it, t in zip(items, tails)]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), L), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = s
        mask[i, L - len(s):] = 1
    return {"input_ids": ids, "attention_mask": mask, "pixel_values": torch.cat([it[1] for it in items], 0),
            "image_grid_thw": torch.stack([it[2] for it in items], 0)}


def block_roles(ids, info, n_action_tokens=G.N_ACTION_TOKENS):
    """What ActionBlockMask allows at each generated token, from the token ids alone:
    0 = anything, 1 = action tokens only, 2 = <|traj_future_end|> only."""
    out, start, ended = [], None, False
    for k, v in enumerate(ids):
        after = None if start is None else k - 1 - start
        inside = start is not None and not ended and after <= n_action_tokens
        out.append(0 if not inside else 1 if after < n_action_tokens else 2)
        if start is None and v == info["ids"]["traj_start"]:
            start = k
        if v == info["ids"]["traj_end"]:
            ended = True
    return out


def score(vlm, batch, gen_ids, info, temperature, mask_actions, pad_id, full=False):
    """Teacher-forced pass over prompt + generated tokens (one forward, no cache): the log-probability of every
    generated token under the sampling distribution, softmax(logits / temperature) with the action-block mask if
    `mask_actions`. This is what the trainer differentiates and what the reproduction test compares with the stored
    values. batch = the prompts (left-padded, as in generate); gen_ids = per example the generated token ids.
    -> dict(logp [N], tokens [N], sizes, log_dist [N, V] if `full`, removed [N] mask-removed mass), N = all tokens."""
    dev = batch["input_ids"].device
    b = join_batch(split_batch(batch), gen_ids, pad_id, dev)
    h = vlm.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], pixel_values=b["pixel_values"],
                  image_grid_thw=b["image_grid_thw"], use_cache=False).last_hidden_state
    L, sizes = b["input_ids"].shape[1], [len(g) for g in gen_ids]
    pos = torch.zeros_like(b["input_ids"], dtype=torch.bool)
    for i, n in enumerate(sizes):
        pos[i, L - n - 1: L - 1] = True                       # the position before a token predicts it
    logits = vlm.lm_head(h[pos]).float()
    tokens = torch.cat([torch.as_tensor(g, device=dev, dtype=torch.long) for g in gen_ids])
    t = temperature if temperature > 0 else 1.0
    removed = torch.zeros(len(tokens), device=dev)
    # temperature 1, no mask (without keeping a second vocabulary-sized tensor in the graph)
    logp_plain = logits.gather(-1, tokens[:, None])[:, 0] - torch.logsumexp(logits, -1)
    if mask_actions:
        roles = torch.tensor([r for g in gen_ids for r in block_roles(list(map(int, g)), info)], device=dev)
        allow = torch.zeros_like(logits, dtype=torch.bool)
        allow[:, info["i0"]:info["i0"] + G.NUM_BINS] = (roles == 1)[:, None]
        allow[:, info["ids"]["traj_end"]] = roles == 2
        block = (roles > 0)[:, None] & ~allow
        with torch.no_grad():
            removed = (torch.softmax(logits / t, -1) * block).sum(-1)
        logits = logits.masked_fill(block, float("-inf"))
    log_dist = torch.log_softmax(logits / t, -1)
    out = {"logp": log_dist.gather(-1, tokens[:, None])[:, 0], "tokens": tokens, "sizes": sizes, "removed": removed,
           "logp_plain": logp_plain}
    if full:
        out["log_dist"] = log_dist
    return out


class _LogpRecorder(LogitsProcessor):
    """Keeps log softmax(raw logits / temperature) of the token each sequence goes on to pick, one step at a time
    (stacking the full-vocabulary logits of every step costs gigabytes at rollout batch sizes)."""

    def __init__(self, temperature, n_prompt):
        self.t, self.n0, self.prev, self.logp = temperature, n_prompt, None, []

    def __call__(self, input_ids, scores):
        if self.prev is not None:
            self.logp.append(self.prev.gather(-1, input_ids[:, -1:])[:, 0])
        self.prev = torch.log_softmax(scores.float() / self.t, -1)
        return scores

    def finish(self, sequences):
        ids = sequences[:, self.n0:]
        if self.prev is not None and ids.shape[1] > len(self.logp):
            self.logp.append(self.prev.gather(-1, ids[:, -1:])[:, 0])
        self.prev = None
        return torch.stack(self.logp, 1)


class ActionBlockMask(LogitsProcessor):
    """Option measured in phase 1: after <|traj_future_start|> only action tokens can be drawn, and after the 16th
    only <|traj_future_end|>. The text before the block is untouched. Placed before the recorder, so the stored
    log-probabilities are those of the masked distribution the tokens were drawn from."""

    def __init__(self, info, n_prompt, n_action_tokens=G.N_ACTION_TOKENS):
        self.start, self.end, self.i0 = info["ids"]["traj_start"], info["ids"]["traj_end"], info["i0"]
        self.n0, self.n = n_prompt, n_action_tokens
        self.t, self.removed = 1.0, []          # removed[k][b]: probability mass the mask took away at step k

    def __call__(self, input_ids, scores):
        gen = input_ids[:, self.n0:]
        self.removed.append(torch.zeros(scores.shape[0], device=scores.device))
        if gen.shape[1] == 0:
            return scores
        is_start = gen == self.start
        after = gen.shape[1] - 1 - is_start.float().argmax(1)            # tokens written since the first start marker
        inside = is_start.any(1) & (after <= self.n) & ~(gen == self.end).any(1)
        if not inside.any():
            return scores
        allow = torch.zeros_like(scores, dtype=torch.bool)
        allow[:, self.i0:self.i0 + G.NUM_BINS] = (inside & (after < self.n))[:, None]
        allow[:, self.end] = inside & (after == self.n)
        p = torch.softmax(scores.float() / self.t, -1)
        self.removed[-1] = torch.where(inside, (p * (~allow)).sum(-1), self.removed[-1])
        return torch.where(inside[:, None] & ~allow, torch.full_like(scores, float("-inf")), scores)


@torch.no_grad()
def generate(vlm, batch, info, temperature, max_new_tokens, seed=None, check=False, top_p=1.0, mask_actions=False,
             autocast=True):
    """-> dict(ids [B, T] long, logp [B, T] float, length [B]). logp is under softmax(logits / temperature); with
    temperature 0 the tokens are the argmax and logp is reported at temperature 1. Positions past a sequence's
    end hold pad ids and logp 0. check=True also verifies that generate() applied nothing but the temperature
    (it keeps every step's full logits, so use it on small batches only). top_p below 1 exists for the audit's
    comparison with the SFT evaluation settings only: logp is then NOT the sampling distribution.
    mask_actions=True applies ActionBlockMask; logp is then under the masked distribution."""
    if seed is not None:
        torch.manual_seed(seed)
    stop = [info["ids"]["traj_end"], info["ids"]["im_end"]]
    t = temperature if temperature > 0 else 1.0
    n0 = batch["input_ids"].shape[1]
    rec = _LogpRecorder(t, n0)                    # first in the processor list: it sees the raw logits
    mask = ActionBlockMask(info, n0) if mask_actions else None
    if mask is not None:
        mask.t = t
    kw = dict(do_sample=True, temperature=float(temperature), top_k=0, top_p=float(top_p)) if temperature > 0 else dict(do_sample=False)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast and batch["input_ids"].is_cuda):
        out = vlm.generate(**batch, max_new_tokens=max_new_tokens, eos_token_id=stop, repetition_penalty=1.0,
                           logits_processor=LogitsProcessorList(([mask] if mask_actions else []) + [rec]),
                           return_dict_in_generate=True,
                           output_logits=check, output_scores=check, **kw)
    ids = out.sequences[:, n0:]
    logp = rec.finish(out.sequences)
    is_stop = torch.isin(ids, torch.tensor(stop, device=ids.device))
    ended = is_stop.any(1)
    length = torch.where(ended, is_stop.float().argmax(1) + 1, torch.full_like(ended, ids.shape[1], dtype=torch.long))
    live = torch.arange(ids.shape[1], device=ids.device)[None] < length[:, None]
    res = {"ids": ids.cpu(), "logp": (logp * live).cpu(), "length": length.cpu()}
    if mask is not None:                          # [B, T]: mass removed before each generated token was drawn
        res["mask_removed"] = (torch.stack(mask.removed[: ids.shape[1]], 1) * live).cpu()
    if check:
        logits = torch.stack([x.float().cpu() for x in out.logits], 1)          # on the CPU: B x T x vocabulary
        scores = torch.stack([x.float().cpu() for x in out.scores], 1)
        live_c = live.cpu()
        ref = torch.log_softmax(logits / t, -1).gather(-1, res["ids"][..., None])[..., 0]
        res["max_processor_gap"] = float(((scores - logits / t).abs() * live_c[..., None]).max())
        res["masked_logits"] = int((torch.isinf(scores) & live_c[..., None]).sum())
        res["max_recorder_gap"] = float(((ref - logp.cpu()).abs() * live_c).max())
    return res


def decode(tok, res, role):
    """Per sequence: raw text (special tokens kept) and its parse."""
    out = []
    for ids, n in zip(res["ids"], res["length"]):
        text = tok.decode(ids[: int(n)], skip_special_tokens=False)
        text = text.replace("<|im_end|>", "") if text.endswith("<|im_end|>") and G.TRAJ_END in text else text
        out.append({"text": text, "parse": G.parse(role, text)})
    return out


class TokenPolicy:
    """One game at a time (phase-0 audit only; the batched arena is phase 1). act(obs) -> (cx, cy).

    One decision step = one model call; the first `n_action_steps` commands of the 8-step chunk are executed.
    A malformed output executes a zero command for that decision step and is counted."""

    def __init__(self, vlm, processor, tok, info, role, temperature, max_new_tokens, n_action_steps=2):
        self.vlm, self.proc, self.tok, self.info, self.role = vlm, processor, tok, info, role
        self.temperature, self.max_new, self.n = temperature, max_new_tokens, n_action_steps
        self.queue, self.calls, self.malformed, self.tokens, self.seconds, self.last = [], 0, 0, 0, 0.0, None

    def reset(self):
        self.queue = []

    def act(self, obs):
        import time
        from feint_cr2.policy import clip_unit
        if not self.queue:
            t0 = time.time()
            b = batch_from_obs(self.proc, [obs], self.vlm.device, self.vlm.dtype)
            res = generate(self.vlm, b, self.info, self.temperature, self.max_new)
            self.last = decode(self.tok, res, self.role)[0]
            self.seconds += time.time() - t0
            self.calls += 1
            self.tokens += int(res["length"][0])
            p = self.last["parse"]
            self.malformed += p["malformed"]
            chunk = [[0.0, 0.0]] * self.n if p["malformed"] else p["chunk"][: self.n]
            self.queue = [clip_unit(c) for c in chunk]
        return self.queue.pop(0)
