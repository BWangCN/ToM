"""Rollout records (brief section 7): one record per decision step of the learner, with everything the trainer and
the reproduction test need.

record = {
  run, scenario (seed), group, game, role, opponent, step (index in the game), t (simulator step),
  obs {image uint8 [256, 256, 3], instruction, state}      the exact model input of the step
  ids, logp          generated token ids and their log-probabilities under the sampling distribution
  temperature, mask  the sampling setting those log-probabilities belong to
  malformed, fields  the parse
  spans              {field: [first token, last token + 1)} in `ids`, plus "action": the 16 action tokens
  command, att, deff the executed command and both robots' states at the step
  z                  +1 learner won, -1 lost (filled when the game ends; this simulator has no draw)
}
"""
from __future__ import annotations

import random

import numpy as np

from . import grammar as G


def token_spans(tok, ids, parse, info):
    """Character spans of the parsed fields -> token spans in `ids`. A token belongs to a field if its characters
    overlap the field's. Returns None for a malformed step."""
    if parse["malformed"]:
        return None
    pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
    edges = np.cumsum([0] + [len(p) for p in pieces])
    off = len(G.COT_START)                                   # the reasoning text starts after the first token
    out = {}
    for f, (a, b) in parse["spans"].items():
        hit = [k for k in range(len(ids)) if edges[k] < b + off and edges[k + 1] > a + off]
        out[f] = [hit[0], hit[-1] + 1]
    act = [k for k, v in enumerate(ids) if info["i0"] <= v < info["i0"] + G.NUM_BINS]
    out["action"] = [act[0], act[-1] + 1]
    return out


def from_games(games, role, tok, info, temperature, mask, run="", group_of=None):
    """Arena games played with keep_inputs=True -> records of `role`, in game order."""
    out = []
    for gi, g in enumerate(games):
        z = (1 if g["attacker_win"] else -1) * (1 if role == "attacker" else -1)
        for k, s in enumerate(g["steps"][role]):
            parse = G.parse(role, s["text"])
            t = s["t"]
            out.append({"run": run, "scenario": g["seed"], "group": gi if group_of is None else group_of[gi], "game": gi,
                        "role": role, "opponent": g["defender" if role == "attacker" else "attacker"], "step": k, "t": t,
                        "obs": s["obs"], "ids": list(s["ids"]), "logp": list(s["logp"]), "temperature": temperature,
                        "mask": mask, "malformed": bool(parse["malformed"]), "fields": s["fields"],
                        "spans": token_spans(tok, s["ids"], parse, info), "command": g["cmd"][role][t],
                        "att": g["traj"]["attacker"][t], "deff": g["traj"]["defender"][t], "z": z})
    return out


def reproduce(vlm, proc, tok, info, records, n=100, seed=0, batch=16):
    """Reproduction test: rebuild the input of n random records, run the model once on the full sequence and
    recompute the log-probabilities. -> dict(mean_abs, max_abs, tokens, records, worst)."""
    import torch
    from . import vla
    rs = random.Random(seed).sample(records, min(n, len(records)))
    diffs, worst = [], (0.0, None)
    for k in range(0, len(rs), batch):
        part = rs[k:k + batch]
        b = vla.batch_from_obs(proc, [r["obs"] for r in part], vlm.device, vlm.dtype)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            sc = vla.score(vlm, b, [r["ids"] for r in part], info, part[0]["temperature"], part[0]["mask"], tok.pad_token_id)
        new, i = sc["logp"].float().cpu().numpy(), 0
        for r in part:
            d = np.abs(new[i:i + len(r["ids"])] - np.asarray(r["logp"]))
            i += len(r["ids"])
            diffs.append(d)
            if d.max() > worst[0]:
                worst = (float(d.max()), {"scenario": r["scenario"], "t": r["t"], "token_index": int(d.argmax()),
                                          "token": tok.decode([r["ids"][int(d.argmax())]]), "stored": r["logp"][int(d.argmax())],
                                          "recomputed": float(new[i - len(r["ids"]) + int(d.argmax())])})
    d = np.concatenate(diffs)
    return {"records": len(rs), "tokens": int(len(d)), "mean_abs": float(d.mean()), "max_abs": float(d.max()),
            "share_above_0.1": float((d > 0.1).mean()), "p99_abs": float(np.percentile(d, 99)), "worst": worst[1]}
