"""The trainer (brief section 8, with the section-15 amendments).

One iteration: the learner plays S groups of G games against a frozen opponent; rules score each game (hindsight
labels, agreement, outcome); the learner is updated once over the iteration's records in minibatches.

  loss = L_choice + belief_weight * L_belief + kl_weight * L_KL + sft_weight * L_sft        (split-credit arm)

Numerics. The learner's master weights are 32-bit floats and the forward pass runs under bf16 autocast. The frozen
reference is the role's SFT checkpoint in 32-bit weights, run through the same autocast forward, so the KL is zero
at the start. The stored log-probabilities of a rollout come from 16-bit incremental generation and differ from a
teacher-forced pass by rounding alone (phase-2 reproduction test); the trainer therefore recomputes pi_old with a
teacher-forced pass of the learner before the first update of an iteration, in the same minibatches it trains on.
Every probability ratio is then exactly 1 at the first step.
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import agreement as A
from . import grammar as G
from . import hindsight as H
from . import losses as L
from . import records as R
from . import vla

IGNORE = -100


def relabel(tok, info, role, rec, labels):
    """The relabelled sequence of a step: the generated text with every labelled belief value replaced by its
    label. -> (ids, label token positions, changed). Positions index the returned ids. A malformed step and a step
    without labels return (rec ids, [], False)."""
    fields = [f for f in H.BELIEF_FIELDS[role] if labels.get(f) is not None]
    if rec["malformed"] or not fields:
        return rec["ids"], [], False
    if all(str(rec["fields"][f]) == str(labels[f]) for f in fields):
        return rec["ids"], [k for f in fields for k in range(*rec["spans"][f])], False
    text = tok.decode(rec["ids"], skip_special_tokens=False)
    a, b = text.index(G.COT_START) + len(G.COT_START), text.index(G.COT_END)
    coc, parse = text[a:b], G.parse_coc(role, text[a:b])
    for f in sorted(fields, key=lambda f: -parse[1][f][0]):             # from the back, so earlier spans stay valid
        s, e = parse[1][f]
        coc = coc[:s] + str(labels[f]) + coc[e:]
    new = text[:a] + coc + text[b:]
    ids = tok(new, add_special_tokens=False)["input_ids"]
    p = G.parse(role, new[: new.index(G.TRAJ_END) + len(G.TRAJ_END)])
    spans = R.token_spans(tok, ids, p, info)
    return ids, [k for f in fields for k in range(*spans[f])], True


def prepare(games, role, tok, info, labeller, cfg, group_of, run=""):
    """Arena games (keep_inputs) -> records with labels, agreement, credit, choice mask and relabelled sequence."""
    r, tc = cfg["rollout"], cfg["train"]
    recs = R.from_games(games, role, tok, info, r["rollout_temperature"], r["mask_action_block"], run, group_of)
    by_game = {}
    for rec in recs:
        by_game.setdefault(rec["game"], []).append(rec)
    skip = set(tc.get("belief_skip_fields") or [])      # test option: fields left out of the belief loss (still scored)
    acc, agr = {}, {}
    for gi, g in enumerate(games):
        labs, cs = labeller.labels(g, role), A.game_agreement(g, role)
        hit = tot = 0
        for rec, lab, c in zip(by_game.get(gi, []), labs, cs):
            rec["labels"], rec["c"] = lab, (0 if c is None else c)
            for f in H.BELIEF_FIELDS[role]:
                if lab.get(f) is not None:
                    tot += 1
                    hit += int(not rec["malformed"] and str(rec["fields"][f]) == str(lab[f]))
            used = {f: (None if f in skip else v) for f, v in lab.items()} if skip else lab
            rec["rel_ids"], rec["label_pos"], rec["rel_changed"] = relabel(tok, info, role, rec, used)
        acc[gi] = hit / tot if tot else 0.0
        ok = [x for x in by_game.get(gi, []) if not x["malformed"]]
        agr[gi] = float(np.mean([x["c"] for x in ok])) if ok else 0.0
    shared = cfg["selfplay"]["credit_mode"] == "shared"
    for grp in sorted(set(group_of)):
        gis = [gi for gi in range(len(games)) if group_of[gi] == grp]
        z = [by_game[gi][0]["z"] if gi in by_game else 0 for gi in gis]
        if tc.get("shuffle_outcomes"):                  # control: outcomes permuted inside the group, so the credit
            random.Random(f"{games[gis[0]]['seed']}-{grp}").shuffle(z)   # keeps its distribution and loses its meaning
        if shared:
            _, adv = L.credit_shared(z, [acc[gi] for gi in gis], [agr[gi] for gi in gis], tc["w_acc"], tc["w_agr"])
            for gi, a in zip(gis, adv):
                for rec in by_game.get(gi, []):
                    rec["adv"], rec["u"] = a, None
        else:
            u, b, adv = L.credit_split(z, [[x["c"] for x in by_game.get(gi, [])] for gi in gis],
                                       [[x["malformed"] for x in by_game.get(gi, [])] for gi in gis])
            for k, gi in enumerate(gis):
                for rec, uu, aa in zip(by_game.get(gi, []), u[k], adv[k]):
                    rec["u"], rec["adv"], rec["b"] = uu, aa, b[k]
    for rec in recs:
        rec["choice"] = L.choice_mask(rec["spans"], len(rec["ids"]), rec["malformed"], G.DECISION_FIELDS[role],
                                      tc.get("pg_action_tokens", G.N_ACTION_TOKENS), every_token=shared)
        rec["acc_game"], rec["agr_game"] = acc[rec["game"]], agr[rec["game"]]
    return recs


class Learner:
    def __init__(self, cfg, paths, role, device="cuda:0", ref_device=None, state=None):
        self.cfg, self.role, self.tc = cfg, role, cfg["train"]
        self.vlm, self.proc, self.tok, self.info = vla.load_vlm(paths[f"{role}_sft_ckpt"], device=device, dtype=torch.float32,
                                                                attn=cfg["model"]["attn"])
        self.ref = vla.load_vlm(paths[f"{role}_sft_ckpt"], device=ref_device or device, dtype=torch.float32,
                                attn=cfg["model"]["attn"])[0]
        for p in self.ref.parameters():
            p.requires_grad_(False)
        for p in self.vlm.parameters():
            p.requires_grad_(True)
        self.opt = torch.optim.AdamW(self.vlm.parameters(), lr=self.tc["lr"], weight_decay=0.0)
        self.iteration = 0
        if state:
            sd = torch.load(state, map_location="cpu")
            self.vlm.load_state_dict(sd["model"])
            self.opt.load_state_dict(sd["opt"])
            self.iteration = sd["iteration"]
        self.T, self.mask = cfg["rollout"]["rollout_temperature"], cfg["rollout"]["mask_action_block"]
        self.pad = self.tok.pad_token_id
        self._sft = self._sft_val = None
        self.paths = paths

    # ------------------------------------------------------------------ policies and checkpoints
    def policy(self, keep_inputs=True, name=None):
        from . import arena
        mx = self.cfg["model"]["max_new_tokens"][self.role]
        return arena.TokenVLA(self.role, None, self.T, mx, self.cfg["model"]["n_action_steps"], self.mask,
                              model=(self.vlm, self.proc, self.tok, self.info), keep_inputs=keep_inputs,
                              name=name or f"{self.role}_learner")

    def save(self, path):
        torch.save({"model": self.vlm.state_dict(), "opt": self.opt.state_dict(), "iteration": self.iteration}, path)

    def save_version(self, path):
        """The weights only, in bf16: what a frozen pool opponent loads."""
        torch.save({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in self.vlm.state_dict().items()}, path)

    # ------------------------------------------------------------------ forward passes
    def _score(self, model, recs, ids_key="ids", full=False, temperature=None, mask=None):
        b = vla.batch_from_obs(self.proc, [r["obs"] for r in recs], model.device, model.dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return vla.score(model, b, [r[ids_key] for r in recs], self.info, self.T if temperature is None else temperature,
                             self.mask if mask is None else mask, self.pad, full=full)

    def sft_examples(self, val=False):
        """SFT examples with the tokens of every hindsight-labelled belief field taken out of the loss (section 15)."""
        from feint_cr2 import data as D
        key = "_sft_val" if val else "_sft"
        if getattr(self, key) is None:
            setattr(self, key, D.CachedDataset(self.paths[f"sft_{'val' if val else 'data'}_{self.role}"], self.proc))
        return getattr(self, key)

    def _sft_batch(self, examples):
        from feint_cr2 import data as D
        out = []
        for e in examples:
            n0 = int((e["labels"] != IGNORE).nonzero()[0])
            ids = e["input_ids"][n0:].tolist()
            text = self.tok.decode(ids, skip_special_tokens=False)
            p = G.parse(self.role, text[: text.index(G.TRAJ_END) + len(G.TRAJ_END)])
            labels = e["labels"].clone()
            if not p["malformed"]:
                spans = R.token_spans(self.tok, ids, p, self.info)
                for f in H.BELIEF_FIELDS[self.role]:
                    labels[n0 + spans[f][0]: n0 + spans[f][1]] = IGNORE
            out.append({**e, "labels": labels})
        b = D.collate(out, self.pad)
        return {k: v.to(self.vlm.device) for k, v in b.items() if k != "action_chunk"}

    def sft_loss(self, examples):
        b = self._sft_batch(examples)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.vlm.model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], pixel_values=b["pixel_values"],
                               image_grid_thw=b["image_grid_thw"]).last_hidden_state
            sup = b["labels"] != IGNORE
            pos = torch.roll(sup, -1, 1)
            pos[:, -1] = False
            return F.cross_entropy(self.vlm.lm_head(h[pos]).float(), b["labels"][sup])

    @torch.no_grad()
    def sft_val_loss(self, n=128, batch=8):
        ds = self.sft_examples(val=True)
        idx = list(range(0, len(ds), max(1, len(ds) // n)))[:n]
        tot = 0.0
        for k in range(0, len(idx), batch):
            part = [ds[i] for i in idx[k:k + batch]]
            tot += float(self.sft_loss(part)) * len(part)
        return tot / len(idx)

    # ------------------------------------------------------------------ the update
    def update(self, recs, seed=0):
        tc, dev = self.tc, self.vlm.device
        mb, accum = tc["minibatch_size"], tc.get("accumulate", 1)
        shared = self.cfg["selfplay"]["credit_mode"] == "shared"
        order = list(range(len(recs)))
        random.Random(seed).shuffle(order)
        mbs = [[recs[i] for i in order[k:k + mb]] for k in range(0, len(order), mb)]
        if tc.get("max_optimizer_steps"):               # test option: at most this many optimizer steps per iteration
            accum = max(accum, -(-len(mbs) // int(tc["max_optimizer_steps"])))
        with torch.no_grad():                                  # pi_old, in the minibatches of the update
            for part in mbs:
                sc = self._score(self.vlm, part)
                i = 0
                for r in part:
                    r["logp_old"] = sc["logp"][i:i + len(r["ids"])].float().cpu()
                    i += len(r["ids"])
        lr = tc["lr"] * min(1.0, (self.iteration + 1) / max(1, tc["warmup_iters"]))
        for g in self.opt.param_groups:
            g["lr"] = lr
        rng, ds = random.Random(seed + 1), self.sft_examples()
        n_sft = max(1, int(round(mb * tc["sft_minibatch_frac"])))
        log = {k: [] for k in ("l_choice", "l_belief", "l_kl", "l_sft", "ratio_dev", "grad_norm", "kl_max")}
        self.opt.zero_grad(set_to_none=True)
        t0 = time.time()
        for j, part in enumerate(mbs):
            sc = self._score(self.vlm, part, full=True)
            with torch.no_grad():
                ref = self._score(self.ref, part, full=True)["log_dist"]
                if ref.device != dev:           # through the CPU: direct copies between GPUs return wrong data on
                    ref = ref.cpu().to(dev)     # this machine when GPU 0 is involved (measured 2026-12-03)
            old = torch.cat([r["logp_old"] for r in part]).to(dev)
            adv = torch.cat([torch.full((len(r["ids"]),), float(r["adv"])) for r in part]).to(dev)
            cm = torch.cat([torch.tensor(r["choice"]) for r in part]).to(dev)
            l_choice = L.choice_loss(sc["logp"], old, adv, cm, tc["clip_eps"])
            kl_tok = (sc["log_dist"].exp() * torch.where(sc["log_dist"] > float("-inf"), sc["log_dist"] - ref,
                                                         torch.zeros_like(ref))).sum(-1)
            l_kl = kl_tok.mean()
            loss = l_choice + tc["kl_weight"] * l_kl
            l_belief, terms, n_lab = torch.zeros((), device=dev), [], 0
            changed = [] if shared else [r for r in part if r["rel_changed"]]
            if not shared:
                same, i = [], 0
                for r in part:                                  # labels equal to what was written: the same forward
                    if r["label_pos"] and not r["rel_changed"]:
                        same += [i + k for k in r["label_pos"]]
                    i += len(r["ids"])
                n_lab = len(same) + sum(len(r["label_pos"]) for r in changed)
                if same:                                        # mean over all label tokens of the minibatch
                    part1 = -sc["logp_plain"][torch.tensor(same, device=dev)].sum() / n_lab
                    l_belief = l_belief + part1.detach()
                    loss = loss + tc["belief_weight"] * part1
            (loss / accum).backward()
            with torch.no_grad():
                dv = (sc["logp"] - old).abs()
                log["ratio_dev"].append(float(dv[cm].max()) if bool(cm.any()) else 0.0)
                log["kl_max"].append(float(kl_tok.max()))
            del sc, ref, loss, kl_tok                           # free the first graph before the next forward
            if changed:                                         # a second forward on the relabelled sequences
                s2 = self._score(self.vlm, changed, ids_key="rel_ids", temperature=1.0, mask=False)
                pos, i = [], 0
                for r in changed:
                    pos += [i + k for k in r["label_pos"]]
                    i += len(r["rel_ids"])
                part2 = -s2["logp_plain"][torch.tensor(pos, device=dev)].sum() / n_lab
                (tc["belief_weight"] * part2 / accum).backward()
                l_belief = l_belief + part2.detach()
                del s2, part2
            l_sft = self.sft_loss([ds[rng.randrange(len(ds))] for _ in range(n_sft)])
            (tc["sft_weight"] * l_sft / accum).backward()
            for k, v in (("l_choice", l_choice), ("l_belief", l_belief), ("l_kl", l_kl), ("l_sft", l_sft)):
                log[k].append(float(v.detach()))
            del l_sft
            if (j + 1) % accum == 0 or j == len(mbs) - 1:
                log["grad_norm"].append(float(torch.nn.utils.clip_grad_norm_(self.vlm.parameters(), tc["grad_clip"])))
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
        self.iteration += 1
        out = {k: float(np.mean(v)) if v else 0.0 for k, v in log.items()}
        out.update(first_minibatch={k: log[k][0] for k in ("l_kl", "ratio_dev", "l_choice", "l_belief", "l_sft")},
                   ratio_dev_max=max(log["ratio_dev"]), kl_token_max=max(log["kl_max"]), lr=lr, records=len(recs),
                   optimizer_steps=len(log["grad_norm"]), seconds=round(time.time() - t0, 1),
                   relabelled=sum(r["rel_changed"] for r in recs), labelled=sum(bool(r["label_pos"]) for r in recs))
        return out


def summarize_records(recs, role):
    """Rollout statistics of one iteration."""
    games = {}
    for r in recs:
        games.setdefault(r["game"], r)
    z = [r["z"] for r in games.values()]
    groups = {}
    for r in games.values():
        groups.setdefault(r["group"], []).append(r["z"])
    ok = [r for r in recs if not r["malformed"]]
    acc = {}
    for f in H.BELIEF_FIELDS[role]:
        lab = [r for r in ok if r["labels"].get(f) is not None]
        acc[f] = {"accuracy": float(np.mean([str(r["fields"][f]) == str(r["labels"][f]) for r in lab])) if lab else None, "labelled": len(lab)}
    return {"games": len(games), "win_rate": float(np.mean([x > 0 for x in z])), "records": len(recs),
            "malformed_rate": 1 - len(ok) / max(1, len(recs)), "agreement_rate": float(np.mean([r["c"] for r in ok])) if ok else None,
            "belief_accuracy": acc, "mixed_groups": float(np.mean([0 < sum(x > 0 for x in g) < len(g) for g in groups.values()])),
            "mean_adv_abs": float(np.mean([abs(r["adv"]) for r in recs]))}
