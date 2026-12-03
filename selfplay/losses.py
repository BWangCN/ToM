"""The trainer's credit and loss terms (brief section 8, with the section-15 amendments), as pure functions.

Split-credit arm
    u = c for a step of a won game, -1 for a step of a lost game, -1 for a malformed step whatever the outcome
    b = mean outcome z of the other games of the group (0 when the group has one game);  A = u - b
    L_choice  clipped policy-gradient term on the choice tokens: the Decision tokens and the first
              `pg_action_tokens` action tokens (4 = the two executed commands; the other twelve get the KL term
              only). For a malformed step: every generated token.
    L_belief  cross-entropy of the hindsight labels on the relabelled sequence.
Shared-credit arm
    r = z + w_acc * (belief accuracy of the game) + w_agr * (agreement rate of the game);  A = r - mean of the others
    every generated token of the game carries A in the clipped term; no belief cross-entropy.
Both arms
    L_KL      KL(pi_theta || pi_ref) at every generated token, under the sampling distribution.
"""
from __future__ import annotations

import torch


def credit_split(z, c, malformed):
    """One group. z[i] = outcome of game i (+1 / -1 / 0); c[i][t] = agreement of step t (0 / 1);
    malformed[i][t] = bool. -> (u[i][t], b[i], A[i][t])."""
    G = len(z)
    b = [0.0 if G == 1 else (sum(z) - z[i]) / (G - 1) for i in range(G)]
    u = [[-1.0 if m else (float(ct) if z[i] > 0 else -1.0 if z[i] < 0 else 0.0) for ct, m in zip(c[i], malformed[i])]
         for i in range(G)]
    return u, b, [[x - b[i] for x in u[i]] for i in range(G)]


def credit_shared(z, acc, agr, w_acc, w_agr):
    """One group. acc[i], agr[i] = the game's belief accuracy and agreement rate. -> (r[i], A[i])."""
    G = len(z)
    r = [z[i] + w_acc * acc[i] + w_agr * agr[i] for i in range(G)]
    return r, [0.0 if G == 1 else r[i] - (sum(r) - r[i]) / (G - 1) for i in range(G)]


def choice_mask(spans, n_tokens, malformed, decision_fields, pg_action_tokens, every_token=False):
    """Which generated tokens of a step carry the policy-gradient term. spans = records.token_spans output."""
    m = [False] * n_tokens
    if malformed or every_token or spans is None:
        return [True] * n_tokens
    for f in decision_fields:
        if f in spans:
            for k in range(*spans[f]):
                m[k] = True
    a0 = spans["action"][0]
    for k in range(a0, min(a0 + pg_action_tokens, spans["action"][1])):
        m[k] = True
    return m


def choice_loss(logp_new, logp_old, adv, mask, clip_eps):
    """Clipped surrogate over the tokens where mask is True. All arguments are [N]."""
    if not bool(mask.any()):
        return logp_new.sum() * 0.0
    ratio = torch.exp(logp_new[mask] - logp_old[mask])
    a = adv[mask]
    return -torch.minimum(ratio * a, ratio.clamp(1 - clip_eps, 1 + clip_eps) * a).mean()


def belief_loss(logp_labels):
    """Mean negative log-likelihood of the label tokens ([M] log-probabilities at temperature 1)."""
    if logp_labels.numel() == 0:
        return logp_labels.sum() * 0.0
    return -logp_labels.mean()


def kl_loss(log_dist, ref_log_dist):
    """Mean KL(pi_theta || pi_ref) over tokens; [N, V] log-distributions (masked entries are -inf in both)."""
    p = log_dist.exp()
    diff = torch.where(p > 0, log_dist - ref_log_dist, torch.zeros_like(log_dist))
    return (p * diff).sum(-1).mean()
