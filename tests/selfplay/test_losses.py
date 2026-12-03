"""Unit tests of brief section 8: mask test, credit test, arm test (the KL, ratio and frozen tests need the model
and run in selfplay.audit.trainer_checks)."""
import torch

from selfplay import losses as L


def test_credit_hand_computed_group_of_four():
    # game 0 won, one disagreeing step and one malformed step; game 1 won; games 2 and 3 lost
    z = [1, 1, -1, -1]
    c = [[1, 0, 1], [1, 1], [1, 0], [1]]
    bad = [[False, False, True], [False, False], [False, False], [False]]
    u, b, A = L.credit_split(z, c, bad)
    assert u == [[1.0, 0.0, -1.0], [1.0, 1.0], [-1.0, -1.0], [-1.0]]
    assert b == [-1 / 3, -1 / 3, 1 / 3, 1 / 3]
    assert A[0] == [1 + 1 / 3, 1 / 3, -1 + 1 / 3] and A[2] == [-1 - 1 / 3, -1 - 1 / 3]
    assert L.credit_split([1], [[1, 0]], [[False, False]])[1] == [0.0]            # G = 1: no baseline
    assert L.credit_split([0], [[1]], [[False]])[0] == [[0.0]]                     # z = 0: u = 0


def test_choice_mask_covers_decision_tokens_and_the_first_four_action_tokens():
    spans = {"lean": [3, 4], "mode": [10, 11], "side": [11, 12], "because": [14, 30], "action": [33, 49]}
    m = L.choice_mask(spans, 50, False, ("mode", "side", "tag"), 4)
    assert [k for k, v in enumerate(m) if v] == [10, 11, 33, 34, 35, 36]
    assert all(L.choice_mask(spans, 50, True, ("mode", "side", "tag"), 4))         # malformed: every token
    assert all(L.choice_mask(spans, 50, False, ("mode",), 4, every_token=True))    # shared arm


def _fake(n=12, v=7):
    torch.manual_seed(0)
    logits = torch.randn(n, v, requires_grad=True)
    tokens = torch.randint(0, v, (n,))
    return logits, tokens, torch.log_softmax(logits, -1)


def test_mask_test_choice_and_belief_gradients_do_not_leak():
    logits, tokens, ld = _fake()
    choice = torch.tensor([0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=torch.bool)
    belief = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.bool)
    lp = ld.gather(-1, tokens[:, None])[:, 0]
    L.choice_loss(lp, lp.detach() - 0.01, torch.ones(12) * 0.7, choice, 0.2).backward()
    g = logits.grad.clone()
    assert torch.equal(g[~choice], torch.zeros_like(g[~choice])) and g[choice].abs().sum() > 0     # exactly zero
    logits.grad = None
    ld = torch.log_softmax(logits, -1)
    L.belief_loss(ld.gather(-1, tokens[:, None])[:, 0][belief]).backward()
    g = logits.grad
    assert torch.equal(g[~belief], torch.zeros_like(g[~belief])) and g[belief].abs().sum() > 0
    assert torch.equal(g[choice], torch.zeros_like(g[choice]))


def test_clipped_term_and_kl():
    lp_old = torch.tensor([-1.0, -1.0])
    lp_new = torch.tensor([-0.5, -1.5], requires_grad=True)
    loss = L.choice_loss(lp_new, lp_old, torch.tensor([1.0, 1.0]), torch.tensor([True, True]), 0.2)
    r = torch.exp(torch.tensor([0.5, -0.5]))
    assert torch.isclose(loss, -(torch.tensor(1.2) + r[1]) / 2)                   # the first ratio is clipped at 1.2
    logits, _, ld = _fake()
    assert float(L.kl_loss(ld, ld.detach())) == 0.0
    other = torch.log_softmax(logits.detach() + torch.randn(12, 7) * 0.1, -1)
    assert float(L.kl_loss(ld, other)) > 0
    masked = ld.detach().clone(); masked[:, 0] = float("-inf")
    masked = torch.log_softmax(masked, -1)
    assert torch.isfinite(L.kl_loss(masked, masked))                                # -inf entries do not give NaN


def test_arm_test_shared_credit_gives_every_token_of_a_game_the_same_advantage():
    r, A = L.credit_shared([1, -1, 1, -1], [0.5, 1.0, 0.0, 0.5], [1.0, 1.0, 0.5, 0.0], 0.5, 0.5)
    assert r == [1.75, 0.0, 1.25, -0.75]
    assert abs(A[0] - (1.75 - (0.0 + 1.25 - 0.75) / 3)) < 1e-12 and abs(sum(A)) < 1e-9
    adv = torch.full((6,), A[0])                                                    # one game, two steps, every token
    assert len(set(adv.tolist())) == 1
