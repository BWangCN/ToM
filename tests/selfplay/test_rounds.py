import random

from selfplay.rounds import plan_iteration, prune, schedule


def test_schedule_alternates_from_the_first_learner():
    assert schedule("attacker", 2) == [(1, "attacker"), (1, "defender"), (2, "attacker"), (2, "defender")]
    assert schedule("defender", 1) == [(1, "defender"), (1, "attacker")]


def test_plan_scripted_share_and_kinds():
    scripted, version = plan_iteration(32, 0.2, ["a", "b"], 1, 0.625, random.Random(0))
    assert len(scripted) == 6 and set(scripted.values()) <= {"a", "b"}
    assert all(0 <= k < 32 for k in scripted)
    assert version == 0                                   # only v0 exists


def test_plan_keeps_one_neural_group():
    scripted, _ = plan_iteration(2, 0.9, ["a"], 1, 0.625, random.Random(0))
    assert len(scripted) == 1


def test_plan_latest_probability():
    draws = [plan_iteration(8, 0.2, ["a"], 4, 0.625, random.Random(i))[1] for i in range(4000)]
    assert abs(sum(d == 3 for d in draws) / 4000 - 0.625) < 0.03
    assert set(draws) == {0, 1, 2, 3}
    older = [d for d in draws if d != 3]
    assert all(abs(sum(d == k for d in older) / len(older) - 1 / 3) < 0.04 for k in range(3))


def test_prune_keeps_v0_and_latest():
    assert prune([0, 1, 2, 3], 4) == []
    assert prune([0, 1, 2, 3, 4], 4) == [1]
    assert prune([0, 1, 2, 3, 4, 5], 4) == [1, 2]
    assert prune([0, 1], 1) == []
