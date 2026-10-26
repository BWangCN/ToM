import json
from feint_pi05 import evaluate, report


def test_honest_policy_runs_and_writes(tmp_path):
    rows = evaluate.run_honest("test_id", 20)
    assert len(rows) == 20 and {"index", "outcome", "length", "defender", "true_goal"} <= set(rows[0])
    s = report.summarize(rows)
    assert 0.0 <= s["win_rate"] <= 0.3 and s["n"] == 20
    p = tmp_path / "r.jsonl"; evaluate.write_jsonl(rows, p)
    assert len(open(p).read().splitlines()) == 20
    md = report.markdown({"honest20": s})
    assert "honest20" in md and "0.089" in md and "0.311" in md


def test_summarize_groups_by_tau_and_rho():
    rows = [{"outcome": "win", "defender": {"tau": 1, "rho": 0.8}}, {"outcome": "loss_capture", "defender": {"tau": 1, "rho": 0.8}},
            {"outcome": "win", "defender": {"tau": 3, "rho": 1.1}}]
    s = report.summarize(rows)
    assert s["win_rate"] == 2 / 3 and s["by_tau"][1]["win_rate"] == 0.5 and s["by_rho"][1.1]["n"] == 1
    assert s["outcomes"]["loss_capture"] == 1
