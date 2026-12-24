"""Small offline replay tests for the blocked model-adaptation stream."""

import asyncio
from collections import Counter

import pytest

from experiments.continual import stream as s


def test_stream_fixed_coverage():
    seq = s.tasks()
    assert (
        len(seq)
        == len({k for k, _ in seq})
        == len({v["prompt"] for _, v in seq})
        == 1000
    )
    assert Counter(k.split("-")[0] for k, _ in seq) == {
        "gsm": 700,
        "human": 34,
        "mbpp": 266,
    }
    assert all(
        sum(x["numeric"] for _, x in seq[start : start + 10]) == 7
        for start in range(0, 1000, 10)
    )
    assert not (set(dict(seq)) & set(s.data.tasks()))


def test_technical_does_not_grade_truth():
    task = {"entry": "solve", "tests": "assert solve()==1"}
    assert s.technical(task, "def solve(): return -77") == "valid"
    assert s.technical(task, "def wrong(): return 1") == "invalid"
    assert s.technical(task, "def solve(): return open('x')") == "invalid"


def test_replay_exposure_and_frozen_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    seq = [(str(i), {"entry": "solve", "prompt": "write solve"}) for i in range(20)]
    calls = []

    async def predict(self, messages, schema, effort):
        calls.append(schema)
        self.calls = 1
        self.cost = 0.00009
        if schema is s.Draft:
            return schema(content="def nope(): return 1")
        return schema(lines=["def solve(): return 1"])

    monkeypatch.setattr(s.OpenRouterModel, "__call__", predict)
    monkeypatch.setattr(
        "src.llm.llm.openrouter_base_url", lambda: "https://openrouter.ai/api/v1"
    )

    def run(seq, live=True):
        return asyncio.run(s.run_lane(s.Lane(0, s.OpenRouterModel(s.CFG)), seq, live))

    first = run(seq[:10])
    assert len(calls) == 10
    assert all(a == b for a, b in first)
    all_pairs = run(seq)
    assert len(calls) == 30
    assert all(a["form"] == "body" and b["form"] == "lines" for a, b in all_pairs[10:])
    assert first == all_pairs[:10]
    assert run(seq, False) == all_pairs
    assert len(calls) == 30
    scores = {
        s.fingerprint(x): x["status"] == "valid" for pair in all_pairs for x in pair
    }
    out = s.summary(all_pairs, scores)
    assert out["warm_wins"] == out["changed"] == 10
    assert out["cold"]["cost"] == out["warm"]["cost"] == 0.0018
    path = tmp_path / "0-0001-body.json"
    path.write_text(path.read_text().replace("nope", "solve"))
    with pytest.raises(ValueError, match="block replay"):
        run(seq, False)


def test_no_retry_after_interrupted_call(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "ROOT", tmp_path)
    monkeypatch.setattr(
        "src.llm.llm.openrouter_base_url", lambda: "https://openrouter.ai/api/v1"
    )
    (tmp_path / "0-0000-body.started").touch()
    lane = s.Lane(0, s.OpenRouterModel(s.CFG))
    row = asyncio.run(
        lane.request(0, ("a", {"entry": "f", "prompt": "write f"}), "body")
    )
    assert row["error"] == "Interrupted"
    assert row["cost"] == s.CFG["max_cost_usd"]
    assert row["calls"] == 0


def test_transport_holdout_disjoint_and_no_counterfactual_leakage():
    from experiments.continual.holdout import N, select, tasks

    held = tasks()
    assert len(held) == len(dict(held)) == N
    assert not set(dict(held)).intersection(dict(s.tasks()))
    bad, good = {"status": "invalid"}, {"status": "valid"}
    decisions, _ = select("demo", [(bad, good), (bad, good), (good, bad)])
    other, _ = select("demo", [(bad, bad), (bad, bad), (bad, good)])
    assert (
        [x[0] for x in decisions]
        == [x[0] for x in other]
        == ["default-api", "default-api", "text-api"]
    )
