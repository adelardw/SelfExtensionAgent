"""Audit identities and separation without executing any saved answer."""

import json
from collections import Counter

import pytest

from experiments.repair_routing import audit, run


def test_equal_cap_design_and_public_only_history():
    spec = audit.read(run.ROOT / "manifest.json")
    jobs = [job for i in range(9) for job in run.jobs(i)]
    assert len(set(jobs)) == len(jobs) == 108
    assert [list(x) for x in jobs] == [job for block in spec["order"] for job in block]
    assert Counter(j[2] for j in jobs) == {a: 27 for a in run.ARMS}
    assert sorted(Counter(job[2] for job in jobs[::4]).values()) == [6, 7, 7, 7]
    for model in run.MODELS:
        config = spec["config"][model]
        priors = config["recursive"].pop("swarm_priors")
        assert priors == run.history(model)
        assert config["recursive"] == config["cold"]
        assert {**config["legacy"], "swarm_routing": "frozen"} == config["cold"]
        assert config["solo"]["orchestration"]["max_nodes"] == 1


def test_study_audit():
    assert audit.audit() == audit.read(run.ROOT / "audit.json")


@pytest.mark.parametrize(
    "tamper", ["digest", "budget", "duplicate", "omission", "paired", "treatment"]
)
def test_audit_rejects_tampering(monkeypatch, tamper):
    read = audit.read

    def changed(path):
        data = read(path)
        if path.name == "scores.json":
            rows = data["rows"]
            if tamper == "digest":
                rows[1]["hash"] = "changed"
            if tamper == "duplicate":
                rows[0] = rows[1]
            if tamper == "omission":
                rows.pop()
            if tamper == "paired":
                data["paired"]["solo"]["wins"] += 1
        if path.name == "manifest.json":
            config = data["config"][run.MODELS[0]]
            if tamper == "budget":
                config["cold"]["max_total_tokens"] += 1
            if tamper == "treatment":
                config["cold"]["swarm_priors"] = config["recursive"]["swarm_priors"]
        return data

    monkeypatch.setattr(audit, "read", changed)
    with pytest.raises(ValueError):
        audit.audit()


def test_replay_integrity_and_exact_failed_draft():
    from experiments.repair_routing import replay

    path = replay.ROOT
    spec = audit.read(path / "manifest.json")
    blocks = replay.blocks()
    assert len(blocks) == 19
    from unittest.mock import patch

    from experiments.verification.archive import before

    core = run.pilot.core
    assert core.inspect()["status"] == "verified"
    original = before(core.source_hashes())
    with patch.object(core, "source_hashes", lambda: original):
        assert spec == json.loads(json.dumps(replay.protocol(blocks)))
    expected = {
        (c, m, a): replay.digest(initial)
        for c, m, initial in blocks
        for a in replay.ARMS
    }
    scores = audit.read(path / "scores.json")
    for row in scores["rows"]:
        c, m, a = row["case"], row["model"], row["arm"]
        digest = expected.pop((c, m, a))
        name = f"{c}-{run.MODELS.index(m)}-{a}"
        raw = audit.read(path / "runs" / f"{name}.json")
        assert raw["usage"]["model"] == m and row["hash"] == run.pilot.core.fingerprint(
            raw
        )
        assert row["first"] and row["within"]
        preview = next(
            e for e in raw["events"] if e["kind"] == "preview" and e["actor"] == "main"
        )
        assert preview["digest"] == digest and not preview["ok"]
    assert not expected
