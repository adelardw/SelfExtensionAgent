import itertools
import json

import pytest

from experiments.swarm_paper import replicate
from experiments.swarm_paper.ablation import replay
from experiments.swarm_paper.sensitivity import certified_shift, costs, profile


def row(arm, sha="shared", rep=0, new=1):
    return {
        "case": "x",
        "arm": arm,
        "status": "done",
        "public": 1,
        "passed": 1,
        "rep": rep,
        "sha": sha,
        "new": new,
    }


def test_same_sha_cancels_but_same_pass_count_does_not():
    rows = [row(a, rep=i) for i in range(2) for a in "ab"]
    assert profile(costs(rows, "a", "b"))["lower"] == [0, 0]
    rows[0]["sha"] = rows[2]["sha"] = "private"
    result = profile(costs(rows, "a", "b"))
    assert result["lower"] == [0, -2]
    assert result["upper"] == [0, 2]
    assert result["erase"] == 0 and result["reverse"] == 1
    rows[2]["passed"] = 0
    with pytest.raises(ValueError, match="Inconsistent"):
        costs(rows, "a", "b")


def test_audit_checks_assumptions():
    rows = [row("a"), row("b")]
    for invalid in [[], rows[:1], rows + rows, [row("a") | {"public": 0}, row("b")]]:
        with pytest.raises(ValueError):
            costs(invalid, "a", "b")
    with pytest.raises(ValueError, match="Non-monotone"):
        certified_shift([r | {"passed": 0} for r in rows], "a", "b", "passed", "new")
    with pytest.raises(ValueError, match="Inconsistent"):
        certified_shift([row("a", new=0), row("b")], "a", "b", "passed", "new")


def test_all_endpoints_against_brute_force():
    for vals in itertools.product(range(-2, 3), repeat=4):
        weights = {"x": dict(enumerate(vals[:2])), "y": dict(enumerate(vals[2:]))}
        stats = profile(weights)
        margins = [[], [], []]
        for mask in itertools.product((0, 1), repeat=4):
            k = int(any(mask[:2])) + int(any(mask[2:]))
            for limit in range(k, 3):
                margins[limit].append(sum(v for v, drop in zip(vals, mask) if not drop))
        assert stats["lower"] == list(map(min, margins))
        assert stats["upper"] == list(map(max, margins))


def test_paired_ties_and_holm_family():
    rows = [
        {"case": i, "arm": a, "passed": a == "evolved" or a == "flat"}
        for i in range(6)
        for a in replicate.ARMS
    ]
    paired = replicate.pairwise(rows, "passed")
    assert paired["solo"]["p"] == 1 / 64
    assert paired["solo"]["holm"] == paired["adaptive"]["holm"] == 3 / 64
    assert paired["flat"]["p"] == 1 and paired["flat"]["ties"] == 6


def test_reproduction_and_corrupt_archive():
    rows = replicate.load()
    result = replicate.reconstruct(rows)
    assert result == json.loads((replicate.ROOT / "results.json").read_bytes())
    audit = result["pilot"]["stress_bounds"]["flat"]
    assert audit["before"]["lower"][1] == audit["after"] == -1
    assert audit["before"]["reverse"] == 1
    for invalid in [
        rows[:-1],
        [rows[1], *rows[1:]],
        [rows[0] | {"tokens": 64001}, *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            replicate.reconstruct(invalid)
    replay()


def test_incidence_and_attribution():
    from experiments.swarm_paper.frontier import frontier
    from experiments.swarm_paper.provenance import replacement
    from experiments.swarm_paper.verify_packet import audit, lean_rows

    audit()
    data = json.loads((replicate.ROOT / "probes.json").read_bytes())
    rows = replicate.load()
    assert lean_rows(rows, data) == 15
    results = frontier(rows, data)
    assert results["flat"]["counts"] == {"1": 8192, "0": 16384, "-1": 8192}
    assert results["flat"]["lower"][:3] == [1, 0, -1]
    assert results["adaptive"]["upper"][-1] == 0
    data["results"]["1-requests-evolved"]["sha"] = "invalid"
    with pytest.raises(ValueError, match="Probe mismatch"):
        frontier(rows, data)
    with pytest.raises(ValueError, match="matching public"):
        replacement(
            {
                "sha": "unseen",
                "trace": [
                    {"kind": "selection", "replaced": True, "selected": "unseen"}
                ],
            }
        )
