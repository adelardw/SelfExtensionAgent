"""Audit immutable artifacts and equal-budget comparisons without using a model."""

from collections import Counter
from pathlib import Path

from experiments.uncertainty import replay, review, transfer
from experiments.uncertainty.run import BASE, ROOT, run


def test_equal_caps_and_active_arms():
    for root in (ROOT, transfer.ROOT):
        manifest = run.read(root / "manifest.json")
        jobs = manifest["jobs"]
        assert len({tuple(j) for j in jobs}) == len(jobs) == len(manifest["tasks"]) * 12
        assert set(manifest["settings"]) == set(run.MODELS)
        for settings in manifest["settings"].values():
            assert settings["recursive"] == {
                **settings["previous"],
                "swarm_information": True,
            }
            assert settings["previous"]["swarm_stress"] is True
            for field in (
                "model",
                "max_total_tokens",
                "max_wall_seconds",
                "max_cost_usd",
                "max_output_tokens",
            ):
                assert len({s[field] for s in settings.values()}) == 1
            assert (
                len(
                    {
                        s["orchestration"]["allocation"]["max_model_calls"]
                        for s in settings.values()
                    }
                )
                == 1
            )
    assert not set(run.read(ROOT / "manifest.json")["tasks"]) & set(transfer.CASES)
    assert Counter(c.domain for c in transfer.CASES.values()) == {"swe": 2, "ml": 2}


def test_archived_information_block():
    totals = review.check()
    assert set(totals) == set(run.ARMS)
    data = run.read(BASE / "decisions.json")
    assert data["source"] == run.core.fingerprint(review.frozen())
    assert data["script"] == run.core.fingerprint(Path(replay.__file__).read_text())
    replayed = run.read(BASE / "replay.json")
    assert replayed["decisions"] == run.core.fingerprint(data)
    expected = {
        run.core.fingerprint(r) for group, _, r in review.inputs() if group == "archive"
    }
    assert {r["hash"] for r in data["numeric"]} == expected
    assert {r["hash"] for r in replayed["results"]} == expected
    for group in data["designs"]:
        for pair in group["comparisons"]:
            assert pair["coverage"]["separated"] >= pair["shortest"]["separated"]
            if pair["coverage"]["separated"] == pair["shortest"]["separated"]:
                assert pair["coverage"]["bytes"] <= pair["shortest"]["bytes"]


def test_closed_form_contrasts():
    for x in (1.0e-86, 1.0e-10, 0.01, 5.0, 1.0e160, 1.0e260):
        import math
        from decimal import Decimal, localcontext

        with localcontext() as ctx:
            ctx.prec = 220
            exact = float((1 + Decimal(x) ** 2).sqrt() - 1)
        assert math.isclose(
            x * (x / (math.hypot(x, 1.0) + 1.0)), exact, rel_tol=1.0e-12, abs_tol=0.0
        )
