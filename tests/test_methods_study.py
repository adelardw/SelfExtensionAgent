"""Recompute the reported numbers using only local records."""

from unittest.mock import patch
from experiments.methods.archive import mesh_version
from experiments.methods import ablation, audit, field, transfer


def test_reconstruct_both_versions():
    audit.verify_manifest(field.read(transfer.ROOT / "manifest.json"))
    with patch.object(
        field.core,
        "source_hashes",
        return_value=mesh_version(field.core.source_hashes()),
    ):
        assert field.core.fingerprint(ablation.manifest()) == field.core.fingerprint(
            field.read(ablation.ROOT / "manifest.json")
        )
        assert field.read(field.BASE / "scale.json")[
            "sources"
        ] == field.core.fingerprint(field.core.source_hashes())


def test_complete_panels_and_no_post_hoc_success():
    for path, totals in [(field.ROOT, [4, 3, 11]), (transfer.ROOT, [9, 13, 16])]:
        scores = audit.summary(path)
        assert [scores["totals"][a]["ok"] for a in field.ARMS] == totals
        assert all(not c["met"] for c in scores["comparisons"].values())
        local = [r for r in scores["rows"] if r["calls"] == 0]
        assert len(local) == 6 and all(
            r["domain"] == "lean" and r["ok"] and not r["workers"] for r in local
        )


def test_same_model_same_caps_and_single_ablated_factor():
    spec = field.read(transfer.ROOT / "manifest.json")
    for model in field.MODELS:
        cfg = spec["settings"][model]
        for key in [
            "max_wall_seconds",
            "max_cost_usd",
            "max_output_tokens",
            "max_total_tokens",
            "max_turns",
            "model",
        ]:
            assert len({cfg[arm][key] for arm in field.ARMS}) == 1
        assert {
            cfg[a]["orchestration"]["allocation"]["max_model_calls"] for a in field.ARMS
        } == {12}
    rows = field.read(ablation.ROOT / "scores.json")["rows"]
    assert sum(r["ok"] for r in rows) == 18 and len(rows) == 27
    assert [(r["task"], r["model"], r["arm"]) for r in rows] == ablation.jobs()
    for r in rows:
        path = (
            ablation.ROOT
            / f"{r['task']}-{field.MODELS.index(r['model'])}-recursive.json"
        )
        assert path.with_suffix(".started").is_file()
        raw = field.read(path)
        assert field.core.fingerprint(raw) == r["hash"]
        assert field.pilot.analysis.within(raw)
        assert r["ok"] == bool(raw["status"] == "done" and raw["public"] and r["grade"])
    assert ablation.compare() == field.read(ablation.ROOT / "paired.json")
