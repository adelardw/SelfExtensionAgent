"""Recompute both experimental panels without an API key."""

from unittest.mock import patch

from experiments.collective_runtime import audit, fresh, run


def test_source_versions_and_all_records():
    for later in (False, True):
        table = audit.audit(later)
        assert tuple(table) == run.ARMS
        assert all(record["within"] == 27 for record in table.values())


def test_same_envelope_and_frozen_models():
    assert not run.CASES.keys() & fresh.fresh_tasks.CASES.keys()
    for model in run.MODELS:
        configs = [run.settings(arm, model) for arm in run.ARMS]
        assert all(
            c["model"] == model and c["backend"] == "openrouter" for c in configs
        )
        for key in (
            "max_cost_usd",
            "max_total_tokens",
            "max_output_tokens",
            "max_wall_seconds",
            "max_turns",
            "temperature",
            "provider_retries",
            "action_protocol",
        ):
            assert len({c[key] for c in configs}) == 1
        assert {
            c["orchestration"]["allocation"]["max_model_calls"] for c in configs
        } == {12}
        assert all(c["orchestration"]["same_model"] for c in configs)
        assert all(not c["learn"] and c["swarm_memory"] == "session" for c in configs)
        assert all(not c["orchestration"]["critic"]["enabled"] for c in configs)
        assert all(not c["allow_web"] for c in configs)
        assert "adaptive_checks" not in configs[2] and configs[3]["adaptive_checks"]


def test_sign_test_clustered_by_task():
    with patch.object(run, "CASES", fresh.fresh_tasks.CASES):
        rows = [
            dict(
                case=c,
                model=m,
                arm=a,
                ok=(a == "recursive" and c == next(iter(run.CASES))),
            )
            for c, m, a in run.jobs()
        ]
        comparison = run.compare(rows)["solo"]
        assert comparison["wins"] == 3 and comparison["task_sign_p"] == 1
        assert not comparison["met"]
