from collections import Counter

from experiments.independent_references import report
from experiments.independent_references import run as study
from experiments.project_information import transfer
from src.coding.coordination import files
from src.harness.project_probes import compile_project


def test_policy_is_only_recursive_contrast():
    with study.study():
        run = study.run
        assert len(set(run.jobs())) == len(run.CASES) * len(run.ARMS) * len(run.MODELS)
        assert not run.CASES.keys() & transfer.CASES.keys()
        for model in run.MODELS:
            configs = {a: run.settings(a, model) for a in run.ARMS}
            assert configs["recursive"] == {
                **configs["previous"],
                "swarm_references": True,
            }
            for key in (
                "max_total_tokens",
                "max_cost_usd",
                "max_wall_seconds",
                "max_output_tokens",
                "max_turns",
            ):
                assert len({c[key] for c in configs.values()}) == 1
            assert (
                len(
                    {
                        c["orchestration"]["allocation"]["max_model_calls"]
                        for c in configs.values()
                    }
                )
                == 1
            )
        modes = Counter()
        for c in run.CASES.values():
            assert c.independent not in c.goal()
            assert {p for p in files(c.goal()) if p.endswith(".py")} == set(c.targets)
            refs = compile_project(c.goal(), c.targets, ["public"]).references
            modes[bool(refs.pending), bool(refs.panel)] += 1
        assert modes == {(True, False): 2, (False, True): 4}


def test_archived_receipts_and_no_treatment_leak():
    rows = report.audit()
    counts = report.describe(rows)
    assert all(not counts[a]["reference_events"] for a in study.run.ARMS[:-1])
    assert counts["recursive"]["live_runs"] > 0
    assert counts["recursive"]["reference_events"]["reference-built"] > 0
    assert sum(s["n"] for s in counts.values()) == len(rows) == 72


def test_replay_is_paired_to_public_archive():
    replay = study.run.run.read(study.ROOT / "replay.json")
    assert replay["source"] == study.run.core.fingerprint(report.initial_sources())
    public = {r["hash"]: r for r in report.report.audit(transfer.ROOT) if r["public"]}
    assert replay["rows"]
    for row in replay["rows"]:
        orig = public[row["hash"]]
        assert (orig["case"], orig["hidden"]) == (row["case"], row["hidden"])


def test_joint_panel_saved_outcomes():
    replay = study.run.run.read(study.ROOT / "joint_replay.json")
    assert replay["source"] == study.run.core.fingerprint(report.delivery_sources())
    public = {r["hash"]: r for r in report.audit() if r["public"]}
    assert len({r["hash"] for r in replay["rows"]}) == len(replay["rows"])
    for row in replay["rows"]:
        orig = public[row["hash"]]
        assert (orig["case"], orig["hidden"]) == (row["case"], row["hidden"])


def test_paired_transfer():
    from experiments.independent_references import transfer as paired

    assert not paired.CASES.keys() & study.CASES.keys()
    with paired.study():
        for m in study.run.MODELS:
            assert study.run.settings("recursive", m) == {
                **study.run.settings("previous", m),
                "swarm_references": True,
            }
        for c in paired.CASES.values():
            assert c.independent not in c.goal()
            assert {p for p in files(c.goal()) if p.endswith(".py")} == set(c.targets)
    rows = report.audit_transfer()
    counts = report.describe(rows)
    assert counts["previous"]["n"] == counts["recursive"]["n"] == 24
    assert not counts["previous"]["reference_events"]


def test_shared_fault_controls_and_frozen_source():
    from pathlib import Path

    from experiments.independent_references import mutations

    data = study.run.run.read(study.ROOT / "mutations.json")
    assert data["script"] == study.run.core.fingerprint(
        Path(mutations.__file__).read_text()
    )
    assert data["policy"] == study.run.core.fingerprint(report.delivery_sources())
    groups = {(r["case"], r["hash"]) for r in data["rows"]}
    assert len(groups) == 3
    assert len(data["rows"]) == len(groups) * len(mutations.FAULTS)
    assert {(r["case"], r["hash"], r["fault"]) for r in data["rows"]} == {
        (key, digest, fault) for key, digest in groups for fault in mutations.FAULTS
    }
    for r in data["rows"]:
        assert r["public"] and r["relation"] and not r["unknown"]
        if r["fault"] == "control":
            assert r["hidden"] and not r["failed"]
        else:
            assert not r["hidden"]
            assert r["shared"] == r["failed"]
