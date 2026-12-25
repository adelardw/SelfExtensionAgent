"""Offline-only audit. Reconstruct old runtime fingerprints from reviewed deltas.
No reruns of models, no changing trial outputs, no accepting missing assignments.
"""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import fresh, run


def repair_default_version(hashes):
    return undo(undo(undo(undo(undo(undo(hashes, "case_witness"), "hypothesis_game"), "branch_composition"), "branch_resume"), "branch_trial"), "repair_cases")


def repair_holdout_version(hashes):
    return undo(repair_default_version(hashes), "repair_default")


def compact_version(hashes):
    return undo(repair_holdout_version(hashes), "repair_holdout")


def lean_version(hashes):
    return undo(compact_version(hashes), "repair_compact")


def followup_version(hashes):
    return undo(lean_version(hashes), "diverse_lean")


def diverse_version(hashes):
    return undo(followup_version(hashes), "diverse_followup")


def paired_version(hashes):
    return undo(diverse_version(hashes), "diverse_swarm")


def joint_version(hashes):
    """Recover the previous inventory only from an exact, reviewed successor."""
    return undo(paired_version(hashes), "paired_exchange")


def evolution_version(hashes):
    return undo(joint_version(hashes), "joint_swarm")


def undo(hashes, name):
    if name == "potential_workers":
        hashes = undo(hashes, "swarm_topology")
    if name == "worker_lifecycle":
        hashes = undo(hashes, "potential_workers")
    if name == "release_replay/limit":
        hashes = undo(hashes, "worker_lifecycle")
    if name == "release_replay/branch":
        hashes = undo(hashes, "release_replay/limit")
    if name == "release_replay":
        hashes = undo(hashes, "release_replay/branch")
    if name == "evidence_flow/guard":
        hashes = undo(hashes, "release_replay")
    if name == "evidence_flow":
        hashes = undo(hashes, "evidence_flow/guard")
    if name == "swarm_validation":
        hashes = undo(hashes, "evidence_flow")
    if name == "repair_impact":
        hashes = undo(hashes, "swarm_validation")
    if name == "acceptance_kernel":
        hashes = undo(hashes, "repair_impact")
    if name == "seven":
        hashes = undo(hashes, "acceptance_kernel")
    if name == "obligation_control":
        hashes = undo(hashes, "seven")
    if name == "context_value/local":
        hashes = undo(hashes, "obligation_control")
    if name == "context_value/diagnostic":
        hashes = undo(hashes, "context_value/local")
    if name == "context_value/types":
        hashes = undo(hashes, "context_value/diagnostic")
    if name == "context_value/abstain":
        hashes = undo(hashes, "context_value/types")
    if name == "context_value/caller":
        hashes = undo(hashes, "context_value/abstain")
    if name == "context_value":
        hashes = undo(hashes, "context_value/caller")
    if name == "uncertainty_graph/finish":
        hashes = undo(hashes, "context_value")
    if name == "uncertainty_graph":
        hashes = undo(hashes, "uncertainty_graph/finish")
    if name == "unified_runtime/contracts":
        hashes = undo(hashes, "uncertainty_graph")
    if name == "unified_runtime/modules":
        hashes = undo(hashes, "unified_runtime/contracts")
    if name == "unified_runtime":
        hashes = undo(hashes, "unified_runtime/modules")
    if name == "compact_policy/concise":
        hashes = undo(hashes, "unified_runtime")
    if name == "compact_policy":
        hashes = undo(hashes, "compact_policy/concise")
    if name == "rebuild/local":
        hashes = undo(hashes, "compact_policy")
    if name == "rebuild/wire":
        hashes = undo(hashes, "rebuild/local")
    if name == "rebuild/third":
        hashes = undo(hashes, "rebuild/wire")
    if name == "rebuild/second":
        hashes = undo(hashes, "rebuild/third")
    if name == "rebuild":
        hashes = undo(hashes, "rebuild/second")
    if name == "discovery/compat":
        hashes = undo(hashes, "rebuild")
    if name == "discovery":
        hashes = undo(hashes, "discovery/compat")
    if name == "chain/reserve":
        hashes = undo(hashes, "discovery")
    if name == "chain/retry":
        hashes = undo(hashes, "chain/reserve")
    if name == "chain":
        hashes = undo(hashes, "chain/retry")
    if name == "control/second":
        hashes = undo(hashes, "chain")
    if name == "control":
        hashes = undo(hashes, "control/second")
    if name == "voi/receipts":
        hashes = undo(hashes, "control")
    if name == "voi/integration":
        hashes = undo(hashes, "voi/receipts")
    if name == "voi/compact":
        hashes = undo(hashes, "voi/integration")
    if name == "voi":
        hashes = undo(hashes, "voi/compact")
    if name == "hierarchical/final":
        hashes = undo(hashes, "voi")
    if name == "hierarchical/wire":
        hashes = undo(hashes, "hierarchical/final")
    if name == "hierarchical/gate":
        hashes = undo(hashes, "hierarchical/wire")
    if name == "hierarchical":
        hashes = undo(hashes, "hierarchical/gate")
    if name == "collective_policy/recovery":
        hashes = undo(hashes, "hierarchical")
    if name == "collective_policy":
        hashes = undo(hashes, "collective_policy/recovery")
    if name == "continual/guard":
        hashes = undo(hashes, "collective_policy")
    if name == "continual/wire":
        hashes = undo(hashes, "continual/guard")
    if name == "continual":
        hashes = undo(hashes, "continual/wire")
    if name == "subject_repair":
        hashes = undo(hashes, "continual")
    if name == "case_witness":
        hashes = undo(hashes, "subject_repair")
    delta = run.read(run.BASE / ".." / name / "versions.json")
    result = hashes.copy()
    if run.core.fingerprint(result) != delta["after"]:
        return result
    for path, (old, new) in delta["paths"].items():
        run.demand(result.get(path) == new and old != new, name + " delta " + path)
        if old is None:
            result.pop(path)
        else:
            result[path] = old
    run.demand(run.core.fingerprint(result) == delta["before"], name + " drift")
    return result


def router_version(hashes):
    """Undo only the reviewed evolution runtime patch on its complete inventory."""
    delta = run.read(run.BASE / "../evolution_runtime/versions.json")
    result = evolution_version(hashes)
    if run.core.fingerprint(result) != delta["after"]:
        return result
    for path, (old, new) in delta["paths"].items():
        run.demand(result.get(path) == new and old != new, "evolution delta " + path)
        if old is None:
            result.pop(path)
        else:
            result[path] = old
    run.demand(run.core.fingerprint(result) == delta["before"], "evolution runtime drift")
    return result


def thread_version(hashes):
    """Undo only the reviewed semantic-router patch on its complete inventory."""
    delta = run.read(run.BASE / "../semantic_router/versions.json")
    result = router_version(hashes)
    if run.core.fingerprint(result) != delta["after"]:
        return result
    for path, (old, new) in delta["paths"].items():
        run.demand(result.get(path) == new and old != new, "router delta " + path)
        if old is None:
            result.pop(path)
        else:
            result[path] = old
    run.demand(run.core.fingerprint(result) == delta["before"], "router runtime drift")
    return result


def exchange_version(hashes):
    """Match both complete inventories before attributing a historical result."""
    delta = run.read(run.BASE / "../thread_chat/versions.json")
    result = thread_version(hashes)
    fingerprint = run.core.fingerprint(result)
    if fingerprint != delta["after"]:
        # The adaptive-verification protocol calls its own baseline audit
        # recursively with an already restored inventory. Do not apply a
        # newer frontend rename to those frozen manifests a second time.
        archive = Path(__file__).parents[1] / "adaptive_verification"
        historical = {run.read(archive / name)["sources"]
                      for name in ("manifest.json", "focused/manifest.json", "final/manifest.json")}
        run.demand(fingerprint in historical, "thread runtime drift")
        return result
    for path, (old, new) in delta["paths"].items():
        run.demand(result.get(path) == new, "thread delta " + path)
        if old is None:
            result.pop(path)
        else:
            result[path] = old
    run.demand(run.core.fingerprint(result) == delta["before"], "exchange runtime drift")
    return result


def checked_finish_version(hashes):
    return version(exchange_version(hashes), "../swarm_exchange/original")


def repair_ledger_version(hashes):
    result = version(checked_finish_version(hashes), "../checked_finish/original")
    result.pop("src/harness/range_guard.py", None)
    return result


def failure_feedback_version(hashes):
    result = version(repair_ledger_version(hashes), "../repair_ledger/original")
    result.pop("src/harness/repair_ledger.py", None)
    return result


def external_body_version(hashes):
    result = version(failure_feedback_version(hashes), "../failure_feedback/original")
    result.pop("src/harness/failure_feedback.py", None)
    return result


def external_paging_version(hashes):
    result = version(external_body_version(hashes), "../external_plus/before_body")
    result.pop("src/harness/body_edit.py", None)
    return result


def external_first_version(hashes):
    return version(external_paging_version(hashes), "../external_plus/first")


def joint_delivery_version(hashes):
    result = version(external_first_version(hashes), "../external_plus/original")
    result.pop("src/harness/refutation.py", None)
    return result


def joint_pilot_version(hashes):
    return version(joint_delivery_version(hashes), "../joint_policy/first")


def recovery_delivery_version(hashes):
    result = version(joint_pilot_version(hashes), "../joint_policy/original")
    result.pop("src/harness/joint.py", None)
    return result


def recovery_pilot_version(hashes):
    return version(recovery_delivery_version(hashes), "../recovery_cost/first")


def reference_delivery_version(hashes):
    result = version(recovery_pilot_version(hashes), "../recovery_cost/original")
    result.pop("src/harness/recovery_cost.py", None)
    return result


def project_delivery_version(hashes):
    result = version(
        reference_delivery_version(hashes), "../independent_references/original"
    )
    for name in ("reference_math", "reference_driver", "references"):
        result.pop(f"src/harness/{name}.py", None)
    return result


def project_preview_version(hashes):
    return version(
        project_delivery_version(hashes), "../project_information/preview_original"
    )


def information_version(hashes):
    result = version(project_preview_version(hashes), "../project_information/original")
    result.pop("src/harness/project_probe_driver.py", None)
    result.pop("src/harness/project_probes.py", None)
    return result


def version(hashes, folder):
    if folder in {"../uncertainty/original", "../uncertainty/cloud_original"}:
        hashes = information_version(hashes)
    result = hashes.copy()
    delta = run.BASE / folder
    for name, digest in run.read(delta / "changes.json").items():
        body = (delta / (Path(name).stem + ".snapshot")).read_bytes()
        run.demand(hashlib.sha256(body).hexdigest() == digest, "snapshot " + name)
        result[name] = digest
    return result


def stable_version(hashes):
    result = version(hashes, "../uncertainty/original")
    result.pop("src/harness/information.py", None)
    return result


def collapse_version(hashes):
    return version(stable_version(hashes), "../stress_policy/collapse_original")


def numeric_version(hashes):
    return version(collapse_version(hashes), "../stress_policy/numeric_original")


def holdout_version(hashes):
    return version(numeric_version(hashes), "../stress_policy/holdout_original")


def stress_version(hashes):
    """The first live stress run, before the retrospective verifier changes."""
    return version(holdout_version(hashes), "../stress_policy/frozen")


def prior(hashes):
    """Undo the later stress-policy delta solely for offline version checks."""
    result = version(stress_version(hashes), "../stress_policy/original")
    result.pop("src/harness/stress.py", None)
    return result


def panel(later, active):
    root, cases, manifest = (
        (fresh.ROOT, fresh.fresh_tasks.CASES, fresh.manifest)
        if later
        else (run.ROOT, run.CASES, run.manifest)
    )
    frozen = version(prior(active), "fresh_original")
    if not later:
        frozen = version(frozen, "pilot_original")
    with (
        patch.object(run, "CASES", cases),
        patch.object(run.core, "source_hashes", return_value=frozen),
    ):
        run.demand(
            run.core.fingerprint(manifest())
            == run.core.fingerprint(run.read(root / "manifest.json")),
            "manifest drift",
        )
    return root, cases


def audit(later=True):
    active = run.core.source_hashes()
    root, cases = panel(later, active)
    scores = run.read(root / "scores.json")
    rows = scores["rows"]
    profile = {}
    with (
        patch.object(run, "CASES", cases),
        patch.object(run.pilot.run, "RESULTS", root),
        patch.object(run.pilot.analysis, "settings", run.settings),
    ):
        jobs = list(run.jobs())
        run.demand(len(jobs) == len(set(jobs)) == len(rows), "count")
        run.demand(
            set(root.glob("*.started"))
            == {run.pilot.path_for(*j).with_suffix(".started") for j in jobs},
            "missing or extra admission",
        )
        run.demand(
            set(root.glob("*-*.json")) == {run.pilot.path_for(*j) for j in jobs},
            "missing or extra result",
        )
        for job, row in zip(jobs, rows, strict=True):
            raw = run.read(run.pilot.path_for(*job))
            u = raw["usage"]
            run.demand(
                job
                == (raw["case"], u["model"], raw["arm"])
                == (row["case"], row["model"], row["arm"]),
                "identity",
            )
            run.demand(row["hash"] == run.core.fingerprint(raw), "raw record changed")
            run.demand(
                row["within"] == run.pilot.analysis.within(raw)
                and row["domain"] == cases[job[0]].domain,
                "limits",
            )
            run.demand(
                row["public"] == raw["public"] and row["status"] == raw["status"],
                "outcome",
            )
            run.demand(
                row["ok"]
                == (
                    row["within"]
                    and row["public"]
                    and row["grade"]
                    and raw["status"] == "done"
                ),
                "success rule",
            )
            run.demand(
                all(u[k] == row[k] for k in ("tokens", "calls", "cost"))
                and row["seconds"] == raw["seconds"],
                "usage",
            )
            run.demand(row["workers"] == len(set(raw["actors"]) - {"main"}), "workers")
            run.demand(
                row["events"] == dict(Counter(e["kind"] for e in raw["events"])),
                "events",
            )
        run.demand(run.compare(rows) == scores["comparisons"], "comparison")
        for arm in run.ARMS:
            group = [r for r in rows if r["arm"] == arm]
            totals = {
                k: round(sum(r[k] for r in group), 8)
                for k in (
                    "ok",
                    "within",
                    "public",
                    "grade",
                    "calls",
                    "cost",
                    "tokens",
                    "workers",
                )
            }
            run.demand(totals == scores["totals"][arm], "totals")
            profile[arm] = dict(
                totals,
                **{
                    d: [sum(r["ok"] for r in group if r[d] == key) for key in keys]
                    for d, keys in [
                        ("model", run.MODELS),
                        ("domain", ("swe", "ml", "lean")),
                    ]
                },
            )
    run.demand(active == run.core.source_hashes(), "runtime changed during audit")
    return profile


async def regrade(later):
    root, cases = panel(later, run.core.source_hashes())

    def check(path, values):
        run.demand(
            path == root / "scores.json" and run.read(path) == values,
            "offline scores changed",
        )

    with (
        patch.object(run, "ROOT", root),
        patch.object(run, "CASES", cases),
        patch.object(run.pilot.run, "RESULTS", root),
        patch.object(run.pilot.analysis, "settings", run.settings),
        patch.object(run.core, "freeze", check),
    ):
        await run.score()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regrade", action="store_true")
    args = parser.parse_args()
    for later in (False, True):
        print("fresh" if later else "pilot", json.dumps(audit(later)))
        if args.regrade:
            asyncio.run(regrade(later))
