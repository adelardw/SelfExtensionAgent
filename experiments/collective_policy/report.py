"""Read-only receipt audit. Count all randomized assignments even on missing delivery."""

import json
from collections import Counter, defaultdict

from experiments.collective_runtime.audit import undo
from experiments.joint_swarm.report import require

from .run import ARMS, MODELS, ROOT, manifest, study, tasks, v


def compare(first, second):
    delta = [a - b for a, b in zip(first, second, strict=True)]
    return {
        "wins": delta.count(1),
        "losses": delta.count(-1),
        "ties": delta.count(0),
        "net": sum(delta),
        "sign_p": v.r.repair.analysis.sign_test(delta),
    }


def report():
    spec = v.load(ROOT / "manifest.json")
    expected = manifest()
    expected["sources"] = v.core.fingerprint(undo(v.core.source_hashes(), "hierarchical"))
    if ROOT.name in ("trial", "patch_trial"):
        expected["sources"] = v.core.fingerprint(
            undo(v.core.source_hashes(), "collective_policy/recovery")
        )
    require(spec == json.loads(json.dumps(expected)), "drift")
    scored = v.load(ROOT / "scores.json")["rows"]
    order = [tuple(job) for wave in spec["order"] for job in wave]
    require(
        len(order)
        == len(set(order))
        == len(scored)
        == len(tasks.CASES) * len(MODELS) * len(ARMS),
        "complete",
    )
    out = {}
    for m in MODELS:
        totals = defaultdict(Counter)
        events = defaultdict(Counter)
        channels = defaultdict(lambda: defaultdict(Counter))
        cases = {arm: [] for arm in ARMS}
        for job, grade in zip(order, scored, strict=True):
            name, model, arm = job
            if model != m:
                continue
            path = v.r.repair.path_for(*job)
            row = v.load(path)
            require(
                path.with_suffix(".started").exists()
                and v.core.fingerprint(row) == grade["hash"],
                "receipt",
            )
            require(
                all((d["case"], d["model"], d["arm"]) == job for d in (row, grade))
                and row["usage"]["model"] == m,
                "identity",
            )
            valid = v.r.repair.analysis.within(row)
            ok = bool(
                row["status"] == "done"
                and row["public"]
                and grade["artifact"]
                and valid
            )
            require(grade["ok"] == ok and grade["over_budget"] != valid, "outcome")
            cases[arm].append(int(ok))
            a = totals[arm]
            a["n"] += 1
            a["passed"] += ok
            a[tasks.CASES[name].domain] += ok
            a["over_budget"] += not valid
            a["false_public"] += row["public"] and not grade["artifact"]
            a["invalid_output"] += row["stop"] == "invalid_model_output"
            for k in ("cost", "tokens", "calls", "failed_requests"):
                a[k] += row["usage"][k]
            pending = {}
            for e in row["events"]:
                k = e["kind"]
                if k in (
                    "graph-menu",
                    "graph-credit",
                    "graph-censored",
                    "competence",
                    "hypothesis-assigned",
                    "graph-dispatch",
                    "recursive-lattice",
                    "recursive-lattice-override",
                    "context-assignment",
                    "context-endpoint",
                ):
                    events[arm][k] += 1
                if k == "recursive-lattice":
                    events[arm]["offered"] += bool(e["offered"])
                if k == "graph-menu":
                    events[arm]["elite_reused"] += e["parents"] > 0
                if k == "context-assignment":
                    p = e["probability"]
                    require(
                        e["trial"] not in pending
                        and arm != "base"
                        and (
                            0 < p < 1
                            if arm == "recursive"
                            else p == int(arm == "send") == int(e["send"])
                        ),
                        "assignment",
                    )
                    pending[e["trial"]] = e
                    ch = channels[arm][e["channel"]]
                    ch["assigned"] += 1
                    ch["sent"] += e["send"]
                if k == "context-endpoint":
                    prior = pending.pop(e["trial"])
                    require(
                        prior["channel"] == e["channel"]
                        and (prior["send"] or not e["delivered"]),
                        "scope",
                    )
                    p = prior["probability"]
                    expected = (
                        (int(e["passed"]) * (1 / p if prior["send"] else -1 / (1 - p)))
                        if 0 < p < 1
                        else None
                    )
                    require(expected == e["itt"], "propensity")
                    ch = channels[arm][e["channel"]]
                    ch["delivered"] += e["delivered"]
                    ch["passed"] += e["passed"]
                    if expected is not None:
                        ch["weighted_sum"] += expected
            require(not pending, "unsettled context")
        for counter in totals.values():
            counter["cost"] = round(counter["cost"], 9)
        out[m] = {
            "totals": totals,
            "events": events,
            "channels": channels,
            "case_order": list(tasks.CASES),
            "outcomes": cases,
            "adaptive-base": compare(cases["recursive"], cases["base"]),
            **(
                {"send-hold": compare(cases["send"], cases["hold"])}
                if "send" in ARMS
                else {}
            ),
        }
    return out


if __name__ == "__main__":
    with study():
        print(json.dumps(report(), sort_keys=True, indent=2))
