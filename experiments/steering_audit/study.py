"""Read-only analysis of frozen trials and a separate offline steering probe."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.checked_finish import run as finish
from experiments.failure_feedback import report as feedback
from experiments.practical.run import fingerprint
from experiments.repair_ledger import run as ledger
from src.coding.control import SessionControl
from src.coding.harness import CodingHarness
from src.coding.supervisor import _active
from src.runtime import hitl
from tests.test_swarm_search import Lab, Script


def pair_ranking(events):
    """Undo the logged recovery_cost.choose penalty, keeping hard exclusions.

    Only compare simultaneous offers at the observed state. No claims about
    unobserved completions or how the next budget would have changed.
    """
    comparisons = Counter()
    for event in events:
        scores = event["scores"]
        if "pair" not in scores:
            continue
        if (
            set(scores).intersection(event["excluded"])
            or max(scores, key=scores.get) != event["selected"]
        ):
            raise ValueError("inconsistent score record")
        gross = {"return": 0.0}
        for action in scores.keys() - {"return"}:
            cost = event["costs"][action]
            fraction = max(
                cost[k] / event[k]
                for k in ("calls", "seconds", "tokens", "usd")
                if event[k]
            )
            penalty = 0.28 * fraction + 0.055 * cost["calls"] + cost["tokens"] / 36000
            gross[action] = scores[action] + penalty
        # Allow for rounding of scores, timestamps and remaining dollars.
        margin = gross.pop("pair") - max(gross.values())
        before = "pair" if margin > 0.005 else "other" if margin < -0.005 else "unclear"
        comparisons[f"{before}_to_{event['selected']}"] += 1
    return dict(comparisons)


def audit(series):
    # Exclude old diagnostic assignments. A repeated function is still not
    # an independent replication, even when the injected bug changed.
    cases = getattr(series, "NEW", series.CASES)
    scores = json.loads((series.ROOT / "scores.json").read_text())["rows"]
    rows = []
    for mark in scores:
        if mark["case"] not in cases or mark["arm"] != "recursive":
            continue
        model = finish.base.MODELS.index(mark["model"])
        path = series.ROOT / f"{mark['case']}-{model}-recursive.json"
        raw = json.loads(path.read_text())
        if fingerprint(raw) != mark["hash"]:
            raise ValueError(f"mismatched assignment {path.name}")
        rows.append({**raw, **mark})
    if len({(r["case"], r["model"]) for r in rows}) != len(rows) or len(rows) != len(
        cases
    ) * len(finish.base.MODELS):
        raise ValueError("incomplete or duplicated assignments")
    with patch.object(feedback, "t", series):
        steps = feedback.contributions(rows)
    events = [e for r in rows for e in r["events"]]
    groups = [e for e in events if e["kind"] == "recursive-group"]
    choices = [
        e for e in events if e["kind"] == "recovery-choice" and e["stage"] == "wave"
    ]
    return {
        "runs": len(rows),
        "done_and_full": sum(r["ok"] for r in rows),
        "roles_per_group": dict(Counter(len(e["roles"]) for e in groups)),
        "nested_groups": sum(e["level"] > 1 for e in groups),
        "other_failure_shared": sum(e["peer"] for e in groups),
        "pair_scored_not_excluded": sum(
            "pair" in e["scores"] and "pair" not in e["excluded"] for e in choices
        ),
        "pair_ranking_before_cost_to_selected": pair_ranking(choices),
        "wave_selections": dict(Counter(e["selected"] for e in choices)),
        "repair_outcomes": dict(Counter(e["outcome"] for e in steps)),
        "delivered": [e for e in steps if e["delivered"]],
        "outcomes": [
            [
                r["case"],
                r["model"],
                sum(e["kind"] == "branch" for e in r["events"]),
                r["stop"],
                r["ok"],
            ]
            for r in rows
        ],
    }


class Probe(Script):
    """Same scripted proposal and checks in every run. Only the operator changes."""

    marker = "OPERATOR_UPDATE_734"

    def __init__(self, target):
        super().__init__(proposals=["pass1", "pass2", "pass1", "pass3", "pass3"])
        self.target = target
        self.posted = None
        self.seen_by = set()

    async def __call__(self, messages, schema, effort):
        agent = _active.get()
        if self.marker in str(messages):
            self.seen_by.add(agent)
        if agent == "mind-1" and self.target and self.posted is None:
            self.posted = self.control.post(self.marker, target=self.target)
            if self.posted["interrupted_generation"]:
                # Yield to the real cancellation path, without a timing race.
                await asyncio.wait_for(asyncio.Event().wait(), timeout=2)
        if agent == "main" and self.n and not (self.root / "answer.txt").exists():
            self.original = "pass1"
            self.n = 0
        return await super().__call__(messages, schema, effort)


async def probe(target, recursive):
    model = Probe(target)
    config = {
        "model": "tiny",
        "checks": {"unit": ["unit"]},
        "required_checks": ["unit"],
        "planning": "adaptive",
        "max_turns": 5,
        "bounded_build": True,
        "max_delegates": 1,
        "swarm_search": "adaptive",
        "orchestration": {
            "enabled": True,
            "decision": {"max_calls": 0},
            "local_slots": 3,
            "max_nodes": 7,
            "max_depth": 2,
            "max_branches": 3,
            "allocation": {
                "enabled": True,
                "max_model_calls": 12,
                "integration_calls": 5,
                "consult_after": 0,
            },
        },
    }
    if recursive:
        config["swarm_policy"] = "recursive"
    with TemporaryDirectory() as d, patch.object(hitl, "_work_mode", {"": "auto"}):
        model.root = Path(d).resolve()
        harness = CodingHarness(
            model.root, model=model, config=config, workspace_factory=Lab
        )
        model.control = SessionControl()
        result = await harness.run(
            "Create answer.txt and check it", control=model.control
        )
        return {
            "accepted": model.posted and model.posted["accepted"],
            "interrupted": model.posted and model.posted["interrupted_generation"],
            "marker_in_input": sorted(model.seen_by),
            "pending": [e["target"] for e in model.control.pending],
            "state": result["completion"]["state"],
            "checks": result["checks_passed"],
        }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "trials": {
                    s.ROOT.parent.name: audit(s) for s in (feedback.t, ledger, finish)
                },
                "scripted_steering": {
                    policy: {
                        t or "baseline": asyncio.run(probe(t, policy == "recursive"))
                        for t in (None, "main", "mind-1")
                    }
                    for policy in ("default", "recursive")
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
