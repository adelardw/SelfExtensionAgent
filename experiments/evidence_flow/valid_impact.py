"""Offline audit of scheduling cards. Check 0 gates all semantic comparisons."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments.swarm_validation.tasks import check, replay

HERE = Path(__file__).parent
PANEL = HERE / "panel"
REPORT = HERE / "valid_impact.json"


def status(starts, failures):
    if starts is None:
        return "missing"
    return "malformed" if 0 in failures else "valid"


def trace(task, calls):
    """Use only the prefix preceding each call, including calls without cards."""
    history = {}
    previous = best = None
    for index, call in enumerate(calls, 1):
        actor, starts = call["actor"], call["starts"]
        if actor in history or not call["graded"]:
            raise ValueError("ambiguous or ungraded call")
        bad = set(check(task, starts))
        after = None if 0 in bad else len(bad)
        packet = call.get("packet", {})
        card = packet.get("possible_issues", {}).get("peer_evidence")
        if card is not None:
            draft = json.loads(packet["draft"])
            before = set(check(task, draft))
            # Reconstruct the historical wire format only for provenance.
            peer = history.get(card["actor"])
            if (
                peer is None
                or not card["peer_passes"]
                or card["peer_passes"] != sorted(before - peer)[:8]
                or card["preserve"] != sorted(peer - before)[:8]
            ):
                raise ValueError("unearned transfer")
            baselines = {
                "draft": None if 0 in before else len(before),
                "previous": previous,
                "best": best,
            }
            yield {
                "call": index,
                "source": card["actor"],
                "recipient": actor,
                "draft_status": status(draft, before),
                "answer_status": status(starts, bad),
                "baselines": baselines,
                "failures": after,
                "reduction": {
                    name: n - after if n is not None and after is not None else None
                    for name, n in baselines.items()
                },
                "targets_closed": (
                    sorted(set(card["peer_passes"]) - bad)
                    if 0 not in before and after is not None
                    else None
                ),
                "solved": replay(task, starts),
            }
        history[actor] = bad
        if after is not None:
            previous = after
            best = after if best is None else min(best, after)


def summarize(rows):
    transitions = Counter(f"{r['draft_status']}->{r['answer_status']}" for r in rows)
    comparisons = {}
    for key in ("draft", "previous", "best"):
        values = [r["reduction"][key] for r in rows if r["reduction"][key] is not None]
        comparisons[key] = {
            "comparable": len(values),
            "improved": sum(x > 0 for x in values),
            "unchanged": values.count(0),
            "worse": sum(x < 0 for x in values),
        }
    return {
        "delivered": len(rows),
        "formats": dict(transitions),
        "comparisons": comparisons,
        "solved": sum(r["solved"] for r in rows),
    }


def measure():
    raw = (PANEL / "plan.json").read_bytes()
    plan = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    rows = []
    calls = 0
    for model in plan["models"]:
        for key, task in plan["tasks"].items():
            data = json.loads((PANEL / f"{model}-{key}-flow.json").read_text())
            if (data["plan"], data["model"], data["task"], data["arm"]) != (
                digest,
                model,
                key,
                "flow",
            ):
                raise ValueError("receipt mismatch")
            calls += len(data["calls"])
            for item in trace(task, data["calls"]):
                rows.append({"model": model, "task": key, **item})
    return {
        "plan": digest,
        "calls": calls,
        "summary": summarize(rows),
        "transfers": rows,
    }


if __name__ == "__main__":
    report = measure()
    if REPORT.exists() and json.loads(REPORT.read_text()) != report:
        raise ValueError("result drift")
    if not REPORT.exists():
        REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["summary"], indent=2))
