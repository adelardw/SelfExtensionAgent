"""Descriptive paired audit. Reads local projections only. No model or hidden tests."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {
    "seven/recheck": "complete final raw receipt repeat transfer trial",
    "acceptance_kernel": "compact repair retry transfer",
    "repair_impact": "control final-run landed producer-run trace transfer-final v2 v3",
}
MODELS = {"ibm-granite/granite-4.2-8b", "qwen/qwen3.5-9b"}
SUITES = {"repair": {"zipp", "python-dotenv"}, "transfer": {"idna", "requests"}}


def read(name):
    lines = (HERE.parent / (name + ".jsonl")).read_text().splitlines()
    return [json.loads(line) for line in lines]


def index(rows):
    cases = {r["case"] for r in rows}
    suite = next((k for k, v in SUITES.items() if v == cases), None)
    if not suite or {r["model"] for r in rows} != MODELS:
        raise ValueError("unexpected project/model set")
    pairs = defaultdict(dict)
    for r in rows:
        key = r["model"], r["case"]
        arm = r["assignment"]
        b = r["budget"]
        if arm not in {"hold", "send"} or arm in pairs[key]:
            raise ValueError("unexpected or repeated arm")
        if (b["limit"], b["call_limit"], b["main_floor"]) != (48000, 9, 4):
            raise ValueError("different ceilings")
        if not (
            0 < r["calls"] <= 9
            and b["accounted"] <= 48000
            and not b["reserved"]
            and 0 <= r["cost"] <= 0.008
        ):
            raise ValueError("budget discrepancy")
        if type(r["accepted"]) is not bool or (r["accepted"] and r["grades"] != [0, 0]):
            raise ValueError("inconsistent acceptance")
        pairs[key][arm] = r
    if len(pairs) != 4 or any(set(p) != {"hold", "send"} for p in pairs.values()):
        raise ValueError("unpaired data")
    for p in pairs.values():
        if not p["hold"]["prefix"] or p["hold"]["prefix"] != p["send"]["prefix"]:
            raise ValueError("unmatched prefix")
    return suite, list(pairs.values())


def ceiling(pairs, fields):
    """Retrospective best count under a constant choice in each observed cell."""
    cells = defaultdict(Counter)
    for p in pairs:
        key = tuple(p["hold"][k] for k in fields)
        for arm in ("hold", "send"):
            cells[key][arm] += int(p[arm]["accepted"])
    return sum(max(counts.values()) for counts in cells.values())


def arm_stats(rows):
    visible = [r for r in rows if "repairs" in r]
    return {
        "rows": len(rows),
        "edited_rows": sum("edit" in r["actions"] for r in rows),
        "with_impact_preview": sum(
            any(e["kind"] == "impact-preview" for e in r.get("interventions", []))
            for r in rows
        )
        if all("interventions" in r for r in rows)
        else None,
        "accepted": sum(r["accepted"] for r in rows),
        "passed_both_checks": sum(r["grades"] == [0, 0] for r in rows),
        "public_only": sum(r["grades"] == [0, 1] for r in rows),
        "with_auxiliary_calls": sum(r["budget"]["auxiliary_calls"] > 0 for r in rows),
        "returned_edges": sum(r["edges"] for r in rows),
        "report_observable": len(visible),
        "with_report_at_proposal": sum(
            any(
                e["reports"] > 0 for e in r["repairs"] if e["kind"] == "module-proposal"
            )
            for r in visible
        )
        if visible
        else None,
        "tokens": sum(r["tokens"] for r in rows),
        "accounted": sum(r["budget"]["accounted"] for r in rows),
        "estimated_rows": sum(bool(r["budget"]["estimated"]) for r in rows),
        "calls": sum(r["calls"] for r in rows),
        "logged_usd": round(sum(r["cost"] for r in rows), 10),
        "stops": dict(Counter(r["stop"] for r in rows)),
    }


def describe(pairs):
    by_arm = {arm: arm_stats([p[arm] for p in pairs]) for arm in ("hold", "send")}
    delta = [int(p["send"]["accepted"]) - int(p["hold"]["accepted"]) for p in pairs]
    return {
        **by_arm,
        "wins": delta.count(1),
        "losses": delta.count(-1),
        "same_output_hash": sum(
            p["send"]["output"] == p["hold"]["output"] for p in pairs
        ),
        "best_constant": ceiling(pairs, ()),
        "best_by_model": ceiling(pairs, ("model",)),
        "best_by_case": ceiling(pairs, ("case",)),
        "best_per_pair": sum(any(r["accepted"] for r in p.values()) for p in pairs),
    }


def replay():
    groups = defaultdict(dict)
    data = json.loads((HERE.parent / "evolution_runtime/replay.json").read_text())
    for r in data["rows"]:
        group = groups[r["model"], r["case"], r["inputs"]]
        if r["arm"] in group:
            raise ValueError("duplicate replay arm")
        group[r["arm"]] = r
    arms = ["control", "portfolio", "explore"]
    if len(groups) != 20 or any(set(g) != set(arms) for g in groups.values()):
        raise ValueError("incomplete replay")
    return {
        "blocks": len(groups),
        "same_final_hash": sum(
            len({r["final"] for r in g.values()}) == 1 for g in groups.values()
        ),
        "ok": {a: sum(g[a]["ok"] for g in groups.values()) for a in arms},
    }


def context_search():
    """Separate treatment and study. Never use these outcomes as policy features."""
    root = HERE.parent / "context_value"
    plan = json.loads((root / "caller/runs/manifest.json").read_text())
    study = json.loads((root / "summary.json").read_text())["search"]
    typed = json.loads((root / "contracts.json").read_text())
    keys = {
        f"{k}-{m}-{r}": (k, m)
        for k, m, r, arms in plan["jobs"]
        if {"base", "caller"}.issubset(arms)
    }
    if (
        len(keys) != len(plan["jobs"])
        or len(keys) != study["blocks"]
        or set(keys) != set(plan["prefixes"])
    ):
        raise ValueError("unmatched context study")
    for key in keys:
        prefix = (root / f"runs/{key}-prefix.json").read_text()
        if (
            hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
            != plan["prefixes"][key]
        ):
            raise ValueError("context prefix changed")
        for arm in ("base", "caller"):
            record = json.loads((root / f"caller/runs/{key}-{arm}.json").read_text())
            if bool(record["public"] and record["hidden"]) != (
                key in study["successes"][arm]
            ):
                raise ValueError("unexpected context outcome")
    expected = {
        f"caller/runs/{key}-{a}.json"
        for a in ("base", "caller")
        for key in study["successes"][a]
    }
    if set(typed) != expected:
        raise ValueError("missing or unexpected type checks")
    result = {}
    for label in ("original", "post_hoc_type"):
        pairs = []
        for key, (case, model) in keys.items():
            p = {}
            for arm, a in (("hold", "base"), ("send", "caller")):
                ok = key in study["successes"][a]
                if label == "post_hoc_type" and ok:
                    ok = typed[f"caller/runs/{key}-{a}.json"]["ok"]
                p[arm] = {"case": case, "model": model, "accepted": ok}
            pairs.append(p)
        result[label] = {
            "blocks": len(pairs),
            "base": sum(p["hold"]["accepted"] for p in pairs),
            "caller": sum(p["send"]["accepted"] for p in pairs),
            "best_constant": ceiling(pairs, ()),
            "best_by_model": ceiling(pairs, ("model",)),
            "best_by_case": ceiling(pairs, ("case",)),
            "best_by_block": sum(any(a["accepted"] for a in p.values()) for p in pairs),
        }
    return result


def audit():
    series, buckets, identical = {}, defaultdict(list), defaultdict(list)
    for folder, stems in SOURCES.items():
        for stem in stems.split():
            name = f"{folder}/{stem}"
            rows = read(name)
            suite, pairs = index(rows)
            if folder == "repair_impact":
                before = {
                    (r["model"], r["case"]): r["prefix"]
                    for r in read("acceptance_kernel/" + suite)
                }
                if any(r["base_prefix"] != before[r["model"], r["case"]] for r in rows):
                    raise ValueError("mismatched base state")
            for row in rows:
                identical[json.dumps(row, sort_keys=True)].append(name)
            series[name] = dict(suite=suite, **describe(pairs))
            buckets[suite].extend(pairs)
    # A row without an execution id need not be a distinct trial. Keep files intact.
    totals = {}
    for suite, pairs in buckets.items():
        subset = [v for v in series.values() if v["suite"] == suite]
        totals[suite] = {
            "series": len(subset),
            "pairs": len(pairs),
            "series_with_mixed_signs": sum(
                bool(s["wins"] and s["losses"]) for s in subset
            ),
            "sum_best_constant_per_series": sum(s["best_constant"] for s in subset),
            "sum_best_per_pair": sum(s["best_per_pair"] for s in subset),
            "wins": sum(s["wins"] for s in subset),
            "losses": sum(s["losses"] for s in subset),
            "same_output_hash": sum(s["same_output_hash"] for s in subset),
            **{arm: arm_stats([p[arm] for p in pairs]) for arm in ("hold", "send")},
        }
    return {
        "series": series,
        "descriptive_only": totals,
        "identical_projections": [v for v in identical.values() if len(v) > 1],
        "separate_replay": replay(),
        "separate_context_search": context_search(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, sort_keys=True, indent=2))
