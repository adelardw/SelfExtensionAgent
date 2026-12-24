"""Audit serialized evidence only. No imports from the harness, code execution or network."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEV = ("requests", "digits", "routing")
TRANSFER = ("idna", "penguins", "lineage")
FROZEN = (
    "457bb95b4e02634e24f7003638c87afbabf7de2c8a833bb7507e33e4c0d68fb1",
    "974e96dd8a97da9ee59b1ccbe3dc94714bfebb9426eaba3d0ab98657c815e067",
)
# Recorded after scoring, separate from the pre-generation design hashes.
EVIDENCE = (
    (
        "16eebc9065afe3201f9885f183fcea674b912fbdc9abf5cacf2c7396db08cab5",
        "d817fa71489e9a63cf5e6c262406e830c680a7e52b820237832205d919bab19a",
    ),
    (
        "f6129029309e26bc75ae44ca29f3ff95d0da9b6490fbf37de2f4ba3dab683c63",
        "3d44c9b539f5acc837465d56bb41c6604371e722c9c5393325efab4fb1451bd2",
    ),
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(valid, where):
    if not valid:
        raise ValueError(f"Inconsistent evidence: {where}")


def audit(folder, revision=False):
    manifest = folder / "manifest.json"
    require(sha(manifest.read_bytes()) == FROZEN[revision], "manifest")
    spec = read(manifest)
    for name, h in spec["files"].items():
        require(sha((ROOT.parent / name).read_bytes()) == h, name)
    for name, h in zip(
        ("committed.json", "scores.json"), EVIDENCE[revision], strict=True
    ):
        require(sha((folder / name).read_bytes()) == h, name)
    committed, scores = read(folder / "committed.json"), read(folder / "scores.json")
    expected = {
        (rep, case, arm)
        for arm in spec["config"]
        for case in spec["projects"]
        for rep in range(1 if case in TRANSFER else 2)
    }
    require(
        len(scores) == len(spec["plan"]) == len(expected) == len(committed)
        and expected == set(map(tuple, spec["plan"])),
        "pairing",
    )
    require(
        set(committed) == {p.name for p in (folder / "runs").glob("*.json")}, "runs"
    )
    rows = []
    for job, score in zip(spec["plan"], scores, strict=True):
        rep, case, arm = job
        name = f"{rep}-{case}-{arm}.json"
        p = folder / "runs" / name
        require(sha(p.read_bytes()) == committed[name], name)
        row = read(p)
        require(score["job"] == job == [row["rep"], row["case"], row["arm"]], name)
        require(score["sha"] == row["sha"] == sha(row["source"].encode()), name)
        usage = row["usage"]
        cfg = spec["config"][arm]
        require(
            usage["model"] == cfg["model"] == "qwen/qwen3.5-9b"
            and cfg["provider_only"] == ["primeintellect/bf16"]
            and not cfg["learn"]
            and cfg["orchestration"]["same_model"]
            and not cfg["orchestration"]["decision"]["max_calls"]
            and not cfg["orchestration"]["critic"]["enabled"]
            and set(usage["endpoints_used"]) <= {"PrimeIntellect"}
            and cfg["orchestration"]["cloud_slots"] == 1
            and max(usage["calls"], row["admitted"])
            <= cfg["orchestration"]["allocation"]["max_model_calls"]
            == 16
            and usage["tokens"] <= cfg["max_total_tokens"] == 64000
            and usage["cost"] <= cfg["max_cost_usd"] == 0.009
            and row["seconds"] <= cfg["max_wall_seconds"] == 420,
            name,
        )
        passed = score["accepted"] and row["status"] == "done" and row["public"]
        require(type(score["accepted"]) is bool and passed == score["passed"], name)
        if passed and row["domain"] == "ml":
            require(
                len(score["metrics"]) == 5
                and min(score["metrics"]) >= {"digits": 0.91, "penguins": 0.88}[case],
                name,
            )
        traces = row["trace"]
        actors = {e["actor"]: e for e in traces if e["kind"] == "branch"}
        if arm == "feedback":
            deliveries = {e["actor"]: e for e in traces if e["kind"] == "delivery"}
            for actor, event in actors.items():
                packet = deliveries[actor]
                require(
                    packet["parent"] == event["parent"]
                    and packet["mode"] == event["mode"]
                    and packet["payload_bytes"] == event["context_bytes"],
                    name,
                )
                if event["mode"] in ("reason", "implement"):
                    require(
                        not {"draft", "failure", "untrusted_examples"}.intersection(
                            packet["fields"]
                        ),
                        name,
                    )
            for e in traces:
                if e["kind"] == "dispatch" and e["action"] == "delegate":
                    require(
                        0
                        < e["workers"]
                        == len(e["roles"])
                        == len(e["net"])
                        <= e["capacity"]
                        <= 1
                        and min(e["net"]) > 0,
                        name,
                    )
        witnesses = [
            e["actor"]
            for e in traces
            if e["kind"] == "preview" and e["ok"] and e["digest"] == row["sha"]
        ]
        rows.append(
            {
                "case": case,
                "rep": rep,
                "arm": arm,
                "passed": int(passed),
                "public": int(row["public"]),
                "workers": len(actors),
                "children": sum(e["parent"] != "main" for e in actors.values()),
                "issues": int(bool(row["problems"] or usage["failed_requests"])),
                "matches": witnesses,
                **{
                    k: usage[k]
                    for k in (
                        "calls",
                        "tokens",
                        "cost",
                        "truncated_outputs",
                        "cost_estimated",
                    )
                },
            }
        )
    return rows


def summary(rows, cases):
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        totals = Counter()
        for row in rows:
            if row["arm"] == arm and row["case"] in cases:
                totals.update(
                    {
                        k: v
                        for k, v in row.items()
                        if isinstance(v, (int, float)) and k != "rep"
                    }
                )
                totals[row["case"]] += row["passed"]
                totals["n"] += 1
        totals["cost"] = round(totals["cost"], 8)
        result[arm] = dict(totals)
    return result


def attribution(rows):
    """Source identity is observable. A causal effect of delegation is not."""
    counts = Counter()
    for r in rows:
        if not r["passed"]:
            continue
        if not r["workers"]:
            key = "no_search_worker"
        elif any(a.startswith("mind-") for a in r["matches"]):
            key = "matches_worker"
        elif r["matches"]:
            key = "matches_other_preview"
        else:
            key = "no_passing_preview_match"
        counts[key] += 1
    return dict(counts)


def paired(rows, cases):
    def outcomes(arm):
        return {
            (r["rep"], r["case"]): r["passed"]
            for r in rows
            if r["arm"] == arm and r["case"] in cases
        }

    left, right = outcomes("feedback"), outcomes("adaptive")
    require(left.keys() == right.keys(), "unmatched tasks")
    return {
        "feedback_only": sum(left[k] > right[k] for k in left),
        "adaptive_only": sum(left[k] < right[k] for k in left),
        "both_pass": sum(left[k] == right[k] == 1 for k in left),
        "both_fail": sum(left[k] == right[k] == 0 for k in left),
    }


def report():
    first = audit(ROOT)
    revision = audit(ROOT / "revision", True)
    return {
        "first": summary(first, DEV),
        "revised": summary(revision, DEV),
        "transfer": summary(revision, TRANSFER),
        "paired": {
            "first": paired(first, DEV),
            "revised": paired(revision, DEV),
            "transfer": paired(revision, TRANSFER),
        },
        "attribution": {
            phase: {
                arm: attribution([r for r in rows if r["arm"] == arm])
                for arm in sorted({r["arm"] for r in rows})
            }
            for phase, rows in (("first", first), ("revision", revision))
        },
        "runs": {"first": first, "revision": revision},
    }


if __name__ == "__main__":
    data = report()
    if (ROOT / "report.json").exists():
        require(data == read(ROOT / "report.json"), "report")
    print(json.dumps(data, indent=2, sort_keys=True))
