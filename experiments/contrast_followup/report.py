"""Reproduce the two-arm follow-up, including the first-failure inclusion rule."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from experiments.contrast_admission import report as f
from experiments.contrast_repair import report as d

ARMS = ("single", "relay")


def recover():
    old = set(d.read(d.HERE / "public.json")) | set(d.read(f.E / "public.json"))
    public = d.read(HERE / "public.json")
    expected = set()
    for name in ("", "replication", "prospective"):
        path = HERE.parent / "contrast" / name
        for k, r in d.read(path / "grades.json").items():
            if k in old or not r.get("banks"):
                continue
            for m, bank in r["banks"].items():
                for i in range(3):
                    if (
                        bank["status"][i][0] == "ok"
                        and bank["classes"][i] != bank["classes"][-1]
                    ):
                        v = public[k]
                        source = d.read(path / "bank" / f"{k}-{m}-{i}.json")["source"]
                        d.require(
                            v["roles"][m] == i and v["seeds"][m] == source,
                            "first failure",
                        )
                        d.require(
                            v["passed"][m]
                            == [
                                x == y
                                for x, y in zip(
                                    bank["classes"][i], bank["classes"][-1], strict=True
                                )
                            ],
                            "mask",
                        )
                        expected.add((k, m))
                        break
    d.require(
        expected == {(k, m) for k, v in public.items() for m in v["roles"]}
        and len(public) == 53
        and len(expected) == 67,
        "inclusion",
    )
    return {(k, m): public[k] for k, m in expected}


def validated_rows(root, seed, prior_dir, output):
    p = d.read(root / "plan.json")
    for name, h in p["files"].items():
        d.require(d.sha((root.parent / name).read_bytes()) == h, name)
    prior = d.read(prior_dir / "plan.json")
    d.require(p["runtime"] == prior["runtime"], "runtime")
    d.require(
        p["config"]
        == {
            m: {a: {**prior["config"][m][a], "max_output_tokens": output} for a in ARMS}
            for m in d.MODELS
        },
        "arm drift",
    )
    inputs = recover()
    rng = random.Random(seed)
    cells = sorted(inputs)
    order = cells.copy()
    rng.shuffle(order)
    d.require(
        p["jobs"] == [[k, m, a] for k, m in order for a in rng.sample(ARMS, 2)],
        "randomization",
    )
    d.require(
        p["data"] == {f"{k}-{m}": d.fingerprint(v) for (k, m), v in inputs.items()},
        "inputs",
    )
    seal = d.read(root / "seal.json")
    grades = d.read(root / "grades.json")
    d.require(
        len(seal) == len(p["jobs"]) == 134
        and set(seal) == {v.stem for v in (root / "runs").glob("*.json")},
        "runs",
    )
    tasks = defaultdict(set)
    sources = defaultdict(set)
    rows = {}
    for k, m, a in p["jobs"]:
        key = f"{k}-{m}-{a}"
        file = root / "runs" / (key + ".json")
        d.require(seal[key] == d.sha(file.read_bytes()), key)
        v = inputs[k, m]
        row = d.read(file)
        d.require(
            row["job"] == [k, m, a] and row["seed"] == d.fingerprint(v["seeds"][m]),
            "seed",
        )
        tasks[k, m].add(row["task"])
        r = d.measures(row, k, m, a, v, p["config"], grades, sources)
        r.update(f.decisions(row, a))
        r.update(f.lineage(row, grades[k], r["strict"]))
        r["packed_requests"] = len(row["packets"])
        r["reserve_e9"] = (
            5000000 if r["estimated"] or r["requests"] != r["calls"] else r["usd_e9"]
        )
        r["rate_limits"] = sum(e[-1] == 429 for e in row["problems"])
        rows[k, m, a] = r
    d.require(all(len(v) == 1 for v in tasks.values()), "prompts")
    d.require(
        set(grades) == set(sources)
        and all(set(grades[k]) == ids for k, ids in sources.items()),
        "grades",
    )
    reserve = sum(r["reserve_e9"] for r in rows.values())
    d.require(reserve <= p["cap"] == 670000000, "cost")
    return inputs, cells, rows, grades, reserve


def summarize(inputs, cells, rows, grades, reserve, seed):
    summary = {}
    tests = {}
    for group in ("all", "m3", "q9", "HumanEval", "Mbpp"):
        subset = [(k, m) for k, m in cells if group in ("all", m, f.family(k))]
        summary[group] = {
            a: d.describe([rows[k, m, a] for k, m in subset]) for a in ARMS
        }
        tests[group] = f.paired(
            [
                (
                    f.family(k),
                    k,
                    rows[k, m, "relay"]["strict"] - rows[k, m, "single"]["strict"],
                )
                for k, m in subset
            ],
            seed,
        )
    return {
        "summary": summary,
        "primary": tests["all"],
        "by_group": {g: r for g, r in tests.items() if g != "all"},
        "criterion": tests["all"]["p"] < 0.05
        and all(t["diff"] > 0 for t in tests.values()),
        "roles": dict(Counter(str(v["roles"][m]) for (k, m), v in inputs.items())),
        "graded_programs": sum(map(len, grades.values())),
        "call_attempts": sum(r["requests"] for r in rows.values()),
        "tokens": sum(r["tokens"] for r in rows.values()),
        "usd_e9": sum(r["usd_e9"] for r in rows.values()),
        "reserve_e9": reserve,
    }


def report():
    return summarize(*validated_rows(HERE, 938101, f.HERE, 1500), 938101)


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
