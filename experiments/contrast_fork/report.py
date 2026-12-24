"""Reproduce I without network, model calls, runtime imports or executing candidates."""

import csv
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from experiments.contrast_admission.report import decisions, lineage
from experiments.contrast_fork.accounting import closed_debit, local_refusal
from experiments.contrast_peer.report import holm
from experiments.contrast_repair import report as d
from experiments.contrast_repair.report import read, require

ARMS = "ABCDEF"
ALIASES = dict(zip(ARMS, ("single", "masked", "masked", "relay", "open", "open")))
MODELS = ("m3", "q9")
SECONDARY = ("CB", "DC", "ED", "FE")


def flip(blocks):
    """Two-sided tail for exercise-level label swaps, with zeros and ties."""
    require(bool(blocks), "empty comparison")
    counts = Counter({0: 1})
    for diff in blocks:
        step = Counter()
        for value, n in counts.items():
            step[value + diff] += n
            step[value - diff] += n
        counts = step
    bound = abs(sum(blocks))
    return sum(n for v, n in counts.items() if abs(v) >= bound) / 2 ** len(blocks)


def contrast(pairs):
    """The two rounds and all eligible endpoints of an exercise stay together."""
    require(bool(pairs), "empty pairs")
    require(
        all(len(x) in (2, 4) and set(x) <= {-1, 0, 1} for x in pairs.values()), "pairs"
    )
    units = [sum(v) * (4 // len(v)) for _, v in sorted(pairs.items())]
    n = len(units)
    rng = random.Random(37521)
    draws = sorted(sum(rng.choices(units, k=n)) for _ in range(10000))
    return {
        "tasks": n,
        "positive": sum(v > 0 for v in units),
        "negative": sum(v < 0 for v in units),
        "tied": units.count(0),
        "pp": round(25 * sum(units) / n, 6),
        "ci_pp": [round(25 * draws[i] / n, 6) for i in (249, 9749)],
        "p": flip(units),
    }


def compare(data, pair):
    blocks = defaultdict(list)
    by = defaultdict(lambda: defaultdict(list))
    for k, m, arm, r in sorted(data):
        if arm != pair[0]:
            continue
        diff = data[k, m, arm, r]["strict"] - data[k, m, pair[1], r]["strict"]
        blocks[k].append(diff)
        for group in (m, r):
            by[group][k].append(diff)
    result = contrast(blocks)
    result["by_pp"] = {
        group: round(
            100 * sum(sum(x) / len(x) for x in values.values()) / len(values), 6
        )
        for group, values in by.items()
    }
    return result


def compare_all(data):
    main = compare(data, "FA")
    main["robust"] = (
        main["pp"] > 0 and main["p"] < 0.05 and min(main["by_pp"].values()) > 0
    )
    tests = {pair: compare(data, pair) for pair in SECONDARY}
    for key, value in holm({pair: r["p"] for pair, r in tests.items()}).items():
        tests[key]["holm"] = value
    return {"FA": main, **tests}


def check_design(p, screen):
    require(screen["cap"] == p["cap"] == 900_000_000, "cap")
    for item in (p, screen):
        for name, h in item["files"].items():
            path = (HERE.parent / name).resolve()
            require(
                path.is_relative_to(HERE.parent) and d.sha(path.read_bytes()) == h, name
            )
    for m in MODELS:
        for a in ARMS:
            c = p["config"][m][a]
            o = c["orchestration"]
            require(
                [c["model"], c["provider_only"][0]] == screen["models"][m]
                and o["cloud_slots"] == 1
                and o["allocation"]["max_model_calls"] == 6
                and c["max_cost_usd"] == 0.005
                and c["max_total_tokens"] == 32000
                and c["max_output_tokens"] == 1500
                and c["max_wall_seconds"] == 105
                and not c["learn"]
                and not c["provider_retries"]
                and not c["allow_web"]
                and c["swarm_evolution"] == (a == "F")
                and c["swarm_edge_mask"] == {"D": 1, "E": 3, "F": 3}.get(a, 0)
                and o["max_depth"] == (1 if a in "BCD" else 3),
                "policy",
            )


def screening(p):
    screen = read(HERE / "screen.json")
    check_design(p, screen)
    data = read(HERE / "public.json")
    held = read(HERE / "audit.json")
    order = sorted(data)
    random.Random(27361).shuffle(order)
    require(
        order == screen["order"] and len(data) == 71 and data.keys() == held.keys(),
        "cohort",
    )
    require(sum(len(x) for x in held.values()) == 743, "withheld count")
    reasons = {m: Counter() for m in MODELS}
    totals = Counter()
    cells = {}
    files = set()
    for k, example in data.items():
        require(len(held[k]) == example["held"] > 0, "panel")
        keys = [d.fingerprint(x[0]) for x in example["tests"] + held[k]]
        require(len(set(keys)) == len(keys), "overlapping cases")
        prompts = set()
        for m in MODELS:
            path = HERE / "seeds" / f"{k}-{m}.json"
            files.add(path)
            require(str(path.relative_to(HERE.parent)) in p["files"], "unlocked seed")
            v = read(path)
            u = v["usage"]
            prompts.add(v["request"])
            ok = u["status"] == "ok"
            require(
                v["task"] == k
                and v["model"] == m
                and len(v["passed"]) == len(example["tests"])
                and all(type(t) is bool for t in v["passed"])
                and (
                    not ok
                    or (
                        u["model"] == screen["models"][m][0]
                        and u["provider"].lower() == screen["models"][m][1]
                    )
                ),
                "seed",
            )
            reason = v["reason"]
            reasons[m][reason] += 1
            require((reason == "pass") == all(v["passed"]), "seed result")
            if reason == "eligible":
                require(ok and v["source"], "executable seed")
                cells[k, m] = dict(
                    example, seeds={m: v["source"]}, passed={m: v["passed"]}
                )
            cost = round(u["usd"] * 1e9)
            require(0 <= cost <= 1_500_000, "seed spending")
            totals.update(
                requests=1,
                tokens=u["tokens"],
                usd_e9=cost,
                failed=int(not ok),
                debit=cost if ok else 1_500_000,
            )
        require(len(prompts) == 1, "mismatched generation")
    require(files == set((HERE / "seeds").glob("*.json")), "seed files")
    require(totals["debit"] == p["seeds"], "seed accounting")
    rng = random.Random(301817)
    jobs = []
    for r in ("1", "2"):
        order = sorted(cells)
        rng.shuffle(order)
        for k, m in order:
            jobs.extend([k, m, a + r] for a in rng.sample(ARMS, 6))
    require(p["jobs"] == jobs and len(jobs) == 840, "order")
    return cells, dict(reasons={k: dict(v) for k, v in reasons.items()}, **totals)


def reconciliation(seal, p):
    path = HERE / "reconciliation.json"
    if not path.exists():
        return {}
    rec = read(path)
    for name, h in rec["files"].items():
        require(
            Path(name).name == name and d.sha((HERE / name).read_bytes()) == h,
            "reconciliation file",
        )
    lost = rec["interrupted"]
    require(not set(lost).intersection(rec["closed"]), "duplicate slots")
    original = verified = p["seeds"] + len(lost) * 5_000_000
    for key, h in rec["closed"].items():
        require(seal.get(key) == h, "earlier receipt")
        path = HERE / "runs" / (key + ".json")
        row = read(path)
        v = row["usage"]
        original += (
            5_000_000
            if (
                v["failed_requests"]
                or v["cost_estimated"]
                or len(row["actors"]) != v["calls"]
            )
            else round(v["cost"] * 1e9)
        )
        verified += closed_debit(path, row)
    require(
        verified == rec["verified"]
        and original == rec["original"]
        and verified + 5_000_000 <= p["cap"] < original + 5_000_000,
        "reconciliation",
    )
    for key, item in lost.items():
        require(
            key in seal
            and item["status"] == "interrupted"
            and item["marker_sha256"] == d.sha(b"")
            and item["reservation"] == 5_000_000,
            "interrupted slot",
        )
    return lost


def rows():
    p = read(HERE / "plan.json")
    cells, generation = screening(p)
    seal = read(HERE / "seal.json")
    require(
        set(seal)
        == {x.stem for x in (HERE / "runs").glob("*.json")}
        == {"-".join(j) for j in p["jobs"]},
        "seal coverage",
    )
    lost = reconciliation(seal, p)
    grades = read(HERE / "grades.json")
    sources = defaultdict(set)
    tasks = defaultdict(set)
    out = {}
    for k, m, label in p["jobs"]:
        a, r = label
        key = f"{k}-{m}-{label}"
        path = HERE / "runs" / (key + ".json")
        raw = path.read_bytes()
        require(seal[key] == d.sha(raw), "receipt digest")
        row = json.loads(raw)
        item = cells[k, m]
        require(
            row["job"] == [k, m, label]
            and row["seed"] == d.fingerprint(item["seeds"][m]),
            "fork",
        )
        if key in lost:
            require(lost[key] == row, "interrupted record")
            continue
        tasks[k, m].add(row["task"])
        alias = ALIASES[a]
        cfg = {m: {alias: p["config"][m][a]}}
        try:
            v = d.measures(row, k, m, alias, item, cfg, grades, sources)
            v.update(decisions(row, "single" if a == "A" else "deferred"))
            v.update(lineage(row, grades[k], v["strict"]))
        except ValueError as exc:
            raise ValueError(f"{key} {exc}") from exc
        require(not row["history"] or a == "B", "shared history")
        require(
            all(
                actor.startswith("mind-") and 0 < size <= 1600 and len(h) == 64
                for actor, size, h in row["history"]
            ),
            "history envelope",
        )
        require(v["maxdepth"] <= cfg[m][alias]["orchestration"]["max_depth"], "depth")
        v["plan_event"] = int(row["events"].get("joint-plan", 0) > 0)
        v["outcome_event"] = int(row["events"].get("joint-outcome", 0) > 0)
        v["evolution_event"] = int(row["events"].get("evolution-choice", 0) > 0)
        require(not v["evolution_event"] or a == "F", "evolution disabled")
        v["interrupted"] = 0
        v["history"] = int(bool(row["history"]))
        v["history_attempts"] = len(row["history"])
        v["parent_exposed"] = int(v["parent"] > 0)
        v["local_refusal"] = int(local_refusal(row))
        v["debit"] = closed_debit(path, row)
        v["original_reservation"] = (
            5_000_000
            if v["estimated"] or v["failed_requests"] or v["requests"] != v["calls"]
            else v["usd_e9"]
        )
        out[k, m, a, r] = v
    for item in lost.values():
        k, m, label = item["job"]
        v = {field: 0 for field in next(iter(out.values()))}
        v.update(n=1, interrupted=1, debit=5_000_000, original_reservation=5_000_000)
        out[k, m, label[0], label[1]] = v
    require(len(out) == len(p["jobs"]), "trajectory coverage")
    require(all(len(s) == 1 for s in tasks.values()), "unmatched tasks")
    require(
        set(sources) == set(grades)
        and all(set(grades[k]) == ids for k, ids in sources.items()),
        "grade coverage",
    )
    return generation, out


def render(data):
    buf = io.StringIO()
    seal = read(HERE / "seal.json")
    writer = csv.writer(buf, lineterminator="\n")
    fields = sorted(next(iter(data.values())))
    writer.writerow(
        [
            "exercise",
            "endpoint",
            "arm",
            "round",
            "seed_sha256",
            "final_sha256",
            "receipt_sha256",
            *fields,
        ]
    )
    for (k, m, a, r), v in sorted(data.items()):
        key = f"{k}-{m}-{a}{r}"
        row = read(HERE / "runs" / (key + ".json"))
        writer.writerow(
            [
                k,
                m,
                a,
                r,
                row["seed"],
                row.get("final"),
                seal[key],
                *(v[f] for f in fields),
            ]
        )
    return buf.getvalue().encode()


def report():
    generation, data = rows()
    summary = {}
    for name in ("all", *MODELS, "1", "2"):
        summary[name] = {
            arm: d.describe(
                [
                    v
                    for (_, m, a, r), v in data.items()
                    if a == arm and name in ("all", m, r)
                ]
            )
            for arm in ARMS
        }
    totals = {
        k: generation[k] + sum(v[k] for v in summary["all"].values())
        for k in ("requests", "tokens", "usd_e9", "debit")
    }
    totals["original_reservation"] = generation["debit"] + sum(
        v["original_reservation"] for v in summary["all"].values()
    )
    totals["interrupted"] = sum(v["interrupted"] for v in summary["all"].values())
    require(totals["debit"] <= 900_000_000, "overspent")
    return {
        "screen": generation,
        "summary": summary,
        "contrasts": compare_all(data),
        "physical": totals,
        "sources": sum(map(len, read(HERE / "grades.json").values())),
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["csv"]:
        sys.stdout.buffer.write(render(rows()[1]))
    else:
        print(json.dumps(report(), sort_keys=True, indent=2))
