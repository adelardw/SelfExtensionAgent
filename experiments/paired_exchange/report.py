"""Reconstruct the planner packets and paired comparisons, offline and read-only."""

import asyncio
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.field_trial.analysis import sign_test

from . import alignment, channels
from . import run as r
from .finite import resolve


def check(ok, where):
    if not ok:
        raise ValueError(f"Trial mismatch: {where}")


def read(path):
    return json.loads(path.read_text())


def inventory(root, jobs):
    expected = {f"{k}-{i}" for k, i, _ in jobs}
    check(len(expected) == len(jobs), root.name)
    for pattern in ("*-*.json", "*.started"):
        check({p.stem for p in root.glob(pattern)} == expected, root.name)


def usage(rows):
    return {
        "calls": sum(z["calls"] for z in rows),
        "tokens": sum(z["tokens"] for z in rows),
        "usd": round(sum(z["cost"] for z in rows), 10),
        "estimated": sum(z["cost_estimated"] for z in rows),
        "errors": dict(Counter(z["error"] for z in rows if z["error"])),
        "providers": dict(sum((Counter(z["endpoints_used"]) for z in rows), Counter())),
    }


def within(rows, config, wall):
    return sum(z["seconds"] for z in rows) <= wall and all(
        z["calls"] == 1
        and z["failed_requests"] == 0
        and 0 <= z["tokens"] <= config["max_total_tokens"]
        and 0 <= z["cost"] <= config["max_cost_usd"]
        and z["seconds"] >= 0
        for z in rows
    )


def compare(outcomes, left, right):
    delta = {
        (k, i): int(ok) - int(outcomes[right][k, i])
        for (k, i), ok in outcomes[left].items()
    }
    sizes = Counter(delta.values())
    tasks, models = Counter(), Counter()
    for (k, i), d in delta.items():
        tasks[k] += d
        models[r.MODELS[i]] += d
    return {
        "wins": sizes[1],
        "ties": sizes[0],
        "losses": sizes[-1],
        "task_sign_p": sign_test(tasks.values()),
        "model_delta": dict(models),
        "different": {f"{k}-{i}": d for (k, i), d in delta.items() if d},
    }


def summary(outcomes, costs, physical):
    return {
        "physical": usage(physical),
        "arms": {
            arm: {
                "exact": sum(ok.values()),
                "blocks": len(ok),
                "by_model": {
                    m: sum(y for (_, j), y in ok.items() if j == i)
                    for i, m in enumerate(r.MODELS)
                },
                **usage(costs[arm]),
            }
            for arm, ok in outcomes.items()
        },
    }


async def trial(manifest):
    records, jobs = r.design()
    inventory(r.DATA, jobs)
    scores = read(r.DATA / "scores.json")
    check(set(scores) == {f"{k}-{i}" for k, i, _ in jobs}, "scores")
    physical, exposure, public = [], Counter(), Counter()
    costs, outcomes = defaultdict(list), defaultdict(dict)
    lost = []
    failure_pairs = Counter()
    for k, i, order in jobs:
        name = f"{k}-{i}"
        raw = read(r.DATA / f"{name}.json")
        check((raw["task"], raw["index"], raw["order"]) == (k, i, order), name)
        record, seeds, opts = records[k], raw["seeds"], raw["options"]
        check(
            len(seeds) == 2
            and all(
                z["input"] == r.digest(r.messages(record, j, {}))
                for j, z in enumerate(seeds)
            ),
            name,
        )
        early = any(z["failed"] == [] for z in seeds)
        packet = {} if early else await r.plan(record, seeds)
        check(raw["exposure"] == sorted(packet), name)
        exposure["early" if early else "+".join(sorted(packet)) or "none"] += 1
        routing = {}
        if not early:
            a, b = (z["failed"] for z in seeds)
            if a is None or b is None:
                failure_pairs["missing"] += 1
            elif set(a) == set(b):
                failure_pairs["equal"] += 1
            elif set(a) < set(b) or set(b) < set(a):
                failure_pairs["nested"] += 1
            else:
                failure_pairs["complementary"] += 1
            for a in order:
                info = {key: v for key, v in packet.items() if a in (key, "auto")}
                routing[a] = r.digest(info)
                check(
                    opts[routing[a]]["input"] == r.digest(r.messages(record, 2, info)),
                    name,
                )
        check(raw["arms"] == routing and set(opts) == set(routing.values()), name)
        rows = seeds + list(opts.values())
        physical.extend(rows)
        score = scores[name]
        check(
            score["hash"] == r.digest(raw)
            and set(score)
            == {"hash", *(z["input"] for z in rows if z["failed"] == [])},
            name,
        )
        check(all(type(v) is bool for key, v in score.items() if key != "hash"), name)
        for arm in ("first", "pair", *r.ARMS):
            path = seeds[:1] if arm == "first" else seeds.copy()
            if arm in routing:
                path.append(opts[routing[arm]])
            costs[arm].extend(path)
            check(
                len(path) <= manifest["limits"]["attempts"]
                and within(path, r.CONFIG, manifest["limits"]["wall"]),
                name,
            )
            selected = next((z for z in path if z["failed"] == []), None)
            public[arm] += selected is not None
            ok = selected is not None and score[selected["input"]]
            outcomes[arm][k, i] = ok
            if arm == "pair" and not ok and any(score.get(z["input"]) for z in path):
                lost.append(name)
    result = summary(outcomes, costs, physical)
    for arm, ok in outcomes.items():
        result["arms"][arm].update(
            public=public[arm],
            by_dataset={
                d: sum(v for (k, _), v in ok.items() if k.startswith(d + "_"))
                for d in ("HumanEval", "Mbpp")
            },
        )
    primary = compare(outcomes, "auto", "independent")
    by_dataset = [
        x["by_dataset"] for x in (result["arms"]["auto"], result["arms"]["independent"])
    ]
    primary["criterion_met"] = (
        primary["task_sign_p"] < 0.05
        and min(primary["model_delta"].values()) > 0
        and all(n > by_dataset[1][d] for d, n in by_dataset[0].items())
    )
    result.update(
        primary=primary,
        exposure=dict(exposure),
        missed_second=lost,
        failure_pairs=dict(failure_pairs),
        supplementary=sum(
            len(r.tasks.inputs(v, True)) - len(v["base_input"])
            for v in records.values()
        ),
    )
    return result


async def control(module, manifest):
    targets, jobs = module.design()
    inventory(module.DATA, jobs)
    meta = read(module.DATA / "manifest.json")
    scripts = {
        **manifest["scripts"],
        "channels": r.digest(Path(channels.__file__).read_text()),
    }
    if module is alignment:
        scripts["alignment"] = r.digest(Path(module.__file__).read_text())
    for key, value in {
        "tasks": targets,
        "jobs": jobs,
        "config": channels.CFG,
        "models": r.MODELS,
        "code": manifest["code"],
        "scripts": scripts,
    }.items():
        check(meta[key] == json.loads(json.dumps(value)), key)
    physical, outcomes, costs = [], defaultdict(dict), defaultdict(list)
    decoded = 0
    for target in targets:
        packets = await channels.packets(target)
        peer = packets["peer"]["peer"]
        n = len(target)
        # Disjoint exact equality probes, with complete contrast (<8 indices).
        universe = set(range(n))
        check(
            n <= 8 and not set(peer["peer_passes"]).intersection(peer["preserve"]),
            target,
        )
        probes = [
            ("0" * n, universe - set(peer["preserve"])),
            ("1" * n, universe - set(peer["peer_passes"])),
        ]
        check(
            [sorted(bad) for _, bad in probes]
            == [packets["central"][f"failed_{x}"] for x in "AB"],
            target,
        )
        decoded += "".join(resolve("012", n, probes)) == target
    for j, i, order in jobs:
        rows = read(module.DATA / f"{j}-{i}.json")
        check(set(rows) == set(order) == set(module.ARMS), j)
        packets = await module.packets(targets[j])
        for a, z in rows.items():
            msg = [
                {"role": "system", "content": module.SYSTEM},
                {"role": "user", "content": json.dumps(packets[a])},
            ]
            check(
                z["input"] == r.digest(msg) and within([z], channels.CFG, 60), (j, i, a)
            )
            outcomes[a][j, i] = z["answer"] == targets[j] and not z["error"]
            physical.append(z)
            costs[a].append(z)
    result = summary(outcomes, costs, physical)
    result.update(decoded=decoded, targets=len(targets))
    if module is alignment:
        result["table_vs_sets"] = compare(outcomes, "table", "sets")
    return result


async def report():
    from experiments.collective_runtime.audit import paired_version

    manifest = r.manifest()
    manifest["code"] = r.digest(paired_version(r.source_hashes()))
    check(
        read(r.DATA / "manifest.json") == json.loads(json.dumps(manifest)),
        "trial manifest",
    )
    return {
        "trial": await trial(manifest),
        "channels": await control(channels, manifest),
        "alignment": await control(alignment, manifest),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(report()), sort_keys=True, indent=2))
