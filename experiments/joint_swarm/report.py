"""Recompute paired comparisons and exposure from one frozen block at a time."""

import json
from collections import Counter

from . import run as r


def load(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent {label}")


def report(protocol=r):
    manifest = load(r.ROOT / "manifest.json")
    from experiments.collective_runtime.audit import joint_version

    expected = protocol.manifest()
    expected["sources"] = r.field.core.fingerprint(
        joint_version(r.field.core.source_hashes())
    )
    require(manifest == json.loads(json.dumps(expected)), "manifest")
    scores = load(r.ROOT / "scores.json")
    receipts = {(x["case"], x["model"], x["arm"]): x for x in scores["rows"]}
    jobs = [tuple(job) for row in manifest["order"] for job in row]
    require(
        set(jobs) == set(receipts)
        and len(jobs)
        == len(receipts)
        == len(scores["rows"])
        == len(r.CASES) * len(r.MODELS) * len(r.ARMS),
        "assignments",
    )
    runs = []
    observed = []
    config = manifest["config"]
    for by_arm in config.values():
        reference = by_arm["previous"]
        require(
            {**reference, "swarm_coevolution": True} == by_arm["recursive"]
            and not reference["swarm_coevolution"],
            "ablation",
        )
        for arm in r.ARMS:
            cfg = by_arm[arm]
            require(
                (
                    cfg["max_total_tokens"],
                    cfg["max_cost_usd"],
                    cfg["max_wall_seconds"],
                    cfg["orchestration"]["allocation"]["max_model_calls"],
                )
                == (64000, 0.009, 320, 12),
                "budget",
            )

    for key in jobs:
        path = r.repair.path_for(*key)
        a = load(path)
        v = receipts[key]
        require(tuple(a[k] for k in ("case", "model", "arm")) == key, path.name)
        require(v["hash"] == r.field.core.fingerprint(a), path.name)
        within = r.repair.analysis.within(a)
        require(
            v["over_budget"] == (not within)
            and v["public"] == a["public"]
            and v["tokens"] == a["usage"]["tokens"]
            and v["cost"] == a["usage"]["cost"]
            and v["domain"] == r.CASES[a["case"]].domain
            and v["stop"] == a["stop"],
            "receipt totals",
        )
        require(
            v["ok"]
            == (v["artifact"] and a["status"] == "done" and a["public"] and within),
            "endpoint",
        )
        events = a["events"]
        plans = [e for e in events if e["kind"] == "joint-plan"]
        require(not plans or a["arm"] == "recursive", "control contamination")
        if a["arm"] == "recursive":
            observed.extend(events)
        runs.append(
            dict(
                case=a["case"],
                model=a["model"],
                arm=a["arm"],
                stop=a["stop"],
                domain=r.CASES[a["case"]].domain,
                finished=a["status"] == "done",
                artifact=v["artifact"],
                ok=v["ok"],
                public=a["public"],
                within=within,
                elapsed=a["seconds"],
                delegated=any(x != "main" for x in a["actors"]),
                planned=bool(plans),
                peer=any(
                    e["kind"] == "recursive-group" and e.get("peer") for e in events
                ),
                nested_dispatch=any(
                    e["kind"] == "recursive-group" and e["level"] > 1 for e in events
                ),
                nested_considered=any(
                    e["kind"] == "recursive-topology" and e["parent"] != "main"
                    for e in events
                ),
                worker_plan=any(e["role"] not in ("owner", "group") for e in plans),
                nested=any(e["parent"] != "main" for e in plans),
                history=any(e["team"] for e in plans),
                local=any(e["local"] for e in plans),
                subgroup=any(e["group"] and e["parent"] != "main" for e in plans),
                signals=sum(e["kind"] == "joint-outcome" for e in events),
                probes=sum(e["kind"] == "joint-stability" for e in events),
                **{
                    k: a["usage"][k]
                    for k in (
                        "calls",
                        "tokens",
                        "cost",
                        "failed_requests",
                        "truncated_outputs",
                    )
                },
            )
        )

    def aggregate(xs):
        sums = {
            k: round(sum(x[k] for x in xs), 8)
            for k, v in xs[0].items()
            if isinstance(v, (int, float))
        }
        return dict(
            n=len(xs),
            **sums,
            stops=Counter(x["stop"] for x in xs),
            false_public=sum(x["public"] and not x["artifact"] for x in xs),
            unfinished_correct=sum(x["artifact"] and not x["finished"] for x in xs),
        )

    paired = {arm: r.repair.analysis.compare(runs, arm) for arm in r.ARMS[:2]}
    require(paired == scores["paired"], "paired analysis")
    return {
        "manifest": r.field.core.fingerprint(manifest),
        "decisions": {
            "role_plans": Counter(
                e["role"] for e in observed if e["kind"] == "joint-plan"
            ),
            "deltas": Counter(
                e["outcome"] for e in observed if e["kind"] == "repair-delta"
            ),
            "recovery_order": Counter(
                e["method"] for e in observed if e["kind"] == "joint-recovery"
            ),
            "signals": Counter(
                e["outcome"] for e in observed if e["kind"] == "joint-outcome"
            ),
            "plans": {
                role: Counter(
                    "".join(map(str, e["genome"]))
                    for e in observed
                    if e["kind"] == "joint-plan" and e["role"] == role
                )
                for role in ("owner", "group", "repair", "reason", "implement")
            },
        },
        "scores": r.field.core.fingerprint(scores),
        "all": aggregate(runs),
        "paired": paired,
        "arms": {k: aggregate([x for x in runs if x["arm"] == k]) for k in r.ARMS},
        "models": {
            m: {
                k: aggregate([x for x in runs if x["arm"] == k and x["model"] == m])
                for k in r.ARMS
            }
            for m in r.MODELS
        },
        "rows": runs,
    }


if __name__ == "__main__":
    import argparse

    from . import delivery

    parser = argparse.ArgumentParser()
    parser.add_argument("--delivery", action="store_true")
    protocol = delivery if parser.parse_args().delivery else r
    with protocol.study():
        print(json.dumps(report(protocol), indent=2, sort_keys=True))
