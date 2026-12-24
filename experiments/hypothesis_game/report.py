"""Audit all assigned jobs, including those which never needed a worker."""

import asyncio
import json
import sys
from collections import Counter

from experiments.collective_runtime.audit import undo
from experiments.diverse_swarm.report import audit, load, require

from .run import DATA, d, inputs, r


def report():
    result = audit(
        lambda h: undo(h, "case_witness"),
        feature="swarm_hypothesis_game",
        events_only={"hypothesis-assigned", "hypothesis-result"},
    )
    pair = result["comparisons"]["previous"]
    pair["met"] = (
        pair["release_sign_p"] < 0.05
        and min(pair["domain_delta"].values()) > 0
        and min(pair["model_delta"].values()) > 0
    )
    rows = load(DATA / "scores.json")["rows"]
    active = set()
    for arm, stats in result["arms"].items():
        group = [v for v in rows if v["arm"] == arm]
        stats["domains"] = {
            domain: sum(v["ok"] for v in group if v["domain"] == domain)
            for domain in ("swe", "ml", "lean")
        }
        stats["models"] = {
            m: sum(v["ok"] for v in group if v["model"] == m) for m in d.MODELS
        }
        stats["artifact"] = sum(v["artifact"] for v in group)
        stats["workers_by_outcome"] = delta = Counter()
        stats["unique_coverage"] = unique = Counter()
        stats["assignments"] = families = Counter()
        stats["actions"] = actions = Counter()
        stats["results"] = observed = Counter()
        stats["activations"] = 0
        stats["repeated_runs"] = 0
        stats["gain_runs"] = 0
        stats["compositions"] = 0
        stats["pair_evidence"] = evidence = Counter()
        for v in group:
            run = load(r.repair.path_for(v["case"], v["model"], arm))
            events = run["events"]
            outcomes = [e["outcome"] for e in events if e["kind"] == "repair-delta"]
            delta.update(outcomes)
            stats["repeated_runs"] += "repeat" in outcomes
            stats["gain_runs"] += any(
                x in {"passed", "more_checks", "fewer_failures"} for x in outcomes
            )
            assignments = [e for e in events if e["kind"] == "hypothesis-assigned"]
            stats["activations"] += bool(assignments)
            if assignments:
                active.add((v["case"], v["model"], arm))
            wave = []
            for event in events:
                if event["kind"] == "hypothesis-result":
                    wave.append(event["unique"])
                if event["kind"] == "recovery-result":
                    if len(wave) == 2:
                        require(event["action"] == "pair", "misaligned wave")
                        evidence[
                            "unknown" if None in wave else str(sum(x > 0 for x in wave))
                        ] += 1
                    wave = []
            families.update(e["family"] for e in assignments)
            stats["compositions"] += sum(
                e["kind"] == "repair-composition" for e in events
            )
            actions.update(
                e["action"] for e in events if e["kind"] == "recovery-result"
            )
            measured = [e for e in events if e["kind"] == "hypothesis-result"]
            observed.update(e["outcome"] for e in measured)
            unique.update(
                "unknown" if e["unique"] is None else str(e["unique"]) for e in measured
            )
            require(len(measured) <= len(assignments), "credit without assignment")
    pair["discordant"] = []
    for v in rows:
        if v["arm"] != "recursive":
            continue
        key = v["case"], v["model"]
        other = next(
            x for x in rows if x["arm"] == "previous" and (x["case"], x["model"]) == key
        )
        if v["ok"] != other["ok"]:
            pair["discordant"].append(
                {
                    "case": key[0],
                    "model": key[1],
                    "win": v["ok"],
                    "assigned": (*key, "recursive") in active,
                }
            )
    result["paired"] = pair
    del result["comparisons"]
    return result


if __name__ == "__main__":
    with inputs(), d.study():
        data = report()
        if sys.argv[1:] == ["--regrade"]:
            from experiments.diverse_swarm.regrade import replay

            asyncio.run(replay())
        else:
            print(json.dumps(data, indent=2, sort_keys=True))
