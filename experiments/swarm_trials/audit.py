"""Offline accounting from raw records. Never execute model output in the report generator."""

import hashlib
import json
from math import comb
from pathlib import Path
from statistics import median

from .run import ARMS, SUITES, outage

ROOT = Path(__file__).parent


def read(path):
    return json.loads(path.read_text())


def paired(rows, baseline):
    """Two-sided exact sign test on discordant pairs, no pooling across versions."""
    groups = {
        arm: {r["case"]: r["accepted"] for r in rows if r["arm"] == arm}
        for arm in ("adaptive", baseline)
    }
    proposed, reference = groups["adaptive"], groups[baseline]
    assert proposed.keys() == reference.keys()
    wins = [c for c in proposed if proposed[c] and not reference[c]]
    losses = [c for c in proposed if reference[c] and not proposed[c]]
    n = len(wins) + len(losses)
    tail = sum(comb(n, k) for k in range(min(len(wins), len(losses)) + 1))
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(proposed) - n,
        "p": min(1.0, 2 * tail / 2**n),
    }


def campaign(folder):
    if not __debug__:
        raise RuntimeError("Run the audit with assertions enabled")
    manifest = read(folder / "manifest.json")
    scores = read(folder / "scores.json")
    plan = [tuple(row) for row in manifest["plan"]]
    settings = manifest["settings"]
    assert len(set(plan)) == len(plan) and len(plan) == len(scores)
    assert set(plan) == {
        (case, stage, a) for case, stage in SUITES[manifest["suite"]] for a in ARMS
    }
    assert set(settings) == set(ARMS)
    common = []
    for arm, cfg in settings.items():
        s = dict(cfg)
        assert s.pop("swarm_search") == ("off" if arm == "solo" else arm)
        assert s.pop("max_delegates") == int(arm != "solo")
        s["orchestration"] = dict(s["orchestration"])
        assert s["orchestration"].pop("max_nodes") == (1 if arm == "solo" else 7)
        common.append(s)
    assert all(s == common[0] for s in common)
    assert manifest["cap"] == round(len(plan) * common[0]["max_cost_usd"], 4)
    rows = []
    for (case, stage, arm), score in zip(plan, scores, strict=True):
        row = read(folder / f"{case}-{stage}-{arm}.json")
        assert (
            (case, stage, arm)
            == (row["case"], row["stage"], row["arm"])
            == (score["case"], score["stage"], score["arm"])
        )
        assert (
            row["source_hash"]
            == score["sha256"]
            == hashlib.sha256(row["source"].encode()).hexdigest()
        )
        assert score["passed"] == (
            score["artifact"] and row["public"] and row["status"] == "done"
        )
        u = row["usage"]
        b = row["budget"]
        cfg = settings[arm]
        assert u["model"] == cfg["model"] and 0 <= u["cost"] <= cfg["max_cost_usd"]
        assert (
            u["tokens"] == u["tokens_in"] + u["tokens_out"]
            and 0 <= u["cached_tokens"] <= u["tokens_in"]
        )
        assert (
            b["limit"] == cfg["max_total_tokens"] and row["domain"] == score["domain"]
        )
        assert (
            u["tokens"] <= b["accounted"] <= cfg["max_total_tokens"]
            and not b["reserved"]
        )
        assert u["calls"] <= len(row["admissions"]) <= b["call_limit"]
        assert b["call_limit"] == cfg["orchestration"]["allocation"]["max_model_calls"]
        assert (
            b["main_floor"] == cfg["orchestration"]["allocation"]["integration_calls"]
        )
        assert b["auxiliary_calls"] + b["main_floor"] <= b["call_limit"]
        assert (
            b["main_calls"] + b["auxiliary_calls"] <= b["call_limit"]
            and not b["provider_bound_overruns"]
        )
        obs = row["trace"]
        # This benchmark has one public check and no independent editing branches.
        if arm == "solo":
            assert not obs and not b["auxiliary_calls"]
        previews, changed = {}, []
        for event in obs:
            if event["text"] == "preview" and event["ok"]:
                previews[event["digest"]] = event["actor"]
            if event.get("replaced"):
                assert event["text"] == "selection" and event["selected"] in previews
                assert previews[event["selected"]] != "main"
                changed.append(event["selected"])
        all_branches = [e for e in obs if e["text"] == "branch"]
        children = {e["actor"] for e in all_branches if e["parent"] != "main"}
        selected = score["passed"] and row["source_hash"] in changed
        origin = previews[row["source_hash"]] if selected else None
        if origin is not None:
            assert origin in {e["actor"] for e in all_branches} or any(
                (e["text"] == "local-proof" and origin.startswith("lean-"))
                or (e["text"] == "crossover" and e["actor"] == origin)
                for e in obs
            )
        rows.append(
            dict(
                row,
                accepted=score["passed"],
                changed_by_search=bool(changed),
                selected_pass=selected,
                origin=origin,
                previews=sum(e["text"] == "preview" for e in obs),
                nested_win=origin in children,
                workers=len(all_branches),
                outage=outage(row),
            )
        )
    usable = not any(r["outage"] for r in rows)
    return {
        "eligible": usable,
        "rows": len(rows),
        "adaptive_vs": {a: paired(rows, a) for a in ("solo", "flat")}
        if usable
        else None,
        "arms": {a: summarize([r for r in rows if r["arm"] == a]) for a in ARMS},
    }


def summarize(rows):
    return {
        "n": len(rows),
        "public": sum(r["public"] for r in rows),
        "passed": [r["case"] for r in rows if r["accepted"]],
        "outages": sum(r["outage"] for r in rows),
        "no_workers": sum(not r["workers"] for r in rows),
        "solo_passes": [r["case"] for r in rows if r["accepted"] and not r["workers"]],
        "selected_passes": [r["case"] for r in rows if r["selected_pass"]],
        "accepted_replacements": {r["case"]: r["origin"] for r in rows if r["origin"]},
        "nested_passes": [r["case"] for r in rows if r["nested_win"]],
        "branches": sum(r["workers"] for r in rows),
        "previews": sum(r["previews"] for r in rows),
        "admissions": sum(len(r["admissions"]) for r in rows),
        "promoted": sum(r["changed_by_search"] for r in rows),
        "median_seconds": median(r["elapsed"] for r in rows),
        "tokens": sum(r["usage"]["tokens"] for r in rows),
        "reasoning": sum(r["usage"]["reasoning_tokens"] for r in rows),
        "uncached_input": sum(
            r["usage"]["tokens_in"] - r["usage"]["cached_tokens"] for r in rows
        ),
        "calls": sum(r["usage"]["calls"] for r in rows),
        "cost_usd": round(sum(r["usage"]["cost"] for r in rows), 8),
        "estimated": sum(r["usage"]["cost_estimated"] for r in rows),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                f.name: campaign(f)
                for f in sorted(ROOT.iterdir())
                if (f / "scores.json").is_file()
            },
            indent=2,
        )
    )
