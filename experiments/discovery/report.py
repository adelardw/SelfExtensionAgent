"""Audit only saved assignments. This module cannot call a model."""

import json
from collections import Counter
from pathlib import Path

from src.harness.recovery import fingerprint

HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_text())


def check(ok, key):
    if not ok:
        raise ValueError(f"Bad receipt: {key}")


def stats(rows):
    return {
        "n": len(rows),
        "done": sum(r.get("status") == "done" for r in rows),
        "solved": sum(r["solved"] for r in rows),
        "public": sum(bool(r.get("public")) for r in rows),
        "false_done": sum(
            r.get("status") == "done" and r.get("hidden") is False for r in rows
        ),
        "within": sum(bool(r.get("within")) for r in rows),
        "tested": sum("experiment-panel" in r.get("experiments", []) for r in rows),
        "witness_runs": sum(
            "experiment-confirmed" in r.get("experiments", []) for r in rows
        ),
        "events": dict(Counter(e for r in rows for e in r.get("experiments", []))),
        "actions": dict(
            Counter(
                name + "-" + tag for r in rows for name, tag in r.get("actions", [])
            )
        ),
        "errors": dict(
            Counter(
                err
                for r in rows
                for err in [r.get("error"), *[x[1] for x in r.get("problems", [])]]
                if err
            )
        ),
        "tokens": sum(r.get("usage", {}).get("tokens", 0) for r in rows),
        "calls": sum(r.get("usage", {}).get("calls", 0) for r in rows),
        "estimated": sum(bool(r.get("usage", {}).get("cost_estimated")) for r in rows),
        "usd": round(sum(r.get("usage", {}).get("cost", 0) for r in rows), 8),
    }


def cohort(name):
    folder = HERE / name
    spec = read(folder / "manifest.json")
    version = read(HERE / "compat" / "versions.json")
    check(
        spec["version"]
        == version["after" if name in {"early", "extensions"} else "before"],
        name,
    )
    check(spec["script"] == fingerprint((HERE / "run.py").read_text()), name)
    for k, path in [
        ("script_transport", "transport.py"),
        ("script_early", "early.py"),
        ("script_extensions", "extensions.py"),
        ("observer", "transport.py"),
    ]:
        if k in spec:
            check(spec[k] == fingerprint((HERE / path).read_text()), path)
    for path, sha in spec["drivers"].items():
        check(sha == fingerprint((HERE.parent / path).read_text()), path)
    check(
        len(spec["jobs"])
        == {"trial": 24, "transport": 6, "early": 16, "extensions": 8}[name],
        name,
    )
    pairs = {}
    for job, cfg in zip(spec["jobs"], spec["configs"], strict=True):
        case, rep, m, arm = job
        path = folder / f"{case}-{rep}-{m}-{arm}.json"
        check(path.with_suffix(".started").exists(), job)
        row = read(path)
        key = (case, rep, m)
        entry = pairs.setdefault(
            key, {"caps": {k: v for k, v in cfg.items() if k != "swarm_discovery"}}
        )
        check(
            arm not in entry
            and cfg == {**entry["caps"], "swarm_discovery": arm == "search"},
            job,
        )
        entry[arm] = row
        if "usage" not in row:
            check(row.get("error") and not row["solved"], job)
            continue
        check(
            [row["case"], row["rep"], row["model"], row["arm"]]
            == [case, rep, cfg["model"], arm],
            job,
        )
        u = row["usage"]
        within = (
            0 <= u["tokens"] <= cfg["max_total_tokens"]
            and 0 <= u["cost"] <= cfg["max_cost_usd"]
            and 0 <= row["seconds"] <= cfg["max_wall_seconds"]
            and len(row["admitted"]) <= cfg["max_turns"]
        )
        check(
            row["within"] == within
            and row["peak"] <= 1
            and (arm == "search" or not row["experiments"]),
            job,
        )
        check(
            row["solved"]
            == (
                row["status"] == "done"
                and row["public"]
                and row["registered"]
                and row["hidden"]
                and within
                and not row["error"]
            ),
            job,
        )
    check(len(list(folder.glob("*-*.json"))) == len(spec["jobs"]), name)
    result = {
        arm: stats([p[arm] for p in pairs.values()]) for arm in ("prior", "search")
    }
    result["pairs"] = dict(
        Counter(
            "tie"
            if p["search"]["solved"] == p["prior"]["solved"]
            else "win"
            if p["search"]["solved"]
            else "loss"
            for p in pairs.values()
        )
    )
    result["solved_by_model"] = {
        model: {
            arm: sum(
                p[arm]["solved"] for p in pairs.values() if p["caps"]["model"] == model
            )
            for arm in ("prior", "search")
        }
        for model in sorted({p["caps"]["model"] for p in pairs.values()})
    }
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {
                name: cohort(name)
                for name in ("trial", "transport", "early", "extensions")
            },
            indent=2,
        )
    )
