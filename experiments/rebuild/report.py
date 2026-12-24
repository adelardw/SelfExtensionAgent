"""Verify the frozen paired experiment using saved telemetry only."""

import json
from collections import Counter

from .run import HERE, ROOT, manifest


def read(path):
    return json.loads(path.read_text())


def require(ok, label):
    if not ok:
        raise ValueError(label)


def summarize(folder, spec):
    require(spec == read(folder / "manifest.json"), "manifest drift")
    pairs = []
    count = Counter()
    for case, r, m, arms in spec["jobs"]:
        rows = {}
        caps = []
        for i, arm in enumerate(arms):
            key = f"{case}-{r}-{m}-{arm}"
            row = read(folder / (key + ".json"))
            require(
                (folder / (key + ".started")).exists() and row["second"] == bool(i), key
            )
            cfg = spec["configs"][2 * m + (arm == "rebuild")]
            require(cfg["swarm_rebuild"] == (arm == "rebuild"), key)
            caps.append({k: v for k, v in cfg.items() if k != "swarm_rebuild"})
            rows[arm] = row
            count[arm + "_runs"] += 1
            if "usage" not in row:
                require(row.get("error") and not row["solved"], key)
                count["missing_usage"] += 1
                continue
            require(
                (row["case"], row["model"], row["arm"], row["rep"])
                == (case, cfg["model"], arm, r),
                key,
            )
            u = row["usage"]
            within = (
                len(row["admitted"]) <= cfg["max_turns"]
                and u["tokens"] <= cfg["max_total_tokens"]
                and row["seconds"] <= cfg["max_wall_seconds"]
                and u["cost"] <= cfg["max_cost_usd"]
            )
            solved = (
                within
                and row["status"] == "done"
                and row["registered"]
                and row["public"]
                and row["hidden"]
                and not row["error"]
            )
            require(
                row["solved"] == solved
                and row["within"] == within
                and row["peak"] <= 1,
                key,
            )
            require(arm == "rebuild" or not row["reconstruction"], key)
            count[arm + "_solved"] += int(solved)
            count[arm + "_false_done"] += int(
                row["status"] == "done" and not row["hidden"]
            )
            count[arm + "_tokens"] += u["tokens"]
            count["estimated_cost"] += int(u["cost_estimated"])
            count["within"] += int(within)
            count["replayed"] += len(row["replay"])
            for field in ("tokens", "cost", "calls"):
                count[field] += u[field] - sum(p[field] for p in row["replay"])
        require(caps[0] == caps[1], case)
        a, b = rows["prior"], rows["rebuild"]
        matched = bool(
            a.get("initial")
            and a.get("checked")
            and b.get("checked")
            and a.get("first_ok") == b.get("first_ok")
            and a.get("witness") == b.get("witness")
            and a.get("initial") == b.get("initial")
            and not (a["diverged"] or b["diverged"])
        )
        triggered = bool(b["reconstruction"])
        outcome = (
            "tie" if a["solved"] == b["solved"] else "win" if b["solved"] else "loss"
        )
        count["all_" + outcome] += 1
        count["matched"] += int(matched)
        count["triggered"] += int(triggered)
        if matched and not a["first_ok"]:
            count["failed_" + outcome] += 1
            if a["witness"]:
                count["witness_" + outcome] += 1
        for kind, data in b["reconstruction"]:
            count[data.get("outcome", kind)] += 1
        pairs.append(
            {
                "id": f"{case}-{r}-{m}",
                "matched": matched,
                "first_ok": a.get("first_ok"),
                "witness": a.get("witness"),
                "triggered": triggered,
                "prior": a["solved"],
                "rebuild": b["solved"],
            }
        )
    count["cost"] = round(count["cost"], 8)
    return {"summary": dict(count), "pairs": pairs}


if __name__ == "__main__":
    from unittest.mock import patch

    from experiments.discovery import run

    from . import run as trial

    with patch.multiple(
        run,
        TASKS=trial.TASKS,
        reference=trial.reference,
        generate=trial.generate,
        config=trial.config,
    ):
        cfg = json.loads(json.dumps(manifest()))
    from experiments.collective_runtime.audit import undo
    from src.harness.recovery import fingerprint
    from src.security.integrity import source_hashes

    cfg["version"] = fingerprint(undo(source_hashes(), "rebuild/second"))
    require(cfg["version"] == read(ROOT / "versions.json")["after"], "wrong runtime")
    print(json.dumps(summarize(HERE, cfg), indent=2))
