"""Recompute interventions and distinguish a clamped selection from a delivered change."""

import json

from experiments.decision_trial.run import F

from . import genes
from .run import digest


def load(path):
    return json.loads(path.read_text())


def require(ok, what):
    if not ok:
        raise ValueError(what)


def audit():
    root = genes.ROOT
    plan = load(root / "plan.json")
    require(plan["script"] == digest(root.parent / "genes.py"), "controller")
    require(plan["kernel"] == load(root.parent / "versions.json")["after"], "kernel")
    require(
        plan["jobs"] == list(map(list, genes.jobs()))
        and plan["seeds"] == genes.seeds(),
        "membership",
    )
    for c, path in plan["parents"].items():
        require(digest(genes.source(c)) == path, "draft")
    for cfg in plan["configs"]:
        for bit in genes.BITS:
            require(cfg[bit] == cfg["swarm"], "different config")
        left, right = (json.loads(json.dumps(cfg[a])) for a in ("single", "swarm"))
        require(
            left["orchestration"].pop("max_nodes") == 1
            and right["orchestration"].pop("max_nodes") == 7
            and left == right,
            "baseline",
        )
    rows = []
    states = {}
    observations = {}
    labels = load(root / "grade.json")
    physical = {"tokens": 0, "calls": 0, "usd": 0, "failed_requests": 0}
    for c, m, a in genes.jobs():
        path = genes.path(root, c, m, a)
        row = load(path)
        rows.append(row)
        state = load(path.with_suffix(".state.json"))
        log = load(path.with_suffix(".plans.json"))
        require(states.setdefault(c, state) == state, "different state")
        seed = next(s for s in plan["seeds"] if s[0] == c)
        require(
            state["draft"] == seed[1] and row["initial"] == seed[2], "different draft"
        )
        require((row["case"], row["model_index"], row["arm"]) == (c, m, a), "identity")
        require(all(F(body) == k for k, body in row["candidates"].items()), "digest")
        first = row["previews"][0]
        require(
            first
            == {"actor": "main", "after_request": 0, "candidate": seed[1], "ok": False},
            "original failure",
        )
        changes = 0
        for e in log:
            if e["kind"] != "select":
                continue
            before, after = e["before"], e["after"]
            require(
                len(before) == len(after) == 7 and set(before + after) <= {0, 1}, "bits"
            )
            if before == after:
                continue
            require(
                a in genes.BITS
                and [i for i in range(7) if before[i] != after[i]]
                == [genes.BITS.index(a)]
                and after[genes.BITS.index(a)] == 0,
                "wrong intervention",
            )
            changes += 1
        u = row["usage"]
        require(u["model"] == plan["models"][m][0], "wrong model")
        for key in physical:
            physical[key] += u["cost" if key == "usd" else key]
        within = bool(
            row["budget"]
            and u["tokens"] <= 48000
            and u["cost"] <= 0.007
            and u["calls"] <= 6
            and len(row["packets"]) <= 6
            and row["peak"] <= 1
            and row["seconds"] <= 120
            and row["budget"]["accounted"] <= 48000
            and not row["budget"]["reserved"]
        )
        checks = labels["checks"][c]
        require(
            all(
                k in checks and type(checks[k]["ok"]) is bool for k in row["candidates"]
            ),
            "ungraded",
        )
        final = row["final"]
        verified = bool(final and final in row["candidates"] and checks[final]["ok"])
        ok = within and row["status"] == "done" and row["public"] and verified
        cell = observations.setdefault(f"{m}-{c}", {})
        cell[a] = {
            "changed": changes,
            "ok": ok,
            "within": within,
            "public": row["public"],
            "verified": verified,
            "workers": len(row["agents"]),
            "packets_filtered": sum(
                e["kind"] == "packet" and e["changed"] for e in log
            ),
            "tokens": u["tokens"],
            "calls": u["calls"],
        }
    require(F(rows) == labels["input"], "unmatched grades")
    physical["usd"] = round(physical["usd"], 9)
    return {"by_state": observations, "physical": physical}


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
