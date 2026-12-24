"""Audit the prospective execution separately from its later full-bank control."""

import json
from collections import Counter

if __package__:
    from .report import HERE, digest, read, require
else:
    from report import HERE, digest, read, require

OUT = HERE / "prospective"


def verify():
    plan = read(OUT / "plan.json")
    for f, sha in plan["files"].items():
        require(digest(HERE.parent / f) == sha, f)
    controls = read(OUT / "controls.json")
    for f in ["plan.json", "replication/plan.json"]:
        require(not set(controls).intersection(k for k, _ in read(f)["jobs"]), f)
    require(
        len(controls) == 50
        and len(plan["jobs"]) == 100
        and set(map(tuple, plan["jobs"]))
        == {(k, m) for k in controls for m in ("m3", "q9")},
        "assignment",
    )
    graded = read(OUT / "grades.json")
    seal = read(OUT / "seal.json")
    require(
        set(graded) == {k for k, g in controls.items() if g["control"] == ["ok", "ok"]},
        "controls",
    )
    require(
        set(seal) == {f"{k}-{m}.json" for k in graded for m in plan["models"]},
        "seal coverage",
    )
    require(len(list((OUT / "bank").iterdir())) == 6 * len(graded), "incomplete")
    bymodel = {m: Counter() for m in plan["models"]}
    changes = []
    for k, m in plan["jobs"]:
        s = bymodel[m]
        s["assigned"] += 1
        if k not in graded:
            s["invalid_reference"] += 1
            continue
        require(controls[k] == {**graded[k], "banks": {}}, "reference drift")
        s["gradable"] += 1
        key = f"{k}-{m}.json"
        path = OUT / "decisions" / key
        require(digest(path) == seal[key], "decision changed")
        decision = read(path)
        got = decision["winner"]
        count = len(decision["receipts"])
        require(
            1 <= count <= 3 and (count == 3 if got is None else count == got + 1),
            "prefix",
        )
        evidence = graded[k]["banks"][m]
        *rows, truth = evidence["classes"]
        require(len(rows) == 3 and truth and len(evidence["receipts"]) == 3, "panel")
        want = next((i for i, row in enumerate(rows) if row == truth), None)
        if got != want:
            changes.append([k, m, got, want])
        for i in range(3):
            p = OUT / "bank" / f"{k}-{m}-{i}.json"
            receipt = read(p)
            stage = "online" if i < count else "suffix"
            require(
                [receipt[x] for x in ("task", "model", "role", "stage")]
                == [k, m, i, stage],
                "stage",
            )
            require(digest(p) == evidence["receipts"][i], "grade receipt")
            if i < count:
                sha, status = decision["receipts"][i]
                require(digest(p) == sha, "decision receipt")
                s["status_drift"] += status != evidence["status"][i][0]
            u = receipt["usage"]
            require(
                u["tokens"] <= plan["limits"]["tokens"]
                and 0 <= u["usd"] <= plan["limits"]["usd"],
                "limit",
            )
            if u["status"] == "ok":
                ref, provider = plan["models"][m]
                require(
                    u["model"].startswith(ref) and u["provider"].lower() == provider,
                    "provider",
                )
            s[stage + "_requests"] += 1
            s[stage + "_tokens"] += u["tokens"]
            s[stage + "_usd_e9"] += round(u["usd"] * 1e9)
            s["api_" + u["status"]] += 1
        for label, winner in [("online", got), ("full", want), ("first", 0)]:
            if winner is None:
                s[label + "_abstain"] += 1
            elif rows[winner] == truth and evidence["held_matches"][winner]:
                s[label + "_strict"] += 1
            else:
                s[label + "_false"] += 1
        s["any_strict"] += any(
            r == truth and h
            for r, h in zip(rows, evidence["held_matches"], strict=True)
        )
    return {
        "by_model": bymodel,
        "changes": changes,
        "criterion": not changes
        and all(v["suffix_requests"] > 0 for v in bymodel.values()),
        "all": sum(bymodel.values(), Counter()),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
