"""Audit aggregate claims with only the Python standard library. Never run proposals."""

import ast
import hashlib
import itertools
import json
from collections import Counter

if __package__:
    from .analyze import ROOT, read, summary
else:
    from analyze import ROOT, read, summary


def require(condition, where):
    if not condition:
        raise ValueError(where)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def grid(case, census):
    """Recover the independent worker axes of the complete cache product."""
    row = read(ROOT / "selection" / (case + "-pool.json"))
    asks = [e for e in row["events"] if e["kind"] == "ask"]
    names = asks[0]["targets"]
    axes = {k: [] for k in names}
    for name, ask in zip(row["used"], asks, strict=True):
        src = read(ROOT / "calls" / (name + ".json"))["source"]
        units = {n.name: ast.unparse(n) for n in ast.parse(src).body}
        for k in names:
            require(sha(json.dumps(units[k], ensure_ascii=False)) == ask["units"][k], k)
            axes[k].append(units[k])
    table = {}
    for idx in itertools.product(range(len(asks)), repeat=len(axes)):
        text = "\n\n".join(axis[i] for axis, i in zip(axes.values(), idx)) + "\n"
        table[idx] = sha(text)
    require(sorted(table.values()) == census["pools"]["pool"], "Incomplete product")
    stress = read(ROOT / "stress.json")
    require(
        set(stress) == {h for h in table.values() if census["grades"][h][1]},
        "Probe coverage",
    )
    require(all(v is False for v in stress.values()), "Sensitivity changed")
    passing = [idx for idx, h in table.items() if h in stress]
    require(
        set(passing) == set(itertools.product((2, 3), (0,), (1, 3))), "Changed witness"
    )
    print(
        "Passing worker triples (one-based)", [tuple(i + 1 for i in t) for t in passing]
    )
    for axis, k in enumerate(axes):
        for j, check in enumerate(("public", "strict")):
            signatures = [
                "".join(
                    str(census["grades"][h][j])
                    for idx, h in sorted(table.items())
                    if idx[axis] == i
                )
                for i in range(len(asks))
            ]
            print(case, k, check, len(set(signatures)), signatures)


def verify():
    report = summary()
    require(report == read(ROOT / "report.json"), "Primary report mismatch")
    replay = read(ROOT / "replay.json")
    require(len(replay) == 45, "Incomplete observer replay")
    checks_by_method = Counter()
    paper = (ROOT / "swarm.tex").read_text()
    for split in ("fresh", "development"):
        for arm, metrics in report[split]["arms"].items():
            fields = [
                "public",
                "strict",
                "attempts",
                "tokens",
                "checks",
                "feedback_bytes",
            ]
            parts = [arm.title()] + [format(metrics[k], ",") for k in fields]
            parts.append(format(metrics["usd"] * 1000, ".3f"))
            require(" & ".join(parts) in paper, "Paper table mismatch: " + arm)
        print(split, report[split]["cases"])
        counts, fixed, failures = Counter(), Counter(), {}
        for case in report[split]["cases"]:
            c = read(ROOT / "census" / (case + ".json"))
            g = c["grades"]
            require(set(g) == set().union(*c["pools"].values()), "Census coverage")
            require(
                all(v in ([0, 0], [1, 0], [1, 1]) for v in g.values()), "Invalid grade"
            )
            counts["union"] += len(g)
            for arm, pool in [
                ("solo", "solo-whole"),
                ("flat", "pool-whole"),
                ("pool", "pool"),
                ("selective", "selective"),
                ("broadcast", "broadcast"),
            ]:
                key = case + "-" + arm
                ids = c["pools"][pool]
                require(ids == sorted(set(ids)), key)
                n = sum(g[h][1] for h in ids)
                counts[arm, "size"] += len(ids)
                counts[arm, "strict"] += n
                counts[arm, "cover"] += int(n > 0)
                data = read(ROOT / "selection" / (key + ".json"))
                s = report["rows"][key]
                if data["source"]:
                    h = sha(data["source"])
                    require(h in ids and g[h] == [1, s["strict"]], key)
                failures.setdefault(arm, []).append(
                    "solved"
                    if s["strict"]
                    else "no-cover"
                    if not n
                    else "rejected"
                    if not s["public"]
                    else "wrong-pass"
                )
                if arm in ("solo", "flat"):
                    continue
                pair = replay[key]
                require(pair["original"]["selected"] == pair["pruned"]["selected"], key)
                for method, result in pair.items():
                    h = result["selected"]
                    ev = result["events"]
                    checks = sum(e["kind"] == "verify" for e in ev)
                    require(checks == result["checks"] <= 24, key)
                    require(sum(e["kind"] == "return" for e in ev) == int(bool(h)), key)
                    require(not h or (h in ids and g[h][0]), key)
                    checks_by_method[method] += checks
                    fixed[arm, method] += checks
                    fixed[arm, method, "strict"] += g[h][1] if h else 0
            if case == "cache":
                grid(case, c)
        print("Union", counts["union"])
        for arm, states in failures.items():
            print(arm, *(counts[arm, k] for k in ("size", "strict", "cover")), *states)
            if (arm, "original") in fixed:
                print(
                    "Fixed",
                    [
                        (m, fixed[arm, m], fixed[arm, m, "strict"])
                        for m in ("original", "pruned")
                    ],
                )
    require(
        checks_by_method == {"original": 576, "pruned": 309}, "Unexpected replay totals"
    )
    print("Paired replay", dict(checks_by_method))
    print("Physical", report["physical"])


if __name__ == "__main__":
    verify()
