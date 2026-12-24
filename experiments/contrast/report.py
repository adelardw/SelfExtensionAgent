"""Recompute paired results without importing the project, a model or a proposal."""

import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

if __package__:
    from .priority import ordered
    from .select_bank import choose, decide
else:
    from priority import ordered
    from select_bank import choose, decide

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(v, msg):
    if not v:
        raise ValueError(msg)


def signflip(deltas):
    d = [x for x in deltas if x]
    denom = math.lcm(*(x.denominator for x in d))
    units = [int(x * denom) for x in d]
    target = abs(sum(units))
    if len(d) <= 18:
        n = 2 ** len(d)
        ge = sum(
            abs(sum(t)) >= target for t in itertools.product(*[(x, -x) for x in units])
        )
        return {"n": len(d), "exact": True, "p": ge / n}
    rng = random.Random(938322)
    ge = sum(
        abs(sum(x if rng.getrandbits(1) else -x for x in units)) >= target
        for _ in range(100000)
    )
    return {"n": len(d), "exact": False, "p": (ge + 1) / 100001}


def sample(bank, n, size=3):
    sig = bank["classes"][:size]
    reference = bank["classes"][-1]
    require(
        len(reference) == n and all(row is None or len(row) == n for row in sig),
        "length",
    )
    ok = [row == reference and bank["held_matches"][i] for i, row in enumerate(sig)]

    def query(j):
        return [
            i for i, row in enumerate(sig) if row is not None and row[j] == reference[j]
        ]

    j, vote, sep = choose(sig)
    chosen = decide(sig, query)
    matches = [next(iter(query(t)), None) for t in range(n)]

    def success(i):
        return int(i is not None and ok[i])

    first_usable = next((i for i, row in enumerate(sig) if row is not None), None)
    full = next((i for i, row in enumerate(sig) if row == reference), None)
    uniform = Fraction(sum(map(success, matches)), n)
    best = int(any(ok))
    require(
        success(first_usable) <= success(chosen) <= success(full) <= best,
        "selection bound",
    )
    if best:
        first = ok.index(True)
        for t in range(n):
            require(
                success(matches[t])
                == all(row is None or row[t] != reference[t] for row in sig[:first]),
                "prefix theorem",
            )
    return {
        "first": success(0),
        "eligible": success(first_usable),
        "vote": success(vote),
        "first_probe": success(matches[0]),
        "last_probe": success(matches[-1]),
        "first_extra": success(matches[n - 12]),
        "ordered": success(matches[ordered(sig)]) if j is not None else 0,
        "silent_disagreement": int(best and not success(full)),
        "known_incorrect": int(chosen is not None and sig[chosen] != reference),
        "first_probe_false": int(matches[0] is not None and not success(matches[0])),
        "first_probe_abstain": int(matches[0] is None),
        "loss_vs_first": int(success(chosen) < success(matches[0])),
        "win_vs_first": int(success(chosen) > success(matches[0])),
        "uniform": uniform,
        "active": success(chosen),
        "all_labels": success(full),
        "oracle": best,
        "no_program": int(first_usable is None),
        "usable": sum(row is not None for row in sig),
        "abstain": int(chosen is None),
        "false_delivery": int(chosen is not None and not success(chosen)),
        "uniform_abstain": Fraction(matches.count(None), n),
        "uniform_false": Fraction(
            sum(i is not None and not success(i) for i in matches), n
        ),
        "disagree": int(bool(sep and max(sep))),
        "changed": int(chosen != first_usable),
        "gain": success(chosen) - uniform,
        "attainable": int(any(map(success, matches))),
        "queries": int(j is not None),
    }


def totals(rows):
    return {
        "banks": len(rows),
        **{
            k: round(float(sum(r[k] for r in rows)), 6)
            if isinstance(rows[0][k], Fraction)
            else sum(r[k] for r in rows)
            for k in rows[0]
        },
    }


def report(replication=False):
    root = HERE / "replication" if replication else HERE
    plan = read(root / "plan.json")
    for f, sha in plan["files"].items():
        p = HERE / f if f != "cloud.py" else HERE.parent / "swarm_validation" / f
        require(digest(p) == sha, f)
    grades = read(root / "grades.json")
    if replication:
        require(not set(grades).intersection(read("grades.json")), "overlap")
    controls = read(root / "controls.json")
    require(
        len(plan["jobs"]) == (192 if replication else 144)
        and set(map(tuple, plan["jobs"]))
        == set(itertools.product(grades, plan["models"])),
        "assignment",
    )
    require(
        len(list((root / "bank").glob("*.json"))) == 3 * len(plan["jobs"])
        and not list((root / "bank").glob("*.pending")),
        "complete",
    )
    groups = defaultdict(list)
    bytask = defaultdict(Fraction)
    vs_first = defaultdict(Fraction)
    invalid_controls = []
    valid = defaultdict(list)
    clean = defaultdict(list)
    noisy = set()
    bank_data = {}
    probes = Counter()
    table = {}
    costs = defaultdict(Counter)
    statuses = Counter()
    for k, m in plan["jobs"]:
        g = grades[k]
        require(
            controls[k] == {**g, "banks": {}},
            "control",
        )
        bad_control = g["control"] != ["ok", "ok"]
        if bad_control:
            invalid_controls.append(k + "-" + m)
            bank = None
            require(not g["banks"], "invalid control received grades")
        else:
            bank = g["banks"][m]
        if bank is None:
            bank = {
                "status": [["ungraded", "skipped"]] * 3,
                "receipts": [None] * 3,
                "held_matches": [False] * 3,
                "classes": [None] * 3 + [[3] * g["sizes"][0]],
            }
        require(
            all(len(bank[a]) == 3 for a in ["receipts", "held_matches", "status"])
            and len(bank["classes"]) == 4,
            "shape",
        )
        for role, receipt in enumerate(bank["receipts"]):
            p = root / "bank" / f"{k}-{m}-{role}.json"
            require(bad_control or digest(p) == receipt, "receipt")
            call = read(p)
            u = call["usage"]
            require(
                (call["task"], call["model"], call["role"]) == (k, m, role), "order"
            )
            require(
                u["tokens"] <= plan["limits"]["tokens"]
                and 0 <= u["usd"] <= plan["limits"]["usd"],
                "limit",
            )
            if u["status"] == "ok":
                require(
                    u["model"].startswith(plan["models"][m][0])
                    and u["provider"].lower() == plan["models"][m][1]
                    and u["output"] <= plan["limits"]["output"],
                    "provider",
                )
            else:
                require(not call["source"], "missing")
            s, h = bank["status"][role]
            require(
                (s == "ok") == (bank["classes"][role] is not None)
                and (not bank["held_matches"][role] or h == "ok"),
                "status",
            )
            statuses[s + "/" + h] += 1
            if (
                u["status"] != "ok"
                or "timeout" in (s, h)
                or "process" in (s, h)
                or bad_control
            ):
                noisy.add(k)
            if s not in ("invalid", "ungraded"):
                probes["draft_probe_processes"] += 1
            if h != "skipped":
                probes["draft_holdout_processes"] += 1
            costs[m].update(
                {
                    "attempts": 1,
                    u["status"]: 1,
                    "tokens": u["tokens"],
                    "usd_e9": round(u["usd"] * 1e9),
                }
            )
        a = sample(bank, g["sizes"][0])
        if bad_control:
            # Unassessable banks receive zero success for every selector.
            # Abstentions and false returns are unknown.
            a["abstain"] = a["first_probe_abstain"] = a["no_program"] = 0
            a["uniform_abstain"] = Fraction()
        else:
            valid["graded"].append(a)
            bank_data[k, m] = a
        for name in ("all", m, k.split("_")[0]):
            groups[name].append(a)
        if not bad_control:
            groups["two_graded"].append(sample(bank, g["sizes"][0], 2))
        vs_first[k] += Fraction(a["active"] - a["first_probe"], 2)
        bytask[k] += a["gain"] / 2
        table[k + "-" + m] = {
            k: str(v) if isinstance(v, Fraction) else v for k, v in a.items()
        }
    for (k, m), a in bank_data.items():
        if k not in noisy:
            clean["complete_tasks"].append(a)
    groups.update(valid)
    groups.update(clean)
    stats = signflip(bytask.values())
    stats["criterion"] = stats["p"] < 0.05 and all(
        totals(groups[k])["gain"] > 0
        for k in (
            ["m3", "q9", "Mbpp"] if replication else ["m3", "q9", "HumanEval", "Mbpp"]
        )
    )
    first_stats = signflip(vs_first.values())
    first_stats["criterion"] = first_stats["p"] < 0.05 and all(
        totals(groups[m])["active"] > totals(groups[m])["first_probe"]
        for m in plan["models"]
    )
    return {
        "tasks": len(grades),
        "invalid_controls": invalid_controls,
        "calls_to_sandbox": probes,
        "primary_contrast": "first_probe" if replication else "uniform",
        "vs_first": first_stats,
        "vs_uniform": stats,
        "inputs": [sum(g["sizes"][i] for g in grades.values()) for i in (0, 1)],
        "physical": costs,
        "status": statuses,
        "primary": first_stats if replication else stats,
        "summary": {name: totals(rows) for name, rows in groups.items()},
        "per_bank": table,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--replication", action="store_true")
    print(json.dumps(report(parser.parse_args().replication), indent=2, sort_keys=True))
