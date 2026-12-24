"""Post-hoc scheduling experiment. Host callbacks supply one isolated draft or label."""

import json
from collections import Counter
from pathlib import Path

if __package__:
    from .report import read, report, require
    from .select_bank import choose
else:
    from report import read, report, require
    from select_bank import choose

HERE = Path(__file__).resolve().parent


def select(width, probes, draft, label, mode):
    """Stop when the earliest survivor has passed all probes, or none survives.

    Rows encode an equivalence class per input, stable across later drafts.
    None is reserved for an invalid row. Labels must be accurate and total.
    """
    if mode not in ("serial", "pool", "split", "prefix") or min(width, probes) < 1:
        raise ValueError("invalid mode or dimensions")
    cache = {}
    rows = {}
    calls = 0

    def load():
        nonlocal calls
        i = calls
        calls += 1
        row = draft(i)
        if row is not None:
            if len(row) != probes or any(v is None for v in row):
                raise ValueError("incomplete")
            if all(row[j] == v for j, v in cache.items()):
                rows[i] = row

    start = {"serial": 1, "pool": width, "split": width, "prefix": min(2, width)}[mode]
    for _ in range(start):
        load()
    while True:
        if not rows:
            if calls == width:
                return None, calls, len(cache)
            load()
            continue
        if len(cache) == probes:
            return next(iter(rows)), calls, len(cache)
        available = [j for j in range(probes) if j not in cache]
        j = available[0]
        if mode in ("split", "prefix") and len(rows) > 1:
            slot, _, _ = choose([[r[t] for t in available] for r in rows.values()])
            j = available[slot]
        value = label(j)
        if value is None:
            raise ValueError("inconclusive label")
        cache[j] = value
        rows = {i: r for i, r in rows.items() if r[j] == value}


def replay(replication):
    root = HERE / "replication" if replication else HERE
    summary = report(replication)
    grades = read(root / "grades.json")
    results = {}
    for mode in ("pool", "serial", "split", "prefix"):
        total = Counter()
        for k, r in grades.items():
            for m, bank in r["banks"].items():
                sig = bank["classes"][:3]
                truth = bank["classes"][-1]
                target = next((i for i, row in enumerate(sig) if row == truth), None)
                selected, calls, labels = select(
                    3, len(truth), sig.__getitem__, truth.__getitem__, mode
                )
                require(selected == target, "selector drift")
                total["banks"] += 1
                total["calls"] += calls
                total["labels"] += labels
                total["label_ceiling"] += len(truth)
                total["probe_batches"] += sum(
                    s[0] != "invalid" for s in bank["status"][:calls]
                )
                for i in range(calls):
                    u = read(root / "bank" / f"{k}-{m}-{i}.json")["usage"]
                    total["tokens"] += u["tokens"]
                    total["usd_e9"] += round(u["usd"] * 1e9)
                if selected is None:
                    total["abstain"] += 1
                elif bank["held_matches"][selected]:
                    total["success"] += 1
                else:
                    total["false"] += 1
        require(
            total["success"] == summary["summary"]["graded"]["all_labels"],
            "incorrect count",
        )
        results[mode] = total
    return results


if __name__ == "__main__":
    print(
        json.dumps(
            {k: replay(k == "replication") for k in ("initial", "replication")},
            indent=2,
            sort_keys=True,
        )
    )
