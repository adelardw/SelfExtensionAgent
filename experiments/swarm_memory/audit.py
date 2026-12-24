"""Audit all three cohorts without importing or executing generated code."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).parent
ARMS = ("cold", "positive", "full", "calibration")


def read(p):
    return json.loads(p.read_bytes())


def digest(text):
    return sha256(
        json.dumps(text, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def audit():
    totals = {k: Counter() for k in ARMS}
    paired = {}
    errors = set()
    paid = Counter()
    for folder in (ROOT, ROOT / "compose", ROOT / "revise"):
        manifest = read(folder / "manifest.json")
        for file, key in manifest["files"].items():
            assert digest((ROOT.parents[1] / file).read_text()) == key
        records = {p.stem: read(p) for p in (folder / "calls").glob("*.json")}
        selections = read(folder / "selection.json")
        assert set(records) == {ref for r in selections for ref in r["calls"]}
        for _, rec in sorted(records.items()):
            u = rec["usage"]
            assert u["model"] == "qwen/qwen3.5-9b"
            assert 0 <= u["tokens"] <= 9000 and u["cost"] <= 0.0015
            paid.update(
                {
                    "attempts": 1,
                    "confirmed": u["calls"],
                    "tokens": u["tokens"],
                    "usd": u["cost"],
                    "estimated_usd": u["cost"] if u["cost_estimated"] else 0,
                }
            )
        cells = read(folder / "report.json")["cells"]
        for r, c in zip(selections, cells, strict=True):
            arm = r["arm"]
            assert all(c[k] == r[k] for k in ("task", "family", "arm"))
            assert len(r["calls"]) <= 4 and len(r["rounds"]) <= 4
            assert not c["strict"] or r["source"]
            assert len(r["calls"]) == c["calls"] and c["veto"] == r["veto"]
            assert sum(records[k]["usage"]["tokens"] for k in r["calls"]) == c["tokens"]
            assert c["public"] == int(bool(r["source"]))
            if arm == "calibration":
                assert c["strict"] is None
            else:
                assert c["strict"] in (0, 1)
            name = r["family"] + "/" + r["task"]
            if arm != "calibration":
                assert arm not in paired.setdefault(name, {})
                paired[name][arm] = c["strict"]
            for ref in r["calls"]:
                u = records[ref]["usage"]
                if u["cost_estimated"]:
                    errors.add(name)
                totals[arm].update(
                    {"calls": 1, "tokens": u["tokens"], "usd": u["cost"]}
                )
            totals[arm].update(
                {
                    "tasks": 1,
                    "passed": c["public"] if arm == "calibration" else c["strict"],
                    "vetoes": r["veto"],
                    "public_assertion_batches": sum(map(len, r["rounds"])),
                    "prior_negative_on_first_turn": int(
                        bool(r["turns"][0]["hint"].get("avoid"))
                    ),
                    "reuses": sum(bool(t["hint"].get("artifact")) for t in r["turns"]),
                }
            )
    assert len(paired) == 33
    assert all(set(row) == set(ARMS[:-1]) for row in paired.values())
    result = {}
    for arm in ("full", "positive"):
        result[arm] = {k: [] for k in ("win", "loss")}
        for name, row in paired.items():
            if row["cold"] != row[arm]:
                result[arm]["win" if row[arm] else "loss"].append(name)
    return {
        "totals": totals,
        "physical": paid,
        "paired_vs_cold": result,
        "full_vs_positive_discordance": [
            n for n, r in paired.items() if r["full"] != r["positive"]
        ],
        "incomplete_accounting": sorted(errors),
        "without_incomplete": {
            k: sum(r[k] for n, r in paired.items() if n not in errors)
            for k in ARMS[:-1]
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2))
