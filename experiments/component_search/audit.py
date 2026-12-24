"""Verify the frozen public artifact, with no network or candidate execution."""

import ast
import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).parent


def read(name):
    return json.loads((ROOT / name).read_bytes(), parse_float=Decimal)


def main():
    for manifest in ("protocol", "controlled", "refresh", "contract", "artifacts"):
        for line in (ROOT / f"{manifest}.sha256").read_text().splitlines():
            key, file = line.split("  ", 1)
            assert sha256((ROOT / file).read_bytes()).hexdigest() == key, file
    records = read("scores.json")
    sel = read("selection.json")
    costs = []
    for case in records:
        for i in range(4):
            row = read(f"pool/{case}-{i}.json")
            assert row["sha"] == sha256(row["source"].encode()).hexdigest()
            costs.append(row["usage"])
        for arm, r in sel[case].items():
            stats = records[case][arm]
            assert stats["calls"] == len(r["trace"]) <= 12
            assert stats["selected"] == (r["source"] is not None)
            assert len(dict(r["trace"])) == len(r["trace"])
            if stats["selected"]:
                assert r["trace"][-1] == [sha256(r["source"].encode()).hexdigest(), 3]
    assert len(records) == 9
    for arm in ("whole", "single", "adaptive"):
        print(
            arm,
            *(
                sum(r[arm][key] for r in records.values())
                for key in ("calls", "selected", "ok")
            ),
            "beyond originals",
            [
                case
                for case, r in records.items()
                if not any(r["original"]) and r[arm]["ok"]
            ],
        )
    census = read("ceiling.json")
    print(
        "Census",
        sum(sum(v.values()) for v in census.values()),
        sum("accepted" in v for v in census.values()),
    )
    split = read("projected.json")
    print(
        "Projection",
        *(
            sum(v[k] for v in split.values())
            for k in ("plans", "pruned", "checks", "ok")
        ),
    )
    paired = read("contract-scores.json")
    for method in ("full", "focused", "contract"):
        usage = [r[method]["usage"] for r in paired.values()]
        costs.extend(usage)
        print(
            method,
            sum(u["tokens"] for u in usage),
            sum(u["cost"] for u in usage),
            sum(r[method]["ok"] for r in paired.values()),
        )
    assert len(costs) == 54 and all(
        u["model"] == "qwen/qwen3.5-9b" and not u["cost_estimated"] for u in costs
    )
    print("Total", sum(c["tokens"] for c in costs), sum(c["cost"] for c in costs))
    loop = read("loop-scores.json")
    for case, r in loop.items():
        assert r["spent"] <= 32 and paired[case]["contract"]["ok"] == r["ok"]
        assert r["epochs"][0]["repair"] == split[case]["repair"]
        assert (
            sum(e["spent"] for e in r["epochs"]) + r["epochs"][0]["repair"]["cost"]
            == r["spent"]
        )
    assert {c for c, r in loop.items() if r["ok"]} == {"f1"}
    files = read("contract-selection.json")
    new = read("loop-selection.json")["f1"]["winner"]
    assert ast.dump(ast.parse(new)) == ast.dump(
        ast.parse(files["f1"]["contract"]["source"])
    )
    print("Closed-loop replay verified")


if __name__ == "__main__":
    main()
