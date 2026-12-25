"""Exploratory stopping costs from fixed rankings with an ideal file oracle."""

import json
from pathlib import Path


def summarize(records, limit):
    def curve(policy):
        ranks = [r["rank"][policy] for r in records]
        return {
            "found": sum(rank <= limit for rank in ranks),
            "inspections": sum(min(rank, limit) for rank in ranks),
        }

    pairs = [(r["rank"]["swarm"], r["rank"]["bm25"]) for r in records]
    return {
        "bm25": curve("bm25"),
        "swarm": curve("swarm"),
        "gained": sum(s <= limit < b for s, b in pairs),
        "lost": sum(b <= limit < s for s, b in pairs),
    }


def report():
    results = {}
    for name in ("sklearn", "pandas", "sympy"):
        data = json.loads(Path(__file__).with_name(name + ".json").read_text())
        records = data["records"]
        if len(records) != data["all"]["n"] or len({r["id"] for r in records}) != len(
            records
        ):
            raise ValueError("Missing or repeated queries")
        if any(
            not 1 <= r["rank"][p] <= data["files"]
            for r in records
            for p in ("bm25", "swarm")
        ):
            raise ValueError("Rank outside the catalogue")
        results[name] = {
            limit: summarize(records, limit) for limit in (1, 3, 10, data["files"])
        }
    return results


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
