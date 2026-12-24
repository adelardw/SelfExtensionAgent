"""Descriptive audit of test imports and the archived format-selection experiment."""

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

from src.coding.swarm_graph import _imports

ROOT = Path(__file__).resolve().parents[2]


def expansion(links, start):
    """Negative control. Following every co-import turns shared utilities into hubs."""
    seen = {start}
    sizes = []
    while True:
        adjacent = [refs for refs in links if seen & refs]
        sizes.append({"modules": len(seen), "tests": len(adjacent)})
        expanded = seen.union(*adjacent)
        if expanded == seen:
            return sizes
        seen = expanded


def imports():
    # Approximation of candidate ownership before scheduling, not coverage of executed lines.
    tests = sorted((ROOT / "tests").rglob("test_*.py"))
    groups = Counter()
    sources = set()
    owners = Counter()
    links = {}
    for path in tests:
        rel = path.relative_to(ROOT).as_posix()
        if path.is_symlink() or path.stat().st_size > 32000:
            groups["skipped_size_or_link"] += 1
            continue
        try:
            tree = ast.parse(path.read_bytes())
        except (SyntaxError, ValueError):
            groups["parse_error"] += 1
            continue
        refs = {p for p in _imports(rel, tree) if not p.endswith("/__init__.py")}
        if len(refs) > 128:
            groups["skipped_refs"] += 1
            continue
        local = {
            p for p in refs if (ROOT / p).is_file() and not (ROOT / p).is_symlink()
        }
        sources.update(local)
        links[rel] = sorted(local)
        if len(local) == 1:
            owners.update(local)
            groups["one"] += 1
        else:
            groups["multiple" if local else "zero"] += 1
    assert sum(groups.values()) == len(tests)
    return {
        "test_files": len(tests),
        "local_import_counts": dict(sorted(groups.items())),
        "distinct_targets_in_single_import_tests": len(owners),
        "targets_with_multiple_single_import_tests": sum(
            n > 1 for n in owners.values()
        ),
        "distinct_local_imports": len(sources),
        "index_sha256": hashlib.sha256(
            json.dumps(links, sort_keys=True).encode()
        ).hexdigest(),
        "unrestricted_co_import_expansion": {
            p: expansion([set(v) for v in links.values()], p)
            for p in (
                "src/coding/thread_chat.py",
                "src/coding/swarm_runtime.py",
                "src/harness/coevolution.py",
                "src/coding/harness.py",
            )
        },
    }


def outcomes():
    path = ROOT / "experiments/continual/stream/report-1000.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    rows = {}
    for model, report in data.items():
        datasets = report["datasets"]
        assert set(datasets) == {"gsm", "human", "mbpp"}
        rows[model] = {}
        for domain, keys in (
            ("code", ("human", "mbpp")),
            ("gsm", ("gsm",)),
            ("all", tuple(datasets)),
        ):
            ds = [datasets[k] for k in keys]
            row = {k: sum(d[k] for d in ds) for k in ("n", "warm_wins", "warm_losses")}
            row.update(
                {mode: sum(d[mode]["passed"] for d in ds) for mode in ("cold", "warm")}
            )
            row["delta"] = row["warm"] - row["cold"]
            assert row["delta"] == row["warm_wins"] - row["warm_losses"]
            rows[model][domain] = row
    return rows


if __name__ == "__main__":
    print(
        json.dumps(
            {"imports": imports(), "archived_format_selection": outcomes()},
            indent=2,
            sort_keys=True,
        )
    )
