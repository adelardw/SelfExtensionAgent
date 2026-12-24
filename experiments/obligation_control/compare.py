"""Frozen retrieval diagnostics. Only use path labels for scoring after ranking."""

import json
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "data/fieldtrial"


def filename(project, target):
    root = DATA / ("src-" + project)
    path = Path(target)
    candidates = sorted(
        {
            p.relative_to(root)
            for pattern in ("test_" + path.name, path.stem + "_test.py")
            for p in root.rglob(pattern)
            if p.is_file() and not p.is_symlink()
        }
    )
    return [
        p.as_posix()
        for p in sorted(
            candidates, key=lambda p: -len(set(p.parent.parts) & set(path.parent.parts))
        )[:3]
    ]


def summary():
    result = {}
    excluded = set()
    for block in ("targets", "transfer"):
        direct = json.loads((HERE / (block + "_direct.json")).read_text())
        resolved = json.loads((HERE / (block + "_exports.json")).read_text())
        combined = json.loads((HERE / (block + ".json")).read_text())
        counts = {
            key: {"hit1": 0, "hit3": 0, "files": 0}
            for key in ("filename", "direct", "exports", "combined")
        }
        wins = losses = 0
        for old, row, final in zip(direct, resolved, combined, strict=True):
            assert (
                row["target"] == final["target"]
                and row["expected"] == final["expected"]
            )
            assert all(
                old[k] == row[k] for k in ("repo", "target", "expected", "domain")
            )
            if block == "transfer":
                assert not excluded.intersection((row["target"], row["expected"]))
            else:
                excluded.update((row["target"], row["expected"]))
            for label, paths in (
                ("filename", filename(row["repo"], row["target"])),
                ("direct", old["top3"]),
                ("exports", row["top3"]),
                ("combined", final["top3"]),
            ):
                counts[label]["files"] += len(paths)
                counts[label]["hit1"] += row["expected"] in paths[:1]
                counts[label]["hit3"] += row["expected"] in paths[:3]
            wins += final["hit"] and not old["hit"]
            losses += old["hit"] and not final["hit"]
        result[block] = {
            "n": len(resolved),
            "repos": len({r["repo"] for r in resolved}),
            "wins_vs_direct": wins,
            "losses_vs_direct": losses,
            **counts,
        }
    return result


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
