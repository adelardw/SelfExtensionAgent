"""Rebind each judged function body to the release to check whole-file worker digests."""

from hashlib import sha256

from . import recheck, transfer
from .report import ROOT, demand, read, run


def rebuild():
    index = {}
    for name, panel in (("unseen", transfer), ("recheck", recheck)):
        rows = {}
        for row in read(ROOT / name / "scores.json")["rows"]:
            c = panel.CASES[row["case"]]
            filename = (
                f"{row['case']}-{run.MODELS.index(row['model'])}-{row['arm']}.json"
            )
            r = read(ROOT / name / filename)
            demand(run.core.fingerprint(r) == row["hash"], filename)
            left, _, _, right = c.parts()
            rows[filename] = {
                "record": row["hash"],
                "file": sha256((left + r["answer"] + right).encode()).hexdigest()
                if r["answer"]
                else None,
            }
        index[name] = rows
    run.core.freeze(ROOT / "repair_digests.json", index)


if __name__ == "__main__":
    rebuild()
