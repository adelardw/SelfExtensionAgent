"""Reduce saved trials to a compact, identity-free supplement. Only reads finished cohorts."""

import csv
import json

from experiments.swarm_policy.audit import ROOT as PILOT
from experiments.swarm_policy.audit import read

from .ablation import ablate
from .experiment import ROOT, cohort, load_rows, manifest
from .provenance import reduce_row
from .replicate import ARMS, load, reconstruct


def extract():
    a = json.loads((PILOT / "audit.json").read_bytes())
    for name, row, s in read(PILOT):
        if a[name]["sha"] != row["sha"] or a[name]["strict"] != s["passed"]:
            raise ValueError("Inconsistent pilot audit")
        yield reduce_row(
            "pilot", row, s, s["passed"] and a[name]["additional_check"] is not False
        )
    frozen = json.loads((ROOT / "manifest.json").read_bytes())
    if manifest() != frozen:
        raise ValueError("Frozen experiment changed")
    with cohort():
        rows = load_rows(frozen)
    for (name, row, s), check in zip(read(ROOT), rows, strict=True):
        if row != check or s["job"] != [row["rep"], row["case"], row["arm"]]:
            raise ValueError("Changed trial")
        yield reduce_row("transfer", row, s)


def write(p, data):
    if p.exists():
        if p.read_bytes() != data:
            raise ValueError(f"{p.name} differs")
        return
    with p.open("xb") as f:
        f.write(data)


def main():
    import io

    records = list(extract())
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    write(ROOT / "trials.csv", out.getvalue().encode())
    report = reconstruct(load())
    for name, folder in (("pilot", PILOT), ("transfer", ROOT)):
        primary = json.loads((folder / "summary.json").read_bytes())["primary"]
        rebuilt = report[name]["primary"]
        if primary["tasks"] != rebuilt["by_task"] or any(
            primary["paired"][arm][k] != v
            for arm in ARMS[:-1]
            for k, v in rebuilt["tests"][arm].items()
        ):
            raise ValueError("Independent replication failed")
        print(name, rebuilt["wins"], rebuilt["tests"])
    for filename, obj in (("results.json", report), ("ablation.json", ablate())):
        write(
            ROOT / filename, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
        )


if __name__ == "__main__":
    main()
