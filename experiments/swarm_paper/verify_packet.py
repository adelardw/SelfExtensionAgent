"""Portable evidence audit. No execution of submissions and no network calls."""

import hashlib
import json
from collections import Counter

if __package__:
    from .ablation import replay
    from .frontier import frontier
    from .provenance import inspect_records
    from .replicate import ROOT, load
    from .replicate import main as scores
else:
    from ablation import replay
    from frontier import frontier
    from provenance import inspect_records
    from replicate import ROOT, load
    from replicate import main as scores


def lean_rows(rows, probes):
    # Assign IDs 0 and 1 to the two decisive checks in Audit.lean.
    decisive = [("requests", "0"), ("markupsafe", "1.1")]
    checks = decisive + [
        (c, x)
        for c, tests in probes["tests"].items()
        for x in tests
        if (c, x) not in decisive
    ]
    result = {"evolved": [], "flat": []}
    for r in rows:
        if r["cohort"] != "transfer" or not r["work"] or r["arm"] not in result:
            continue
        name = f"{r['rep']}-{r['case']}-{r['arm']}"
        failed = probes["results"][name]["failed"] if r["domain"] == "swe" else []
        result[r["arm"]].append(tuple(checks.index((r["case"], j)) for j in failed))
    if Counter(result["flat"]) != {(): 11} or Counter(result["evolved"]) != {
        (): 10,
        (0,): 1,
        (1,): 1,
    }:
        raise ValueError("Incidence rows differ from the formalized example")
    return len(checks)


def audit():
    if (ROOT / "SHA256SUMS").exists():
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            sha, name = line.split("  ", 1)
            path = (ROOT / name).resolve()
            if (
                not path.is_relative_to(ROOT)
                or hashlib.sha256(path.read_bytes()).hexdigest() != sha
            ):
                raise ValueError("Packet digest mismatch")
    scores()
    replay()
    links = inspect_records()
    counts = Counter((r["domain"], r["strict"]) for r in links.values())
    if counts != {("swe", 0): 4, ("ml", 1): 2, ("math", 1): 2} or not all(
        r["work"] for r in links.values()
    ):
        raise ValueError("Replacement attribution mismatch")
    print("Selected worker replacements", dict(counts))
    probes = json.loads((ROOT / "probes.json").read_bytes())
    report = frontier(load(), probes)
    if report != json.loads((ROOT / "frontier.json").read_bytes()):
        raise ValueError("Probe reconstruction mismatch")
    n = lean_rows(load(), probes)
    print("Probe subsets", 2**n, "Evolved minus Flat", dict(report["flat"]["counts"]))
    home = ROOT.parent if (ROOT / "runs").exists() else ROOT / "experiments"
    lock = home / "swarm_paper" / "manifest.json"
    if (
        hashlib.sha256(lock.read_bytes()).hexdigest()
        != "f27efce679cadd7b9ea73fe8958a101801bcd61ff69059073482cd599216e071"
    ):
        raise ValueError("Wrong transfer manifest")
    for name, expected in json.loads(lock.read_bytes())["files"].items():
        if hashlib.sha256((home / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen experiment script differs")
    print("Transfer manifest and frozen files verified")


if __name__ == "__main__":
    audit()
