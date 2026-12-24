"""Test whether lexical relevance adds value over cheap alternatives. No model calls."""

import argparse
import asyncio
import json
import re
from pathlib import Path
from unittest.mock import patch

from experiments.swarm_loops.run import digest, freeze
from experiments.swarm_paper import projects as grader
from experiments.swarm_policy import projects as pilot
from src.coding.swarm_evidence import lean_focus
from src.security.integrity import inspect, source_hashes

from .library import CASES, plans
from .projects import PROOFS as joint
from .prospective import PROOFS as prospective

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "control"
GROUPS = {
    "library": CASES,
    "additional": {**prospective, **joint, **grader.PROOFS, **pilot.PROOFS},
}


def design():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity required")
    meta = {
        "core": digest(json.dumps(source_hashes(), sort_keys=True).encode()),
        "script": digest(Path(__file__).read_bytes()),
        "planner": digest(Path(__file__).with_name("library.py").read_bytes()),
        "grader": digest(Path(grader.__file__).read_bytes()),
        "tasks": {},
    }
    for group, entries in GROUPS.items():
        for key, (lib, ns, stmt) in entries.items():
            src = (ROOT.parent / lib).read_text()
            chosen = lean_focus(src, stmt, limit=2200)
            first = plans(chosen)[0]
            count = first.count(", ") - 1
            rows = re.findall(
                r"(?m)^(?:theorem|lemma) [a-zA-Z_][a-zA-Z_0-9']*(?=\s)", src
            )
            baseline = plans("")
            baseline[1] = "  grind only\n"
            baseline[2] = "  grind\n"
            meta["tasks"][key] = {
                "group": group,
                "library": digest(src.encode()),
                "goal": stmt,
                "ns": ns,
                "plans": {
                    "plain": baseline,
                    "prefix": plans("\n".join(r + " " for r in rows[:count])),
                    "ranked": plans(chosen),
                },
            }
    return meta


async def run(check):
    OUT.mkdir(exist_ok=True)
    spec = design()
    path = OUT / "manifest.json"
    if check and not path.exists():
        raise ValueError("Lock before grading")
    freeze(path, spec)
    if not check:
        return
    results = {}
    cached = {}
    with patch.object(grader, "PROOFS", {**GROUPS["library"], **GROUPS["additional"]}):
        for case, t in spec["tasks"].items():
            for arm, alternatives in t["plans"].items():
                checks = []
                for body in alternatives:
                    if (case, body) not in cached:
                        result = await grader.grade(case, body, True)
                        if re.search(
                            r"timeout expired|timed out|sandbox unavailable",
                            result["output"],
                            re.IGNORECASE,
                        ):
                            raise RuntimeError("Inconclusive sandbox")
                        cached[case, body] = result
                    r = cached[case, body]
                    checks.append(r["ok"])
                    if r["ok"]:
                        if not (await grader.grade(case, body, False))["ok"]:
                            raise RuntimeError("Unstable checker")
                        break
                results[case, arm] = {
                    "checks": checks,
                    "body": body if checks[-1] else None,
                    "axioms": r.get("axioms"),
                }
            print(
                case, [results[case, a]["checks"][-1] for a in t["plans"]], flush=True
            )
    freeze(
        OUT / "results.json",
        {
            case: {a: results[case, a] for a in t["plans"]}
            for case, t in spec["tasks"].items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    asyncio.run(run(p.parse_args().check))
