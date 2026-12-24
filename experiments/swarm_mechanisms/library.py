"""Paired, deterministic trial of local lemma retrieval. No LLM output or API calls."""

import argparse
import asyncio
import json
import re
from pathlib import Path
from unittest.mock import patch

from experiments.project_compare.projects import digest
from experiments.swarm_loops.run import freeze
from experiments.swarm_paper import projects as grader
from src.coding.swarm_evidence import lean_focus
from src.security.integrity import inspect, source_hashes

ROOT = Path(__file__).resolve().parent
CASES = {
    "budget": (
        "certified_portfolio/Portfolio.lean",
        "Portfolio",
        """theorem projectGoal {β : Type} (test : β → Bool) (xs ys : List β) (n m : Nat) :
    spent test n xs + spent test m ys ≤ n + m := by""",
    ),
    "maxima": (
        "foundation_bounds/Harness.lean",
        "Harness",
        """theorem projectGoal (f : Nat → Nat) (xs : List Nat) (a b : Nat)
    (ha : a ∈ xs) (hb : b ∈ xs) : f a + f b ≤ 2 * peak f xs := by""",
    ),
    "mutual": (
        "swarm_trials/Graph.lean",
        "SwarmGraph",
        """theorem projectGoal (p : Parents) (v : Current) (x y : Nat)
    (rows : List Nat) (hx : x ∈ scan p v rows) (dep : Depends p x y) :
    Supported p v x ∧ v y = true := by""",
    ),
    "validity": (
        "verified_extension/Extension.lean",
        "Extension",
        """theorem projectGoal {T D X : Type} (w : World T D X) (lib : List T)
    (d₁ d₂ : D) (ok : Valid w lib) :
    Valid w (admit w (admit w lib d₁) d₂) := by""",
    ),
    "check": (
        "swarm_trials/Selection.lean",
        "CheckedSearch",
        """theorem projectGoal (test : Nat → Bool) (pool : List Nat) (k x : Nat)
    (ok : test x = true) :
    test (choose true test (choose false test x pool k) pool k) = true := by""",
    ),
    "slots": (
        "delegation/Reserve.lean",
        "Delegation",
        """theorem projectGoal (cap keep : Nat) (u : Usage) (h : 0 < auxiliaryLeft cap keep u) :
    u.aux < cap ∧ u.main < cap := by""",
    ),
}
OUT = ROOT / "library"


def plans(packet):
    names = list(
        dict.fromkeys(
            re.findall(
                r"(?m)^(?:theorem|lemma) ([a-zA-Z_][a-zA-Z_0-9']*)(?=\s)", packet
            )
        )
    )[:5]
    rules = ", ".join(names)
    extra = ", " + rules if names else ""
    return [
        f"  solve_by_elim (maxDepth := 5) only [*, And.intro{extra}]\n",
        f"  grind only [{rules}]\n",
        f"  grind [{rules}]\n",
        f"  solve_by_elim (maxDepth := 7) only [*, And.intro, Nat.le_trans, Nat.add_le_add{extra}]\n",
    ]


def design():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity")
    spec = {
        "core": digest(json.dumps(source_hashes(), sort_keys=True).encode()),
        "script": digest(Path(__file__).read_bytes()),
        "grader": digest(Path(grader.__file__).read_bytes()),
        "tasks": {},
        "cap": 4,
        "metric": "First full Lean acceptance per task. Check same source again.",
    }
    for key, (lib, _, stmt) in CASES.items():
        p = ROOT.parent / lib
        packet = lean_focus(p.read_text(), stmt, 2200)
        spec["tasks"][key] = {
            "library": digest(p.read_bytes()),
            "packet": packet,
            "base": plans(""),
            "retrieved": plans(packet),
        }
    return spec


async def run(check):
    OUT.mkdir(exist_ok=True)
    file = OUT / "manifest.json"
    if check and not file.exists():
        raise ValueError("Lock before grading")
    spec = design()
    freeze(file, spec)
    print("Design:", digest(file.read_bytes()), flush=True)
    if not check:
        return
    results = {}
    with patch.object(grader, "PROOFS", CASES):
        for case, task in spec["tasks"].items():
            for arm in ("base", "retrieved"):
                calls = []
                for body in task[arm]:
                    result = await grader.grade(case, body, True)
                    if re.search(
                        "timeout expired|timed out|sandbox unavailable",
                        result["output"],
                        re.IGNORECASE,
                    ):
                        raise RuntimeError("Unknown checker outcome")
                    calls.append(bool(result["ok"]))
                    if calls[-1]:
                        again = await grader.grade(case, body, False)
                        if not again["ok"]:
                            raise RuntimeError("Unstable checker")
                        break
                results[f"{case}-{arm}"] = {
                    "checks": calls,
                    "body": body if calls[-1] else None,
                    "axioms": result.get("axioms"),
                }
                print(case, arm, calls, flush=True)
    freeze(OUT / "results.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    asyncio.run(run(p.parse_args().check))
