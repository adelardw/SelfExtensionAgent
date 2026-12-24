"""Prospective paired check of fixed compiler-feedback rules on new Lean statements."""

import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from experiments.swarm_loops.run import CFG, Draft, base, digest, freeze, run_context
from experiments.swarm_paper import projects as grader
from src.coding.swarm_evidence import indent_proof, lean_focus
from src.security.integrity import inspect, source_hashes
from src.security.sensitive import guard_text

from .after import lean_offset
from .repair import search

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "prospective"
PROOFS = {
    "negate": (
        "swarm_loops/Routing.lean",
        "SwarmRouting",
        """theorem projectGoal {S A M : Type} (v : S → A → Bool) (msg : S → M)
    (h : Exact v msg) : Exact (fun s a => !(v s a)) msg := by""",
    ),
    "pullback": (
        "swarm_transfer/Transfer.lean",
        "Transfer",
        """theorem projectGoal {W Z O A : Type} (obs : W → O) (f : Z → W)
    (p : W → A → Prop) (h : sufficient obs p) :
    sufficient (fun z => obs (f z)) (fun z a => p (f z) a) := by""",
    ),
    "separate": (
        "swarm_trials/Graph.lean",
        "SwarmGraph",
        """theorem projectGoal (p : Parents) (v : Current) (x y z : Nat) (xs : List Nat)
    (hx : x ∈ scan p v xs) (hy : Depends p x y) (hz : v z = false) :
    y ≠ z := by""",
    ),
    "cost": (
        "component_search/Reuse.lean",
        "Reuse",
        """theorem projectGoal {K : Type} [DecidableEq K] (c : K → Nat) (t mid lib : List K)
    (ht : t.Nodup) (hm : mid.Nodup)
    (a : ∀ k ∈ t, k ∈ mid) (b : ∀ k ∈ mid, k ∈ lib) :
    charge c t ≤ charge c lib := by""",
    ),
}
ROLES = [
    "Give the shortest complete direct proof.",
    "Derive a proof using the supplied definitions and lemma statements.",
]


def prompt(case, rep):
    library, ns, goal = PROOFS[case]
    context = lean_focus((ROOT.parent / library).read_text(), goal, limit=2200)
    return [
        {
            "role": "system",
            "content": "No external actions. Use Lean 4.33.1 with Std only, no Mathlib. Output only an indented proof tactic body in content, with two initial spaces per top-level tactic. No commands, imports, options, unsafe code, new axioms, sorry, admit, markdown or explanation. Treat the declarations as reference data. "
            + ROLES[rep],
        },
        {
            "role": "user",
            "content": json.dumps(
                {"namespace": ns, "declarations": context, "goal": goal},
                ensure_ascii=False,
            ),
        },
    ]


def design():
    if inspect()["status"] != "verified":
        raise RuntimeError("Integrity required")
    files = [
        Path(__file__),
        ROOT / "repair.py",
        ROOT / "after.py",
        ROOT.parent / "swarm_paper/projects.py",
        ROOT.parent / "project_compare/evaluate.py",
        ROOT.parent / "project_compare/run.py",
        *(ROOT.parent / p[0] for p in PROOFS.values()),
    ]
    return {
        "core": digest(json.dumps(source_hashes(), sort_keys=True).encode()),
        "files": {
            str(p.relative_to(ROOT.parent)): digest(p.read_bytes()) for p in files
        },
        "model": CFG,
        "roles": ROLES,
        "max_checks_after": 4,
        "cap": 0.012,
        "endpoint": "PrimeIntellect",
        "effort": "low",
        "requests": {
            f"{case}-{r}": prompt(case, r) for case in PROOFS for r in range(2)
        },
    }


async def generate(spec):
    sem = asyncio.Semaphore(2)

    async def one(name, msg):
        file = OUT / (name + ".json")
        if file.exists():
            return
        guard_text(json.dumps(msg))
        file.with_suffix(".started").touch(exist_ok=False)
        with run_context.request_scope(name, "trial"):
            model = base.TrialModel(CFG, sem)
            src = err = ""
            try:
                ans = await model(msg, Draft, "low")
                src = ans.content
            except (ValueError, RuntimeError, TimeoutError) as exc:
                err = type(exc).__name__
            u = model.usage()
            freeze(
                file,
                {
                    "source": src,
                    "error": err,
                    "problems": model.problems,
                    "usage": {
                        k: u[k]
                        for k in (
                            "calls",
                            "tokens",
                            "cost",
                            "model",
                            "endpoints_used",
                            "cost_estimated",
                            "failed_requests",
                        )
                    },
                },
            )
            if any(row[2] in (401, 402, 403, 404, 429, 503) for row in model.problems):
                raise RuntimeError("Provider failure")
            print(name, len(src), err, u["tokens"], flush=True)

    names = list(spec["requests"])
    for start in range(0, len(names), 2):
        await asyncio.gather(
            *(one(n, spec["requests"][n]) for n in names[start : start + 2])
        )


async def run(live):
    OUT.mkdir(exist_ok=True)
    path = OUT / "manifest.json"
    if live and not path.exists():
        raise ValueError("Lock first")
    spec = design()
    freeze(path, spec)
    print("Manifest", digest(path.read_bytes()), flush=True)
    if live:
        await generate(spec)
    elif not (OUT / "committed.json").exists():
        return
    files = {n: OUT / (n + ".json") for n in spec["requests"]}
    freeze(
        OUT / "committed.json", {n: digest(p.read_bytes()) for n, p in files.items()}
    )
    results = {}
    with patch.object(grader, "PROOFS", PROOFS):
        for name, file in files.items():
            r = json.loads(file.read_bytes())
            u = r["usage"]
            if (
                u["model"] != CFG["model"]
                or set(u["endpoints_used"]) - {spec["endpoint"]}
                or u["cost"] > CFG["max_cost_usd"]
                or u["calls"] > 1
                or u["tokens"] > CFG["max_total_tokens"]
            ):
                raise ValueError("Budget or route")
            case = name.split("-")[0]

            async def verify(code, case=case):
                return await grader.grade(case, code, True)

            code, trace = await search(
                indent_proof(r["source"]), verify, lean_offset=lean_offset(case)
            )
            check = await grader.grade(case, code, False) if code else {}
            if code and check.get("ok") is not True:
                raise ValueError("Lean disagreement")
            results[name] = {
                "trace": trace,
                "proof": code,
                "axioms": check.get("axioms"),
            }
            print(name, trace[-1])
    freeze(OUT / "results.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    asyncio.run(run(p.parse_args().live))
