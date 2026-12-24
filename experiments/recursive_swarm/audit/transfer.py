"""Near transfer, defined after inspection of the original examples."""

import asyncio
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.coding.swarm_evidence import lean_focus

from ..run import ROOT, engine, suite
from .lemma_search import plans

GOALS = {
    "lengths": (
        "swarm_space/Space.lean",
        "PromptSpace",
        """theorem projectGoal {V m n : Nat} (p q : Prompt V)
    (hp : p ∈ window V m) (hq : q ∈ layer V n) :
    [q, p ++ q, p] ∈ tuples [n,m+n,m] V ∧ (q ++ p).length ≥ n := by""",
    ),
    "reordered": (
        "certified_portfolio/Portfolio.lean",
        "Portfolio",
        """theorem projectGoal {α : Type} (ok shape : α → Bool) (n : Nat) (old xs ys : List α)
    (necessary : ∀ a, ok a = true → shape a = true)
    (ha : ys.any ok = true) (h : (run ok n xs).isSome = true) :
    ∃ a ∈ (weave xs (protect shape old ys)).take (2*n), ok a = true := by""",
    ),
    "serial": (
        "swarm_feedback/Serial.lean",
        "Serial",
        """theorem projectGoal {J R : Type} (api : J → R) (xs ys : List J) (seen : List R) :
    queue api (xs ++ ys) seen = queue api xs seen ++ queue api ys [] := by""",
    ),
}


async def main():
    report = {}
    with patch.object(suite, "PROOFS", GOALS):
        for case in GOALS:
            with TemporaryDirectory() as d:
                p = suite.build(Path(d), case)
                ref = lean_focus((Path(d) / p.reference).read_text(), p.goal, 2400)
            rows = []
            for body in islice(plans(p.goal, ref), 4):
                result = await suite.grade(case, body, True)
                rows.append(
                    {"body": body, "ok": result["ok"], "axioms": result.get("axioms")}
                )
                if result["ok"]:
                    break
            print(case, len(rows), any(r["ok"] for r in rows), flush=True)
            report[case] = rows
    engine.freeze(ROOT / "audit" / "transfer.json", report)


if __name__ == "__main__":
    asyncio.run(main())
