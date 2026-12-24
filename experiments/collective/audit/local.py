"""Diagnostic outside the pilot. Compare the extra runtime solver with a generic constructor step."""

import asyncio
import re

from src.harness.contracts import alternate_proof, assemble, goals

from ..run import ROOT, base, fixtures, run


def branchwise(goal, ref):
    rw = re.findall(r"(?m)^(?:theorem|lemma) (\w+) [^\n]*↔", ref)
    for row in re.split(r"\n(?=\S)", ref):
        m = re.match(r"(theorem|lemma) (\w+) ", row)
        if m and "↔" in row:
            rw.append(m[2])
    facts = ", ".join(dict.fromkeys(rw))
    bodies = []
    for part in goals(goal):
        choices = ["assumption", "omega"]
        if facts:
            choices.append(f"simp only [{facts}] at * <;> omega")
        for row in re.split(r"\n(?=\S)", ref):
            m = re.match(r"inductive (\w+) ", row)
            if m and m[1] in part:
                for ctor in re.findall(r"(?m)^\s*\| (\w+)\b", row)[:6]:
                    choices.append(
                        f"apply {m[1]}.{ctor} <;> first | assumption | omega | (simp only [{facts}] at * <;> omega)"
                    )
        bodies.append("solve\n" + "\n".join("| " + t for t in choices))
    return assemble(bodies)


async def main():
    task = run.read(ROOT / "manifest.json")["tasks"]["gate"]
    rows = []
    with fixtures():
        for fn in (alternate_proof, branchwise):
            body = fn(task["goal"], task["reference"])
            r = await base.grade("gate", body, False)
            print(fn.__name__, r["ok"], r["output"][-155:])
            rows.append(
                {
                    "strategy": fn.__name__,
                    "body": body,
                    "ok": r["ok"],
                    "axioms": r.get("axioms"),
                }
            )
    run.engine.freeze(ROOT / "audit/local.json", rows)


if __name__ == "__main__":
    asyncio.run(main())
