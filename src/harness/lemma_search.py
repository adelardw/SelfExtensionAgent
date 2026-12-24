"""Exploratory retrieval of checked Lean proposals without a solution database."""

import re

from src.coding.swarm_evidence import lean_binders

IDENT = r"[A-Za-z_][A-Za-z0-9_']*"


def plans(goal, reference):
    """Suggest bounded, untrusted tactic bodies from sanitized declaration names."""
    if len(goal) > 16000 or len(reference) > 12000:
        return
    header = goal.rsplit("theorem ", 1)[-1].partition(":= by")[0].strip()
    name = re.match(IDENT + r"\s+", header)
    parsed = lean_binders(header[name.end() :]) if name else None
    if not parsed or len(parsed[0]) > 48:
        return
    local, conclusion = parsed
    eq, iff, forward, inductive = [], [], [], []
    for row in re.split(r"\n(?=\S)", reference):
        decl = re.match(r"(theorem|lemma|inductive) (" + IDENT + r")\s+", row)
        if not decl:
            continue
        key = decl[2]
        if decl[1] == "inductive":
            inductive.extend(
                key + "." + n
                for n in re.findall(r"(?m)^\s*\| (" + IDENT + r")\b", row)[:4]
            )
            continue
        rule = lean_binders(row[decl.end() :])
        if not rule:
            continue
        args, out = rule
        if "↔" in out:
            iff.append(key)
        elif (
            " = " in out
            and " = true" not in out
            and set(re.findall(IDENT, out.split(" = ")[0]))
            & set(re.findall(IDENT, conclusion))
        ):
            # A section variable may be an extra explicit parameter of the rule.
            free = [
                x
                for x in local
                if x not in args
                and re.search(r"\b" + re.escape(x) + r"\b", row)
                and re.fullmatch(IDENT, x)
            ]
            if free:
                eq.append(key + " " + free[0])
            eq.append(key)
        if any("(" + a + " :" in row and a.startswith("h") for a in args):
            forward.append(key)

    # Convert membership assumptions to length bounds; backchain with local constructors.
    if "∧" in conclusion and inductive:
        for rule in forward[:2]:
            facts = ", ".join(iff[:4] + ["List.length_append"])
            ctors = " | ".join("apply " + n for n in inductive[:6])
            yield f"  simp only [{facts}] at *\n  constructor\n  · apply {rule}\n    repeat' first | assumption | (simp only [List.length_append]; omega) | omega | {ctors}\n  · omega\n"
    # Rewrite a function with its conditional identity, solve side conditions by
    # hypotheses, then match the RHS of an iff and apply a forward lemma.
    for rewrite in eq[:2]:
        for bridge in iff[:2]:
            for rule in [n for n in forward if n != rewrite.split()[0]][:2]:
                yield (
                    f"  rw [{rewrite}] <;> try assumption\n"
                    f"  rw [← {bridge}]\n  apply {rule}\n  assumption\n"
                )
    for rule in forward[:2]:
        yield f"  apply {rule} <;> solve_by_elim\n"
