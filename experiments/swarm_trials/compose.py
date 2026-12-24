"""Replay two checked milestones in a joint Lean environment. Expose signatures only."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.project_compare import evaluate, projects
from experiments.swarm_trials import fresh
from src.coding.harness import Workspace
from src.coding.lean import check_dependencies, verify

ROOT = Path(__file__).resolve().parent
PORTFOLIO = projects.PROOFS["portfolio"]
FILES = (
    (
        ROOT / "evidence",
        "portfolio",
        1,
        ROOT.parent / PORTFOLIO[0],
        PORTFOLIO[2],
        "Portfolio",
    ),
    (ROOT / "fresh_run", "timing", 3, fresh.LIBRARY, fresh.GOAL, "Timing"),
)
GOAL = """theorem integrated {α : Type} (hit : α → Bool) {ks : List Nat}
    (p : Plan α ks) (bs : List Bool) (h : accepted hit p bs = true)
    (ys zs : List α) :
    ∃ xs : List α, xs.length ≤ capacity ks ∧
      (run hit (2 * (2 * xs.length)) (weave (weave xs ys) zs)).isSome = true := by"""
PROJECT = projects.Project(
    "compose",
    "math",
    "Prove a Lean 4.33.1 theorem integrating two previously proved results. "
    "The checker already has both libraries, open Timing Portfolio, in namespace Integration. "
    "Interface.lean lists available results, no need to reprove them. "
    "Create proof.txt with only the tactic body indented by at least two spaces on each line. "
    "No imports, new declarations, axioms, options, sorry, admit, markdown or theorem header. "
    "The goal is\n" + GOAL,
    "proof.txt",
    "Interface.lean",
)


def inputs():
    """Only accepted immutable artifacts. The kernel rechecks everything together on each invocation."""
    parts, signatures = ["import Std\n"], []
    for folder, case, stage, library, header, ns in FILES:
        row = json.loads((folder / f"{case}-{stage}-adaptive.json").read_text())
        scores = json.loads((folder / "scores.json").read_text())
        (score,) = [
            s
            for s in scores
            if (s["case"], s["arm"], s["stage"]) == (case, "adaptive", stage)
        ]
        body = row["source"]
        if not (
            score["passed"]
            and row["public"]
            and row["status"] == "done"
            and (row["case"], row["arm"], row["stage"]) == (case, "adaptive", stage)
            and projects.digest(body.encode()) == row["source_hash"] == score["sha256"]
            and not evaluate.validate(PROJECT, body)
        ):
            raise ValueError("Invalid prerequisite")
        text = library.read_text()
        if not text.startswith("import Std\n"):
            raise ValueError("Unexpected prerequisite import")
        parts += [
            text.removeprefix("import Std\n"),
            f"namespace {ns}",
            header,
            body,
            f"end {ns}",
            f"#print axioms {ns}.projectGoal",
        ]
        signatures.append(
            header.removesuffix(" := by").replace(
                "theorem projectGoal", f"theorem {ns}.projectGoal"
            )
        )
    parts += ["namespace Integration", "open Timing Portfolio"]
    signatures += [
        (
            "theorem Portfolio.success_iff {α : Type} (ok : α → Bool) (b : Nat) (xs : List α) :\n"
            "    (run ok b xs).isSome = true ↔ ∃ x ∈ xs.take b, ok x = true"
        ),
        "-- Std includes List.take_length and List.any_eq_true.",
    ]
    return "\n".join(parts) + "\n", "\n\n".join(signatures) + "\n"


def fingerprint():
    return [
        projects.digest(Path(__file__).read_bytes()),
        *(projects.digest(x.encode()) for x in inputs()),
    ]


def build(root):
    _, api = inputs()
    (root / PROJECT.reference).write_text(api)
    (root / "Goal.lean").write_text(GOAL + "\n")
    return PROJECT


async def check(code=None):
    """Compile the dependencies alone on preflight and recompile them with every submitted proof."""
    source, _ = inputs()
    if code is not None:
        reason = evaluate.validate(PROJECT, code)
        if reason:
            return {"ok": False, "output": reason}
        source += GOAL + "\n" + code + "\n"
    source += "end Integration\n"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "Combined.lean").write_text(source)
        session = root / ".sea" / "check"
        session.mkdir(parents=True)
        ws = Workspace(root, session, {})
        try:
            label = "lean:Combined.lean" + (
                "#Integration.integrated" if code is not None else ""
            )
            result = await asyncio.wait_for(verify(ws, label), 35)
        finally:
            ws._scratch.cleanup()
        text = (
            result["output"]
            .replace(str(root), "PROJECT")
            .replace(str(Path.home()), "HOME")
        )
        if any(
            s in text for s in ("sandbox_apply", "sandbox-exec:", "unavailable offline")
        ):
            raise RuntimeError("Sandbox or toolchain unavailable")
        if result["ok"]:
            for ns in ("Portfolio", "Timing"):
                check_dependencies(text, ns + ".projectGoal")
        # No library source or proof bodies in feedback.
        output = "\n".join(
            line for line in text.splitlines() if not line.startswith("'")
        )
        return {
            "ok": bool(result["ok"]),
            "output": output[-1800:],
            "axioms": result.get("axioms"),
        }
