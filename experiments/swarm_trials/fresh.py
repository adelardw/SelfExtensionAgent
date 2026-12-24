"""Small transfer probe. This module and its private assertions stay outside trial workspaces."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.project_compare import evaluate
from experiments.project_compare.projects import HEADER, Project, copy_package, digest
from src.coding.harness import Workspace
from src.coding.lean import verify

CASES = ("click", "precision", "timing")
LIBRARY = Path(__file__).resolve().parents[1] / "feedback_timing" / "Timing.lean"
GOAL = """theorem projectGoal {α : Type} (hit : α → Bool) {ks : List Nat}
    (p : Plan α ks) (bs : List Bool) (h : accepted hit p bs = true) :
    ∃ xs : List α, xs.length ≤ capacity ks ∧ xs.any hit = true := by"""
GOALS = {
    "click": Project(
        "click",
        "swe",
        "Add click/abbrev.py defining AbbrevGroup as a click.Group subclass. "
        "Override get_command(ctx, cmd_name) to return an exact command first (even hidden), "
        "otherwise the unique visible command having the given nonempty case-sensitive prefix. "
        "Return None for missing or empty prefixes. For ambiguous prefixes raise click.UsageError "
        "with the visible matching names sorted and joined by ', ' in the message. Keep registration "
        "and help intact. A command registered later must be visible immediately.",
        "click/abbrev.py",
        "click/core.py",
    ),
    "precision": Project(
        "precision",
        "ml",
        "Create metric.py with average_precision(y, scores, weights) for equal length 1-D NumPy "
        "arrays with binary labels, finite scores and nonnegative finite sample weights. "
        "Return the scalar non-interpolated weighted average precision, summing precision times "
        "the increase in recall as the threshold decreases. Process equal scores as one group. "
        "Skip zero-weight groups, return 0.0 if total positive weight is zero. "
        "No input mutation. Use at most O(n log n) time and O(n) memory.",
        "metric.py",
        "public.py",
    ),
    "timing": Project(
        "timing",
        "math",
        "Prove the Lean 4.33.1 theorem in namespace Timing using Library.lean. Create proof.txt "
        "containing ONLY the indented tactic body after := by. No markdown, commands, theorem header, "
        "sorry, admit, axioms, options or imports. Every nonblank line must start with two or more "
        "spaces. The public check assembles Library.lean, Goal.lean and your body. The goal is\n"
        + GOAL,
        "proof.txt",
        "Library.lean",
    ),
}
PUBLIC = {
    "click": """import click
from click.abbrev import AbbrevGroup
g = AbbrevGroup('deploy')
ctx = click.Context(g)
for name in ['start', 'stop', 'status', 'save']:
    g.add_command(click.Command(name))
assert g.get_command(ctx, 'sa') is g.commands['save']
assert g.get_command(ctx, 'stop') is g.commands['stop']
assert g.get_command(ctx, 'zzz') is None
try:
    g.get_command(ctx, 'sta')
except click.UsageError as e:
    assert 'start, status' in str(e)
else:
    raise AssertionError('missing ambiguity')
""",
    "precision": """import numpy as np
from metric import average_precision
def ap(y, scores, weights):
    return average_precision(np.array(y), np.array(scores), np.array(weights))
assert np.isclose(ap([1,0,1],[9,8,7],[1,1,1]),5/6)
assert np.isclose(ap([0,1],[1,1],[3,1]),0.25)
assert ap([0],[5],[2]) == 0.0
""",
}
EXTRA = {
    "click": """from click.testing import CliRunner
assert g.get_command(ctx, '') is None and g.get_command(ctx, 'SA') is None
g.add_command(click.Command('stash', hidden=True))
assert g.get_command(ctx, 'stas') is None
assert g.get_command(ctx, 'stash') is g.commands['stash']
g.add_command(click.Command('st', callback=lambda: click.echo('exact')))
assert CliRunner().invoke(g, ['st']).output == 'exact\\n'
g.add_command(click.Command('sample', callback=lambda: click.echo('sample')))
assert CliRunner().invoke(g, ['sam']).output == 'sample\\n'
r = CliRunner().invoke(g, ['sa'])
assert r.exit_code == 2 and 'sample, save' in r.output
assert 'stash' not in CliRunner().invoke(g,['--help']).output
assert g.list_commands(ctx) == sorted(g.commands)
""",
    "precision": """assert ap([], [], []) == 0.0
assert ap([1,0,0],[1,2,3],[0,0,1]) == 0.0
rng = np.random.default_rng(108)
for n in [2, 17, 91, 500]:
    y = rng.integers(2, size=n)
    s = rng.integers(-9, 10, size=n)
    w = rng.integers(0, 5, size=n) / 3.0
    before = [a.copy() for a in (y,s,w)]
    expected = 0.0
    for t in np.unique(s[(y == 1) & (w > 0)]):
        expected += (w[y == 1][s[y == 1] == t].sum() / w[y == 1].sum()
                     * w[(s >= t) & (y == 1)].sum() / w[s >= t].sum())
    assert np.isclose(average_precision(y,s,w), expected, atol=1e-10, rtol=1e-9)
    assert all(np.array_equal(a,b) for a,b in zip(before,(y,s,w)))
""",
}


def fingerprint():
    return [
        digest(path.read_bytes())
        for path in (Path(__file__), LIBRARY, Path(evaluate.__file__))
    ]


def build(root, case):
    p = GOALS[case]
    if case == "click":
        copy_package(root, case)
    if p.domain == "math":
        (root / p.reference).write_bytes(LIBRARY.read_bytes())
        (root / "Goal.lean").write_text("namespace Timing\n" + GOAL + "\n")
    else:
        (root / "public.py").write_text(HEADER + PUBLIC[case])
    return p


async def grade(case, code, public):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        p = build(root, case)
        reason = evaluate.validate(p, code)
        if reason:
            return {"ok": False, "output": reason}
        (root / p.target).write_text(code)
        if p.domain == "math":
            body = (
                (root / p.reference).read_text()
                + "\n"
                + (root / "Goal.lean").read_text()
            )
            (root / "Final.lean").write_text(body + code + "\nend Timing\n")
            session = root / ".sea" / "check"
            session.mkdir(parents=True)
            ws = Workspace(root, session, {})
            try:
                result = await asyncio.wait_for(
                    verify(ws, "lean:Final.lean#Timing.projectGoal"), 35
                )
            finally:
                ws._scratch.cleanup()
            output = (
                result["output"]
                .replace(str(root), "PROJECT")
                .replace(str(Path.home()), "HOME")
            )
            if any(
                s in output
                for s in ("sandbox_apply", "sandbox-exec:", "unavailable offline")
            ):
                raise RuntimeError("Sandbox or toolchain unavailable")
            return {
                "ok": bool(result["ok"]),
                "output": output[-2200:],
                "axioms": result.get("axioms"),
            }
        script = (root / "public.py").read_text()
        return await evaluate.execute(
            p, root, script if public else script + EXTRA[case]
        )
