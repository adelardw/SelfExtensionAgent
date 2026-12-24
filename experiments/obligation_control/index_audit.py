"""Static scope on archived sources, with no execution of dependencies or model."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from src.coding.harness import Workspace
from src.coding.obligation_control import ObligationControl

DATA = Path(__file__).resolve().parents[2] / "data/fieldtrial"
PROJECTS = ("toolz", "networkx", "sklearn", "django", "pandas")


def run(project, exports=True):
    root = DATA / ("src-" + project)
    if not root.is_dir():
        raise FileNotFoundError("Missing offline source tree " + project)
    with TemporaryDirectory() as work:
        argv = ("@sea-python", "-m", "pytest", "-q", "--tb=short")
        ws = Workspace(root, Path(work), {"pytest": list(argv)})
        runtime = SimpleNamespace(ws=ws, commands={"pytest": argv}, initial={"pytest"})
        c = ObligationControl(runtime, "")
        c.resolve_exports = exports
        start = perf_counter()
        c.refresh((0, 0, 0))
        elapsed = perf_counter() - start
        rows = list(c.rows.values())
        return {
            "project": project,
            "indexed": len(rows),
            "zero": sum(not r for r in rows),
            "one": sum(len(r) == 1 for r in rows),
            "multiple": sum(len(r) > 1 for r in rows),
            "direct_modules": len(set().union(*rows)),
            "with_export_hints": len(c.aliases),
            "partial": c.partial,
            "seconds": round(elapsed, 3),
            "indexed_digest": hashlib.sha256(
                json.dumps(c.digests, sort_keys=True).encode()
            ).hexdigest(),
        }


def archived_queries(transfer=False, exports=True, names=True):
    """Rank the known test file using only each previously frozen target path."""
    from experiments.branch_trial import run as branch
    from experiments.diverse_swarm import run as diverse
    from experiments.joint_swarm import run as joint
    from experiments.repair_compact import run as pilot
    from experiments.repair_default import run as defaults
    from experiments.repair_holdout import run as holdout

    pairs = {}
    for trial in (pilot, holdout, defaults, branch, joint, diverse):
        for case in trial.CASES.values():
            if case.domain != "lean":
                pairs[(case.repo, case.target, case.suite)] = case.domain
    if transfer:
        from importlib import import_module

        excluded = {path for _, target, suite in pairs for path in (target, suite)}
        pairs = {}
        for name in [
            "branch_composition.run",
            "branch_resume.run",
            "case_witness.tasks",
            "external_plus.releases",
            "field_trial.repair",
            "field_trial.repair_followup",
            "field_trial.screened",
            "swarm_holdout.transfer",
            "swarm_holdout.recheck",
            "failure_feedback.run",
            "collective_policy.tasks",
            "continual.tasks",
            "diverse_followup.run",
            "repair_ledger.run",
        ]:
            trial = import_module("experiments." + name)
            for case in getattr(trial, "CASES", {}).values():
                if getattr(case, "suite", "").endswith(
                    ".py"
                ) and not excluded.intersection({case.target, case.suite}):
                    pairs[(case.repo, case.target, case.suite)] = case.domain
    rows = []
    for repo, target, expected in sorted(pairs):
        root = DATA / ("src-" + repo)
        if not (root / target).is_file() or not (root / expected).is_file():
            raise FileNotFoundError((repo, target, expected))
        with TemporaryDirectory() as work:
            argv = ("@sea-python", "-m", "pytest", "-q", "--tb=short")
            ws = Workspace(root, Path(work), {"pytest": list(argv)})
            runtime = SimpleNamespace(
                ws=ws, commands={"pytest": argv}, initial={"pytest"}
            )
            c = ObligationControl(runtime, "Fix " + target)
            c.resolve_exports = exports
            c.filename_hints = names
            c.refresh((0, 0, 0))
            top = c.focus({target}).get("tests", [])
            rows.append(
                {
                    "repo": repo,
                    "target": target,
                    "domain": pairs[repo, target, expected],
                    "expected": expected,
                    "top3": top,
                    "indexed": expected in c.rows,
                    "hit": expected in top,
                }
            )
    return rows


if __name__ == "__main__":
    import sys

    flags = set(sys.argv[1:])
    if flags & {"--targets", "--transfer"}:
        result = archived_queries(
            "--transfer" in flags,
            "--direct" not in flags,
            not flags.intersection({"--direct", "--exports-only"}),
        )
    else:
        result = [run(p, "--direct" not in flags) for p in PROJECTS]
    print(json.dumps(result, indent=2))
