"""Fresh replication of every ML arm with the promised scikit-learn dependency."""

import argparse
import asyncio
import json
import sys
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial.checks import DATA, copy_deps, grade

from . import run
from .controls import GOOD
from .run import CASES, HERE, F, core

ROOT = HERE / "ml"
ORDER = [job for job in run.jobs() if CASES[job[0]].domain == "ml"]


def plan():
    if json.loads((HERE / "manifest.json").read_text()) != json.loads(
        json.dumps(run.manifest())
    ):
        raise ValueError("pilot mismatch")
    return {
        "script": F(Path(__file__).read_text()),
        "parent": F(run.manifest()),
        "correction": "All and only ML rerun regardless of original result. Install dependencies for all previews and scoring. Same conditions. No pooling with replaced trajectories.",
        "packages": {
            p.name: p.version for p in distributions(path=[str(DATA / "ml-deps")])
        },
        "order": ORDER,
    }


async def control():
    with TemporaryDirectory() as tmp:
        runtime = Path(tmp).resolve()
        copy_deps(runtime)
        for key in sorted({j[0] for j in ORDER}):
            probe = "import sklearn\nfrom sklearn.metrics import precision_score\nassert precision_score([0,1],[0,1]) == 1\n"
            for hidden in [False, True]:
                out = await grade(CASES[key], probe + GOOD[key], hidden, runtime)
                if not out["ok"]:
                    raise ValueError(out["output"][-440:])
            print(key, "scikit-learn runtime verified")


_LAB = run.Lab


class WithDeps(_LAB):
    async def overview(self):
        if not (self.runtime / "runtime").exists():
            copy_deps(self.runtime)
        return await super().overview()

    async def preview_candidate(self, *args, **kwargs):
        if not (self.runtime / "runtime").exists():
            copy_deps(self.runtime)
        result = await super().preview_candidate(*args, **kwargs)
        if "No module named 'sklearn'" in result["output"]:
            raise RuntimeError("runtime not available")
        return result


async def launch(m):
    for i, job in enumerate(ORDER):
        if job[1] != m or run.name_for(*job).exists():
            continue
        p = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "experiments.decision_trial.ml_runtime", "one", str(i)
        )
        if await p.wait():
            raise RuntimeError("failed ML job")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "live", "one"))
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    file = ROOT / "plan.json"
    if args.action == "freeze":
        ROOT.mkdir(exist_ok=True)
        asyncio.run(control())
        core.freeze(file, plan())
        return
    if json.loads(file.read_text()) != plan():
        raise RuntimeError("unregistered version")
    with patch.object(run, "RUNS", ROOT), patch.object(run, "Lab", WithDeps):
        if args.action == "one":
            asyncio.run(run.solve(*ORDER[args.index]))
        elif args.index in (0, 1):
            asyncio.run(launch(args.index))
        else:
            raise ValueError("expected model index")


if __name__ == "__main__":
    main()
