"""Use the original runner with a second cohort and independent output directory."""

import argparse
import asyncio
from unittest.mock import patch

from .. import run as base
from .projects import CASES, ROOT, VERSIONS, fixtures

design_v1 = base.design


def design():
    with patch.object(base, "ROOT", ROOT.parent):
        spec = design_v1()
    for name in ("run.py", "projects.py", "protocol.md", "implementation.patch"):
        p = ROOT / name
        spec["files"][str(p.relative_to(ROOT.parents[1]))] = base.digest(p.read_bytes())
    return spec


class Trial(base.Trial):
    async def run(self, *args, **kwargs):
        result = await super().run(*args, **kwargs)
        result["swarm_search"][-1]["budget"] = self.token_budget.packet()
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--score", action="store_true")
    with patch.multiple(
        base,
        ROOT=ROOT,
        RUNS=ROOT / "runs",
        CASES=CASES,
        VERSIONS=VERSIONS,
        fixtures=fixtures,
        Trial=Trial,
        design=design,
    ):
        asyncio.run(base.main(**vars(parser.parse_args())))
