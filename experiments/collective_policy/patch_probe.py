"""Exploratory paired follow-up on known tasks, with a different default encoding."""

import asyncio
import fcntl
import json
import sys
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from src.coding.model import OutputBudgetExceeded
from src.harness.continual import Controller

from . import report as audit
from . import run as r

ROOT = r.ROOT.with_name("patch_trial")
ARMS = ("base", "recursive")
original = r.manifest
defaults = r.settings


def settings(arm, model):
    return dict(defaults(arm, model), swarm_line_patches=True)


def manifest():
    m = original()
    m["scripts"]["collective_policy/patch_probe.py"] = r.v.core.fingerprint(
        Path(__file__).read_text()
    )
    m["criterion"] = (
        "Post hoc diagnostic. Same nine targets and limits as trial. Both arms use numbered patches "
        "for the first Python proposal, then standard adaptation, including the stock long-body patch option. "
        "Compare final delivery under adaptive versus base, retain failures. No claims of independent replication."
    )
    return m


class Probe(Controller):
    first = True

    def select(self, chunk, default, invalid):
        if self.first and chunk.path.endswith(".py"):
            self.first = False
            self.search.record(
                "profile-choice",
                language="py",
                default=default,
                selected="patch",
                reason="probe",
            )
            return "patch", None
        return super().select(chunk, default, invalid)

    async def observe(self, call, kind, choice, chunk=None):
        try:
            return await super().observe(call, kind, choice, chunk)
        except (ValueError, OutputBudgetExceeded) as exc:
            # Closed labels only. No raw content, free-form diagnostics or hidden checks.
            if isinstance(exc, ValidationError):
                reason = "schema"
            elif isinstance(exc, OutputBudgetExceeded):
                reason = "truncated"
            elif isinstance(exc.__cause__, SyntaxError):
                reason = "syntax"
            else:
                reason = {
                    "Invalid or overlapping replacement": "range",
                    "Expected physical lines": "multiline",
                    "Unchanged proposal": "unchanged",
                    "Keep the definition and its scope intact": "scope",
                    "Return just the complete indented body": "wrapper",
                }.get(str(exc), "other")
            self.search.record(
                "probe-rejection", language=kind, choice=choice, reason=reason
            )
            raise


async def main(args):
    with (
        patch.multiple(r, ROOT=ROOT, ARMS=ARMS, manifest=manifest, settings=settings),
        patch.multiple(audit, ROOT=ROOT, ARMS=ARMS, manifest=manifest),
        patch("src.harness.continual.Controller", Probe),
    ):
        if args == ["report"]:
            with r.study():
                print(json.dumps(audit.report(), sort_keys=True, indent=2))
        elif args == ["live", "--live"]:
            with (ROOT / "live.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                processes = [
                    await asyncio.create_subprocess_exec(
                        sys.executable, "-u", "-m", __spec__.name, str(i), "--live"
                    )
                    for i in range(r.SHARDS)
                ]
                if any(await asyncio.gather(*(p.wait() for p in processes))):
                    raise RuntimeError("incomplete trial")
        else:
            await r.execute(args)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
