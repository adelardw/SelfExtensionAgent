"""Reconcile the second trial against the latest runtime."""

import asyncio
import json
import sys

from experiments.branch_trial.report import report
from experiments.collective_runtime.audit import undo

from .run import inputs, trial

if __name__ == "__main__":
    with inputs(), trial.inputs(), trial.d.study():
        if sys.argv[1:] == ["--regrade"]:
            from experiments.diverse_swarm.regrade import replay

            asyncio.run(replay())
        else:
            print(
                json.dumps(
                    report(
                        lambda h: undo(undo(undo(h, "case_witness"), "hypothesis_game"), "branch_composition")
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
