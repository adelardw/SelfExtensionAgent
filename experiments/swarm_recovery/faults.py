"""Inject abrupt process death at every invocation, before or after a durable receipt."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.swarm_structure.demo import example, verify, worker
from src.harness.recovery import Journal
from src.harness.swarm import Swarm


class FaultJournal(Journal):
    def __init__(self, path, at, phase):
        self.at = at
        self.phase = phase
        super().__init__(path)

    def commit(self, run_id, used, *args, **kwargs):
        if self.at == used and self.phase == "before":
            os._exit(22)
        super().commit(run_id, used, *args, **kwargs)
        if self.at == used and self.phase == "after":
            os._exit(22)


def engine(db):
    return Swarm(
        example().state,
        journal=db,
        learn=True,
        contract="demo-1",
        run_id="run",
        family="format",
        budget=17,
    )


def sweep():
    ref = example()
    expected = ref.solve(verify, worker)
    assert expected
    outcomes = []
    for phase in ["before", "after"]:
        for stop in range(1, ref.used + 1):
            with TemporaryDirectory() as d:
                path = Path(d) / "store"
                child = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "experiments.swarm_recovery.faults",
                        "--kill",
                        str(stop),
                        phase,
                        str(path),
                    ],
                    check=False,
                    timeout=15,
                )
                assert child.returncode == 22
                db = Journal(path)
                resumed = engine(db)
                assert resumed.used == stop
                cached = len(resumed.tape)
                assert cached == stop - int(phase == "before")
                assert resumed.solve(verify, worker) == expected
                assert resumed.events == ref.events and not resumed.pending
                assert resumed.used == ref.used + int(phase == "before")
                done = engine(db)
                assert done.solve(None, None) == expected and done.used == resumed.used
                with db.transaction() as con:
                    assert con.execute(
                        "SELECT max(wins),max(losses) FROM lessons"
                    ).fetchone() == (1, 1)
                outcomes.append(
                    {
                        "phase": phase,
                        "stop": stop,
                        "replayed": cached,
                        "charged": done.used,
                    }
                )
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kill", nargs=3)
    args = parser.parse_args()
    if args.kill:
        stop, phase, path = args.kill
        engine(FaultJournal(path, int(stop), phase)).solve(verify, worker)
        raise RuntimeError("missed injection")
    print(json.dumps(sweep(), indent=2))
