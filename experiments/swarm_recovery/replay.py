"""Inject failure into frozen 9B calibration paths. No network."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue, Swarm

from . import run


class Outage(Exception):
    pass


def restore(row, stop, phase):
    delivered = []

    class Interrupted(Journal):
        fails = True

        def commit(self, rid, used, *args, **kwargs):
            if self.fails and used == stop and phase == "before":
                raise Outage
            super().commit(rid, used, *args, **kwargs)
            if self.fails and used == stop and phase == "after":
                raise Outage

    def render(state):
        return (
            "\n\n".join(
                "" if ref == "empty" else (folder / ref).read_text()
                for ref in state.values()
            )
            + "\n"
        )

    def verify(state):
        if all(v == "empty" for v in state.values()):
            return Issue(run.NAMES, "build")
        return True if run.check(case, render(state)) else Issue(run.NAMES, "build")

    def worker(t):
        idx = (
            (t.ticket - 1) * 2
            + (2 if t.mode == "review" else 0)
            + run.NAMES.index(t.target)
        )
        assert t.mode == row["modes"][idx]
        delivered.append(idx)
        rec = json.loads((run.CALLS / (row["used"][idx] + ".json")).read_text())
        units = run.extract(rec["source"], t.actor, (t.target,), run.NAMES)
        if t.target not in units:
            return None
        text = units[t.target].body
        key = fingerprint(text)
        (folder / key).write_text(text)
        return key

    case = run.CASES[row["case"]]
    with TemporaryDirectory() as d:
        folder = Path(d)
        db = Interrupted(folder / "db")

        def engine(journal):
            return Swarm(
                dict.fromkeys(run.NAMES, "empty"),
                budget=13,
                learn=True,
                journal=journal,
                run_id=row["case"],
                contract=fingerprint(case.__dict__),
                family=case.family,
            )

        try:
            engine(db).solve(verify, worker)
        except Outage:
            pass
        else:
            raise AssertionError("fault missed")
        s = engine(Journal(folder / "db"))
        result = s.solve(verify, worker)
        assert s.finished and not s.pending
        assert render(result) == row["source"]
        assert s.used == 9 + int(phase == "before")
        assert len(delivered) == 6 + int(
            phase == "before" and stop in (2, 3, 5, 6, 7, 8)
        )
        return {
            "case": row["case"],
            "phase": phase,
            "stop": stop,
            "charged": s.used,
            "cached_requests": len(delivered),
            "match": True,
        }


def main():
    rows = json.loads((run.ROOT / "selection.json").read_text())
    out = [
        restore(row, i, phase)
        for row in rows
        if row["case"] in {"merge", "loss"}
        for phase in ["before", "after"]
        for i in range(1, 10)
    ]
    run.freeze(run.ROOT / "replay.json", out)
    print(len(out), "matched")


if __name__ == "__main__":
    main()
