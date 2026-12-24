"""Re-validate archived public before/after pairs. No held-out queries here."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.swarm_memory.run import checked, engine
from src.harness.memory import Interface, Memory
from src.harness.recovery import Journal, fingerprint
from src.harness.swarm import Issue, Swarm
from src.harness.transfer import learn_repair

ROOT = Path(__file__).parent
SCOPE = "python-public-v1"


def check(src, probe):
    return checked(src + "\ndef total(rows): pass\n", probe)


def seeds():
    archive = ROOT.parent / "swarm_memory"
    for parent, task, arm, fact, witness, challenge, regression in (
        (
            archive / "exact",
            "digits",
            "full",
            "exact-int",
            "unit(10**70-1,10)==70",
            "unit(2**90-1,2)==90",
            "unit(12,10)==2",
        ),
        (
            archive / "exact",
            "geomean",
            "full",
            "exact-int",
            "unit(2**120-1,2**120+1)==2**120-1",
            "unit(2**81-1,2**81+1)==2**81-1",
            "unit(2,3)==2",
        ),
        (
            archive,
            "precision",
            "cold",
            "one-shot",
            "unit(iter([(1,2,3),(1,1,2)]))=={1:(2,0,3),2:(0,3,0)}",
            "unit(iter([(4,4,7)]))=={4:(7,0,0)}",
            "unit(iter([]))=={}",
        ),
    ):
        row = (
            next(
                r
                for r in json.loads((parent / "selection.json").read_bytes())
                if r["arm"] == arm and r["task"] == task
            )
            if parent == archive
            else next(
                r
                for r in json.loads((parent / "selection.json").read_bytes())
                if r["arm"] == arm and r["name"] == task
            )
        )
        store = {}
        for ref in row["calls"][:2]:
            source = json.loads((parent / "calls" / (ref + ".json")).read_bytes())[
                "source"
            ]
            body = engine.extract(source, "source", ("unit",), ("unit",))["unit"].body
            store[fingerprint(body)] = body
        proposals = iter(store)

        def verify(state, store=store, witness=witness):
            if state["unit"] == "blank":
                return Issue(("unit",), "implement")
            if check(store[state["unit"]], witness):
                return True
            return Issue(("unit",), "repair", counterexample=witness)

        with TemporaryDirectory() as d:
            s = Swarm(
                {"unit": "blank"},
                budget=5,
                policy="fixed",
                journal=Journal(Path(d) / "db"),
                run_id=task,
                family="source",
                contract=task,
                memory=Memory("py-v1", {"unit": Interface(task, facts=(fact,))}),
            )
            assert s.solve(verify, lambda t, it=proposals: next(it))
            rule = learn_repair(
                s,
                "unit",
                scope=SCOPE,
                contract=task,
                resolve=store.get,
                check=check,
                challenge=challenge,
                regression=regression,
            )
            if rule is not None:
                yield rule


if __name__ == "__main__":
    print(list(seeds()))
