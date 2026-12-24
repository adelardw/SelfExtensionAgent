from types import SimpleNamespace as NS

import pytest

from src.harness.draft_channel import DraftChannel
from src.harness.integration_contract import contracts, diagnostic, missing_helpers

TASK = "Compute risk. risk.py risk(rows) must use both helpers to evaluate."
SOURCE = "from trim import clean as trim\nimport mean as m\ndef risk(rows):return m.mean(rows)"


def search():
    plan = {k: {"outputs": [k + ".py"]} for k in ("risk", "trim", "mean")}
    plan["risk"]["inputs"] = ["trim.py", "mean.py"]
    return NS(
        verification=True,
        o=NS(harness=NS(config={}), control=NS(version=lambda: 0, pending=False)),
        hierarchy=NS(graph=NS(plan=plan)),
        record=lambda *a, **kw: None,
    )


def test_dispute_requires_exact_contract_and_snapshot():
    s = search()
    s.dependencies = contracts(s, TASK)
    assert diagnostic(s, "risk", "risk.py", SOURCE, "review").startswith(
        "Required imported helpers never referenced: trim."
    )
    assert not diagnostic(
        s,
        "risk",
        "risk.py",
        SOURCE.replace("m.mean(rows)", "m.mean(trim(rows))"),
        "review",
    )
    assert not diagnostic(s, "risk", "other.py", SOURCE, "review")
    s.o.control.pending = True
    assert not diagnostic(s, "risk", "risk.py", SOURCE, "review")
    s.o.harness.config["swarm_dependency_checks"] = False
    assert not contracts(s, TASK)


@pytest.mark.parametrize(
    "phrase", ["must not use both", "must use all three", "may use both", "uses one"]
)
def test_abstain_without_exhaustive_contract(phrase):
    assert not contracts(search(), TASK.replace("must use both", phrase))


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("import mean as m", ""),
        SOURCE + "\nprint(globals())",
        SOURCE + "\nfrom unknown import *",
        "def (",
    ],
)
def test_ambiguous_source(source):
    assert not missing_helpers(source, ("trim", "mean"))


def test_single_cold_merge_uses_text_unless_it_failed():
    ch = DraftChannel()
    assert ch.choose("repair", single=True) == "text"
    assert ch.choose("repair") == "default"
    ch.bad["text"] += 1
    assert ch.choose("repair", single=True) == "default"
