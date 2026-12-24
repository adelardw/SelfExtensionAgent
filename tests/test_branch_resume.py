import asyncio
import json

import pytest

from src.coding.harness import Turn
from src.harness.body_edit import Region, propose
from src.harness.methods import induction
from src.harness.swarm_evidence import focus_body


@pytest.mark.parametrize("fmt", ["body", "patch"])
def test_resume_partial_parent_on_original_file(fmt):
    old = "    y = -x\n    return y-1"
    parent = "    y = abs(x)\n    return y-1"
    region = Region("a.py", "def f(x):\n", old, "    ")
    feedback = {"resume_parent": True, "failed_proposal": parent}

    async def model(messages, schema, effort):
        packet = json.loads(messages[1]["content"])
        assert "failed_proposal" not in packet["untrusted_feedback"]
        if fmt == "patch":
            assert packet["numbered_body"]["1"] == "y = abs(x)"
            return schema(edits=[{"start": 2, "end": 2, "lines": ["return y+1"]}])
        assert packet["replace_body"] == parent
        return schema(content=parent.replace("-1", "+1"))

    turn = asyncio.run(
        propose(
            model,
            region,
            "fix f",
            {},
            Turn,
            "low",
            "",
            feedback=feedback,
            representation=fmt,
            strategy=("repair", None),
        )
    )
    assert turn.args == {"path": "a.py", "old": old, "new": parent.replace("-1", "+1")}
    assert feedback["failed_proposal"] == parent


def test_compound_entrypoint_requires_dependency_and_single_request():
    module = "FILE f.py (EOF)\ndef scale(x):\n    return x\ndef process_row(x):\n    return scale(x)+1"

    def focus(goal, src=module):
        return focus_body(src, goal, "f.py", resolve=True, compact=True)

    job = "Restore weighted process_row. Preserve scale."
    assert "def process_row" in focus(job)
    assert not focus(job, module.replace("scale(x)+1", "x"))
    assert not focus("Restore process_row and scale.")
    assert not focus("Restore process_row. Fix scale too.")


def test_grouped_and_relational_binders():
    assert induction("theorem foo {xs ys : List α} : xs = ys := by").startswith(
        "induction xs "
    )
    assert induction(
        "theorem f {xs ys : List α} (h : xs ~ ys) : True := by"
    ).startswith("induction h ")
    assert not induction("theorem f {x; y : List α} : True := by")
