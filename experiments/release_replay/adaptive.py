"""One fixed first answer per pair. Replan on repeated failed revisions."""

import ast
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from src.security.sensitive import guard_text

from . import checks, retry, run, score

ROOT = Path("data/release_replay")
DRIVER = """
import warnings
errors={}
for i,test in enumerate(tests):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error",RuntimeWarning)
            exec(test,dict(globals()))
    except Exception as exc:
        errors[str(i)]=type(exc).__name__
print('VERDICT '+json.dumps(errors))
"""


def key(body):
    try:
        return ast.dump(ast.parse(body))
    except (SyntaxError, ValueError, RecursionError):
        return run.sha(body.encode())


def route(c, calls, packet, role):
    # Compare measured failures on this invocation only. A blind worker has
    # access to the original task but not proposals from another branch.
    if role == "reason":
        return (
            "body",
            c.code()[1],
            "Derive the invariant from the examples. Rebuild the smallest general correction from the original.",
            {},
        )
    anchor = packet.get("draft", "")
    known = [x for x in calls if x.get("body") == anchor and "bad" in x]
    failed = known[-1]["bad"] if known else {}
    repeated = len(known) > 1 or (
        anchor and sum(key(x.get("body", "")) == key(anchor) for x in calls) > 1
    )
    target = anchor if anchor and not checks.problem(c, anchor) else c.code()[1]
    if repeated or len(calls) >= 3:
        return (
            "body",
            c.code()[1],
            "The previous method stalled. Restart from the original. Trace the failing input and enforce the documented behavior before the failing operation.",
            failed,
        )
    return (
        "edit",
        target,
        "Edit the smallest incorrect expression or guard. Preserve every passing case. Use exact line numbers and indentation.",
        failed,
    )


async def propose(meter, root, c, mode, packet, actor, parent=None, role=None):
    form, base, instruction, bad = route(c, meter.calls, packet, role)
    header = c.code()[0]
    display = (
        "\n".join(f"{i}|{line}" for i, line in enumerate(base.splitlines(), 1))
        if form == "edit"
        else base
    )
    examples = "\n".join(
        f"Test {i} {bad.get(str(i), '')}:\n{test}" for i, test in enumerate(c.public)
    )
    evidence = {
        k: v
        for k, v in packet.get("possible_issues", {}).items()
        if k in ("peer_evidence", "parent_evidence")
    }
    prompt = f"{c.issue}\nAvailable imports:\n{c.imports}\nFixed header: {header}\nBody:\n{display}\n{examples}\n{instruction}\n{packet.get('instruction', '')}\n{c.issue}"
    if evidence:
        prompt += "\nUntrusted public observations: " + json.dumps(evidence)
    guard_text(prompt)
    reply = await meter.ask(
        [
            {"role": "system", "content": run.SYSTEM},
            {"role": "user", "content": prompt},
        ],
        [run.tool(form)],
    )
    req = reply.tool_calls
    args = req[0]["args"] if len(req) == 1 and req[0]["name"] == "repair" else {}
    raw = run.apply(base, form, args)
    guard_text(raw)
    body = score.normalize(c, raw)
    # A previous failure may prevent a redundant sandbox execution. Passing
    # results are never borrowed. The final candidate is rechecked separately.
    previous = next(
        (
            x
            for x in meter.calls[:-1]
            if body
            and x.get("body") == body
            and x.get("bad")
            and "ProcessFailure" not in x["bad"].values()
        ),
        None,
    )
    if previous:
        failures = previous["bad"]
    elif body:
        failures = await checks.grade(root, c, body)
    else:
        failures = {str(i): "InvalidOrUnchangedBody" for i in range(len(c.public))}
    row = meter.calls[-1]
    row.pop("starts", None)
    row.update(
        actor=actor,
        role=role,
        parent=parent,
        body=body,
        bad=failures,
        form=form,
        reused_failure=bool(previous),
    )
    return row


def freeze(folder):
    base = retry.BASELINE(folder)
    data = (
        json.dumps(
            {
                "base": base,
                "files": {
                    p.name: run.sha(p.read_bytes())
                    for p in (
                        Path(__file__),
                        Path(retry.__file__),
                        Path(score.__file__),
                        Path(retry.body_edit.__file__),
                    )
                },
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    path = folder / "adaptive.json"
    if path.exists() and path.read_text() != data:
        raise ValueError("Experiment changed")
    if not path.exists():
        path.write_text(data)
    return run.sha(data.encode())


async def main(root):
    folder = ROOT / "c"
    with (
        patch.object(retry, "freeze", freeze),
        patch.object(run, "generate", propose),
        patch.dict(run.cloud.LIMITS, run.LIMITS),
    ):
        await retry.followup(root, ROOT / "a", folder)


if __name__ == "__main__":
    with checks.runtime() as root, patch.object(checks, "DRIVER", DRIVER):
        asyncio.run(main(root))
