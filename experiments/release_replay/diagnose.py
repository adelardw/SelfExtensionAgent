"""Offline investigation only. Preserve archived prompts, grades and failures."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from . import checks, run, score

# Keep stdout strict. Unexpected output is still a failure. Record only warning
# categories and the test index so candidate-controlled text cannot spoof a report.
DIAGNOSTIC_DRIVER = """
import warnings as _warnings
errors={}
for i,test in enumerate(tests):
    with _warnings.catch_warnings(record=True) as caught:
        try:
            exec(test,dict(globals()))
        except Exception as exc:
            errors[str(i)]=type(exc).__name__
        if caught:
            errors[str(i)]=errors.get(str(i),'Passed')+'With'+caught[0].category.__name__
print('VERDICT '+json.dumps(errors))
"""

# This stress check was designed after observing the failure. It is never used
# for ranking or selection. At the domain boundary the contract requires ValueError.
STRICT = """with np.errstate(divide='raise', invalid='raise'):
    with raises(ValueError):
        f([-1.0],[0.0])
    with raises(ValueError):
        f([0.0],[-1.0])"""


async def details(root, c, body, *, fixed=False):
    n = len(c.public) + len(c.hidden)
    with patch.object(checks, "DRIVER", DIAGNOSTIC_DRIVER):
        data = await checks.grade(root, c, body, hidden=True, fixed=fixed)
    if "ProcessFailure" in data.values() or "InvalidReport" in data.values():
        raise RuntimeError("No diagnostic verdict")
    observed = {k: v.partition("With")[2] for k, v in data.items() if "With" in v}
    data = {
        k: v.partition("With")[0]
        for k, v in data.items()
        if not v.startswith("PassedWith")
    }
    return {
        "public": {k: v for k, v in data.items() if int(k) < len(c.public)},
        "hidden": {k: v for k, v in data.items() if len(c.public) <= int(k) < n},
        "warnings": observed,
    }


async def diagnose(folder, root):
    reports = []
    c = run.CASES["log"]
    strict = replace(c, public=(STRICT,), hidden=())
    control = await checks.grade(root, strict, c.code(True)[1], fixed=True)
    if control:
        raise ValueError("Upstream release does not meet stress check")
    for batch in ["a", "b"]:
        for path in sorted((folder / batch).glob("*-*.json")):
            item = score.read(path)
            for i, call in enumerate(item["calls"]):
                if "ProcessFailure" not in call.get("bad", {}).values():
                    continue
                c = run.CASES[item["task"]]
                report = {
                    "batch": batch,
                    "run": path.stem,
                    "index": i,
                    **await details(root, c, call["body"]),
                }
                if item["task"] == "log":
                    report["strict_boundary"] = await checks.grade(
                        root, strict, call["body"]
                    )
                reports.append(report)
                print(report, flush=True)
    (folder / "diagnostics.json").write_text(
        json.dumps({"strict_control": control, "reports": reports}, indent=2) + "\n"
    )


if __name__ == "__main__":
    with checks.runtime() as root:
        asyncio.run(diagnose(Path("data/release_replay"), root))
