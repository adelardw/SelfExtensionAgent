"""Post hoc API audit. Keep the original grader and all original scores intact."""

import asyncio
import json
from dataclasses import replace
from unittest.mock import patch

from . import trial as tr
from .audit import additional, verify_versions
from .caller.study import ROOT, read
from .projects import CASES

# Execute inside the isolated copy. Capture actual return before the adapter
# reduces an object to its string, list or other serialized representation.
WRAPPER = """
from typing import get_type_hints, get_origin
def check_return(original):
    annotation = get_type_hints(original)["return"]
    required = get_origin(annotation) or annotation
    def checked(*args, **kwargs):
        result = original(*args, **kwargs)
        if not isinstance(result, required):
            raise TypeError("expected API return type " + required.__name__)
        return result
    return checked
"""


def typed_case(t):
    target = {
        "join_options": "join_options",
        "wrap_text": "wrap_text",
        "include_query_params": "URL.include_query_params",
        "make_absolute_url": "URLPath.make_absolute_url",
        "merge": "QueryParams.merge",
        "add": "QueryParams.add",
    }[t.method]
    import_line, rest = t.adapter.split("\n", 1)
    if target.startswith("URLPath."):
        import_line += ", URL"
    return replace(
        t,
        adapter=f"{import_line}\n{WRAPPER}\n{target} = check_return({target})\n{rest}",
    )


def installed(t):
    return patch.multiple(
        tr.run, TASKS={t.package: t.task()}, reference=lambda _: t.reference
    )


async def strict(k, code):
    t = typed_case(CASES[k])
    with installed(t):
        p = tr.run.project(t.package)
        cases = list(t.public + t.inputs() + t.held) + additional().get(k, [])
        good = 0
        for start in range(0, len(cases), 10):
            batch = cases[start : start + 10]
            try:
                values = await tr.run.observe(p, code, batch)
            except ValueError as exc:
                last = str(exc).strip().splitlines()[-1]
                reason = (
                    "wrong API type"
                    if "TypeError: expected API return type " in last
                    else last.partition(":")[0]
                )
                if reason not in (
                    "NameError",
                    "TypeError",
                    "AttributeError",
                    "ValueError",
                    "ImportError",
                    "RecursionError",
                    "wrong API type",
                ):
                    raise
                return {
                    "ok": False,
                    "reason": reason,
                    "passed_before_failure": good,
                }
            good += sum(
                value == t.reference(*args)
                for args, value in zip(batch, values, strict=True)
            )
        return {"ok": good == len(cases), "correct": good, "total": len(cases)}


async def main():
    verify_versions()
    tr.hitl.set_work_mode("auto")
    report = {}
    for path in [tr.OUT, ROOT]:
        for f in sorted(path.glob("*-?-?-*.json")):
            r = read(f)
            if r["public"] and r["hidden"]:
                report[str(f.relative_to(tr.HERE))] = await strict(
                    f.stem.split("-")[0], r["code"]
                )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(main())
