"""Independent executable check of the non-Python domain adapter."""

import asyncio
import json
from types import SimpleNamespace as NS

from src.coding.control import SessionControl
from src.coding.project_tools import _run
from src.coding.swarm_search import SwarmSearch
from src.harness.discovery import Discovery, Domain
from src.runtime import hitl


async def observe(domain, source, inputs):
    return await _run(source, [seq for (seq,) in inputs])


async def main():
    hitl.set_work_mode("auto")
    control = SessionControl()
    control.execution = "auto"
    spec = Domain("total.js", "solve", (([3, 5, 7],), ([1, 1, 1],)), sum, observe)
    owner = NS(
        control=control,
        ws=NS(experiment_domains={"total": spec}),
        harness=NS(config={}),
        supervisor=NS(event=lambda *args, **kw: None),
    )
    search = SwarmSearch(owner, "adaptive")
    search.verification = True
    discovery = Discovery.bind(search, "", ["total"])
    rows = []
    for body in (
        "(a[1]||0)*3",
        "a.length ? (a[0]+a[a.length-1])*a.length/2 : 0",
        "a.reduce((x,y)=>x+y,0)",
    ):
        source = f"function solve(a){{return {body}}}"
        assert await observe(spec, source, spec.seeds) == [15, 3]
        note = await discovery.probe(search, "total", source, "live")
        rows.append({"expression": body, "witness": note})
    assert rows[0]["witness"] and rows[1]["witness"] and rows[2]["witness"] == ""
    print(json.dumps({"subjects": rows, "events": search.trace}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
