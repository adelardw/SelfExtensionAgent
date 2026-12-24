"""Retrospective only. No service request and no imported candidate code."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

from experiments.chain.final import CASES, base
from src.coding.control import SessionControl
from src.coding.swarm_search import SwarmSearch
from src.harness.discovery import Discovery
from src.runtime import hitl


async def main():
    hitl.set_work_mode("auto")
    case = CASES["filters"]
    name = "glue"
    cfg = base.config(case, "unused", "chain")
    ctl = SessionControl()
    ctl.execution = "auto"
    owner = NS(
        control=ctl,
        ws=NS(),
        harness=NS(config=cfg),
        supervisor=NS(event=lambda *args, **kw: None),
    )
    search = SwarmSearch(owner, "adaptive")
    search.verification = True
    discovery = Discovery.bind(search, case["task"], list(case["modules"]))
    # The hidden checker is called only after binding and collecting witnesses.
    output = {}
    for folder in ("final", "repeat"):
        for path in sorted(
            (Path(__file__).parent.parent / "chain" / folder).glob("filters-*-*.json")
        ):
            answer = json.loads(path.read_text())["answer"]
            if not (await base.grade(case, answer, name))["ok"]:
                continue
            note = await discovery.probe(search, name, answer[name], "live")
            grade = await base.grade(case, answer)
            corrected = await base.grade(case, {**answer, name: case["oracle"][name]})
            assert grade["exit_code"] >= 0 and corrected["exit_code"] >= 0
            output[folder + "/" + path.stem] = {
                "witness": note,
                "hidden": grade["ok"],
                "replacement": corrected["ok"],
            }
    assert await discovery.probe(search, name, case["oracle"][name], "live") == ""
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
