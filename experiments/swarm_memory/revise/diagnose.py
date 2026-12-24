"""Public diagnostic probe. Only bounded numeric data or fixed labels leave sandbox."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.swarm_recovery import run as engine


def diagnostic(source, example):
    if engine.ev.validate(engine.P, source):
        return "invalid module"
    left = example.split("==")[0]
    script = (
        engine.HEADER
        + "from answer import unit,total\nimport json\ntry:\n    print('OBS',json.dumps("
        + left
        + "))\nexcept Exception:\n    print('OBS null')"
    )
    with TemporaryDirectory() as d:
        path = Path(d).resolve()
        (path / "answer.py").write_text(source)
        result = asyncio.run(engine.ev.execute(engine.P, path, script))
    for line in result["output"].splitlines():
        if line.startswith("OBS ") and len(line) < 100:
            try:
                value = json.loads(line[4:])
            except ValueError:
                continue
            if type(value) in (float, int) or (
                type(value) == list and all(type(i) in (float, int) for i in value)
            ):
                return "returned " + json.dumps(value)
    return "invalid result"
