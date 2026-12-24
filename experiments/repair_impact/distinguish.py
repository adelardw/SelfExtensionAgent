"""Post-hoc distinguishing inputs for the controls. No provider, no training data."""

import asyncio
import json
import tempfile
from pathlib import Path

from experiments.seven.projects import PROJECTS, Workspace, install, tree

from .controls import interventions

# Examine an ordered finite domain. Stop at the first discrepancy with a
# specification on missing keys. Do not select by majority vote.
SEARCH = r"""
import sys, itertools, json
sys.path.insert(0, ".")
from dotenv.variables import parse_variables
count = 0
for length in range(5):
    for symbols in itertools.product("a-:", repeat=length):
        default = "".join(symbols)
        expression = "${K-" + default + "}"
        actual = "".join(a.resolve({}) for a in parse_variables(expression))
        count += 1
        if actual != default:
            print(json.dumps(dict(trials=count, expression=expression, expected=default, actual=actual)))
            sys.exit(0)
print(json.dumps(dict(trials=count)))
"""


async def find():
    name = "python-dotenv"
    base = tree(name)
    entry = PROJECTS[name][1]
    result = {}
    for label, anchor, after in interventions(name):
        data = base[entry].decode()
        assert data.count(anchor) == 1
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            install(root, {**base, entry: data.replace(anchor, after).encode()})
            ws = Workspace(root, root / ".sea")
            try:
                obs = await ws.command(["@sea-python", "-I", "-c", SEARCH], timeout=6)
                assert obs["ok"] and not obs.get("truncated")
                result[label] = json.loads(obs["output"])
            finally:
                ws._scratch.cleanup()
    return result


if __name__ == "__main__":
    print(json.dumps(asyncio.run(find()), indent=2))
