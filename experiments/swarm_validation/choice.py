"""Protocol replication. Use a scalar choice with an explicit range for each menu."""

import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from . import portfolio as base
from .cloud import Meter
from .run import digest

OUT = Path(__file__).parent / "choice"
GUIDE = (
    base.GUIDE.split("Call submit")[0]
    + "Call choose with the integer index of one option. No prose."
)


class ChoiceMeter(Meter):
    async def ask(self, messages, tools):
        info = json.JSONDecoder().raw_decode(messages[-1]["content"])[0]
        top = len(info["choices"]) - 1
        schema = {
            "type": "function",
            "function": {
                "name": "choose",
                "description": "Choose one listed bundle by its zero-based index.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer", "minimum": 0, "maximum": top}
                    },
                    "required": ["index"],
                    "additionalProperties": False,
                },
            },
        }
        reply = await super().ask(messages, [schema])
        calls = reply.tool_calls
        choice = None
        if (
            len(calls) == 1
            and calls[0]["name"] == "choose"
            and set(calls[0]["args"]) == {"index"}
        ):
            n = calls[0]["args"]["index"]
            if type(n) is int and 0 <= n <= top:
                choice = [n]
        self.calls[-1]["starts"] = choice
        return reply


def freeze(folder):
    parent = base.OUT / "plan.json"
    frozen = json.loads(parent.read_text())
    if frozen["tasks"] != dict(base.instances()) or any(
        digest(base.HERE / k) != v for k, v in frozen["hash"].items()
    ):
        raise ValueError("Replication input drift")
    serial = (
        json.dumps(
            {
                **frozen,
                "parent": digest(parent),
                "protocol": digest(Path(__file__)),
                "note": "Repeat all arms with scalar schema. Exploratory. Same instances.",
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / "plan.json"
    if file.exists() and file.read_text() != serial:
        raise ValueError("Different plan")
    file.write_text(serial)
    return digest(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    with patch.multiple(base, Meter=ChoiceMeter, GUIDE=GUIDE, freeze=freeze):
        asyncio.run(base.run(args.out, args.live))
