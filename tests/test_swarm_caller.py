import asyncio
from types import SimpleNamespace as NS

import pytest

from src.coding.swarm_context import caller_context
from src.coding.swarm_search import SwarmSearch

FILE = """from .engine import adapt as helper
class Client(str):
    def forward(self, name: str, **fields) -> Response:
        'PRIVATE DOC'
        return helper(self, name, fields)
    def other(self):
        return self.path + 'PRIVATE DATA'
"""


def test_caller():
    row = caller_context(FILE, "pkg/view.py", "pkg/engine.py")
    assert (
        "Client.forward returns adapt(self: Client, name: str, fields: dict) -> Response"
        in row
    )
    assert "PRIVATE" not in row and "members=path" in row and "bases=str" in row
    assert not caller_context(FILE, "pkg/view.py", "other/engine.py")
    assert not caller_context(FILE, "pkg/view.py", "pkg/engine.py", 10)
    assert "adapt(" in caller_context(
        FILE.replace(".engine", "pkg.engine"), "view.py", "pkg/engine.py"
    )


@pytest.mark.parametrize(
    "bad",
    [
        FILE.replace("return helper(", "helper = evil\n        return helper("),
        FILE.replace("return helper(", "return other("),
        FILE.replace("name, fields)", "name, 123)"),
        FILE.replace("name, fields)", "name, **fields)"),
        FILE.replace("def forward(self,", "def forward(helper, self,"),
        FILE.replace("return helper", "return wrong"),
        FILE.replace(".engine", "..engine"),
        FILE + "bad syntax",
    ],
)
def test_ambiguous_or_dynamic(bad):
    assert not caller_context(bad, "pkg/view.py", "pkg/engine.py")


@pytest.mark.parametrize(
    "read,flag,complete,ok",
    [
        (True, True, True, True),
        (False, True, True, False),
        (True, False, True, False),
        (True, True, False, False),
    ],
)
def test_bounded_library_search(read, flag, complete, ok):
    async def execute(name, args, readonly):
        assert read and name == "read" and readonly and args["path"] == "pkg/view.py"
        if args["start"] > 1:
            return {"ok": False}
        return {"ok": True, "output": ("(EOF)" if complete else "first") + "\n" + FILE}

    s = NS(
        o=NS(
            ws=NS(execute=execute),
            scheduler=NS(nodes={"main": NS(tools={"read"} if read else set())}),
            harness=NS(config={"swarm_caller_context": flag}),
        ),
        task="Implement pkg/engine.py for pkg/view.py",
        family="general",
        path="pkg/engine.py",
        recursive=True,
        router=None,
        space=False,
        record=lambda *a, **kw: None,
        expected=None,
        stage_preview=False,
        api="",
        symbols={},
        current=lambda: True,
    )
    asyncio.run(SwarmSearch.library(s, ""))
    assert ("Client.forward returns" in s.api) == ok
    assert "PRIVATE DATA" not in s.api
