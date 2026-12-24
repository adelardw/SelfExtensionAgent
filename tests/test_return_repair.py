import asyncio
from types import SimpleNamespace as NS

import pytest

from src.coding.control import SessionControl
from src.coding.harness import Turn
from src.harness.rebuild import Proposal, Repairs, interface, return_variant

SOURCE = "def rebuild(doc, delta):\n    value = doc.text + delta\n    return value\n"
CALL = "Caller in api.py: Document.change returns rebuild(self: Document, delta: str) -> Document members=text"


def test_simple_boundary_only():
    edited = return_variant(SOURCE, "rebuild", CALL)
    assert edited == SOURCE.replace("return value", "return type(doc)(value)")
    assert interface(SOURCE, "rebuild")[:2] == interface(edited, "rebuild")[:2]


@pytest.mark.parametrize(
    "old, new",
    [
        ("return value", "if doc: return value\n    return value"),
        ("return value", "return type(doc)(value)"),
        ("return value", "return foo()"),
        ("value =", "doc ="),
        ("value =", "type ="),
        ("def rebuild", "@wrapper\ndef rebuild"),
    ],
)
def test_dynamic_or_ambiguous(old, new):
    assert not return_variant(SOURCE.replace(old, new), "rebuild", CALL)


@pytest.mark.parametrize(
    "caller",
    [
        "",
        CALL + "\n" + CALL,
        CALL.replace("-> Document", "-> str"),
        CALL.replace("rebuild", "other"),
        CALL.replace("-> Document", "-> Document|None"),
    ],
)
def test_incompatible(caller):
    assert not return_variant(SOURCE, "rebuild", caller)


@pytest.mark.parametrize(
    "note,permitted,expected",
    [
        ("", True, True),
        ("wrong", True, False),
        (None, True, False),
        ("", False, False),
    ],
)
@pytest.mark.parametrize("access", ["ok", "no-read", "incomplete", "stale", "disabled"])
def test_probe_required(note, permitted, expected, access):
    m = Repairs(reasons={"check": "return type mismatch"})

    async def probe(*args, **kwargs):
        assert kwargs["include_seeds"] and args[-1] == "local"
        return note

    d = NS(function="rebuild", observe=object() if permitted else None)

    async def execute(name, args, readonly):
        assert readonly and name == "read" and args["path"] == "api.py"
        if args["start"] > 1:
            return {"ok": False}
        header = "partial" if access == "incomplete" else "(EOF)"
        return {
            "ok": True,
            "output": header
            + "\nfrom doc import rebuild\nclass Document:\n    def change(self, delta: str) -> Document:\n        return rebuild(self,delta)",
        }

    owner = NS(
        control=SessionControl(),
        ws=NS(execute=execute, revision=2 if access == "stale" else 1),
        scheduler=NS(nodes={"main": NS(tools=[] if access == "no-read" else ["read"])}),
        harness=NS(config={"swarm_caller_context": access != "disabled"}),
    )
    s = NS(
        experiments=NS(domains={"check": d}, repairs=m, probe=probe),
        o=owner,
        rep_left=8,
        record=lambda *a, **k: None,
        path="doc.py",
    )
    p = Proposal(
        "check",
        "doc.py",
        SOURCE,
        interface(SOURCE, "rebuild"),
        1,
        "Restore doc.py for api.py",
    )
    assert bool(asyncio.run(p.local(s, Turn))) is (expected and access == "ok")
    assert asyncio.run(p.local(s, Turn)) is None
