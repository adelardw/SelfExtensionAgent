"""Resolve the two nested declaration paths that failed the original control."""

import asyncio
from unittest.mock import patch

from . import lean_panel as lp
from .report import proof_counts
from .run import HERE, core

QUALIFIED = {
    "String.byteIdx_zero_add_string": "String.Pos.Raw.byteIdx_zero_add_string",
    "String.wellFounded_gt": "String.Pos.wellFounded_gt",
}


async def main():
    first = proof_counts(HERE / "lean-results.json")
    if set(first["excluded"]) != set(QUALIFIED):
        raise ValueError("unexpected set of excluded theorems")
    rows = [
        (module, (QUALIFIED[name], *args))
        for module, (name, *args) in lp.panel()
        if name in QUALIFIED
    ]
    if len(rows) != len(QUALIFIED):
        raise ValueError("missing item")
    root = HERE / "namespaces"
    root.mkdir(exist_ok=True)
    core.freeze(root / "names.json", QUALIFIED)
    with patch.object(lp, "panel", lambda: rows), patch.object(lp, "HERE", root):
        await lp.run()
    if proof_counts(root / "lean-results.json")["eligible"] != len(QUALIFIED):
        raise ValueError("nested control failed")


if __name__ == "__main__":
    asyncio.run(main())
