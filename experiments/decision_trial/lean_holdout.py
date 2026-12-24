"""Replication on disjoint larger files, with no change to the proposal function."""

import argparse
import asyncio
import json
import re
from pathlib import Path
from unittest.mock import patch

from . import lean_panel as lp
from .run import HERE, F, core, sources


def panel():
    for ns in ("Array", "Option", "Vector", "ByteArray", "String", "Sum"):
        directory = sources.tree("lean") / "src/Init/Data" / ns
        for path in sorted(directory.glob("*.lean")):
            text = path.read_text()
            if len(text) <= 46000:
                continue
            pool = []
            for match in lp.DECL.finditer(text):
                prefix = text[: match.start()]
                if (
                    prefix.count("namespace " + ns + "\n") != 1
                    or "end " + ns + "\n" in prefix
                ):
                    continue
                chunk = re.match(r"(?:  [^\n]*\n)+", text[match.end() :])
                if not chunk:
                    continue
                suffix = text[match.end() + len(chunk[0]) :]
                if suffix.lstrip("\n").startswith((" ", "|")):
                    continue
                options = lp.proposals(prefix, match[0])
                if (
                    not options["current"]
                    or options["current"] == options["structural"]
                ):
                    continue
                pool.append(
                    (ns + "." + match[1], prefix + match[0], chunk[0], suffix, options)
                )
            for item in sorted(pool, key=lambda p: F(p[0]))[:5]:
                yield ns + "/" + path.stem, item


def plan():
    first = json.loads((HERE / "lean-plan.json").read_text())
    if first != lp.plan():
        raise ValueError("pilot mismatch")
    rows = list(panel())
    assert {module for module, _ in rows}.isdisjoint(first["items"])
    assert len({item[0] for _, item in rows}) == len(rows)
    return {
        "script": F(Path(__file__).read_text()),
        "parent": F(first),
        "selection": "Previously excluded files above 46000 characters, first five eligible by theorem name SHA per module. Same policies, budget, controls and verifier.",
        "items": [[key, item[0], F(item)] for key, item in rows],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "run"))
    file = HERE / "lean-holdout-plan.json"
    if parser.parse_args().action == "freeze":
        core.freeze(file, plan())
        print(len(plan()["items"]))
    else:
        if plan() != json.loads(file.read_text()):
            raise RuntimeError("plan mismatch")
        out = HERE / "holdout"
        out.mkdir(exist_ok=True)
        with patch.object(lp, "panel", panel), patch.object(lp, "HERE", out):
            asyncio.run(lp.run())
