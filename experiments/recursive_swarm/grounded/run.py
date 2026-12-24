"""Re-use frozen v1 policies. Only replace the context and transport adapters."""

import argparse
import asyncio
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.coding.swarm_context import api_excerpt, strategy
from src.coding.swarm_evidence import standard_apis
from src.coding.swarm_search import LINE_INSTRUCTION, Draft, LineDraft, collapsed_python
from src.harness.recovery import fingerprint

from .. import run as base

ROOT = Path(__file__).parent
ORIGINAL = base.diagnostic
ENGINE = base.engine
RAW = ENGINE.request
TASKS = json.loads((base.ROOT / "manifest.json").read_text())["tasks"]


def feedback(domain, result):
    if result["ok"]:
        return ""
    text = result["output"]
    if domain == "math":
        lines = [l for l in text.splitlines() if "depends on axioms" not in l]
        return "\n".join(lines)[:520] or "Lean rejected the proof"
    # Restrict to short host diagnostic templates. No exception messages from user code.
    for pattern in [
        r"(?:NameError: name|has no attribute) '[A-Za-z_]\w{0,55}'",
        r"shapes? \([0-9, ]+\) and \([0-9, ]+\) not aligned",
        r"Unexpected import \['[a-zA-Z0-9_.]+'\]",
        r"(?:SyntaxError|IndentationError) [a-zA-Z ]{2,55}",
    ]:
        match = re.search(pattern, text)
        if match:
            return match.group(0)[:110]
    if "oversized artifact" in text:
        return "Missing draft. Return a very short valid source file in the specified JSON field."
    return ORIGINAL(domain, result)


def context(case):
    task = TASKS[case]
    goal = task["goal"]
    with TemporaryDirectory() as d:
        path = Path(d)
        p = base.suite.build(path, case)
        if p.domain == "math":
            text = (path / p.reference).read_text()
            variables = re.findall("^variable [^\\n]+", text, re.MULTILINE)
            return (
                "Section parameters may be additional arguments to lemmas. "
                + " ".join(variables)[:220]
                + "\nUse exact, apply, refine, rw and omega. Keep existing binders in scope. Use only Lean Std. "
                + "Only return tactic body, no theorem header."
            ).strip()
        if p.domain == "swe":
            text = (path / p.reference).read_text()
            fields = sorted(set(re.findall(r"self\.([a-z][a-z_]+)\s*=", text)))[:28]
            return (
                standard_apis(goal)
                + "\n"
                + api_excerpt(text, goal, "", 580)
                + "\nObserved attributes: "
                + ", ".join(fields)
            )
        return (
            "Use NumPy only. For classification try vectorized nearest neighbors with squared distances "
            "Z2[:,None] + X2[None,:] - 2*Z@X.T. Select informative columns if specified. Map back to actual labels. "
            "For regression consider ridge with polynomial features. Use safe scales for constant columns. "
            "No dataset generation, file access or tests. Only predict(X,y,X_test)."
        )


def design():
    with base.fixtures():
        base.design()
        refs = {case: context(case) for case in base.CASES}
    ENGINE.freeze(
        ROOT / "manifest.json",
        {
            "references": refs,
            "scripts": {
                p.name: fingerprint(p.read_text())
                for p in (
                    Path(__file__),
                    ROOT / "protocol.md",
                    base.ROOT / "manifest.json",
                )
            },
        },
    )
    return refs


async def run(model, live):
    refs = design()
    dest = ROOT / model
    dest.mkdir(exist_ok=True)
    cfg = base.MODELS[model]
    gate = asyncio.Lock()

    async def adapter(messages, effort, ref, live):
        packet = json.loads(messages[1]["content"])
        name = next(k for k, t in TASKS.items() if t["goal"] == packet["goal"])
        if messages[0]["content"].startswith(
            base.SYSTEM + " " + base.FIRST.instruction
        ):
            first = base_dir / model / (ref + ".json")
            if not first.exists():
                raise RuntimeError("wait for initial retained draft")
            data = json.loads(first.read_bytes())
            assert data["usage"]["model"] == cfg["model"]
            ENGINE.freeze(dest / (ref + ".json"), data)
            return data
        domain = packet["domain"]
        role = "repair" if "failure" in packet or "drafts" in packet else "reason"
        family = {"math": "proof", "ml": "prediction", "swe": "general"}[domain]
        packet["guidance"] = refs[name]
        use_lines = domain != "math" and collapsed_python(packet.get("draft"))
        instructions = (
            messages[0]["content"]
            .split(" Return indented tactic lines")[0]
            .removesuffix(" " + LINE_INSTRUCTION)
        )
        instructions += (
            " "
            + strategy(family, role)
            + " No annotations, examples, comments or docstrings. Under 35 lines."
        )
        instructions += (
            " " + LINE_INSTRUCTION
            if use_lines
            else " Return the source as a string in content with proper newlines and indentation."
        )
        msg = [
            {"role": "system", "content": instructions},
            {
                "role": "user",
                "content": json.dumps(packet, ensure_ascii=False, sort_keys=True),
            },
        ]
        # Distinguish prompts by v1 request id in this isolated versioned store.
        async with gate:
            with patch.object(ENGINE, "Draft", LineDraft if use_lines else Draft):
                try:
                    row = await RAW(msg, "low", ref, live)
                except RuntimeError:
                    file = dest / (ref + ".json")
                    if not file.exists():
                        raise
                    row = json.loads(file.read_bytes())
                    if not any(p[2] == 429 for p in row["problems"]):
                        raise
                    await asyncio.sleep(10)
                if row["usage"]["calls"] == 0 and any(
                    p[2] == 429 for p in row["problems"]
                ):
                    return {**row, "usage": {**row["usage"], "calls": 1}}
                return row

    base_dir = base.ROOT
    wrapper = SimpleNamespace(
        CONFIG=cfg, CALLS=dest, Draft=LineDraft, request=adapter, freeze=ENGINE.freeze
    )
    with (
        base.fixtures(),
        patch.multiple(ENGINE, CONFIG=cfg, CALLS=dest),
        patch.multiple(base, ROOT=ROOT, diagnostic=feedback, engine=wrapper),
    ):
        for name in base.CASES:
            await base.trial(name, TASKS[name], model, live)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=base.MODELS)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.model, args.live))
