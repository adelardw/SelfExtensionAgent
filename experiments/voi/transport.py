"""Format diagnostic. Generated code is never run."""

import ast
import asyncio
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from experiments.hierarchical.run import CASES, MODELS, config
from src.coding.model import OpenRouterModel
from src.coding.swarm_search import Draft, LineDraft
from src.runtime import run_context

OUT = Path(__file__).parent / "diagnostic"
TASK = "Create a multiline Python function offsets(xs) returning the list of running totals including the initial zero, using an explicit for loop and an accumulator. No imports."


async def probe(i, mode, form):
    key = f"{i}-{mode}-{form}"
    cfg = config(next(iter(CASES.values())), MODELS[i], "silent")
    cfg.update(structured_output=mode, max_output_tokens=600, max_cost_usd=0.003)
    engine = OpenRouterModel(cfg)
    if engine.base != "https://openrouter.ai/api/v1":
        raise RuntimeError("Endpoint mismatch")
    schema = Draft if form == "body" else LineDraft
    hint = (
        r"Return a JSON object with a content string. Use JSON \n escapes for each physical newline."
        if schema is Draft
        else "Return a JSON object with lines, one string per physical line. Preserve indentation."
    )
    messages = [
        {"role": "system", "content": hint + " No markdown."},
        {"role": "user", "content": TASK},
    ]
    status = "unavailable"
    error = output = ""
    with run_context.request_scope(key, "trial"):
        (OUT / f"{key}.started").touch(exist_ok=False)
        try:
            v = await engine.bounded_call(messages, schema, "low", 600)
            output = v.content
            tree = ast.parse(output)
            status = (
                "function"
                if any(
                    isinstance(n, ast.FunctionDef) and n.name == "offsets"
                    for n in tree.body
                )
                else "other"
            )
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_context=False)[0]["type"]
        except Exception as exc:  # noqa: BLE001 - record only the exception type
            error = type(exc).__name__
        usage = engine.usage()
        row = {
            "model": engine.name,
            "mode": mode,
            "form": form,
            "status": status,
            "error": error,
            "lines": len(output.splitlines()),
            "escaped": output.count(r"\n"),
            "wire": getattr(engine, "context_receipt", {}).get("response_transport"),
            "provider": usage.get("endpoints_used"),
            "cost": usage["cost"],
            "tokens": usage["tokens"],
        }
        with (OUT / f"{key}.json").open("x") as f:
            json.dump(row, f, indent=2)
        print(
            key,
            status,
            error,
            row["lines"],
            row["escaped"],
            row["provider"],
            flush=True,
        )


async def main():
    if sys.argv[1:] != ["--live"]:
        raise ValueError("use --live")
    OUT.mkdir(exist_ok=False)
    for i in [1, 0]:
        for form in ["body", "lines"]:
            await asyncio.gather(*(probe(i, m, form) for m in ["auto", "text"]))


if __name__ == "__main__":
    asyncio.run(main())
