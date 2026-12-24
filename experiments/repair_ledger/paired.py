"""Mechanism check with identical scripted proposals, genuine pytest and snapshot checks."""

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import CodingHarness
from src.runtime import hitl

ORIGINAL = """    subtotal = sum(prices) + discount
    shipping = max(0, weight - 1) * 2
    return subtotal + shipping"""
SUITE = """from invoice import amount
def test_discount():
    assert amount([100, 5], 5, 0) == 100
def test_shipping():
    assert amount([1], 0, 3) == 7
def test_empty():
    assert amount([], 0, 0) == 0
"""


class Replay:
    def __init__(self):
        self.n = 0

    def usage(self):
        return {"calls": self.n, "tokens": 0}

    async def __call__(self, messages, schema, effort):
        self.n += 1
        if "content" in schema.model_fields:
            draft = (
                ORIGINAL.replace("+ discount", "- discount")
                if self.n == 1
                else ORIGINAL.replace("* 2", "* 3")
            )
            return schema(content=draft)
        return schema.model_validate({"action": "finish", "summary": "Finished."})


async def run(enabled):
    hitl.set_work_mode("auto")
    with TemporaryDirectory() as d:
        folder = Path(d).resolve()
        target = folder / "invoice.py"
        target.write_text("def amount(prices,discount,weight):\n" + ORIGINAL + "\n")
        (folder / "test_invoice.py").write_text(SUITE)
        config = {
            "model": "scripted",
            "backend": "openrouter",
            "action_protocol": "tools",
            "reproduce_first": True,
            "repair_body": True,
            "adaptive_tools": True,
            "checks": {
                "public": [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--tb=short",
                    "test_invoice.py",
                ]
            },
            "required_checks": ["public"],
            "planning": "adaptive",
            "max_turns": 6,
            "swarm_policy": "recursive",
            "swarm_recovery": True,
            "swarm_search": "adaptive",
            "swarm_repair_ledger": enabled,
            "max_delegates": 1,
            "orchestration": {
                "enabled": True,
                "decision": {"max_calls": 0},
                "max_nodes": 5,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 9,
                    "integration_calls": 5,
                },
            },
        }
        model = Replay()
        engine = CodingHarness(folder, model=model, config=config)
        result = await engine.run(
            "Fix invoice.py in function amount. Subtract the discount, then charge 3 for each unit above one. Check public then finish."
        )
        events = result["swarm_search"]
        joined = [e for e in events if e["kind"] == "repair-composition"]
        expected = ORIGINAL.replace("+ discount", "- discount").replace("* 2", "* 3")
        if (result["status"] == "done") != enabled or (
            expected if enabled else ORIGINAL
        ) not in target.read_text():
            raise ValueError(
                (
                    result["status"],
                    result["completion"]["state"],
                    [(e["kind"], e.get("ok")) for e in events],
                )
            )
        if enabled and not (
            any(e["passed"] for e in joined) and "public" in engine.workspace.passed
        ):
            raise ValueError("unverified merge")
        return {
            "ledger": enabled,
            "status": result["status"],
            "proposals_from": [
                e["actor"]
                for e in events
                if e["kind"] == "preview" and not e["actor"].startswith("combine-")
            ],
            "compositions": [e["passed"] for e in joined],
            "verified": sorted(engine.workspace.passed),
            "withheld": any("withheld" in w for w in result["warnings"]),
        }


async def main():
    return [await run(i) for i in (False, True)]


if __name__ == "__main__":
    print(json.dumps(asyncio.run(main()), indent=2))
