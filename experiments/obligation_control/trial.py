"""Small paired mechanism test with real edits. Run explicitly, uses paid OpenRouter."""

import asyncio
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from src.coding.harness import CodingHarness, Workspace
from src.coding.workflows import automatic_swarm
from src.runtime import hitl

MODEL = "qwen/qwen3.5-9b"
CHECK = ["@sea-python", "-m", "pytest", "-q", "--tb=short"]
CASES = {
    "batches": (
        (
            "Batches must not silently drop a short final chunk, including a one-shot iterable. "
            "Return lists of lists. Reject nonpositive widths with ValueError."
        ),
        (
            "def chunks(values, width):\n"
            "    if width <= 0: raise ValueError('width')\n"
            "    data = list(values)\n"
            "    return [data[i:i+width] for i in range(0, len(data)-width+1, width)]\n"
        ),
        "from core import chunks\ndef dispatch(values, size=2): return chunks(iter(values), size)\n",
        "def test_tail(): assert dispatch('abc') == [['a','b'],['c']]\n",
        "def test_exact(): assert dispatch('xy') == [['x','y']]\n",
        """for n in range(12):
    for w in range(1,8):
        x=list(range(n))
        assert dispatch(iter(x),w)==[x[j:j+w] for j in range(0,n,w)]
for w in (0,-1):
    try: dispatch([],w)
    except ValueError: pass
    else: raise AssertionError
""",
    ),
    "telemetry": (
        (
            "Calculate the weighted average of all valid readings. Ignore missing values "
            "(None) and nonpositive weights. Zero is a valid reading. Return None if no values remain."
        ),
        (
            "def mean(rows):\n"
            "    pairs = [(v,w) for v,w in rows if v and w > 0]\n"
            "    return sum(v*w for v,w in pairs)/len(pairs) if pairs else None\n"
        ),
        "from core import mean\ndef dispatch(rows): return mean(iter(rows))\n",
        "def test_weight(): assert dispatch([(2,1),(8,2)]) == 6\n",
        "def test_empty(): assert dispatch([(None,2)]) is None\n",
        """from itertools import product
from math import isclose
for rows in product([(0,3),(None,2),(-2,1),(5,0),(7,-2),(3,2)],repeat=3):
    vals=[v for v,w in rows if v is not None for _ in range(w)]
    got=dispatch(rows)
    assert (isclose(got,sum(vals)/len(vals)) if vals else got is None)
""",
    ),
}


class Restricted(Workspace):
    """Only permit offline checks and source edits inside disposable fixtures."""

    async def execute(self, name, args, readonly=False):
        if name not in {
            "tree",
            "read",
            "search",
            "grep",
            "diff",
            "context",
            "edit",
            "write",
            "check",
            "share",
            "evidence",
        }:
            return {"ok": False, "denied": True, "output": "Unavailable in this trial"}
        if name in {"edit", "write"} and args.get("path") not in {"api.py", "core.py"}:
            return {"ok": False, "denied": True, "output": "Edit implementation only"}
        if args.get("network") or args.get("project_write"):
            return {"ok": False, "denied": True, "output": "No extra permissions"}
        return await super().execute(name, args, readonly=readonly)


def settings(enabled):
    return automatic_swarm(
        {
            "backend": "openrouter",
            "model": MODEL,
            "action_protocol": "tools",
            "planning": "required",
            "swarm_obligation_control": enabled,
            "max_wall_seconds": 120,
            "timeout_seconds": 30,
            "max_total_tokens": 48000,
            "max_turns": 12,
            "max_output_tokens": 1400,
            "max_cost_usd": 0.008,
            "max_input_usd_per_million": 0.15,
            "max_output_usd_per_million": 0.5,
            "provider_retries": 0,
            "learn": False,
            "allow_web": False,
            "checks": {"pytest": CHECK},
            "required_checks": ["pytest"],
            "orchestration": {
                "enabled": True,
                "cloud_slots": 1,
                "local_slots": 1,
                "max_nodes": 4,
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 9,
                    "integration_calls": 4,
                },
            },
        }
    )


async def attempt(name, enabled):
    goal, core, api, first, second, hidden = CASES[name]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        (root / "tests").mkdir()
        for p, s in {
            "pyproject.toml": "[tool.pytest.ini_options]\n",
            "core.py": core,
            "api.py": api,
            "tests/test_deliver.py": "from api import dispatch\n" + first,
            "tests/test_contract.py": "from api import dispatch\n" + second,
        }.items():
            (root / p).write_text(s)
        engine = CodingHarness(
            root, config=settings(enabled), workspace_factory=Restricted
        )
        result = await engine.run(
            "Fix the bug in the core.py implementation used by api.py. "
            + goal
            + " Reproduce with the registered pytest check first, fix the implementation, then verify. Do not edit tests or configuration."
        )
        # Evaluate only the submitted implementation in a separate, clean workspace.
        with tempfile.TemporaryDirectory() as scratch:
            clean = Path(scratch).resolve()
            for p in ("core.py", "api.py"):
                (clean / p).write_bytes(engine.workspace.path(p).read_bytes())
            ws = Workspace(clean, clean / ".sea")
            probe = await ws.command(
                [
                    "@sea-python",
                    "-I",
                    "-c",
                    "import sys\nsys.path.insert(0,'.')\nfrom api import dispatch\n"
                    + hidden,
                ],
                timeout=10,
            )
        events = (result.get("swarm_runtime", {}).get("controller") or {}).get(
            "events", []
        )
        return {
            "case": name,
            "enabled": enabled,
            "model": MODEL,
            "status": result["status"],
            "stop_reason": result["completion"]["state"],
            "http_status": (result.get("provider_error") or {}).get("status"),
            "passed": result["checks_passed"],
            "hidden": probe["ok"],
            "hidden_exit": probe.get("exit_code"),
            "accepted": bool(
                result["status"] == "done"
                and "pytest" in result["checks_passed"]
                and probe["ok"]
                and not result.get("failed_requests")
            ),
            "tools": result["tools_used"],
            "automatic": [e["tool"] for e in events if e.get("automatic")],
            **{
                k: result.get(k) for k in ("calls", "tokens", "cost", "failed_requests")
            },
        }


async def main():
    from src.llm.llm import api_key, openrouter_base_url

    if openrouter_base_url() != "https://openrouter.ai/api/v1" or not (
        api_key() or ""
    ).startswith("sk-or-"):
        raise ValueError("Explicit OpenRouter credentials required")
    with patch.object(hitl, "_work_mode", {"": "auto"}):
        for i, name in enumerate(CASES):
            for enabled in (bool(i % 2), not bool(i % 2)):
                row = await attempt(name, enabled)
                print(json.dumps(row), flush=True)
                if not row["calls"] or row["failed_requests"]:
                    return


if __name__ == "__main__":
    asyncio.run(main())
