"""Small reproducible group with two independent drivers and no provider request."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.coding.harness import CodingHarness
from src.runtime import hitl, run_context


class Offline:
    calls = 0

    async def __call__(self, *args):
        self.calls += 1
        raise AssertionError("Unexpected need for inference")


async def demo():
    catalog = json.loads(Path(__file__).with_name("reader.json").read_text())
    model = Offline()
    cfg = {
        "model": "demo",
        "planning": "adaptive",
        "learn": False,
        "max_turns": 4,
        "orchestration": {
            "enabled": True,
            "local_slots": 1,
            **catalog,
            "root_delegation_min_observations": 0,
            "decision": {"max_calls": 0},
            "critic": {"enabled": False},
        },
    }
    with (
        TemporaryDirectory() as d,
        run_context.request_scope("catalogue-demo", "catalogue-demo"),
    ):
        root = Path(d).resolve()
        (root / "README.md").write_text("Example project\nSecond line\n")
        (root / "LICENSE").write_text("Sample terms\nSecond line\n")
        hitl.set_work_mode("auto")
        engine = CodingHarness(root, model=model, config=cfg)
        result = await engine.run("Read the first lines of README.md and LICENSE")
        answer = result["final_answer"]
        assert (
            result["status"] == "done"
            and "Example project" in answer
            and "Sample terms" in answer
            and "Second line" not in answer
        ), answer
        assert model.calls == 0
        return {
            "summary": answer,
            "workers": engine.control.scheduler.summary(),
            "calls": model.calls,
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), ensure_ascii=False, indent=2))
