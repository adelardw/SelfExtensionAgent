"""Re-run the unchanged 59 proof controls through the compact runtime generator."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from experiments.decision_trial import lean_holdout as hold
from experiments.decision_trial import lean_panel as lp
from experiments.decision_trial.lean_namespaces import QUALIFIED
from src.harness.coevolution import Joint
from src.harness.failure_feedback import Feedback

from .run import HERE


def rows():
    for source in (lp.panel, hold.panel):
        for module, (name, left, body, right, options) in source():
            match = list(lp.DECL.finditer(left))[-1]
            header = match[0]
            assert left.endswith(header)
            state = SimpleNamespace(
                o=SimpleNamespace(
                    harness=SimpleNamespace(config={"swarm_diversity": True})
                ),
                before=left + lp.MASK.rstrip(),
                old=header + lp.MASK.rstrip(),
            )
            region = lp.Region("Masked.lean", header, lp.MASK.rstrip(), "  ")
            for arm, enabled in (("current", False), ("structural", True)):
                state.o.harness.config["swarm_structural_proof"] = enabled
                state.joint = Joint(state)
                candidates = [
                    text.removeprefix(header) + "\n"
                    for text, _, _ in Feedback(state, region).tactics()
                ][:3]
                if candidates != options[arm]:
                    raise ValueError((name, candidates, options[arm]))
                options[arm] = candidates
            yield module, (QUALIFIED.get(name, name), left, body, right, options)


async def main():
    panel = list(rows())
    if len(panel) != 59:
        raise ValueError(len(panel))
    with patch.object(lp, "panel", lambda: panel), patch.object(lp, "HERE", HERE):
        await lp.run()


if __name__ == "__main__":
    asyncio.run(main())
