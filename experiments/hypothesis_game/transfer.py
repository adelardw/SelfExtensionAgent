"""Post hoc test of diagnostic policies on final Python submissions.

No live decision or early acceptance. Only replay on complete public masks.
"""

import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .run import CASES, DATA, d, inputs, r
from .sensors import decision_tree, separate


def evaluate(states, observations):
    fixed = separate(states, return_keys=True)
    full = sorted(states[0])
    trace = decision_tree(states, full, return_policy=True)
    totals = Counter()
    for state, artifact, known_body in observations:
        if sorted(state) != full:
            raise ValueError("inconsistent masks")
        totals["answers"] += 1
        totals["exact_control"] += known_body
        totals["novel_mask"] += state not in states
        totals["public_failed"] += not all(state.values())
        totals["full_failed"] += not artifact
        for method, keys in (
            ("fixed", fixed),
            ("adaptive", trace(state)[1]),
            ("full", full),
        ):
            totals[method + "_queries"] += len(keys)
            totals[method + "_distinctions"] += sum(
                any(control[k] != state[k] for k in keys) for control in states
            )
            if all(state[k] for k in keys):
                totals[method + "_missed_public"] += not all(state.values())
                totals[method + "_missed_full"] += not artifact
    return totals


async def main():
    rows = json.loads((DATA / "scores.json").read_text())["rows"]
    out = {}
    counts = Counter()
    with inputs(), d.study(), TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        r.repair.copy_deps(root)
        for name, c in CASES.items():
            if c.domain == "lean":
                continue
            _, original, broken, _ = c.parts()
            bodies = [
                original,
                *(original.replace(a, b, 1) for a, b in c.mutation),
                broken,
            ]
            states = [
                (await r.repair.grade(c, s, root, False))["case_outcomes"]
                for s in bodies
            ]
            observations = []
            for row in rows:
                if row["case"] != name:
                    continue
                run = json.loads(
                    r.repair.path_for(name, row["model"], row["arm"]).read_text()
                )
                if r.field.core.fingerprint(run) != row["hash"]:
                    raise ValueError("changed answer")
                body = run["answer"]
                result = await r.repair.grade(c, body, root, False)
                if "case_outcomes" in result:
                    observations.append(
                        (result["case_outcomes"], row["artifact"], body in bodies)
                    )
            totals = evaluate(states, observations)
            totals["missing"] = sum(row["case"] == name for row in rows) - len(
                observations
            )
            counts.update(totals)
            out[name] = totals
    print(
        json.dumps({"totals": dict(counts), "by_target": out}, indent=2, sort_keys=True)
    )


if __name__ == "__main__":
    asyncio.run(main())
