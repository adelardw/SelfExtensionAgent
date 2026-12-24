"""Replay observed deltas against Lean without sending or storing test source."""

import json
import subprocess
from collections import Counter

from .report import ROOT, TRIALS, read


def replay():
    table = subprocess.check_output(
        ["lean", "--run", str(ROOT / "Impact.lean")], text=True
    ).splitlines()
    assert len(table) == 512
    stats = {}
    for trial in TRIALS:
        counts = Counter()
        for row in read(ROOT / (trial + ".jsonl")):
            for event in row["interventions"]:
                if event["kind"] != "impact-preview":
                    continue
                if event.get("fixed") is None or event.get("broken") is None:
                    counts["no_counts"] += 1
                    continue
                old, new = event["before"], event["after"]
                fixed, broken = event["fixed"], event["broken"]
                assert min(old, new, fixed, broken) >= 0
                assert old - fixed == new - broken >= 0 and old + broken <= 4
                # Canonical relabeling of a fixed panel: removed failures, shared
                # failures, new failures, then common passes. Order is irrelevant.
                a = (1 << old) - 1
                b = ((1 << (old + broken)) - 1) ^ ((1 << fixed) - 1)
                eligible = table[256 + 16 * a + b].removeprefix("Effect.")
                if event["effect"] == "unknown":
                    # The counters alone cannot prove that a second run was stable.
                    counts["abstained"] += 1
                    continue
                assert event["effect"] == eligible, (trial, event, eligible)
                counts[eligible] += 1
                if (
                    eligible == "progress"
                    and event["passed"]
                    and row["grades"] == [0, 1]
                ):
                    counts["public_progress_hidden_failure"] += 1
        stats[trial] = dict(counts)
    return stats


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
