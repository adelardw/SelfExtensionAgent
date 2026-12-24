"""Public feedback only."""

import asyncio
import json
from collections import Counter

from ..run import MODELS, ROOT, fixtures, suite


async def main():
    with fixtures():
        for m in MODELS:
            for file in sorted((ROOT / m).glob("*.selection.json")):
                case = file.name.split(".")[0]
                data = json.loads(file.read_bytes())
                issues = Counter()
                for code in data["artifacts"].values():
                    if not code:
                        continue
                    r = await suite.grade(case, code, True)
                    lines = [
                        line
                        for line in r["output"].splitlines()
                        if line and "depends on axioms" not in line
                    ]
                    issues[
                        "pass" if r["ok"] else (lines[-1][:90] if lines else "unknown")
                    ] += 1
                print(m, case, issues, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
