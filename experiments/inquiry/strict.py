"""Post-hoc sensitivity check. Regenerate no candidates and change no trial score."""

import asyncio
from collections import Counter
from unittest.mock import patch

from src.harness.inquiry import interfaces

from .audit import archived
from .run import ROOT, base, engine, fingerprint, fixtures, grade, read


async def main():
    tasks = archived()
    before = Counter()
    repaired = Counter()
    fixes = []
    hidden = base.HIDDEN.copy()
    hidden["penguins"] += """
assert list(predict(X=np.array([[0.],[8.]]),y=np.array([17,-4]),X_test=np.array([[4.],[8.]])))==[17,-4]
"""
    with patch.object(base, "HIDDEN", hidden):
        for r in read(ROOT / "scores.json")["rows"]:
            if not r["ok"]:
                continue
            case, model, arm = r["case"], r["model"], r["arm"]
            source = read(ROOT / model / (case + ".selection.json"))["artifacts"][
                r["pick"]
            ]
            assert fingerprint(source) == r["pick"]
            bad, fix = interfaces(source, tasks[case]["goal"])
            checked = await grade(case, source, False)
            passed = checked["ok"] and not bad
            before[arm] += int(passed)
            after = passed
            if not passed and fix:
                validated = await grade(case, fix, False)
                after = validated["ok"] and not interfaces(fix, tasks[case]["goal"])[0]
                fixes.append(
                    {
                        "model": model,
                        "case": case,
                        "arm": arm,
                        "original": r["pick"],
                        "mismatch": bad,
                        "keyword_check": checked["ok"],
                        "proposal": fix,
                        "passed": after,
                        "metrics": validated.get("metrics"),
                    }
                )
            repaired[arm] += int(after)
    data = {"strict": dict(before), "post_hoc_repair": dict(repaired), "changes": fixes}
    engine.freeze(ROOT / "strict.json", data)
    print(before, repaired, len(fixes))


if __name__ == "__main__":
    with fixtures():
        asyncio.run(main())
