"""Count failure modes without interpreting model-supplied output as an oracle."""

from collections import Counter

from .run import ARMS, CASES, MODELS, ROOT, engine, read


def diagnostic():
    result = {}
    for m in MODELS:
        folder = ROOT / m
        counts = Counter()
        for case in CASES:
            r = read(folder / (case + ".selection.json"))
            for k, report in r["reports"].items():
                counts[
                    "inconclusive"
                    if report is None
                    else "witness"
                    if report["failed"]
                    else "pass"
                ] += 1
                if report and report["failed"] and r["public"][k]:
                    counts["public_counterexample"] += 1
            for arm in ARMS:
                a = r["arms"][arm]
                sources = [
                    read(folder / (ref + ".json"))["source"] for ref in a["used"]
                ]
                counts[arm + "_repeated_nonempty"] += len(
                    [s for s in sources if s]
                ) - len(set(sources) - {""})
                counts[arm + "_empty"] += sources.count("")
                counts[arm + "_losses"] += len(
                    {e["digest"] for e in a["events"] if e.get("lost")}
                )
                counts[arm + "_gains"] += len(
                    {e["digest"] for e in a["events"] if e.get("gained")}
                )
        result[m] = dict(counts)
    print(result)
    engine.freeze(ROOT / "diagnostic.json", result)


if __name__ == "__main__":
    diagnostic()
