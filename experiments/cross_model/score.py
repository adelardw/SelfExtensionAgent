"""Read the answer keys only in the scoring phase."""

import json
from functools import lru_cache

from experiments.swarm_recovery.run import freeze

from .check import check
from .data import ROOT, load, tasks
from .run import configs, manifest


def hidden(key):
    name, index = key.split("-")
    row = load(name)[int(index)]
    if name == "human":
        return row["test"] + "\ncheck(" + row["entry_point"] + ")"
    if name == "mbpp":
        return "\n".join(row["test_list"][1:])
    answer = int(row["answer"].split("####")[-1].strip().replace(",", ""))
    return f"assert abs(v-({answer})) <= 1e-6"


def main():
    dataset = tasks()
    manifest(dataset)

    @lru_cache(None)
    def grade(model, key, ref):
        row = json.loads((ROOT / model / (ref + ".json")).read_text())
        return check(dataset[key], row["source"], hidden(key)).ok

    results = []
    for model in configs():
        rows = json.loads((ROOT / model / "selection.json").read_text())
        if set(rows) != set(dataset):
            raise ValueError("incomplete")
        for key, arms in rows.items():
            for arm, run in arms.items():
                slot = run["selected"]
                used = run["used"]
                passed = slot is not None and grade(model, key, used[slot])
                replies = [
                    json.loads((ROOT / model / (ref + ".json")).read_text())
                    for ref in used
                ]
                results.append(
                    dict(
                        model=model,
                        key=key,
                        arm=arm,
                        passed=passed,
                        calls=len(used),
                        errors=sum(bool(r["error"] or r["problems"]) for r in replies),
                        **{
                            k: sum(r["usage"][k] for r in replies)
                            for k in ("cost", "tokens")
                        },
                    )
                )
    freeze(ROOT / "scores.json", results)


if __name__ == "__main__":
    main()
