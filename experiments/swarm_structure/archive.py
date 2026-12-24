"""Read-only, post hoc analysis. Never import or execute the archived proposals."""

import ast
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "swarm_loops"


def read(path):
    return json.loads(path.read_bytes())


def digest(text):
    return sha256(text.encode()).hexdigest()


def bank(case):
    obs = read(ROOT / "selection" / f"{case}-pool.json")
    grades = read(ROOT / "census" / f"{case}.json")
    asks = [e for e in obs["events"] if e["kind"] == "ask"]
    names = tuple(asks[0]["targets"])
    variants = {k: {} for k in names}
    for ref, ask in zip(obs["used"], asks, strict=True):
        if not ask["units"]:
            continue
        tree = ast.parse(read(ROOT / "calls" / f"{ref}.json")["source"])
        for f in tree.body:
            text = ast.unparse(f)
            key = digest(json.dumps(text, ensure_ascii=False))
            if ask["units"][f.name] != key:
                raise ValueError("archive unit mismatch")
            variants[f.name][key] = text
    table = {}
    seen = set()
    for row in product(*variants.values()):
        body = "\n\n".join(variants[k][v] for k, v in zip(names, row)) + "\n"
        ref = digest(body)
        seen.add(ref)
        table[row] = tuple(grades["grades"][ref])
    if seen != set(grades["pools"]["pool"]):
        raise ValueError("incomplete product")
    return names, table


def audit():
    from .boundaries import factor, messages

    out = {}
    for case in read(ROOT / "manifest.json")["cases"]:
        names, table = bank(case)
        domains = tuple(tuple(dict.fromkeys(col)) for col in zip(*table))
        item = {"assemblies": len(table)}
        for j, label in enumerate(("public", "strict")):
            verdicts = {row: bool(g[j]) for row, g in table.items()}
            result = factor(names, domains, verdicts)
            good = {r for r in table if verdicts[r]}
            if result is None:
                item[label] = {"accepted": 0, "blocks": None}
                continue
            blocks, conflicts = result
            widths = [messages(good, (i,)) for i in range(len(names))]
            item[label] = {
                "accepted": len(good),
                "blocks": blocks,
                "unsafe_mixes": sum(
                    row not in good for row in product(*map(set, zip(*good)))
                ),
                "classes": {
                    name: len(set(sig.values())) for name, sig in zip(names, widths)
                },
                "conflicts": [dict(zip(e, v)) for e, v in conflicts],
            }
        out[case] = item
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
