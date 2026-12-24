"""One property per Exercism exercise. No solution repository or generated oracle."""

import hashlib
import json
import zipfile
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
REV = "b16732a05e6796c6873c302e6df2a56d5fab140c"
PIN = "79d0cdf2b03c369ac2efad0e6d581d68d363d53984b59b642c025f820a7d68a1"
ZIP = HERE.parents[1] / "data/eval/contrast-exercism-b16732a.zip"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def key(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)


def supported(x):
    if isinstance(x, list):
        return all(map(supported, x))
    if isinstance(x, dict):
        return "error" not in x and all(map(supported, x.values()))
    return not isinstance(x, float)


def leaves(rows):
    for row in rows:
        if "cases" in row:
            yield from leaves(row["cases"])
        elif (
            supported(row["expected"])
            and supported(row["input"])
            and len(key([row["input"], row["expected"]]).encode()) <= 280
        ):
            yield row


def split(z):
    public, audit = {}, {}
    for path in sorted(z.namelist()):
        if "/exercises/" not in path or not path.endswith("/canonical-data.json"):
            continue
        base = path.removesuffix("canonical-data.json")
        if base + ".deprecated" in z.namelist():
            continue
        doc = next(
            z.read(base + f).decode().strip()
            for f in ("instructions.md", "description.md")
            if base + f in z.namelist()
        )
        if len(doc.encode()) > 2100:
            continue
        problem = json.loads(z.read(path))
        pools = defaultdict(dict)
        for t in leaves(problem["cases"]):
            pools[t["property"]].setdefault(key(t["input"]), t)
        if not pools:
            continue
        prop = min(pools, key=lambda a: (-len(pools[a]), a))
        rows = sorted(
            pools[prop].values(), key=lambda r: digest(("SEA-I/" + r["uuid"]).encode())
        )
        if len(rows) < 8:
            continue
        k = problem["exercise"].replace("-", "_")
        p = min(8, len(rows) // 2)

        def panel(items):
            return [[[r["input"]], repr(r["expected"])] for r in items]

        prompt = (
            "Implement def solve(data): for property "
            + prop
            + ". data is one Python dictionary. "
            "Return the exact Python value corresponding to the expected JSON (arrays are lists). "
            "Use only math, re, collections, datetime, calendar, string, itertools, functools, "
            "statistics, typing or builtins. No I/O.\n"
            + doc
            + "\nExample: solve("
            + repr(rows[0]["input"])
            + ") == "
            + repr(rows[0]["expected"])
        )
        public[k] = dict(
            prompt=prompt, fn="solve", tests=panel(rows[:p]), held=len(rows) - p
        )
        audit[k] = panel(rows[p:])
    return public, audit


def prepare():
    if digest(ZIP.read_bytes()) != PIN:
        raise ValueError("release drift")
    with zipfile.ZipFile(ZIP) as z:
        public, audit = split(z)
        files = {
            "Exercism.LICENSE": z.read("problem-specifications-" + REV + "/LICENSE")
        }
    for name, obj in [("public", public), ("audit", audit)]:
        files[name + ".json"] = (
            json.dumps(obj, sort_keys=True, indent=2) + "\n"
        ).encode()
    for name, b in files.items():
        dest = HERE / name
        if not dest.exists():
            dest.write_bytes(b)
        if dest.read_bytes() != b:
            raise ValueError(name)
    print(
        len(public), "exercises", sum(len(p) for p in audit.values()), "withheld cases"
    )


if __name__ == "__main__":
    prepare()
