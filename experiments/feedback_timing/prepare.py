"""Reconstruct the offline replay inputs. Read only the pinned public reports and pilot."""

import argparse
import importlib.util
import json
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE.parent / "paired_audit"
PILOT = HERE.parent / "certified_portfolio"


def pinned(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unrecognized input {path.name}")
    return path


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def external(cache):
    ex = module(
        pinned(
            EXT / "extract.py",
            "038810c67b9faa081e6832a69d6a2079ffa58585e2560b7f9c8d65d7804c18ed",
        )
    )
    src = json.loads(
        pinned(
            EXT / "sources.json",
            "0e04eae705d65f335dfe25be45c70816a4d288c52f29aa5e9f1addbceeac5923",
        ).read_text()
    )
    original = json.loads(
        pinned(
            EXT / "histograms.json",
            "2f0253bfef748e4f8edbe3057ded9886a0bb30cdf57c2b913b4c88c044424903",
        ).read_text()
    )
    raw = {n: ex.report(cache, n, d, False) for n, d in src["git_blobs"].items()}
    rebuilt = ex.external(src, raw)
    first = raw[src["universe"][0]]
    keys = set(first["generated"]) | set(first["no_generation"])
    output = {}
    for cohort in ex.GROUPS:
        if rebuilt[cohort] != original[cohort]:
            raise ValueError("Frozen cohort mismatch")
        names = src[cohort]
        groups = defaultdict(Counter)
        for key in keys:

            def mask(field, key=key, names=names):
                return sum(
                    (key in raw[name][field]) << i for i, name in enumerate(names)
                )

            groups[key.rsplit("-", 1)[0]][mask("resolved"), mask("no_generation")] += 1
        output[cohort] = {
            "names": names,
            "groups": {
                k: [[a, b, c] for (a, b), c in sorted(h.items())]
                for k, h in groups.items()
            },
        }
    return output


def qwen():
    t = module(
        pinned(
            PILOT / "tasks.py",
            "3784504eb9b961944c1228bbbd46e3d7a9614d0cf1b2198f093174809dbb8bfc",
        )
    )
    output = {"names": t.ROLES[1:]}
    for split, digest in {
        "dev": "a973d0830a1e73d4ebe09e0288214f2515c8195424b57d051a675e7c4ac71ba8",
        "test": "e2e6cd4bd0b446961ee252f2624e1c03f1c4ca4a199612a4e33dc1086cb907cb",
    }.items():
        tasks = {task["name"]: task for task in t.generate() if task["split"] == split}
        records = defaultdict(dict)
        for line in pinned(PILOT / (split + ".jsonl"), digest).read_text().splitlines():
            item = json.loads(line, parse_float=Decimal)
            k, r = item["name"], item["role"]
            if item["status"] != "ok" or r in records[k]:
                raise ValueError("Incomplete pilot")
            cost = item["cost"] * 10**10
            if int(cost) != cost:
                raise ValueError("Unexpected cost precision")
            records[k][r] = [
                t.validate(tasks[k], item["answer"]),
                item["prompt"] + item["output"],
                int(cost),
            ]
        rows = []
        for k in sorted(tasks):
            data = records[k]
            roles = t.ROLES[:1] if data["root"][0] == "pass" else t.ROLES
            rows.append([data[r] for r in roles])
        output[split] = rows
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rendered = (
        json.dumps(
            {"external": external(args.cache), "pilot": qwen()},
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    target = HERE / "inputs.json"
    if args.write:
        target.write_text(rendered)
    elif target.read_text() != rendered:
        raise SystemExit("Data mismatch")
