"""Rebuild paired mask counts from pinned public reports and an archived pilot."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha1, sha256
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "certified_portfolio"
SOURCE = (
    "https://raw.githubusercontent.com/SWE-bench/experiments/main/evaluation/verified"
)
GIT_BLOB = "https://api.github.com/repos/SWE-bench/experiments/git/blobs/"
GROUPS = ("same", "mixed")


def report(folder, name, digest, download):
    if not re.fullmatch(r"20\d{6}_[A-Za-z0-9._+-]+", name):
        raise ValueError("Invalid report name")
    path = folder / (name + ".json")
    if download and not path.exists():
        with urlopen(f"{SOURCE}/{name}/results/results.json", timeout=30) as resp:
            content = resp.read()
    else:
        content = path.read_bytes()
    if sha1(f"blob {len(content)}\0".encode() + content).hexdigest() != digest:
        raise ValueError(
            f"{name} changed. Retrieve pinned blob from {GIT_BLOB}{digest}"
        )
    if download and not path.exists():
        with path.open("xb") as out:
            out.write(content)
    return json.loads(content)


def ids(data, key):
    labels = data[key]
    if not isinstance(labels, list) or len(set(labels)) != len(labels):
        raise ValueError(f"Bad or repeated ID in {key}")
    if any(not re.fullmatch(r"[\w.-]+__[\w.-]+-\d+", label) for label in labels):
        raise ValueError("Invalid issue ID")
    return set(labels)


def aggregate(rows):
    groups = defaultdict(Counter)
    for project, mask in rows:
        groups[project][mask] += 1
    return {
        project: [counts[i] for i in range(32)] for project, counts in groups.items()
    }


def external(sources, reports):
    universes = [
        ids(reports[k], "generated") | ids(reports[k], "no_generation")
        for k in sources["universe"]
    ]
    tasks = universes[0]
    if len(tasks) != 500 or any(u != tasks for u in universes):
        raise ValueError("Inconsistent universe")
    output = {}
    for group in GROUPS:
        systems = sources[group]
        if len(set(systems)) != 5:
            raise ValueError("Invalid cohort")
        outcomes, counts = [], []
        for name in systems:
            sets = {
                k: ids(reports[name], k)
                for k in ("resolved", "no_logs", "no_generation")
            }
            if any(not labels <= tasks for labels in sets.values()):
                raise ValueError("Unexpected issue ID")
            counts.append({k: len(v) for k, v in sets.items()})
            outcomes.append(sets["resolved"])
        rows = aggregate(
            (
                key.rsplit("-", 1)[0],
                sum((key in col) << i for i, col in enumerate(outcomes)),
            )
            for key in tasks
        )
        if len(rows) != 12:
            raise ValueError("Unexpected number of repositories")
        output[group] = {"columns": systems, "reported": counts, "histograms": rows}
    return output


def pilot():
    for name, digest in {
        "test.jsonl": "e2e6cd4bd0b446961ee252f2624e1c03f1c4ca4a199612a4e33dc1086cb907cb",
        "tasks.py": "3784504eb9b961944c1228bbbd46e3d7a9614d0cf1b2198f093174809dbb8bfc",
    }.items():
        if sha256((PILOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Pilot input changed: {name}")
    sys.path.insert(0, str(PILOT))
    from tasks import ROLES, generate, validate

    cases = {t["name"]: t for t in generate() if t["split"] == "test"}
    traces = defaultdict(dict)
    for line in (PILOT / "test.jsonl").read_text().splitlines():
        item = json.loads(line)
        name, role = item["name"], item["role"]
        if role in traces[name] or item["status"] != "ok":
            raise ValueError("Invalid pilot row")
        traces[name][role] = validate(cases[name], item["answer"]) == "pass"
    rows = []
    for name, task in cases.items():
        labels = traces[name]
        if not labels["root"]:
            if set(labels) != set(ROLES):
                raise ValueError("Incomplete follow-ups")
            rows.append(
                (task["family"], sum(labels[r] << i for i, r in enumerate(ROLES[1:])))
            )
    if len(rows) != 63:
        raise ValueError("Unexpected pilot subset")
    return {"columns": ROLES[1:], "histograms": aggregate(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, help="directory with the 13 <id>.json reports"
    )
    parser.add_argument(
        "--download", action="store_true", help="fetch missing public reports"
    )
    parser.add_argument(
        "--write", action="store_true", help="create the frozen histogram file"
    )
    args = parser.parse_args()
    sources = json.loads((HERE / "sources.json").read_text())
    if args.download:
        args.cache.mkdir(exist_ok=True, parents=True)
    reports = {
        n: report(args.cache, n, digest, args.download)
        for n, digest in sources["git_blobs"].items()
    }
    output = external(sources, reports)
    output["pilot"] = pilot()
    rendered = json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n"
    target = HERE / "histograms.json"
    if args.write:
        target.write_text(rendered)
    elif target.read_text() != rendered:
        raise SystemExit("Histogram mismatch")
    print("Verified source reports and pilot.")
