"""Public-data preparation. Strip the replacement before creating any request."""

import hashlib
import io
import json
import random
import re
import tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/eval/swarm-verified-c104f84.parquet"
REV = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
PIN = "a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd"
MODELS = {
    "m3": ("mistralai/ministral-3b-2512", "mistral"),
    "q9": ("qwen/qwen3.5-9b", "primeintellect"),
}
ROLES = [
    "Apply a minimal change to the failing line and preserve the existing contract.",
    "Check edge cases, empty inputs, missing values, errors and exceptions.",
    "Trace how arguments and keyword parameters pass through the function call.",
    "Check the expected output, return type, value, precision and formatting.",
    "Track state, mutation, copies and object attributes across method calls.",
    "Inspect class inheritance, class methods, names and default settings.",
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(d):
    return (
        json.dumps(d, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    )


def norm(line):
    if (
        not isinstance(line, str)
        or not line.strip()
        or len(line.encode()) > 480
        or len(line.strip().splitlines()) != 1
    ):
        return None
    # Match lexemes, retaining quote style. Some lines are fragments of a larger statement.
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(line.strip()).readline):
            if t.type not in {
                tokenize.COMMENT,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.ENDMARKER,
            }:
                if t.type == tokenize.ERRORTOKEN and t.string.isspace():
                    continue
                out.append((t.type, t.string))
    except tokenize.TokenError as e:
        if e.args[0] != "EOF in multi-line statement":
            return None
    except (SyntaxError, ValueError):
        return None
    return sha(json.dumps([v for _, v in out]).encode()) if out else None


def example(i, p, title):
    lines = p.splitlines()
    if p.count("diff --git ") != 1 or p.count("@@ -") != 1:
        return
    match = re.fullmatch(r"diff --git a/([a-zA-Z0-9_./-]+\.py) b/\1", lines[0])
    if not match or re.search(
        "crypto|security|password|credential|vulnerability|exploit|CVE-|SECURE_|FILE_UPLOAD_PERMISSION",
        match[1] + " " + title,
        re.IGNORECASE,
    ):
        return
    body = lines[next(k for k, x in enumerate(lines) if x.startswith("@@ -")) + 1 :]
    fixes = [x[1:].strip() for x in body if x.startswith("+")]
    bad = [x[1:].strip() for x in body if x.startswith("-")]
    if len(fixes) != 1 or len(bad) != 1:
        return
    fix = fixes[0]
    if not norm(fix) or not norm(bad[0]) or norm(fix) == norm(bad[0]) or fix in title:
        return
    issue = re.sub(
        r"https?://\S+|\S+@\S+|/(?:Users|home)/[^/\s]+|@[\w-]+", "[removed]", title
    )
    issue = "\n".join(x.rstrip() for x in issue.splitlines() if x.strip())
    code = "\n".join(x for x in body if x.startswith((" ", "-")))
    if len(code.encode()) > 1200:
        return
    question = {
        "file": match[1],
        "issue": issue.encode()[:1400].decode(errors="ignore"),
        "before": code,
    }
    return question, norm(fix), norm(bad[0])


def cohort():
    import duckdb

    if sha(DATA.read_bytes()) != PIN:
        raise ValueError("Unexpected dataset")
    rows = duckdb.execute(
        "select instance_id, patch, problem_statement from read_parquet(?) order by 1",
        [str(DATA)],
    ).fetchall()
    if len(rows) != 500:
        raise ValueError("Unexpected cohort")
    return {i: item for i, p, t in rows if (item := example(i, p, t))}


def files():
    return {
        f: sha((HERE / f).read_bytes())
        for f in ("design.py", "run.py", "report.py", "protocol.md")
    }


def plan(data):
    from src.security.integrity import source_hashes

    rng = random.Random(827953)
    jobs = []
    order = [(i, m) for i in sorted(data) for m in sorted(MODELS)]
    rng.shuffle(order)
    for i, m in order:
        jobs.extend([i, m, a] for a in rng.sample(["A", "B", "D"], 3))
    return json.loads(
        dump(
            {
                "files": files(),
                "runtime": sha(dump(source_hashes()).encode()),
                "revision": REV,
                "dataset": PIN,
                "models": MODELS,
                "cases": {
                    i: [sha(dump(x).encode()), y, z] for i, (x, y, z) in data.items()
                },
                "jobs": jobs,
            }
        )
    )


if __name__ == "__main__":
    with (HERE / "plan.json").open("x") as f:
        f.write(dump(plan(cohort())))
