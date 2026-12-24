"""Public contracts only. Selection is deterministic and independent of labels."""

import ast
import doctest
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).parent
FILES = {
    "human": (
        "HumanEval.jsonl.gz",
        "openai/human-eval/master/data/HumanEval.jsonl.gz",
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    ),
    "mbpp": (
        "mbpp.json",
        "google-research/google-research/master/mbpp/sanitized-mbpp.json",
        "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9",
    ),
    "gsm": (
        "gsm8k.jsonl",
        "openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    ),
}


def load(name, fetch=False):
    file, url, digest = FILES[name]
    path = ROOT / "inputs" / file
    if not path.exists() and fetch:
        path.parent.mkdir(exist_ok=True)
        with urlopen("https://raw.githubusercontent.com/" + url, timeout=30) as f:
            data = f.read(4_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(file)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(file)
    if name == "mbpp":
        return json.loads(data)
    if name == "human":
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.splitlines()]


def public(name, row):
    if name == "gsm":
        return {
            "entry": "solve",
            "prompt": row["question"]
            + "\nImplement solve() with no arguments returning the numeric answer, using arithmetic.",
            "tests": "",
            "numeric": True,
        }
    if name == "mbpp":
        first = row["test_list"][0]
        entry = next(
            n.func.id
            for n in ast.walk(ast.parse(first))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        )
        return {
            "entry": entry,
            "prompt": row["prompt"] + "\n" + first,
            "tests": "\n".join(row["test_imports"] + [first]),
            "numeric": False,
        }
    prompt = row["prompt"]
    tests = []
    doc = ast.get_docstring(ast.parse(prompt).body[-1]) or ""
    for ex in doctest.DocTestParser().get_examples(doc):
        try:
            expr = ast.parse(ex.source, mode="eval").body
            expected = ast.literal_eval(ex.want)
        except (ValueError, SyntaxError):
            continue
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == row["entry_point"]
        ):
            tests.append(f"assert {ex.source.strip()} == {expected!r}")
    return {
        "entry": row["entry_point"],
        "prompt": prompt,
        "tests": "\n".join(tests),
        "numeric": False,
    }


def tasks():
    out = {}
    for name in FILES:
        rows = load(name)
        indices = sorted(
            range(len(rows)),
            key=lambda i: hashlib.sha256(f"cross-v1:{name}:{i}".encode()).digest(),
        )[:8]
        for i in indices:
            out[f"{name}-{i}"] = public(name, rows[i])
    return out


if __name__ == "__main__":
    for key in FILES:
        print(key, len(load(key, True)))
