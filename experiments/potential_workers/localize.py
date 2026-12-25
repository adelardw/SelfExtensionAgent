"""Offline localization. Only the evaluator sees the test bodies and imports."""

import argparse
import ast
import hashlib
import json
import math
import random
import re
import warnings
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from experiments.field_trial.sources import SOURCES, tree
from src.coding.control import SessionControl
from src.coding.decision import Branch
from src.coding.minds import Mind
from src.coding.potential import LIMIT, choices, key, scope


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def tokens(name):
    return re.findall("[a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).lower())


def is_test(p):
    return p.stem.startswith("test_") or p.stem.endswith("_test")


def parse(p):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(p.read_bytes(), filename=p.name)


def corpus(name):
    root = tree(name)
    if not root.is_dir():
        raise FileNotFoundError(f"Prepare pinned field_trial snapshot for {name}")
    paths = sorted(p.relative_to(root) for p in (root / name).rglob("*.py"))
    prod = [
        p
        for p in paths
        if not is_test(p)
        and p.name != "__init__.py"
        and not {"test", "tests"} & set(p.parts)
    ]
    indexed = sorted(prod, key=lambda p: sha(p.as_posix()))[:LIMIT]
    docs = {}
    for p in indexed:
        module = parse(root / p)
        symbols = [
            n.name
            for n in module.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        docs[p.as_posix()] = " ".join(tokens(" ".join([p.as_posix(), *symbols])))[
            :1024
        ].strip()
    queries = []
    omitted = 0
    for p in paths:
        if not is_test(p):
            continue
        model = parse(root / p)
        aliases = {}
        for imp in model.body:
            if (
                isinstance(imp, ast.ImportFrom)
                and not imp.level
                and (imp.module or "").startswith(name + ".")
            ):
                path = imp.module.replace(".", "/") + ".py"
                for member in imp.names:
                    aliases.setdefault(member.asname or member.name, set()).add(
                        (path, member.name)
                    )
        eligible = []
        for fn in ast.walk(model):
            if not isinstance(
                fn, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) or not fn.name.startswith("test_"):
                continue
            called = {
                label
                for n in ast.walk(fn)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                for label in aliases.get(n.func.id, ())
            }
            targets = {path for path, symbol in called}
            if len(targets) != 1:
                continue
            target = next(iter(targets))
            if target not in docs:
                omitted += 1
                continue
            query = " ".join(tokens(fn.name[5:]))
            if not query:
                continue
            trivial = any(" ".join(tokens(symbol)) == query for _, symbol in called)
            eligible.append((sha(p.as_posix() + "#" + fn.name), query, target, trivial))
        if eligible:
            queries.append(min(eligible))
    if not queries:
        raise ValueError(f"No usable queries for {name}")
    return docs, queries, len(prod) - len(docs), omitted


def scores(docs):
    counts = {p: Counter(d.split()) for p, d in docs.items()}
    freq = Counter(w for words in counts.values() for w in words)
    mean = sum(c.total() for c in counts.values()) / len(counts)

    def rank(query):
        q = set(query.split())

        def bm(p):
            count = counts[p]
            k = 1.2 * (0.25 + 0.75 * count.total() / mean)
            return sum(
                math.log(1 + (len(docs) - freq[w] + 0.5) / (freq[w] + 0.5))
                * count[w]
                * 2.2
                / (count[w] + k)
                for w in sorted(q)
                if w in count
            )

        return {
            "initial": sorted(
                docs, key=lambda p: -len(q & counts[p].keys()) / max(1, len(counts[p]))
            ),
            "hash": list(docs),
            "overlap": sorted(docs, key=lambda p: -len(q & counts[p].keys())),
            "bm25": sorted(docs, key=lambda p: -bm(p)),
        }

    return rank


def scheduler(docs):
    # All documents have the same authority, profile and estimated cost.
    node = Mind("main", "", "inspect", "", 0, frozenset())
    o = SimpleNamespace(
        ws=SimpleNamespace(allow_web=False, revision=0, directory=Path("fixed")),
        scheduler=SimpleNamespace(
            nodes={"main": node}, harnesses=SimpleNamespace(digest="fixed")
        ),
        workspaces={},
        readviews={},
        control=SessionControl(),
    )
    paths = {}
    for p, d in docs.items():
        branch = Branch(mode="inspect", task=d, tools=[])
        identifier = key(branch)
        if identifier in paths:
            raise ValueError("Nonunique normalized document")
        paths[identifier] = p
        node.potential[identifier] = branch.model_dump()

    def rank(query):
        node.task = query
        node.potential_epoch = scope(o, node)
        return [paths[i] for i, *_ in choices(o, node)]

    return rank


def summary(records):
    n = len(records)
    if not n:
        return {"n": 0}
    out = {"n": n}
    for cutoff in (1, 3):
        hits = {
            k: [int(r["rank"][k] <= cutoff) for r in records]
            for k in records[0]["rank"]
        }
        deltas = [x - y for x, y in zip(hits["swarm"], hits["bm25"], strict=True)]
        rng = random.Random(82731)
        draws = sorted(sum(rng.choices(deltas, k=n)) for _ in range(10000))
        out[str(cutoff)] = {
            "hits": {k: sum(v) for k, v in hits.items()},
            "delta_pp": round(sum(deltas) * 100 / n, 2),
            "ci_pp": [round(100 * draws[i] / n, 2) for i in (249, 9749)],
        }
    return out


def evaluate(name):
    docs, queries, excluded, omitted = corpus(name)
    rank, control = scheduler(docs), scores(docs)
    records = []
    for identifier, q, target, trivial in queries:
        ranks = {**control(q), "swarm": rank(q)}
        records.append(
            {
                "id": identifier,
                "exact": trivial,
                "rank": {k: order.index(target) + 1 for k, order in ranks.items()},
            }
        )
    return {
        "tag": SOURCES[name][1],
        "files": len(docs),
        "omitted_files": excluded,
        "omitted_functions": omitted,
        "index_sha256": sha(json.dumps(docs)),
        "all": summary(records),
        "nonexact": summary([r for r in records if not r["exact"]]),
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", choices=["sklearn", "pandas", "sympy"])
    print(json.dumps(evaluate(p.parse_args().corpus), indent=2, sort_keys=True))
