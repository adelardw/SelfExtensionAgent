"""Frozen external tasks, separated into diagnostic and confirmation blocks."""

import ast
import gzip
import hashlib
import json
import textwrap
import warnings
from pathlib import Path

from experiments.project_information.tasks import Case

CACHE = Path(__file__).resolve().parents[2] / "data/eval/external_plus"
SOURCES = {
    "HumanEvalPlus": (
        "v0.1.10",
        "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
    ),
    "MbppPlus": (
        "v0.2.0",
        "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63",
    ),
}


def records(name):
    archive = (CACHE / f"{name}.jsonl.gz").read_bytes()
    if hashlib.sha256(archive).hexdigest() != SOURCES[name][1]:
        raise ValueError(f"{name} checksum")
    return [json.loads(line) for line in gzip.decompress(archive).splitlines()]


def example(r):
    name = r["entry_point"]
    for node in ast.walk(ast.parse(r.get("assertion") or r["test"])):
        if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
            continue
        t = node.test
        if not (
            len(t.ops) == 1
            and isinstance(t.ops[0], ast.Eq)
            and isinstance(t.left, ast.Call)
            and isinstance(t.left.func, ast.Name)
            and t.left.func.id in (name, "candidate")
            and not t.left.keywords
        ):
            continue
        try:
            args = [ast.literal_eval(x) for x in t.left.args]
            expected = ast.literal_eval(t.comparators[0])
        except (ValueError, TypeError):
            continue
        return args, expected
    return None


def ranked(name):
    eligible = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for r in records(name):
            if r["atol"] or len(r["plus_input"]) < 50:
                continue
            try:
                tree = ast.parse(r["prompt"] + r["canonical_solution"])
            except SyntaxError:
                continue
            if (
                len(
                    [
                        n
                        for n in ast.parse(r["prompt"]).body
                        if isinstance(n, ast.FunctionDef)
                    ]
                )
                > 1
                or example(r) is None
            ):
                continue
            score = sum(
                isinstance(
                    n,
                    (
                        ast.If,
                        ast.For,
                        ast.While,
                        ast.comprehension,
                        ast.IfExp,
                        ast.BoolOp,
                        ast.Try,
                    ),
                )
                for n in ast.walk(tree)
            )
            eligible.append((-score, int(r["task_id"].split("/")[1]), r))
    return sorted(eligible)[:12]


def make_case(name, r):
    fn = r["entry_point"]
    args, expected = example(r)
    public = f"from solution import {fn}\nassert {fn}({', '.join(map(repr, args))}) == {expected!r}"
    # Literal inputs are re-created for each call so mutation cannot affect the other side.
    inputs = [x for x in r["base_input"] + r["plus_input"] if x != args]
    oracle = r["prompt"] + r["canonical_solution"] + "\n"
    private = (
        "def _build_reference():\n"
        + textwrap.indent(oracle, "    ")
        + f"    return {fn}\n"
        "import copy\n_ref = _build_reference()\n"
        f"for _i, _args in enumerate({inputs!r}):\n"
        f"    assert {fn}(*copy.deepcopy(_args)) == _ref(*_args), _i\n"
    )
    return Case(
        name,
        ("solution.py",),
        f"Implement {fn} in full from this specification:\n" + r["prompt"],
        public,
        private,
    )


def split(block):
    if block not in ("diagnosis", "confirmation"):
        raise ValueError("unknown block")
    return {
        r["task_id"].replace("/", "_"): make_case(name, r)
        for name in SOURCES
        for _, _, r in ranked(name)[int(block == "confirmation") :: 2]
    }
