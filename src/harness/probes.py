"""Compile a small language of public postconditions into bounded, isolated probes."""

from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .recovery import fingerprint


@dataclass(frozen=True)
class Law:
    kind: str
    names: tuple[str, ...]
    inputs: tuple

    @property
    def label(self):
        return "probe:" + ":".join(
            (*self.names, self.kind, fingerprint(self.inputs)[:12])
        )


NAME = r"([a-zA-Z][a-zA-Z0-9_]{0,55})"


def compile_laws(task):
    """Only whole, affirmative lines. Never evaluate text or infer a law from a draft."""
    laws = []
    for line in task[:16000].splitlines():
        if len(line) > 320:
            continue
        line = line.strip().removesuffix(".")
        pair = re.fullmatch(
            NAME
            + r"\("
            + NAME
            + r"\(x\)\) == x for all lists of (strings|string pairs)",
            line,
        )
        matrix = re.fullmatch(NAME + r"\(X, (y, )?Z\) is batch invariant", line)
        tie = re.fullmatch(
            NAME
            + r"\(X, y, Z\) chooses the (smallest|first) label when all training rows are identical",
            line,
        )
        if pair:
            atoms = ["", "a", "+ &=", "é", "a", 'x,"y"', "a\nb"]
            seq = (
                atoms
                if pair[3] == "strings"
                else list(zip(atoms, atoms[1:] + atoms[:1]))
            )
            laws.append(
                Law(
                    "roundtrip",
                    pair.groups()[:2],
                    ([], *([a] for a in seq[:4]), seq[:2], [seq[1]] * 2, seq),
                )
            )
        elif matrix or tie:
            if tie:
                fn, kind = tie.groups()
            else:
                fn = matrix[1]
                kind = "predict_batch" if matrix[2] else "transform_batch"
            laws.append(
                Law(
                    kind,
                    (fn,),
                    tuple(
                        (x, y, z)
                        for x, y, z in [
                            (
                                [[1.0, 1.0], [1.0, 1.0]],
                                [17, -3],
                                [[1.0, 1.0], [0.0, 0.0]],
                            ),
                            (
                                [[0.0, 0.0], [2.0, 1.0], [1.0, 1.0]],
                                [8, -1, 8],
                                [[0.0, 0.0], [2.0, 1.0], [10.0, -3.0]],
                            ),
                            ([[2.0], [2.0], [2.0]], [31, -5, -5], [[3.0], [2.0]]),
                        ]
                        if not tie or x[0] == x[-1]
                    ),
                )
            )
        elif line.startswith("assert "):
            try:
                (stmt,) = ast.parse(line).body
                expr = stmt.test
                if not (
                    isinstance(stmt, ast.Assert)
                    and not stmt.msg
                    and isinstance(expr, ast.Compare)
                    and len(expr.ops) == 1
                    and isinstance(expr.ops[0], ast.Eq)
                    and isinstance(expr.left, ast.Call)
                    and isinstance(expr.left.func, ast.Name)
                    and re.fullmatch(NAME, expr.left.func.id)
                    and not expr.left.keywords
                ):
                    continue
                args = [ast.literal_eval(a) for a in expr.left.args]
                answer = ast.literal_eval(expr.comparators[0])
                # Keep the JSON subset. Reject tuples and non-string object keys, including nested ones.
                data = [args, answer]
                if json.loads(json.dumps(data, allow_nan=False)) == data:
                    json.dumps(data, ensure_ascii=False).encode()
                    laws.append(Law("example", (expr.left.func.id,), (data,)))
            except (ValueError, TypeError, SyntaxError, RecursionError, AttributeError):
                continue
        if len(laws) >= 6:
            break
    from .obligations import numeric_laws
    from .relations import relations

    # Never evict an existing public test for an inferred boundary.
    return tuple(
        {
            law.label: law for law in (*laws, *numeric_laws(task), *relations(task))
        }.values()
    )[:6]


# The child sees only this fixed driver, JSON data and the candidate. A result is
# diagnostic only. It can never replace an independent project check.
DRIVER = """
import json,sys,os,copy,warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
sys.path.insert(0,os.getcwd())
import candidate
def check(kind,names,data):
    if kind.startswith("invariant_"):
        return invariant(kind,names,data)
    if kind.startswith("fixture_"):
        return fixture(kind,names,data)
    if kind.startswith("relation_"):
        return relation(kind,names,data)
    f=getattr(candidate,names[0])
    if kind=='bounds':
        try:
            f(*data[2])
        except ValueError:
            return True
        return False
    if kind=='calls':
        from unittest.mock import patch
        with patch.object(candidate,names[1],wraps=getattr(candidate,names[1])) as witness:
            f(*data)
            return witness.called
    if kind=='example':
        args,want=data
        return f(*args)==want
    if kind=='roundtrip':
        if data and isinstance(data[0],list):
            data=list(map(tuple,data))
        return f(getattr(candidate,names[1])(copy.deepcopy(data)))==data
    import numpy as np
    X,y,Z=map(np.array,data)
    def run(rows):
        if kind=='transform_batch':
            result=f(X.copy(),rows.copy())
            if isinstance(result,tuple) and len(result)==2 and all(np.ndim(v)>=2 for v in result):
                a,b=result
                return np.asarray(a),np.asarray(b)
            return X,np.asarray(result)
        return X,np.asarray(f(X.copy(),y.copy(),rows.copy()))
    a,b=run(Z)
    if kind in ('first','smallest'):
        return b.shape==(len(Z),) and np.all(b==(y[0] if kind=='first' else y.min()))
    if b.ndim==0 or len(b)!=len(Z):
        return False
    for i in range(len(Z)):
        c,d=run(Z[i:i+1])
        if c.shape!=a.shape or d.shape!=b[i:i+1].shape or not np.allclose(a,c):
            return False
        if not (np.array_equal(b[i:i+1],d) if kind=='predict_batch' else np.allclose(b[i:i+1],d)):
            return False
    return True
with open('laws.json') as file:
    laws=json.load(file)
out=[]
for kind,names,inputs in laws:
    unavailable=False
    for i,data in enumerate(inputs):
        try:
            verdict=check(kind,names,data)
            if verdict is None:
                unavailable=True
                continue
            if verdict:
                continue
        except Exception:
            if kind.startswith("fixture_"):
                unavailable=True
                continue
        out.append(i)
        break
    else:
        out.append(-2 if unavailable or not inputs else -1)
print('RESULT',json.dumps(out))
"""


@dataclass(frozen=True)
class Report:
    passed: frozenset[str]
    failed: frozenset[str]
    witnesses: tuple[str, ...]
    inconclusive: frozenset[str] = frozenset()


async def probe(source, laws, *, prepare=None):
    """First failing input per law, shortest families first. None means unavailable."""
    if not laws or len(laws) > 6 or not source.strip() or len(source.encode()) > 16000:
        return None
    from src.coding.harness import Workspace
    from src.security.integrity import require_integrity

    from .relations import DRIVER as RELATIONS
    from .verification import DRIVER as FIXTURES
    from .verification import witness

    require_integrity()
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        (root / "candidate.py").write_text(source)
        bootstrap = ""
        if prepare is not None:
            # Only a host adapter may supply the same immutable dependencies as
            # the public verifier. Never take a package path from a model.
            prepare(root)
            bootstrap = "import sys,os\nsys.path.append(os.path.abspath('runtime'))\n"
        (root / "driver.py").write_text(bootstrap + RELATIONS + FIXTURES + DRIVER)
        (root / "laws.json").write_text(
            json.dumps([(law.kind, law.names, law.inputs) for law in laws])
        )
        ws = Workspace(root, root / ".sea" / "check", {})
        try:
            r = await ws.command(
                [sys.executable, "-I", "-B", "driver.py"], timeout=5, clean_room=True
            )
        finally:
            ws._scratch.cleanup()
    if not r["ok"]:
        if (
            r.get("exit_code") == -1 and not r.get("timed_out")
        ) or "sandbox_apply" in r["output"]:
            raise ValueError("Probe sandbox unavailable")
        return None
    lines = r["output"].splitlines()
    if len(lines) != 1 or not re.fullmatch(r"RESULT \[[-0-9, ]{1,40}\]", lines[0]):
        return None
    try:
        indexes = json.loads(lines[0][7:])
    except ValueError:
        return None
    if len(indexes) != len(laws):
        return None
    passed, failed, witnesses = set(), set(), []
    inconclusive = set()
    for law, i in zip(laws, indexes, strict=True):
        if type(i) is not int or not -2 <= i < len(law.inputs):
            return None
        if i == -2:
            if not law.kind.startswith("fixture_"):
                return None
            inconclusive.add(law.label)
        elif i == -1:
            passed.add(law.label)
        else:
            failed.add(law.label)
            from .obligations import feedback

            if law.kind.startswith(("fixture_", "invariant_")):
                witnesses.append(witness(law, law.inputs[i]))
                continue
            witnesses.append(
                (feedback(law, law.inputs[i]) + " " + law.label).lstrip()
                + " input="
                + json.dumps(law.inputs[i], ensure_ascii=False)[:220]
            )
    return Report(frozenset(passed), frozenset(failed), tuple(witnesses), frozenset(inconclusive))


def countermodel(task):
    """Find a bounded countermodel in an unconditional Nat arithmetic fragment.
    A witness is a hint only. Skip binders with hypotheses and unsupported syntax.
    """
    import itertools

    head = task.rsplit("theorem ", 1)[-1].partition(":= by")[0].strip()
    match = re.fullmatch(
        r"[a-zA-Z_]\w*\s+\(([a-z](?: [a-z]){0,2}) : Nat\)\s*:\s*(.{1,360})",
        head,
        re.DOTALL,
    )
    if not match:
        return None
    names = match[1].split()
    if len(set(names)) != len(names):
        return None

    def val(s, env):
        if not re.fullmatch(r"[0-9a-z +*-]{1,60}", s):
            raise ValueError

        def walk(node):
            if isinstance(node, ast.Name):
                return env[node.id]
            if isinstance(node, ast.Constant) and type(node.value) is int:
                return node.value
            if isinstance(node, ast.BinOp):
                a, b = walk(node.left), walk(node.right)
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return max(0, a - b)
                if isinstance(node.op, ast.Mult):
                    return a * b
            raise ValueError

        return walk(ast.parse(s.strip(), mode="eval").body)

    try:
        for i, clause in enumerate(match[2].split("∧"), 1):
            a, op, b = re.split(r"([<≤=])", clause.strip())
            for values in itertools.product(range(4), repeat=len(names)):
                env = dict(zip(names, values))
                x, y = val(a, env), val(b, env)
                if not {"<": x < y, "≤": x <= y, "=": x == y}[op]:
                    return f"part{i} counterexample {env}: {x} {op} {y} fails"
    except (ValueError, KeyError, SyntaxError):
        return None
    return None
