"""Generate bounded follow-up cases from explicit contracts and inert public fixtures.

No test source is executed here. Only literal values and a closed set of operations
cross into the same isolated interpreter as the existing contract probe driver.
"""

from __future__ import annotations

import ast
import asyncio
import json
import math
import operator
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from src.security.sensitive import SecurityViolation, guard_text

from .probes import Law

HEADER = re.compile(
    r"(?m)^\s*def ([A-Za-z]\w{0,55})\(([^()\n]{1,180})\)([^\n]{0,1500})$"
)
STREAM = r"(?:single[- ]pass|one[- ]shot|one[- ]pass)"
ARRAY = {"np.array", "numpy.array", "np.asarray", "numpy.asarray"}
COMPARISONS = {
    "np.testing.assert_allclose",
    "np.testing.assert_array_equal",
    "np.isclose",
    "np.allclose",
}


def dotted(expr):
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return dotted(expr.value) + "." + expr.attr
    return ""


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp, "abs": abs}


def scalar(node, depth=0):
    """Fold bounded numeric examples, never evaluate names or load the test module."""
    if depth > 10:
        raise ValueError

    def child(term):
        return scalar(term, depth + 1)

    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        result = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        result = child(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        result = _OPS[type(node.op)](child(node.left), child(node.right))
    elif isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1:
        package, _, name = dotted(node.func).rpartition(".")
        if package not in ("math", "np", "numpy", "") or name not in _FUNCS:
            raise ValueError
        result = _FUNCS[name](child(node.args[0]))
    else:
        raise ValueError
    if (type(result) is int and result.bit_length() > 320) or not math.isfinite(result):
        raise ValueError
    return result


def literal(node):
    if isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1:
        if dotted(node.func) in ARRAY:
            return ["array", literal(node.args[0])]
        if dotted(node.func) == "list":
            return ["sequence", literal(node.args[0])]
    if isinstance(node, (ast.Call, ast.BinOp, ast.UnaryOp)):
        try:
            return ["atom", scalar(node)]
        except ArithmeticError as exc:
            raise ValueError from exc
    if isinstance(node, (ast.Tuple, ast.List)):
        return [
            "tuple" if isinstance(node, ast.Tuple) else "list",
            [literal(v) for v in node.elts],
        ]
    value = ast.literal_eval(node)
    if type(value) not in (int, float, bool, str, type(None)) or len(str(value)) > 100:
        raise ValueError
    return ["atom", value]


def examples(public, names):
    if len(public.encode()) > 16000:
        return
    try:
        tree = ast.parse(public)
    except (SyntaxError, ValueError, RecursionError):
        return
    for stmt in tree.body[:70]:
        if not isinstance(stmt, (ast.Assert, ast.Expr)):
            continue
        expr = stmt.test if isinstance(stmt, ast.Assert) else stmt.value
        if sum(1 for _ in ast.walk(expr)) > 150:
            continue
        if (
            isinstance(expr, ast.Compare)
            and len(expr.ops) == 1
            and isinstance(expr.ops[0], ast.Eq)
            and isinstance(stmt, ast.Assert)
        ):
            call, target = expr.left, expr.comparators[0]
            comparison = "exact"
        elif (
            isinstance(expr, ast.Call)
            and dotted(expr.func) in COMPARISONS
            and (
                isinstance(stmt, ast.Assert)
                or dotted(expr.func).startswith("np.testing.")
            )
            and not expr.keywords
            and len(expr.args) == 2
        ):
            call, target = expr.args
            comparison = (
                "array" if dotted(expr.func).endswith("array_equal") else "close"
            )
        else:
            continue
        collect = False
        if (
            isinstance(call, ast.Call)
            and dotted(call.func) == "list"
            and len(call.args) == 1
            and not call.keywords
        ):
            call = call.args[0]
            collect = True
        if (
            not isinstance(call, ast.Call)
            or call.keywords
            or not 1 <= len(call.args) <= 6
        ):
            continue
        name = dotted(call.func)
        if name not in names:
            continue
        try:
            args = [literal(x) for x in call.args]
            answer = literal(target)
            if len(json.dumps([args, answer], allow_nan=False)) <= 2200:
                yield name, [args, answer, comparison, collect]
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            continue


def variants(args, desc, all_stream, immutable, parameters):
    """Only alter representations whose equivalence was requested."""
    text = desc.lower()
    raw = [
        i
        for i, (tag, value) in enumerate(args)
        if tag == "list" or (tag == "atom" and isinstance(value, str))
    ]
    stream = []
    if all_stream:
        stream = raw
    elif not re.search(
        r"\b(?:not|no|never|except|only|cannot|without)\b.{0,32}" + STREAM, text
    ):
        if (
            len(args) == 1
            and re.search(
                r"^\s*(?:takes|accepts|receives|reads|consumes) (?:a |an )?(?:[a-z]+, )?"
                + STREAM
                + r" (?:iterable|iterator|stream)\b",
                text,
            )
            or len(raw) == 2
            and re.search(
                r"^\s*(?:takes|accepts|receives|reads|consumes) two (?:[a-z]+ )?"
                + STREAM
                + r" (?:iterables|iterators|streams)\b",
                text,
            )
        ):
            stream = raw
        else:
            stream = [
                i
                for i in raw
                if i < len(parameters)
                and re.search(
                    r"\b"
                    + re.escape(parameters[i].lower())
                    + r" (?:is|may be|can be) (?:a |an )?"
                    + STREAM
                    + r"\b",
                    text,
                )
            ]
    if stream:
        # Prefer an actionable single-argument counterexample.
        for i in stream:
            yield "iter", [i]
        if len(stream) > 1:
            yield "iter", stream
    if immutable and any(t in ("list", "array") for t, _ in args):
        yield "unchanged", []
    arrays = [i for i, (tag, _) in enumerate(args) if tag == "array"]
    if (
        len(arrays) == 2
        and re.search(r"\bbroadcastable to\b", text)
        and not re.search(r"\b(?:not|never|non)[ -]broadcastable", text)
    ):
        match = re.search(r"\b(\w+) (?:is )?broadcastable to (\w+)\b", text)
        if match and all(x in parameters for x in match.groups()):
            source, dest = (parameters.index(x) for x in match.groups())
            if source != dest and sorted([source, dest]) == arrays:
                yield "broadcast", [source, dest]


def _diversify(seeds):
    """Bounded evolutionary testing. Select for novelty without consulting the test oracle."""
    def features(x):
        return (len(x), len(set(x)), x.count(0), x[0] == x[-1],
                sum(a < b for a,b in pairwise(x)), sum(a < 0 for a in x))
    population = list(map(tuple, seeds))
    seen = {features(x) for x in population}
    for _ in range(2):
        candidates = set()
        for x in population:
            for y in population:
                child = (x[:(len(x)+1)//2] + y[len(y)//2:])[:12]
                candidates.update(((x+y)[:12], child, (-child[0],) + child[1:], child[:-1] + (0,)))
        pool = {x: features(x) for x in candidates if x not in population}
        for _ in range(4):
            if not pool:
                break
            def novelty(x, pool=pool):
                return min(sum(abs(a-b) for a,b in zip(pool[x], f)) for f in seen)
            best = max(pool, key=lambda x: (novelty(x), x))
            if novelty(best) == 0:
                break
            seen.add(pool.pop(best))
            population.append(best)
    return list(map(list, population))


def totality(task):
    """Only unconditional one-argument domains explicitly supplied by the caller."""
    headers = HEADER.findall(task)
    if len(headers) != 1 or headers[0][1].strip() != "x":
        return ()
    name = headers[0][0]
    declarations = re.findall(
        r"(?m)^" + re.escape(name) + r"\(x\) accepts all nonempty (integer lists|real vectors)\.?[ \t]*$", task
    )
    if len(declarations) != 1:
        return ()
    vector = declarations[0] == "real vectors"
    values = [[0], [-1], [1,1], [0,2,0,-1], [3,3,3], [-1,0,1,-1,0,1]]
    if vector:
        values += [[0.25,-0.75], [1e5,1e5,-1e5]]
    samples = tuple((vector, x) for x in _diversify(values))
    laws = [Law("invariant_total", (name,), samples)]
    if re.search(r"(?im)(?:^|[.!?]\s+)No input mutation\.", task):
        laws.append(Law("invariant_pure", (name,), samples))
    return tuple(laws)


@lru_cache(maxsize=1)
def _invariant_samples():
    # Keep the original edge cases. New cases depend only on the contract,
    # never on a candidate, so every peer has to pass the same panel.
    # Include both zero and one: novelty in shape/order alone can leave
    # the entire population with the same parity or no nonzero singleton.
    seeds = [[0], [1, -1], [0, 2, 2], [-2, 1, 0, 3], [3, 3, 3, 3], [1]]
    return tuple(map(tuple, _diversify(seeds)))


def invariants(task, headers):
    """Universal properties have fresh small inputs independent of the public examples."""
    options = {
        "permutation invariant": "permutation",
        "permutation equivariant": "equivariant",
        "translation invariant": "translation",
        "translation equivariant": "shift",
        "positive scale invariant": "scale",
    }
    for line in task.splitlines():
        match = re.fullmatch(
            r"([a-zA-Z]\w{0,55})\(x\) is (.+?) for all nonempty (integer lists|real vectors)\.?",
            line.strip(),
        )
        if (
            not match
            or match[1] not in headers
            or match[2] not in options
            or headers[match[1]][0].strip() != "x"
        ):
            continue
        vector = match[3] == "real vectors"
        kind = "invariant_" + options[match[2]]
        samples = tuple((vector, list(x)) for x in _invariant_samples())
        yield Law(kind, (match[1],), samples)


def generate(task, public):
    headers = {
        name: (signature, desc) for name, signature, desc in HEADER.findall(task[:6000])
    }
    if (
        not headers
        or len(headers) != len(HEADER.findall(task[:6000]))
        or len(task) > 6000
    ):
        return ()
    preamble = task.split("def ", 1)[0].lower()
    stream = bool(
        re.search(
            r"(?:^|[.\n])\s*(?:all )?inputs (?:are|may be|can be) "
            + STREAM
            + r"(?:\.| and |$)",
            preamble,
        )
    )
    immutable = bool(
        re.search(
            r"(?:^|[.\n])\s*(?:no input mutation|do not (?:modify|mutate) (?:the )?inputs)\.",
            task,
            re.IGNORECASE,
        )
    )
    groups = {}
    for name, example in examples(public, headers):
        signature, desc = headers[name]
        parameters = [s.partition("=")[0].strip().lower() for s in signature.split(",")]
        for op, positions in variants(example[0], desc, stream, immutable, parameters):
            cases = groups.setdefault((name, op), [])
            data = [positions, *example]
            if data not in cases and len(cases) < 4:
                cases.append(data)
    # Preserve the first property for each function before allocating extra slots.
    laws = {}
    for law in invariants(task, headers):
        laws[law.label] = law
    for name, kind in sorted(
        groups, key=lambda pair: (pair[1] == "unchanged", pair[0])
    ):
        law = Law("fixture_" + kind, (name,), tuple(groups[name, kind]))
        laws[law.label] = law
    chosen = []
    seen = set()
    for law in laws.values():
        if law.names not in seen:
            chosen.append(law)
            seen.add(law.names)
    return tuple((chosen + [law for law in laws.values() if law not in chosen])[:6])


DRIVER = """
def invariant(kind,names,data):
    f=getattr(candidate,names[0])
    if kind in ("invariant_raises", "invariant_cycle"):
        import builtins
        error,inputs=data
        expected=getattr(builtins,error)
        if kind=="invariant_cycle":
            import networkx as nx
            graph=nx.DiGraph()
            graph.add_edges_from(inputs)
            args=[graph]
        else:
            args=[decode_input(item) for item in inputs]
        try:
            f(*args)
        except expected:
            return True
        return False
    vector,x=data
    def run(values):
        if vector:
            import numpy as np
            return np.asarray(f(np.array(values,dtype=float)))
        return f(list(values))
    def equal(a,b):
        if vector:
            return a.shape==b.shape and np.allclose(a,b,rtol=1e-6,atol=1e-8)
        return a==b
    if vector:
        import numpy as np
    if kind in ("invariant_total", "invariant_pure"):
        arg = np.array(x, dtype=float) if vector else list(x)
        f(arg)
        if kind=="invariant_pure":
            return np.array_equal(arg,x) if vector else arg==x
        return True
    y=run(x)
    if kind in ("invariant_permutation","invariant_equivariant"):
        # Reflections and rotations preserve cyclic adjacency. A transposition
        # can distinguish functions that depend on the neighbouring elements.
        orders=[list(range(len(x)))[::-1],list(range(1,len(x)))+[0]]
        if len(x)>=4:
            orders.append([1,0]+list(range(2,len(x))))
        for order in orders:
            test=run([x[i] for i in order])
            if kind=="invariant_equivariant":
                if len(y)!=len(x):return False
                target=y[order] if vector else [y[i] for i in order]
            else:target=y
            if not equal(test,target):return False
        return True
    if kind=="invariant_scale":
        return all(equal(y,run([k*a for a in x])) for k in (2,3))
    for offset in (-3,5):
        test=run([a+offset for a in x])
        if kind=="invariant_shift":
            target=[v+offset for v in y] if isinstance(y,list) else y+offset
        else:target=y
        if not equal(test,target):return False
    return True
def decode_input(node):
    tag,data=node
    if tag=='atom':return data
    if tag=='tuple':return tuple(map(decode_input,data))
    if tag=='list':return list(map(decode_input,data))
    if tag=='sequence':return list(decode_input(data))
    if tag=='array':
        import numpy as np
        return np.array(decode_input(data))
    raise ValueError
def same(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if hasattr(a,"dtype"):
        import numpy as np
        return a.dtype==b.dtype and np.array_equal(a,b)
    return a==b
def fixture(kind,names,data):
    indices,inputs,answer,comparison,collect=data
    f=getattr(candidate,names[0])
    def run(op):
        args=[decode_input(x) for x in inputs]
        want=decode_input(answer)
        if op=='fixture_iter':
            for i in indices:args[i]=iter(args[i])
        if op=='fixture_broadcast':
            import numpy as np
            i,j=indices
            if args[i].shape==args[j].shape:return None
            args[i]=np.broadcast_to(args[i],args[j].shape).copy()
        before=copy.deepcopy(args) if op=='fixture_unchanged' else None
        try:
            value=f(*args)
            if collect:
                from itertools import islice
                value=list(islice(value,len(want)+1))
            if before is not None and not same(before,args):return False
            if comparison=='exact':return bool(value==want)
            import numpy as np
            if comparison=='array':return np.array_equal(value,want)
            return np.allclose(value,want,rtol=1e-5,atol=1e-8)
        except Exception:
            return False
    # If we cannot reproduce the baseline in this environment, abstain.
    if kind=='fixture_baseline':return run('original')
    if not run('original'):return None
    return run(kind)
"""

HINTS = {
    "invariant_pure": "The call must leave the input unchanged.",
    "invariant_total": "The declared input must not raise an exception.",
    "invariant_permutation": "Permuting inputs must not change the result.",
    "invariant_equivariant": "Permute the output just as the input.",
    "invariant_translation": "Adding a constant to all values must preserve the result.",
    "invariant_shift": "Adding a constant must shift the result by that constant.",
    "invariant_scale": "Multiplying all values by a positive constant must preserve the result.",
    "fixture_baseline": "Reproduce the original public result.",
    "fixture_iter": "Consume the indicated arguments as one-shot iterators. Preserve the output without indexing or rescanning an exhausted iterator.",
    "fixture_broadcast": "Explicitly broadcasting the argument must preserve the public result.",
    "fixture_unchanged": "The call must leave its input data unchanged.",
}


def witness(law, data):
    if law.kind in ("invariant_cycle", "invariant_raises"):
        case = "directed cycle with edges" if law.kind == "invariant_cycle" else "arguments"
        return f"Counterexample for {law.names[0]}. Must raise {data[0]} for {case} {str(data[1])[:220]}."
    if law.kind.startswith("invariant_"):
        return f"Counterexample for {law.names[0]}. {HINTS[law.kind]} Input {data[1]}"
    indices, args, _, _, _ = data
    return f"Counterexample for {law.names[0]}. {HINTS[law.kind]} Argument positions (zero-based) {indices}. Public inputs {str(args)[:250]}"


def mutations(source, functions, limit=2):
    """Independent, bounded single-site mutants of the selected implementation."""
    try:
        tree = ast.parse(source)
        sites = []
        swaps = {
            ast.Gt: ast.GtE,
            ast.Lt: ast.LtE,
            ast.GtE: ast.Gt,
            ast.LtE: ast.Lt,
            ast.Eq: ast.NotEq,
            ast.NotEq: ast.Eq,
            ast.Add: ast.Sub,
            ast.Sub: ast.Add,
            ast.Mult: ast.Add,
        }
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name not in functions:
                continue
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Compare)
                    and len(node.ops) == 1
                    and type(node.ops[0]) in swaps
                ):
                    sites.append((fn.name, node, "ops", [swaps[type(node.ops[0])]()]))
                elif isinstance(node, ast.BinOp) and type(node.op) in swaps:
                    sites.append((fn.name, node, "op", swaps[type(node.op)]()))
                elif (
                    isinstance(node, ast.Return)
                    and isinstance(node.value, ast.Constant)
                    and type(node.value.value) in (bool, int)
                ):
                    sites.append(
                        (
                            fn.name,
                            node,
                            "value",
                            ast.Constant(int(not node.value.value)),
                        )
                    )
        # A long first function must not monopolize both mutation slots.
        # Within a function prefer a different kind of defect on the next try.
        covered, operators = set(), set()

        def priority(site):
            name, _, attr, _ = site
            return (name not in covered, attr not in operators)

        for _ in range(min(limit, len(sites))):
            index = max(range(len(sites)), key=lambda i: priority(sites[i]))
            name, node, attr, replacement = sites.pop(index)
            covered.add(name)
            operators.add(attr)
            old = getattr(node, attr)
            setattr(node, attr, replacement)
            candidate = ast.unparse(tree)
            setattr(node, attr, old)
            if len(candidate.encode()) <= 16000:
                yield name, candidate
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return


# The host builds these outside the checkout, using a trusted reference
# implementation or retained fixtures. No expected values enter the child.
@dataclass(frozen=True)
class Reference:
    function: str
    samples: tuple  # (positional arguments, expected result) pairs
    arrays: tuple[int, ...] = ()
    iterators: tuple[int, ...] = ()
    collect: bool = False
    tolerance: float = 0.0


REFERENCE_DRIVER = """
import os,sys,json,itertools
sys.path.insert(0,os.getcwd())
sys.path.append(os.path.abspath("runtime"))
import candidate
with open("inputs.json") as f:
    name,inputs,arrays,streams,collect=json.load(f)
out=[]
for args in inputs:
    for i in arrays:
        import numpy as np
        args[i]=np.array(args[i])
    for i in streams:
        args[i]=iter(args[i])
    result=getattr(candidate,name)(*args)
    if collect:result=list(itertools.islice(result,257))
    if hasattr(result,"tolist"):result=result.tolist()
    out.append(result)
print(json.dumps(out,allow_nan=False))
"""


def agrees(got, want, tolerance):
    import math

    if isinstance(want, list):
        return (
            isinstance(got, list)
            and len(got) == len(want)
            and all(agrees(a, b, tolerance) for a, b in zip(got, want, strict=True))
        )
    if type(want) in (float, int):
        if type(got) not in (float, int) or not math.isfinite(got):
            return False
        return (
            got == want
            if not tolerance
            else math.isclose(got, want, rel_tol=0, abs_tol=tolerance)
        )
    return (
        type(want) in (bool, str, type(None))
        and type(got) is type(want)
        and got == want
    )


async def differential(ws, text, ref):
    """No executable tests, paths or answers from the candidate or chat."""
    import math
    import sys
    from tempfile import TemporaryDirectory

    from src.coding.harness import Workspace
    from src.security.integrity import require_integrity

    require_integrity()
    if not isinstance(ref, Reference) or not re.fullmatch(
        r"[a-zA-Z]\w{0,55}", ref.function
    ):
        return None
    if (
        not 3 <= len(ref.samples) <= 24
        or not 0 <= ref.tolerance <= 1e-5
        or not math.isfinite(ref.tolerance)
    ):
        return None
    args, want = zip(*ref.samples, strict=True)
    if ref.collect and any(
        not isinstance(v, (tuple, list)) or len(v) > 256 for v in want
    ):
        return None
    if len({json.dumps(x, allow_nan=False, sort_keys=True) for x in args}) < 3:
        return None
    data = json.dumps(
        [ref.function, args, ref.arrays, ref.iterators, ref.collect], allow_nan=False
    )
    if len(data) > 10000 or len(text.encode()) > 16000:
        return None
    guard_text(data)
    expected = json.loads(json.dumps(want, allow_nan=False))
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        prepare = getattr(ws, "prepare_probe_dependencies", None)
        if prepare:
            prepare(root)
        (root / "candidate.py").write_text(text)
        (root / "inputs.json").write_text(data)
        (root / "driver.py").write_text(REFERENCE_DRIVER)
        child = Workspace(root, root / ".sea" / "reference", {})
        try:
            result = await child.command(
                [sys.executable, "-I", "-B", "driver.py"], timeout=4, clean_room=True
            )
        finally:
            child._scratch.cleanup()
        if not result["ok"] or len(result["output"]) > 12000:
            return None
        values = json.loads(result["output"])
        return agrees(values, expected, ref.tolerance)


@dataclass
class Verification:
    """One immutable panel per task and target. A receipt belongs to one live digest."""

    panel: tuple = ()
    receipt: tuple | None = None
    loaded: bool = False
    fixture: tuple | None = None
    obligations: set[str] = field(default_factory=set)

    def missing(self, report):
        # A previously demonstrated defect stays binding for all peer repairs.
        return self.obligations - (report.passed | report.failed if report else set())

    def current(self, search):
        if not self.fixture:
            return True
        path, digest = self.fixture
        ws = search.o.ws
        try:
            return (
                "read" in search.o.scheduler.nodes["main"].tools
                and path not in ws.changed
                and ws.path(path) == ws.root / path
                and ws.path(path).stat().st_size <= 16000
                and ws.file_digest(path) == digest
            )
        except (ValueError, OSError):
            return False

    async def load(self, search):
        if self.loaded or not search.contract:
            return
        path, task, _, _ = search.contract
        o = search.o
        extra = totality(task) if getattr(search, "adaptive_checks", False) else ()
        from .evidence_flow import exception_laws

        config = getattr(getattr(o, "harness", None), "config", {})
        negative = (exception_laws(task) if getattr(search, "recursive", False)
                    and config.get("swarm_contract_scope", True) is True else ())
        self.panel = (*generate(task, ""), *extra, *negative)[:6]
        self.loaded = True
        if "read" not in o.scheduler.nodes["main"].tools:
            return
        from src.coding.coordination import files

        paths = [
            p
            for p in files(task)
            if p != path
            and p.endswith(".py")
            and (Path(p).name == "public.py" or Path(p).name.startswith("test_"))
        ]
        if len(paths) != 1:
            return
        public = paths[0]
        if public in o.ws.changed:
            return
        try:
            target = o.ws.path(public)
            if (
                target != o.ws.root / public
                or not target.is_file()
                or target.stat().st_size > 16000
            ):
                return
            previous = o.ws.file_digest(public)
            row = await o.ws.execute(
                "read", {"path": public, "start": 1, "end": 200}, readonly=True
            )
            if not row.get("ok") or previous != o.ws.file_digest(public):
                return
            text = row["output"].partition("\n")[2]
            guard_text(text)
            self.fixture = (public, previous)
            self.panel = (*generate(task, text), *extra, *negative)[:6]
            search.record(
                "verification-plan",
                families=[l.kind for l in self.panel],
                cases=sum(len(l.inputs) for l in self.panel),
            )
        except SecurityViolation:
            raise
        except (OSError, ValueError, RecursionError):
            return

    async def verify(self, search, text, actor):
        await self.load(search)
        if not self.panel or not self.current(search):
            return None
        deadline = search.o.control.deadline_at
        if deadline is not None and deadline - time.time() < 6:
            return None
        try:
            report = await search.probe_candidate(text, self.panel)
            if not self.current(search):
                return None
        except SecurityViolation:
            raise
        except (OSError, ValueError, TimeoutError):
            report = None
        if report:
            self.obligations.update(report.failed)
        search.record(
            "verification",
            actor=actor,
            unresolved=len(self.missing(report)),
            available=report is not None,
            passed=len(report.passed) if report else 0,
            failed=sorted(report.failed) if report else [],
            inconclusive=len(report.inconclusive) if report else len(self.panel),
        )
        return report

    async def calibrate(self, search, text, panels, report):
        """Measure whether the supplemental tests distinguish actual implementation changes."""
        import hashlib

        self.receipt = None
        o = search.o
        router = search.router
        if (
            not router
            or not router.pending
            or router.pending[0] != hashlib.sha256(text.encode()).hexdigest()
        ):
            return
        path, _, _, _ = search.contract
        epoch = (o.control.version(), o.ws.revision)
        if not any(router.pending[1] in a.winners for a in router.attempts):
            return
        if self.missing(report) or (report and report.failed):
            return
        # Optional trusted, host-only differential oracle takes precedence.
        # Fail closed for credit even if a weaker property would pass.
        references = getattr(o.ws, "repair_references", None)
        if isinstance(references, dict) and path in references:
            verdict = None
            try:
                if (
                    not o.control.pause
                    and not o.control.expired()
                    and not o.control.is_cancelled("main")
                    and (
                        o.control.deadline_at is None
                        or o.control.deadline_at - time.time() >= 6
                    )
                ):
                    async with asyncio.timeout(5):
                        verdict = await differential(o.ws, text, references[path])
            except SecurityViolation:
                raise
            except (
                OSError,
                ValueError,
                TypeError,
                OverflowError,
                RecursionError,
                TimeoutError,
            ):
                pass
            search.record(
                "verification-reference",
                available=verdict is not None,
                matched=verdict is True,
            )
            if (
                verdict is True
                and self.current(search)
                and epoch == (o.control.version(), o.ws.revision)
                and not o.control.pause
                and not o.control.expired()
                and not o.control.is_cancelled("main")
            ):
                self.receipt = (path, router.pending[0], epoch)
            return
        if self.panel and (
            not report or report.inconclusive
            or report.passed != {law.label for law in self.panel}
        ):
            return
        # Public examples by themselves are never evidence of generalization.
        laws = {
            law.label: law for panel in panels for law in panel if law.kind != "example"
        }
        supplemental = tuple(laws.values())
        if not supplemental:
            return
        functions = {name for law in supplemental for name in law.names}
        variants = list(mutations(text, functions))
        # Score the whole panel and the extra signal separately. A broken
        # baseline is inconclusive only for the transformed test, not the control.
        attempted = killed = additional = unavailable = 0
        covered = set()
        tested = set()
        try:
            async with asyncio.timeout(5):
                for name, mutant in variants:
                    if (
                        o.control.deadline_at is not None
                        and o.control.deadline_at - time.time() < 7
                        or o.control.is_cancelled("main")
                        or o.control.pause
                        or o.control.expired()
                    ):
                        break
                    attempted += 1
                    # Allocate the six slots per target, not across unrelated
                    # functions. Prioritize witnessed failures and fresh families.
                    relevant = [law for law in supplemental if name in law.names]
                    relevant.sort(
                        key=lambda law: (
                            law.label not in self.obligations,
                            law.kind in tested,
                        )
                    )
                    examples = tuple(
                        data
                        for law in relevant
                        if law.kind.startswith("fixture_")
                        for data in law.inputs
                    )
                    control = None
                    slots = 5 if examples else 6
                    relevant = tuple(relevant[:slots])
                    tested.update(law.kind for law in relevant)
                    if examples:
                        # Keep a slot for the public control. Never infer that
                        # a mutation survived it just because we did not run it.
                        control = Law("fixture_baseline", (name,), examples)
                        relevant = (*relevant, control)
                    outcome = await search.probe_candidate(mutant, relevant)
                    if not outcome:
                        unavailable += 1
                        continue
                    if outcome.failed:
                        killed += 1
                    observed = outcome.failed | outcome.passed
                    # Loaded live probes must account for the exact labels.
                    # Unbound evaluators may only expose anonymous verdicts.
                    bound = self.loaded or bool(self.panel)
                    if (
                        outcome.inconclusive
                        or outcome.failed & outcome.passed
                        or len(observed) != len(relevant)
                        or (bound and observed != {law.label for law in relevant})
                    ):
                        unavailable += 1
                    elif outcome.failed and (
                        control is None or control.label in outcome.passed
                    ):
                        additional += 1
                        covered.add(name)
        except SecurityViolation:
            raise
        except (OSError, ValueError, TimeoutError):
            unavailable += 1
        search.record(
            "verification-sensitivity",
            attempted=attempted,
            detected=killed,
            additional=additional,
            unavailable=unavailable,
            recovered=len(self.obligations & report.passed) if report else 0,
            checks=len(supplemental),
            target_functions=len(functions),
            covered_functions=len(covered),
        )
        if (
            attempted
            and additional == attempted == len(variants)
            # A peer's bug justifies a repair, but cannot calibrate the
            # checker on the selected code. Require incremental sensitivity.
            and covered == functions
            and self.current(search)
            and epoch == (o.control.version(), o.ws.revision)
            and not o.control.pause
            and not o.control.is_cancelled("main")
            and not o.control.expired()
        ):
            self.receipt = (path, router.pending[0], epoch)


def eligible(search, path, digest):
    """External Lean receipts remain independent. Other routes need a current challenge receipt."""
    if getattr(getattr(search, "project", None), "disputed", False):
        return False
    if getattr(search, "disputed", lambda *_: False)(path, digest):
        return False
    v = getattr(search, "verification", None)
    if v is None:
        return True
    o = search.o
    if path.endswith(".lean") and any(
        k.startswith("lean:" + path + "#") for k in search.checks
    ):
        return True
    return v.current(search) and v.receipt == (
        path,
        digest,
        (o.control.version(), o.ws.revision),
    )
