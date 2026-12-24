"""Compile supplementary probes from explicit laws and published examples."""

import ast
import hashlib
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from src.runtime import hitl
from src.security.integrity import require_integrity

from .representation_check import derive_checks, representation_checks


def fixture_probe(ws, spec, task):
    """Literal test input, explicit function and unambiguous single-pass parameter."""
    import re

    from src.coding.swarm_graph import _path

    if len(task) > 6000 or len(spec["outputs"]) != 1:
        return ()
    path = spec["outputs"][0]
    if not re.fullmatch(r"[a-zA-Z]\w*\.py", path):
        return ()
    fixtures = [
        f
        for f in spec["inputs"]
        if Path(f).name.startswith("test_") and f.endswith(".py")
    ]
    if len(fixtures) != 1 or re.search(
        r"\b(?:not|except|never|reject|invalid|disallow|unsupported)\b[^.\n]{0,80}\b(?:iterable|iterator|single-pass|one-pass)\b",
        task,
        re.IGNORECASE,
    ):
        return ()
    try:
        test = ws.path(_path(ws, fixtures[0]))
        if test.stat().st_size > 1600:
            return ()
        source = test.read_text()
        imp, _ = ast.parse(source).body
        if not isinstance(imp, ast.ImportFrom) or len(imp.names) != 1:
            return ()
        fn = imp.names[0].name
        signatures = list(
            re.finditer(r"\b" + re.escape(fn) + r"\(([^()\n]{1,120})\)", task)
        )
        if len(signatures) != 1:
            return ()
        signature = signatures[0]
        params = [s.strip() for s in signature[1].split(",")]
        if not all(p.isidentifier() for p in params):
            return ()
        stream = r"(?:a |an )?(?:one|single)[- ]pass (?:iterable|iterator|stream)\b"
        positions = [
            i
            for i, p in enumerate(params)
            if re.search(
                r"(?:^|[.!?\n])\s*" + re.escape(p) + r"\s+is\s+" + stream, task, re.IGNORECASE
            )
        ]
        if len(params) == 1 and re.match(
            r"\s+for " + stream, task[signature.end() :], re.IGNORECASE
        ):
            positions = [0]
        if len(positions) != 1:
            return ()
        return representation_checks(
            path[:-3], fn, [source], positions=positions, limit=1
        )
    except (OSError, ValueError, SyntaxError, RecursionError, OverflowError):
        return ()


def plan(search, task):
    cfg = search.o.harness.config
    if (
        not search.hierarchy
        or not search.verification
        or cfg.get("swarm_representation_checks", True) is not True
    ):
        return {}
    catalog = getattr(search.o.ws, "public_case_examples", None)
    if catalog is None:
        catalog = cfg.get("public_case_examples")
    from .independent import laws

    search.law_types = {}
    search.law_errors = {}
    if type(catalog) is not dict:
        catalog = {}
    out = {}
    for name, spec in search.hierarchy.graph.plan.items():
        rows = catalog.get(name, {})
        if len(spec["outputs"]) != 1 or type(rows) is not dict:
            continue
        path = spec["outputs"][0]
        codes = derive_checks(path, task, list(rows.values())[:16], limit=2)
        if cfg.get("swarm_chain", True) is True:
            independent = laws(path, task, list(rows.values())[:16])
            search.law_types.update(independent)
            codes = tuple(independent) + codes
        if (
            cfg.get("swarm_unified")
            and "read" in search.o.scheduler.nodes["main"].tools
            and "probe" in getattr(search.o.ws, "verifier_tools", ())
        ):
            extra = fixture_probe(search.o.ws, spec, task)
            for code in extra:
                search.law_types[code] = (
                    "one-pass input must preserve the registered literal result"
                )
            codes = tuple(dict.fromkeys((*codes, *extra)))
        if codes:
            out[name] = (path, codes)
    return out


def imports(search, name, tree, *, declared=False):
    """Only copy explicitly needed Python outputs with currently valid receipts."""
    from .representation_check import _identifier

    allowed = {"math", "itertools", "collections", "functools", "fractions"}
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            if n.level or not n.module:
                return None
            names.add(n.module)
        elif isinstance(n, ast.Import):
            names.update(alias.name for alias in n.names)
    if not names - allowed:
        return {}
    if not declared and not getattr(search, "law_types", {}):
        return None
    graph = search.hierarchy.graph
    if graph.damaged:
        return None
    live = graph.valid()
    active = graph._active(live)
    spec = graph.plan[name]
    pending = list(spec["needs"])
    # A new module has no imports during planning. Resolve its direct imports only
    # to graph outputs already attested by a current receipt, never arbitrary files.
    if getattr(getattr(getattr(search, "o", None), "harness", None), "config", {}).get(
        "swarm_unified"
    ):
        pending.extend(
            k
            for k, step in graph.plan.items()
            if k != name and any(n + ".py" in step["outputs"] for n in names - allowed)
        )
    seen, modules = set(), {}
    while pending:
        k = pending.pop()
        if k in seen:
            continue
        seen.add(k)
        if k not in active:
            return None
        pending.extend(graph.plan[k]["needs"])
        for path in graph.plan[k]["outputs"]:
            if (
                not path.endswith(".py")
                or not _identifier(path[:-3])
                or path[:-3] in allowed
                or len(modules) >= 8
            ):
                return None
            file = graph.ws.path(path)
            if file != graph.ws.root / path or file.stat().st_size > 16000:
                return None
            data = file.read_bytes()
            if len(data) > 16000 or hashlib.sha256(data).hexdigest() != active[k][
                "files"
            ].get(path):
                return None
            modules[path] = data
    if any(n + ".py" not in modules for n in names - allowed):
        return None
    return modules


async def run_one(path, source, check, modules=None):
    from src.coding.harness import Workspace

    # No workspace mount, credentials, or model-supplied test runner.
    require_integrity()
    if (
        not path.endswith(".py")
        or not path[:-3].isidentifier()
        or len(source.encode()) > 16000
    ):
        return None
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        for key, data in (modules or {}).items():
            if not key.endswith(".py") or not key[:-3].isidentifier() or key == path:
                return None
            (root / key).write_bytes(data)
        (root / path).write_text(source)
        program = "import sys\nsys.path.insert(0,'.')\ntry:\n"
        program += "".join("    " + s + "\n" for s in check.splitlines())
        program += "except (ImportError, SystemExit):\n    print('UNAVAILABLE')\nexcept Exception:\n    print('CONTRADICTION')\nelse:\n    print('CONSISTENT')\n"
        (root / "__probe__.py").write_text(program)
        ws = Workspace(root, root / ".sea" / "probe", {})
        try:
            r = await ws.command(
                [sys.executable, "-I", "-B", "__probe__.py"], timeout=3, clean_room=True
            )
        finally:
            ws._scratch.cleanup()
    if not r.get("ok") or any(r.get(k) for k in ("timed_out", "denied", "truncated")):
        return None
    return {"CONSISTENT": True, "CONTRADICTION": False}.get(r["output"].strip())


async def challenge(search, name, path, source, actor):
    """Probe only self-contained modules or attested dependency snapshots. No new permissions."""
    pair = search.representations.get(name)
    control = search.o.control
    if not pair or path != pair[0] or control.version() or control.pending:
        return None
    try:
        tree = ast.parse(source)
    except (ValueError, SyntaxError, RecursionError):
        return None
    try:
        modules = imports(search, name, tree)
    except (OSError, ValueError, KeyError):
        return None
    if modules is None:
        return None
    for i, check in enumerate(pair[1]):
        law = getattr(search, "law_types", {}).get(check)
        if not hitl.full_auto() or hitl.is_plan():
            return None
        if search.rep_left <= 0 or (
            control.deadline_at and control.deadline_at - time.time() < 10
        ):
            return None
        search.rep_left -= 1
        result = await control.call(
            lambda check=check: run_one(path, source, check, modules)
        )
        if modules:
            try:
                if imports(search, name, tree) != modules:
                    return None
            except (OSError, ValueError, KeyError):
                return None
        if control.version() or control.pending:
            return None
        search.record(
            "representation-probe",
            check=name,
            actor=actor,
            index=i,
            consistent=result,
            law=law,
        )
        if result is False:
            if hasattr(search, "law_errors"):
                search.law_errors[name] = law
            return False
        if result is None:
            return None
    return True


def failure(search, name):
    law = getattr(search, "law_errors", {}).get(name)
    return (
        f"Independent check failed: {law}. Revisit the declared contract."
        if law
        else DIAGNOSTIC
    )


DIAGNOSTIC = (
    "Equivalent iterable inputs disagree. Compare the public example using a list and a "
    "single-pass iterator, including empty inputs when allowed. Check repeated traversal, "
    "truth tests, indexing and exhaustion."
)
