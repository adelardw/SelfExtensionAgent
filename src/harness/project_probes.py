"""Finite project-level experiments on explicitly quantified public relations."""

import ast
import json
import random
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.runtime import hitl
from src.security.integrity import require_integrity
from src.security.sensitive import SecurityViolation, guard_text

from .information import select

BUILTINS = {"sum", "abs", "len", "min", "max", "sorted"}
NAME = r"[A-Za-z][A-Za-z0-9_]*"
FILE = re.compile(rf"(?:{NAME}/)*{NAME}\.py")
RELATION = re.compile(
    r"(.+?)\s*(==|~=|<=)\s*(.+?) for all "
    r"((?:nonempty )?(?:integer lists|real vectors|strings)|integers|real numbers|domain [a-z][a-z0-9_]{0,40})\.?"
)


def expression(node, functions, variables):
    if isinstance(node, ast.Name) and node.id in ("x", "y"):
        variables.add(node.id)
        return ("var", node.id)
    if (
        isinstance(node, ast.Constant)
        and type(node.value) in (float, int)
        and abs(node.value) <= 1000
    ):
        return ("const", node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
        op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)]
        return (
            op,
            expression(node.left, functions, variables),
            expression(node.right, functions, variables),
        )
    if isinstance(node, ast.Call) and not node.keywords and 1 <= len(node.args) <= 4:
        fn = node.func
        if isinstance(fn, ast.Name):
            name = fn.id
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            name = fn.value.id + "." + fn.attr
        else:
            raise ValueError
        if not re.fullmatch(rf"(?:{NAME}\.)?{NAME}", name) or name in ("const", "var"):
            raise ValueError
        if name not in BUILTINS:
            functions.add(name)
        return (name, *(expression(term, functions, variables) for term in node.args))
    raise ValueError


def samples(domain):
    rng = random.Random(731)
    if domain == "integers":
        return [0, 1, -1, 2, -2, 7, 10, -16, 31, 64, 127, -128] + [
            rng.randrange(-64, 65) for _ in range(12)
        ]
    if domain == "real numbers":
        return (
            [0.0, 1.0, -1.0, 0.125, -0.5, 2.0, 10.0, -3.25]
            + [rng.uniform(-8, 8) for _ in range(12)]
            + [sign * 2.0**power for power in (-30, 20, 40) for sign in (-1, 1)]
        )
    if domain.endswith("strings"):
        values = [
            "",
            "a",
            "b",
            "ab",
            "aa",
            "a b",
            "a/b",
            "a\nb",
            "λ",
            "😀",
            "e\u0301",
            "123",
            '"\\',
        ] + ["".join(rng.choices("abc :+-0", k=i)) for i in range(2, 14)]
    else:
        values = [
            [],
            [0],
            [1],
            [-1],
            [1, 1],
            [1, 0],
            [0, 1],
            [3, 2, 1],
            [-1, 0, 1],
            [2, 1, 2, 0],
        ]
        values.extend([rng.randint(-5, 5) for _ in range(i % 8 + 1)] for i in range(16))
        if domain.endswith("vectors"):
            values = [
                [float(v) if i < 10 else v / 3 for v in x]
                for i, x in enumerate(values[:20])
            ]
            # Keep the same panel size. Exercise cancellation, small residuals,
            # translations and dynamic range independently of the function name.
            for power in (-30, 20, 40):
                scale = 2.0**power
                values.extend(([scale, -scale, 0.0], [scale, scale, scale]))
    return values[1:] if domain.startswith("nonempty") else values


def domain_samples(domain, domains):
    """Custom domains come from the operator, never from candidate code."""
    if not domain.startswith("domain "):
        return samples(domain)
    data = domains.get(domain[7:]) if isinstance(domains, dict) else None
    if not isinstance(data, list) or not 1 <= len(data) <= 26:
        return []
    try:
        encoded = json.dumps(data, allow_nan=False)
        if len(encoded) > 4096 or any(len(json.dumps(x)) > 80 for x in data):
            return []
        guard_text(encoded)
        return json.loads(encoded)
    except SecurityViolation:
        raise
    except (TypeError, ValueError, RecursionError):
        return []


def compile_project(task, targets, checks, *, domains=None, independent=True):
    if not checks or not 1 <= len(targets) <= 8 or len(task.encode()) > 6000:
        return None
    if not all(FILE.fullmatch(p) for p in targets):
        return None
    functions, laws, labels, cases = set(), [], [], []
    for raw in task.splitlines():
        line = raw.strip()
        if len(line) > 200 or "#" in line:
            continue
        match = RELATION.fullmatch(line)
        if not match:
            continue
        left, relation, right, domain = match.groups()
        variables, calls = set(), set()
        try:
            trees = [
                ast.parse(part.strip(), mode="eval").body for part in (left, right)
            ]
            if sum(1 for tree in trees for _ in ast.walk(tree)) > 48:
                continue
            a, b = (expression(t, calls, variables) for t in trees)
        except (ValueError, SyntaxError, RecursionError):
            continue
        if (
            not calls
            or not variables
            or a == b
            or any(
                name in {"eval", "exec", "open", "compile", "input", "getattr"}
                for name in calls
            )
        ):
            continue
        values = domain_samples(domain, domains)
        if not values:
            continue
        for j, x in enumerate(values):
            env = {
                "x": x,
                "y": values[(j + (7 if len(values) > 7 else 1)) % len(values)],
            }
            cases.append((len(laws), {k: env[k] for k in sorted(variables)}))
        functions.update(calls)
        labels.append(line)
        laws.append((a, relation, b))
        if len(laws) == 4:
            break
    refs = None
    if independent:
        from .references import References

        refs = References(task, laws, labels)
        if not (refs.panel or refs.pending or refs.skipped):
            refs = None
    if laws or refs:
        return Project(
            tuple(sorted(targets)),
            frozenset(checks),
            functions,
            laws,
            labels,
            cases,
            refs,
        )


def resolve(sources, functions):
    owners = {}
    for path, text in sources.items():
        module = path[:-3].replace("/", ".")
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef):
                owners.setdefault(node.name, set()).add(module)
    result = {}
    for name in sorted(functions):
        prefix, _, fn = name.rpartition(".")
        options = owners.get(fn, set())
        if prefix:
            options = options & {prefix}
        if len(options) != 1:
            return None
        result[name] = next(iter(options))
    return result


async def run_isolated(sources, payload, prepare, *, reference_mode=False):
    from src.coding.harness import Workspace

    require_integrity()
    if not 1 <= len(sources) <= 8 or any(
        not FILE.fullmatch(p) or len(text.encode()) > 16000
        for p, text in sources.items()
    ):
        raise ValueError("Invalid probe source")
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        for name, text in sources.items():
            dest = root / "code" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text, encoding="utf-8")
        driver = "reference_driver.py" if reference_mode else "project_probe_driver.py"
        (root / "driver.py").write_bytes(Path(__file__).with_name(driver).read_bytes())
        filename = "requests.json" if reference_mode else "plan.json"
        (root / filename).write_text(json.dumps(payload, allow_nan=False))
        if prepare is not None:
            prepare(root)
        ws = Workspace(root, root / ".sea" / "check", {})
        try:
            result = await ws.command(
                [sys.executable, "-I", "-B", "driver.py"], timeout=5, clean_room=True
            )
        finally:
            ws._scratch.cleanup()
    return result["output"] if result.get("ok") else None


async def run_panel(sources, laws, cases, modules, prepare):
    if len(cases) > 104 or not cases or len(laws) > 4 or not laws:
        raise ValueError("Invalid probe panel")
    output = await run_isolated(sources, (laws, cases, modules), prepare)
    if not output or not re.fullmatch(r"\[[0-3](?:, [0-3]){0,103}\]\s*", output):
        return None
    statuses = json.loads(output)
    return statuses if len(statuses) == len(cases) else None


class Project:
    def __init__(self, targets, checks, functions, laws, labels, cases, refs=None):
        self.references = refs
        self.targets, self.checks, self.functions = targets, checks, functions
        self.laws, self.labels, self.cases = laws, labels, cases
        self.multi = len(targets) > 1
        self.history = []
        self.disputed = False

    def missing(self, ws):
        try:
            return [p for p in self.targets if not ws.path(p).is_file()]
        except SecurityViolation:
            raise
        except (ValueError, OSError):
            return []

    def ready(self, ws, path):
        return self.multi and path in self.targets and self.missing(ws) == [path]

    def capture(self, search, override=None):
        o = search.o
        node = o.scheduler.nodes["main"]
        if (
            o.control.version()
            or o.control.pause
            or o.control.expired()
            or o.control.is_cancelled("main")
            or not hitl.full_auto()
            or hitl.is_plan()
            or o.control.execution != "auto"
            or o.ws.browser_runtime
            or not {"read", "check"} <= set(node.tools)
        ):
            return None
        sources = {}
        for p in self.targets:
            target = o.ws.path(p)
            if target != o.ws.root / p:
                return None
            if override and p == override[0]:
                text = override[1]
            elif target.is_file() and target.stat().st_size <= 16000:
                text = target.read_text(encoding="utf-8")
            else:
                return None
            if len(text.encode()) > 16000:
                return None
            guard_text(text)
            sources[p] = text
        return node.generation, o.ws.revision, sources

    def receipt(self, search):
        try:
            return self.capture(search)
        except SecurityViolation:
            raise
        except (OSError, ValueError):
            return None

    def diagnose(self, statuses, modules):
        row = tuple(None if code == 3 else int(code) for code in statuses)
        failed = [i for i, v in enumerate(row) if v in (1, 2)]
        if not failed:
            return "", None
        if row not in self.history:
            self.history = (self.history + [row])[-4:]
        # Keep distinct obligations represented even with only one observed draft.
        ideal = (0,) * len(row)
        rows = [ideal, *self.history]
        for j in range(len(self.laws)):
            isolated = tuple(v if i == j else 0 for (i, _), v in zip(self.cases, row))
            if isolated not in rows:
                rows.append(isolated)
        plan = select(self.cases, rows, failed, budget=384)
        witnesses = []
        for k in plan.indices if plan else failed[:1]:
            i, env = self.cases[k]
            reason = "raised" if row[k] == 2 else "mismatch"
            witnesses.append(
                f"{self.labels[i]} {reason} at {json.dumps(env, ensure_ascii=True)}"
            )
        return (
            "Project relation failed. "
            + " ".join(witnesses)
            + " Modules: "
            + ", ".join(f"{name} in {path}" for name, path in modules.items())
        )[:950], plan

    async def verify(self, search, actor, *, override=None, receipt=None):
        live = override is None
        statuses = plan = modules = None
        message = ""
        try:
            before = self.capture(search, override)
            if live and before != receipt:
                message = "Project changed during the registered check. Check again."
            elif before is not None:
                modules = resolve(before[2], self.functions)
                prepare = getattr(search.o.ws, "prepare_probe_dependencies", None)
                if not self.laws:
                    statuses = []
                elif modules:
                    statuses = await run_panel(
                        before[2], self.laws, self.cases, modules, prepare
                    )
                if (
                    self.references
                    and statuses is not None
                    and not any(statuses)
                    and before == self.capture(search, override)
                ):
                    message = await self.references.check(
                        search, before[2], actor, prepare
                    )
                if before != self.capture(search, override):
                    statuses = None
                    message = "Project changed during verification. Check again."
                elif statuses is not None and not message:
                    message, plan = self.diagnose(statuses, modules)
        except SecurityViolation:
            raise
        except (OSError, ValueError, SyntaxError, RecursionError):
            statuses = None
        unknown = statuses is None or 3 in statuses
        if live:
            self.disputed = (
                bool(message)
                or unknown
                or bool(self.references and self.references.disputed)
            )
        elif modules and message and not unknown and any(statuses):
            # Do not spend a child on a module absent from all failed expressions.
            failed = {i for (i, _), code in zip(self.cases, statuses) if code in (1, 2)}
            affected = {
                modules[k]
                for k in modules
                if any(
                    re.search(r"(?<![\w.])" + re.escape(k) + r"\s*\(", self.labels[i])
                    for i in failed
                )
            }
            if override[0][:-3].replace("/", ".") not in affected:
                message = "Check an earlier module. " + message
        search.record(
            "project-probe",
            actor=actor,
            modules=len(self.targets),
            properties=len(self.laws),
            cases=len(self.cases),
            failed=sum(s in (1, 2) for s in statuses or []),
            unknown=unknown,
            selected=len(plan.indices) if plan else 0,
            separated_pairs=plan.separated if plan else 0,
            context_bytes=plan.cost if plan else 0,
        )
        if unknown and not message:
            message = "Project relation unavailable or unstable. Check module names, dependencies and determinism."
        return message
