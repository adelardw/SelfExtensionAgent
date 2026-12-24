"""On-demand, immutable, revision-scoped symbol lookup. No package is imported."""

import ast
import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import distribution
from types import MappingProxyType

from .controller import BreakEven

PACKAGES = (
    "click",
    "httpx",
    "starlette",
    "jinja2",
    "rich",
    "pydantic",
    "requests",
    "networkx",
)
HORIZONS = (1, 2, 4, 8, 16, 32)


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Snapshot:
    project: str
    files: tuple[tuple[str, bytes], ...]

    def __post_init__(self):
        if (
            type(self.project) is not str
            or type(self.files) is not tuple
            or any(
                type(row) is not tuple
                or len(row) != 2
                or type(row[0]) is not str
                or type(row[1]) is not bytes
                for row in self.files
            )
        ):
            raise ValueError("An immutable source snapshot is required")
        paths = [path for path, _ in self.files]
        if paths != sorted(set(paths)):
            raise ValueError("Expected distinct sorted paths")

    @property
    def revision(self):
        return digest(
            (
                self.project,
                [(path, sha256(source).hexdigest()) for path, source in self.files],
            )
        )


def snapshot(project):
    if project not in PACKAGES:
        raise ValueError("Unrecognised study fixture")
    dist = distribution(project)
    sources = []
    root = dist.locate_file(project).resolve()
    for path in sorted(dist.files or (), key=str):
        if (
            path.parts[0] != project
            or path.suffix != ".py"
            or {"tests", "__pycache__"}.intersection(path.parts)
        ):
            continue
        file = dist.locate_file(path).resolve()
        file.relative_to(root)
        sources.append((str(path), file.read_bytes()))
    if not sources:
        raise ValueError("Missing sources")
    return dist.version, Snapshot(project, tuple(sources))


def build(snap):
    catalog = {}
    for path, source in snap.files:
        for node in ast.parse(source, filename=path).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                catalog.setdefault(node.name, []).append((path, node.lineno))
    return {k: tuple(v) for k, v in catalog.items()}


def reference(snap):
    # Independent extraction path on the same Python parser.
    rows = []
    for path, source in snap.files:
        module = compile(
            source, path, "exec", flags=ast.PyCF_ONLY_AST, dont_inherit=True
        )
        for obj in ast.iter_child_nodes(module):
            if type(obj).__name__ in ("FunctionDef", "ClassDef", "AsyncFunctionDef"):
                rows.append((obj.name, path, obj.lineno))
    result = {}
    for name, path, line in sorted(rows):
        result[name] = (*result.get(name, ()), (path, line))
    return result


def direct(snap, key):
    return tuple(
        (path, node.lineno)
        for path, source in snap.files
        for node in ast.parse(source, filename=path).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node.name == key
    )


class Symbols:
    def __init__(self, mode="online"):
        if mode not in ("scan", "online", "build", "unchecked"):
            raise ValueError("Unknown lookup policy")
        self.mode = mode
        self.spent = 0
        self._snapshot = None
        self._revision = None

    def _bind(self, snapshot):
        if self._snapshot is snapshot:
            return
        revision = snapshot.revision
        if self._revision != revision:
            self.data = None
            self.cache = {}
            self.blocked = False
            self.policy = BreakEven(2 * len(snapshot.files))
            self._revision = revision
        self._snapshot = snapshot

    def lookup(self, snap, key):
        if not snap.files:
            raise ValueError("Empty snapshot")
        self._bind(snap)
        f = len(snap.files)
        if key in self.cache:
            self.spent += 1
            return self.cache[key]
        if (
            self.data is None
            and not self.blocked
            and self.mode != "scan"
            and (self.mode != "online" or self.policy.should_build(f - 1))
        ):
            candidate = build(snap)
            self.spent += f
            if self.mode != "unchecked":
                self.spent += f
                if candidate != reference(snap):
                    self.blocked = True
            if not self.blocked:
                self.data = MappingProxyType(dict(candidate))
        if self.data is not None:
            self.spent += 1
            return self.data.get(key, ())
        self.spent += f
        self.cache[key] = direct(snap, key)
        return self.cache[key]


def study(snap):
    labels = reference(snap)
    names = sorted(
        labels, key=lambda k: sha256(f"fh-index-1/{snap.project}/{k}".encode()).digest()
    )[:32]
    if not names:
        raise ValueError("No queries")
    actors = {k: Symbols(k) for k in ("online", "build", "scan", "unchecked")}
    horizons = {}
    queries = []
    f = len(snap.files)
    for i, name in enumerate(names, 1):
        for actor in actors.values():
            if actor.lookup(snap, name) != labels[name]:
                raise ValueError("Incorrect symbol locations")
        cost = {k: v.spent for k, v in actors.items()}
        cost["best"] = min(cost["scan"], cost["build"])
        if (
            cost["scan"] != i * f
            or cost["build"] != 2 * f + i
            or cost["unchecked"] != f + i
            or cost["online"] > 2 * cost["best"]
            or cost["online"]
            != (
                i * f
                if i * (f - 1) < 2 * f
                else ((2 * f - 1) // (f - 1)) * (f - 1) + 2 * f + i
            )
        ):
            raise ValueError("Cost replay failed")
        queries.append((name, labels[name]))
        if i in HORIZONS or i == len(names):
            horizons[str(i)] = cost
    return {
        "files": f,
        "revision": snap.revision,
        "queries": len(names),
        "answers_sha256": digest(queries),
        "definitions": sum(len(v) for v in labels.values()),
        "symbols": len(labels),
        "prefix": horizons,
    }


def experiment():
    result = {}
    for package in PACKAGES:
        version, snap = snapshot(package)
        result[package] = {"version": version, **study(snap)}
    return result
