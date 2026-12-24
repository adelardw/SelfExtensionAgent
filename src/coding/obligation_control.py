"""Versioned routing for a suite with many consumers. Import edges are hints only."""

from __future__ import annotations

import ast
import hashlib
import re
from collections import Counter
from pathlib import Path

from src.security.sensitive import guard_text

from .coordination import files
from .swarm_graph import _imports, _path


def _pytest(argv):
    if not argv or not all(isinstance(s, str) for s in argv):
        return None
    runner, *tail = argv
    if Path(runner).name in {"python", "python3", "@sea-python"} and tail[:2] == [
        "-m",
        "pytest",
    ]:
        tail = tail[2:]
    elif Path(runner).name != "pytest":
        return None
    # Deliberately abstain on custom collection/selection. Never synthesize argv.
    args = [s for s in tail if s not in {"-q", "--tb=short", "-x", "-v"}]
    if any(s.startswith("-") or not s.endswith(".py") for s in args):
        return None
    return tuple(args)


def _test(path):
    name = Path(path).name
    return name.startswith("test_") or name.endswith("_test.py")


def _parse(ws, path, budget):
    p = ws.path(_path(ws, path))
    if not p.is_file() or p.stat().st_size > min(64000, budget[0]):
        raise ValueError("outside indexing budget")
    with p.open("rb") as f:
        blob = f.read(64001)
    budget[0] -= len(blob)
    if len(blob) > 64000 or budget[0] < 0:
        raise ValueError("source changed")
    return ast.parse(blob), hashlib.sha256(blob).hexdigest()


def _imports_at(ws, path, budget):
    tree, stamp = _parse(ws, path, budget)
    refs = set()
    for ref in _imports(path, tree):
        if not ref.endswith("/__init__.py"):
            refs.add(ref)
        if len(refs) > 128:
            raise ValueError("too many imports")
    return refs | {"src/" + r for r in refs}, stamp, tree


def _symbols(tree):
    """Public names actually imported or selected through an alias, never all exports."""
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.split(".")[0]
                aliases[item.asname or root] = item.name if item.asname else root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for item in node.names:
                if item.name != "*":
                    aliases[item.asname or item.name] = node.module + "." + item.name
    names = set(aliases.values())
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            parts = []
            while isinstance(node, ast.Attribute) and len(parts) < 4:
                parts.append(node.attr)
                node = node.value
            if isinstance(node, ast.Name) and node.id in aliases:
                names.add(".".join([aliases[node.id], *reversed(parts)]))
        if len(names) > 128:
            break
    return sorted(names)[:128]


class _Exports:
    """Resolve explicit re-exports statically. Wildcards require a literal export list."""

    def __init__(self, ws, paths):
        self.ws, self.paths = ws, paths
        self.cache = {}
        self.star_index = {}
        self.budget = [1_000_000]
        self.partial = False

    def table(self, path):
        if path in self.cache:
            return self.cache[path]
        if len(self.cache) >= 192:
            self.partial = True
            return {}, set(), []
        explicit, public, stars = {}, set(), []
        self.cache[path] = (explicit, public, stars)
        try:
            tree, _ = _parse(self.ws, path, self.budget)
        except (ValueError, OSError, SyntaxError, RecursionError, LookupError):
            self.partial = True
            return self.cache[path]
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                if node.level >= len(Path(path).parts):
                    continue
                base = Path(path).parts[: -node.level] if node.level else ()
                mod = "/".join((*base, (node.module or "").replace(".", "/"))).strip(
                    "/"
                )
                for item in node.names:
                    if item.name == "*":
                        stars.append(mod)
                    else:
                        explicit[item.asname or item.name] = mod
            elif (
                isinstance(node, ast.Assign)
                and isinstance(node.value, (ast.List, ast.Tuple))
                and any(
                    isinstance(x, ast.Name) and x.id == "__all__" for x in node.targets
                )
            ):
                public.update(
                    x.value
                    for x in node.value.elts
                    if isinstance(x, ast.Constant) and isinstance(x.value, str)
                )
        return self.cache[path]

    def star_sources(self, init, stars):
        if init not in self.star_index:
            providers = list(stars[:96])
            for star in stars[:32]:
                sub = star + "/__init__.py"
                if sub in self.paths:
                    providers.extend(self.table(sub)[2][:96])
            by_name = {}
            for source in providers[:256]:
                by_name.setdefault(source.rsplit("/", 1)[-1], []).append(source + ".py")
            self.star_index[init] = by_name
        return self.star_index[init]

    def candidates(self, tree):
        found = set()
        for symbol in _symbols(tree):
            parts = symbol.split(".")
            for prefix in ("", "src/"):
                for i in range(1, min(len(parts), 6)):
                    mod = prefix + "/".join(parts[:i])
                    attr = parts[i]
                    init = mod + "/__init__.py"
                    if init not in self.paths:
                        continue
                    child = mod + "/" + attr + ".py"
                    if i + 1 < len(parts) and child in self.paths:
                        found.add(child)
                    named, _, stars = self.table(init)
                    if attr in named:
                        found.add(named[attr] + ".py")
                    # Traverse at most one intermediary package, and never
                    # infer a relation from a matching filename alone.
                    for file in self.star_sources(init, stars).get(attr, ()):
                        if file in self.paths and attr in self.table(file)[1]:
                            found.add(file)
        return found & self.paths


class ObligationControl:
    """Many-to-many routing over registered checks. No independent proof or command rights."""

    def __init__(self, runtime, task):
        self.runtime = runtime
        self.ws = runtime.ws
        self.epoch = None
        self.suites = {}
        self.rows = {}
        self.aliases = {}
        self.resolve_exports = True
        self.filename_hints = True
        self.dependencies = {}
        self.digests = {}
        self.partial = False
        self.failures = {}
        self.failure_sites = {}
        self.since_failure = {}
        self.receipts = {}
        self.journal = []
        self.paths = files(task)
        self.attempted = set()
        self.candidates = {
            k: tests
            for k, argv in sorted(runtime.commands.items())
            if k in runtime.initial and (tests := _pytest(argv)) is not None
        }

    def note(self, state, **data):
        self.journal.append(dict(state=state, revision=self.ws.revision, **data))
        self.journal = self.journal[-64:]

    def revoke_goal(self):
        """A new instruction cannot inherit a green suite from the previous goal."""
        revoked = sorted(self.candidates.keys() & self.ws.passed)
        self.ws.passed.difference_update(revoked)
        self.receipts.clear()
        self.failures.clear()
        self.failure_sites.clear()
        self.since_failure.clear()
        self.paths.clear()
        self.note("revoked", reason="goal_changed", checks=revoked)

    def packed(self, recipient, receipt):
        """Only report items surviving the adapter's final context compaction."""
        tests = [
            t
            for t in receipt.get("impact_tests", ())
            if isinstance(t, str) and t in self.rows
        ]
        findings = {
            e["finding"]
            for e in self.journal
            if e["state"] == "offered"
            and e["recipient"] == recipient
            and e["epoch"] == list(self.epoch or ())
        }
        received = [i for i in receipt.get("peer_findings", ()) if i in findings]
        if tests or received:
            self.note(
                "packed", recipient=recipient, tests=tests[:3], findings=received[:2]
            )

    def checks_for(self, path):
        tests = {
            t
            for t in self.rows
            if t == path or path in self.inputs(t) or path in self.aliases.get(t, ())
        }
        return sorted(n for n, rows in self.suites.items() if tests & rows)

    def refresh(self, epoch):
        if self.epoch == epoch:
            return
        if self.epoch and self.epoch[1:] != epoch[1:]:
            if self.epoch[1] != epoch[1]:
                self.note("revoked", reason="source_changed")
            self.failures.clear()
            self.failure_sites.clear()
            self.since_failure.clear()
        if self.epoch and self.epoch[0] != epoch[0]:
            self.receipts.clear()
        self.epoch = epoch
        self.rows.clear()
        self.aliases.clear()
        self.dependencies.clear()
        self.digests.clear()
        self.suites.clear()
        self.partial = False
        if not self.candidates:
            return
        ws = self.ws
        try:
            python = {p for p in ws.files() if p.endswith(".py")}
            available = {p for p in python if not p.endswith("/__init__.py")}
        except (ValueError, OSError):
            self.partial = True
            return
        self.partial = not getattr(ws, "inventory_complete", False)
        # One bounded expansion through direct consumers. No co-import closure.
        tests = {p for p in available if _test(p)}
        for name, explicit in self.candidates.items():
            if tuple(ws.checks.get(name, ())) == self.runtime.commands[name]:
                self.suites[name] = tests if not explicit else set(explicit) & available
        targets = set().union(*self.suites.values())
        if not targets:
            return
        budget = [2_000_000]
        roots = self.paths | ws.changed
        priority = {Path(p).stem for p in roots}
        order = sorted(
            targets,
            key=lambda p: (
                Path(p).stem.removeprefix("test_").removesuffix("_test")
                not in priority,
                p,
            ),
        )
        self.partial |= len(order) > 384
        exports = _Exports(ws, python)
        for path in order[:384]:
            if budget[0] <= 0:
                self.partial = True
                break
            try:
                refs, stamp, tree = _imports_at(ws, path, budget)
                self.digests[path] = stamp
                self.rows[path] = refs & available - targets
                if self.resolve_exports:
                    indirect = (
                        exports.candidates(tree) & available - targets - self.rows[path]
                    )
                    if indirect:
                        self.aliases[path] = {
                            _path(ws, p) for p in sorted(indirect)[:32]
                        }
            except (ValueError, OSError, SyntaxError, RecursionError, LookupError):
                self.partial = True
        self.partial |= exports.partial
        modules = set().union(*self.rows.values())
        budget = [2_000_000]
        self.partial |= len(modules) > 384
        for path in sorted(modules, key=lambda p: (p not in roots, p))[:384]:
            try:
                refs, stamp, _ = _imports_at(ws, path, budget)
                self.dependencies[path] = refs & available - targets - {path}
                self.digests[path] = stamp
            except (ValueError, OSError, SyntaxError, RecursionError, LookupError):
                self.partial = True
        leaves = set().union(*self.dependencies.values()) - self.digests.keys()
        self.partial |= len(leaves) > 384
        budget = [2_000_000]
        for path in sorted(leaves, key=lambda p: (p not in roots, p))[:384]:
            try:
                _, stamp = _parse(ws, path, budget)
                self.digests[path] = stamp
            except (ValueError, OSError, SyntaxError, RecursionError, LookupError):
                self.partial = True
        for edges in (self.rows, self.dependencies):
            for refs in edges.values():
                refs.intersection_update(self.digests)
        for name, paths in self.suites.items():
            self.suites[name] = paths & self.rows.keys()
        self.note(
            "indexed",
            tests=len(self.rows),
            partial=self.partial,
            checks=sorted(self.suites),
            goal=epoch[2],
        )

    def inputs(self, path):
        direct = self.rows[path]
        return direct.union(*(self.dependencies.get(p, ()) for p in direct))

    def observe(self, name, result, eid):
        if name not in self.suites:
            return
        disputed = bool(result.get("swarm_disputed"))
        passed = bool(result.get("ok")) and not disputed
        self.failures.pop(name, None)
        self.since_failure.pop(name, None)
        self.failure_sites.pop(name, None)
        self.receipts.pop(name, None)
        snapshot = getattr(self.ws, "suite_snapshots", {}).pop(name, None)
        if passed and snapshot is not None:
            self.receipts[name] = snapshot
        if (
            not passed
            and not disputed
            and not any(
                result.get(k)
                for k in ("timed_out", "denied", "needs_input", "truncated")
            )
            and result.get("exit_code") in (1, 2)
        ):
            sites = {}
            for path, test in re.findall(
                r"(?m)^(?:FAILED|ERROR)[ \t]+([^\s:]+\.py)(?=::|\s|$)(?:::(?:\w+::)*(\w+))?",
                str(result.get("output", ""))[:32000],
            ):
                if path in self.suites[name]:
                    sites.setdefault(path, test)
            self.failure_sites[name] = sites
            self.failures[name] = (self.ws.revision, set(sites))
            self.since_failure[name] = self.digests.copy()
        self.note(
            "observed",
            check=name,
            evidence=eid,
            passed=passed,
            disputed=disputed,
            failed_tests=sorted(self.failure_sites.get(name, {}))[:8],
        )

    def stale(self, live=None):
        """Check the entire original snapshot, including files the actor never read."""
        active = self.receipts.keys() & self.ws.passed
        if not active:
            return False
        from .branches import BranchStore, sha

        if live is None:
            try:
                live = {
                    p: sha(blob)
                    for p, blob in BranchStore(self.ws, None, {}).files(self.ws).items()
                }
            except (ValueError, OSError):
                live = None
        invalid = [
            n
            for n in active
            if self.receipts[n] != live
            or self.runtime.commands[n] != tuple(self.ws.checks.get(n, ()))
        ]
        if not invalid:
            return False
        self.note("revoked", reason="snapshot_changed", checks=sorted(invalid))
        for name in invalid:
            self.runtime.scheduled.discard((name, self.ws.revision))
        self.epoch = None
        self.failures.clear()
        self.failure_sites.clear()
        self.since_failure.clear()
        self.receipts.clear()
        return True

    def impact(self, paths):
        failed = set().union(
            *(f for r, f in self.failures.values() if r == self.ws.revision)
        )
        weight = {}
        for path, refs in self.rows.items():
            value = (
                4
                if path in failed
                else 3
                if path in paths
                else 2
                if refs & paths
                else 1
                if (self.inputs(path) | self.aliases.get(path, set())) & paths
                else 0
            )
            if value:
                weight[path] = value
        return sorted(weight, key=lambda p: (-weight[p], len(self.rows[p]), p))

    def focus(self, paths, *, owner=False):
        if not self.rows:
            return {}
        paths = set(paths)
        selected = self.impact(paths)
        if not owner:
            selected = [
                t
                for t in selected
                if t in paths or (self.inputs(t) | self.aliases.get(t, set())) & paths
            ]
        # A name match is useful for navigation even if the package hides its
        # imports. Never use it to authorize a read, send evidence or retry.
        if self.filename_hints:
            explicit = {Path(p) for p in paths if p in self.digests or p in self.paths}
            names = {
                name
                for p in explicit
                for name in ("test_" + p.name, p.stem + "_test.py")
            }
            matches = {t for t in self.rows if Path(t).name in names}
            if matches:
                urgent = {
                    t
                    for rev, items in self.failures.values()
                    if rev == self.ws.revision
                    for t in items
                }
                first = [t for t in selected if t in urgent or t in paths]
                matching = sorted(
                    matches,
                    key=lambda t: (
                        t not in selected,
                        -max(
                            len(set(Path(t).parent.parts) & set(p.parent.parts))
                            for p in explicit
                        ),
                        t,
                    ),
                )
                selected = list(
                    dict.fromkeys(first + matching[:1] + selected + matching[1:])
                )
        if not selected:
            return {}
        modules = Counter(
            p for t in selected[:3] for p in self.inputs(t) | self.aliases.get(t, set())
        )
        return {
            "tests": selected[:3],
            "related": sorted(modules, key=lambda p: (p not in paths, -modules[p], p))[
                :4
            ],
            "scope": "Import and filename hints only. Inspect the consumer and recheck the full required suite.",
        }

    def linked(self, paths, view):
        """Join public observations across branches only for current, shared source relationships."""
        if not paths or not self.rows:
            return set()
        related = set()
        for test in self.impact(paths)[:4]:
            refs = self.rows[test]
            # Do not infer co-ownership merely because a large test imports two files.
            for module in sorted(refs, key=lambda p: (p not in paths, p))[:12]:
                support = {test, module}
                if module in paths:
                    for dep in sorted(self.dependencies.get(module, set()))[:8]:
                        if self.current(view, support | {dep}):
                            related.add(dep)
                if not support & paths:
                    deps = self.dependencies.get(module, set()) & paths
                    if not deps:
                        continue
                    support.update(deps)
                if self.current(view, support):
                    related.update(support)
        return related - paths

    def transfer(self, item, recipient):
        self.note(
            "offered",
            source=item["author"],
            recipient=recipient,
            finding=item["id"],
            epoch=list(self.epoch or ()),
        )

    def current(self, view, paths):
        try:
            return all(
                p in self.digests
                and view.path(_path(view, p)).stat().st_size <= 64000
                and view.file_digest(p) == self.digests[p]
                for p in paths
            )
        except (OSError, ValueError):
            return False

    def report(self):
        return {
            "epoch": list(self.epoch or ()),
            "partial": self.partial,
            "suites": {name: sorted(tests) for name, tests in self.suites.items()},
            "test_imports": {t: sorted(paths) for t, paths in self.rows.items()},
            "export_hints": {t: sorted(paths) for t, paths in self.aliases.items()},
            "consumes": {
                p: sorted(deps) for p, deps in self.dependencies.items() if deps
            },
            "events": self.journal,
        }

    def repair_target(self, read, failed):
        """Look only at recognized, bounded tests in the existing inventory."""
        if self.ws.revision in self.attempted:
            return None
        for name in sorted(failed):
            rev, paths = self.failures.get(name, (-1, set()))
            if (
                not paths
                or rev != self.ws.revision
                or tuple(self.ws.checks.get(name, ()))
                != self.runtime.commands.get(name)
            ):
                continue
            for path in sorted(paths):
                if path in read or not self.current(self.ws, {path}):
                    continue
                try:
                    source = self.ws.path(path).read_text()
                    guard_text(source)
                    test = self.failure_sites[name][path]
                    lines = source.splitlines()
                    start, end = 1, min(len(lines), 100)
                    if test:
                        tree = ast.parse(source)
                        nodes = [
                            node
                            for node in ast.walk(tree)
                            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and node.name == test
                        ]
                        if len(nodes) != 1:
                            continue
                        start = nodes[0].lineno
                        end = min(nodes[0].end_lineno, start + 49)
                    if (
                        start <= end
                        and len("\n".join(lines[start - 1 : end]).encode()) <= 5000
                    ):
                        return {"path": path, "start": start, "end": end}
                except (ValueError, OSError, SyntaxError, RecursionError):
                    continue
        return None

    def choose(self, missing, failed, verify, read, tools, remaining):
        """Propose only reversible observations or already mandatory checks."""
        from src.harness.action_policy import Option

        ws = self.ws
        proposals = {}
        if remaining >= 3 and "read" in tools:
            target = self.repair_target(read, failed)
            if target:
                proposals["inspect_failure"] = (
                    Option(0.96, seconds=1),
                    "read",
                    target,
                )
        if "check" not in tools or not ws.changed or remaining < 2:
            return proposals
        impacted = set(self.impact(ws.changed))
        for name in missing:
            if (
                name not in self.suites
                or not self.suites[name]
                or name not in self.runtime.required
                or name not in self.runtime.initial
                or tuple(ws.checks.get(name, ())) != self.runtime.commands[name]
                or (name, ws.revision) in self.runtime.scheduled
            ):
                continue
            old, cases = self.failures.get(name, (-1, set()))
            before = self.since_failure.get(name, {})
            retry = (
                name in failed
                and 0 <= old < ws.revision
                and any(
                    p in self.digests and p in before and before[p] != self.digests[p]
                    for case in cases & impacted
                    for p in self.inputs(case) & ws.changed
                )
            )
            if retry or (verify and not failed):
                score = (
                    1.10 if retry else 1.03 if self.suites[name] & impacted else 1.01
                )
                proposals["check/" + name] = (
                    Option(score, seconds=2),
                    "check",
                    {"name": name},
                )
        return proposals
