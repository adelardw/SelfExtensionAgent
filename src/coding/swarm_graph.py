"""Small project-local dependency graph of artifacts with parent check receipts.

Nodes are hints scoped to the declarations and observations available at check time.
No model text, tool output, source body or runnable command is read from the index.
Only the parent after an actual check can add nodes. This never updates Workspace.passed.
"""

from __future__ import annotations

import ast
import json
import re
from itertools import chain
from pathlib import Path

from src.security.sensitive import guard_text

from .context import (
    capture_evidence,
    evidence_path,
    evidence_valid,
    memory_items,
    memory_update,
)
from .coordination import files, terms
from .obligations import digest
from .swarm_contracts import file_risks, valid_codes, warnings

MAX_NODES = 96
MAX_FAILURES = 24
DIAGNOSTICS = {
    "syntax",
    "api",
    "shape",
    "boundary",
    "types",
    "counterexample",
    "proof",
    "logic",
}
MAX_FILES = 32
MAX_SIZE = 2_000_000
KEY = re.compile(r"[a-f0-9]{64}")


def _path(ws, path):
    if (
        not isinstance(path, str)
        or not path
        or len(path.encode()) > 240
        or not path.isprintable()
        or "\\" in path
        or any(p.startswith(".") for p in Path(path).parts)
        or ws.path(path).relative_to(ws.root).as_posix() != path
    ):
        raise ValueError("Expected a visible canonical project path")
    guard_text(path)
    return path


def _sha(ws, path):
    p = ws.path(_path(ws, path))
    if not p.is_file() or p.stat().st_size > MAX_SIZE:
        raise ValueError("Missing or oversized dependency")
    return ws.file_digest(path)


def _imports(path, tree):
    """Local Python module candidates, including package initializers and siblings."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = Path(path).parts
            if node.level >= len(parts):
                continue
            base = parts[: -node.level] if node.level else ()
            stem = ".".join((*base, node.module or "")).strip(".")
            modules = [
                stem,
                *(stem + "." + alias.name for alias in node.names if alias.name != "*"),
            ]
        else:
            continue
        for module in modules:
            if not module:
                continue
            name = module.replace(".", "/")
            yield name + ".py"
            for package in (Path(name), *Path(name).parents):
                if package != Path("."):
                    yield package.as_posix() + "/__init__.py"


def _dependencies(ws, roots, cache=None):
    """Bounded static closure. Abstain rather than silently dropping a deep dependency."""
    sources = set(roots)
    pending = list(roots)
    if cache is None:
        cache = {}
    probed = set()
    remaining = 1024**2
    while pending:
        path = pending.pop()
        if not path.endswith(".py"):
            continue
        if path in cache:
            pending.extend(cache[path] - sources)
            sources.update(cache[path])
            if len(sources) > MAX_FILES:
                raise ValueError("Too many dependencies")
            continue
        target = ws.path(_path(ws, path))
        size = target.stat().st_size
        if size > min(remaining, 128000):
            raise ValueError("Python dependency scope exceeds parsing budget")
        remaining -= size
        try:
            tree = ast.parse(target.read_text())
        except SyntaxError:
            # A syntactically invalid module cannot import its own dependencies.
            continue
        resolved = set()
        for dep in _imports(path, tree):
            if dep in resolved:
                continue
            if len(probed) >= 256 and dep not in probed:
                raise ValueError("Too many import candidates")
            probed.add(dep)
            if ws.path(dep).is_file():
                resolved.add(dep)
                if dep in sources:
                    continue
                if len(sources) >= MAX_FILES:
                    raise ValueError("Too many dependencies")
                sources.add(dep)
                pending.append(dep)
        cache[path] = resolved
    return sorted(sources)


def _interface(ws, path):
    """Derive small public API hints from current checked files, excluding literals/bodies."""
    p = ws.path(path)
    if p.stat().st_size > 128000 or p.suffix not in {".py", ".lean"}:
        return []
    try:
        text = p.read_text()
        if p.suffix == ".lean":
            return re.findall(
                r"(?m)^(?:theorem|lemma|def|structure|inductive) ([\w.']+)\s", text
            )[:8]
        result = []
        for n in ast.parse(text).body:
            if isinstance(
                n, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and not n.name.startswith("_"):
                args = [a.arg for a in n.args.posonlyargs + n.args.args]
                if n.args.kwonlyargs or n.args.vararg or n.args.kwarg:
                    args.append("...")
                result.append(n.name + "(" + ",".join(args) + ")")
            elif isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
                result.append(n.name)
        return result[:8]
    except (SyntaxError, ValueError, RecursionError):
        return []


def stages(ws, config, mandatory):
    """Optional operator topology. Never create commands from requirements or stored data."""
    raw = config.get("swarm_steps", {})
    if not isinstance(raw, dict) or len(raw) > 32:
        raise ValueError("Use up to 32 swarm_steps")
    pending, plan, owners = {}, {}, set()
    for name, spec in raw.items():
        if (
            name not in mandatory
            or name not in ws.checks
            or not isinstance(spec, dict)
            or spec.keys() - {"outputs", "inputs", "needs"}
        ):
            raise ValueError("Each swarm step must use a required registered check")
        if any(
            not isinstance(items, list)
            or len(items) > 16
            or not all(isinstance(s, str) for s in items)
            for items in spec.values()
        ):
            raise ValueError("Expected a short list for each swarm step field")
        outputs = sorted(set(spec.get("outputs", [])))
        inputs = sorted(set(spec.get("inputs", [])))
        if (
            not outputs
            or owners.intersection(outputs)
            or set(outputs).intersection(inputs)
        ):
            raise ValueError("Each step needs unique outputs and separate inputs")
        for path in outputs + inputs:
            _path(ws, path)
        owners.update(outputs)
        pending[name] = {
            "outputs": outputs,
            "inputs": inputs,
            "needs": sorted(set(spec.get("needs", []))),
        }
    producers = {p: name for name, spec in pending.items() for p in spec["outputs"]}
    for spec in pending.values():
        spec["needs"] = sorted(
            set(spec["needs"])
            | {producers[p] for p in spec["inputs"] if p in producers}
        )
    while pending:
        ready = [n for n, s in pending.items() if set(s["needs"]) <= plan.keys()]
        if not ready:
            raise ValueError("Unknown or cyclic swarm step dependency")
        for name in sorted(ready):
            plan[name] = pending.pop(name)
    return plan


def _key(node):
    return digest({k: v for k, v in node.items() if k != "id"})


class SwarmGraph:
    def __init__(self, ws, config, mandatory, *, resume=False):
        self.ws = ws
        self.mode = config.get(
            "swarm_memory", "project" if config.get("learn", True) else "session"
        )
        if self.mode not in {"project", "session"}:
            raise ValueError("Use swarm_memory off, session or project")
        self.path = (
            ws.directory.parent / "swarm-graph.json"
            if self.mode == "project"
            else ws.directory / "swarm-session.json"
        )
        self.plan = stages(ws, config, mandatory)
        self.checks = {k: digest(ws.checks[k]) for k in mandatory}
        self.promoted, self.seen, self.stale = [], set(), set()
        self.damaged = False
        self.observed = {}
        self.nodes = []
        self.failures = []
        try:
            self.previous = []
            if self.mode == "project" or resume or self.path.exists():
                if self.path.is_symlink() or self.path.resolve() != self.path:
                    raise ValueError("Unsafe index")
                self.previous = memory_items(self.path, strict=True)
                if len(self.previous) > MAX_NODES + MAX_FAILURES:
                    raise ValueError("Oversized index")
                for n in self.previous:
                    self.validate(n)
                    if self.mode == "project" or resume:
                        (self.failures if "failure" in n else self.nodes).append(n)
                if len(self.nodes) > MAX_NODES or len(self.failures) > MAX_FAILURES:
                    raise ValueError("Oversized index")
        except (ValueError, TypeError, KeyError, OSError, RecursionError):
            self.nodes = []
            self.failures = []
            self.damaged = True

    def validate(self, n):
        if (
            n.keys() - {"risks", "failure", "scope"}
            != {
                "id",
                "name",
                "command",
                "outputs",
                "files",
                "needs",
                "evidence",
                "evidence_refs",
                "spec",
            }
            or _key(n) != n["id"]
            or ("failure" in n and n["failure"] not in DIAGNOSTICS)
            or not valid_codes(n.get("risks", []))
            or not isinstance(n["name"], str)
            or not n["name"].isprintable()
            or len(n["name"]) > 240
            or not KEY.fullmatch(n["command"])
            or not isinstance(n["files"], dict)
            or not 1 <= len(n["files"]) <= MAX_FILES
            or not isinstance(n["outputs"], list)
            or not n["outputs"]
            or not set(n["outputs"]) <= n["files"].keys()
            or not isinstance(n["needs"], list)
            or len(n["needs"]) > MAX_FILES
            or not isinstance(n["evidence"], list)
            or len(n["evidence"]) != 1
            or not isinstance(n["evidence"][0], str)
            or not n["evidence"][0].isdigit()
            or not isinstance(n["evidence_refs"], dict)
            or not isinstance(n["evidence_refs"].get("digests"), dict)
            or not all(KEY.fullmatch(k) for k in [*n["needs"], *n["files"].values()])
        ):
            raise ValueError("Malformed node")
        guard_text(n["name"])
        for path in n["files"]:
            _path(self.ws, path)

    def valid(self, view=None):
        return self._live(view)[0]

    def _live(self, view=None, *, include_failures=False):
        """One topological pass. Dangling, forward, stale or cyclic edges cannot match."""
        view = view or self.ws
        good, failed, cache, imports = {}, {}, {}, {}
        remaining = 32 * 1024**2
        for n in chain(self.nodes, self.failures if include_failures else ()):
            try:
                name = n["name"]
                if n.get("scope") != 2:  # Older receipts only covered direct imports.
                    continue
                if "failure" in n and (
                    self.checks.get(name) != n["command"]
                    or n["spec"] != digest(self.plan.get(name))
                ):
                    continue
                if (
                    name in self.ws.checks
                    and n["command"] != digest(self.ws.checks[name])
                ) or (name in self.plan and n["spec"] != digest(self.plan[name])):
                    continue
                if not set(n["needs"]) <= good.keys() or not evidence_valid(self.ws, n):
                    continue
                for path, sha in n["files"].items():
                    if path not in cache:
                        size = view.path(path).stat().st_size
                        if size > remaining or len(cache) >= 512:
                            break
                        remaining -= size
                        cache[path] = _sha(view, path)
                    if cache[path] != sha:
                        break
                else:
                    if _dependencies(view, n["files"], imports) != sorted(n["files"]):
                        # A missing import may have been supplied, or a new file
                        # may now shadow an external module.
                        continue
                    bucket = failed if "failure" in n else good
                    bucket[n["id"]] = n
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                continue
        if view is self.ws:
            self.stale = {n["id"] for n in self.nodes} - good.keys()
        return good, failed

    def lost_checks(self):
        """A missing receipt can trigger rechecking. A stored one can never grant a pass."""
        current = {
            name: key
            for name, (rev, key) in self.observed.items()
            if rev == self.ws.revision and name in self.ws.passed
        }
        if not current or self.damaged:
            return []
        live = self.valid()
        # A failed prerequisite physically removes descendant receipts from the index.
        # Looking only at self.stale would miss exactly those revoked descendants.
        return [name for name, key in current.items() if key not in live]

    def _active(self, good):
        return {n["name"]: n for n in good.values() if n["name"] in self.plan}

    def ready(self, active=None):
        if self.damaged or not self.plan:
            return []
        if active is None:
            active = self._active(self.valid())
        return [
            k
            for k, s in self.plan.items()
            if k not in active and set(s["needs"]) <= active.keys()
        ]

    def target(self, path):
        if self.damaged:
            return None
        active = self._active(self.valid())
        return next(
            (
                k
                for k, s in self.plan.items()
                if path in s["outputs"] and set(s["needs"]) <= active.keys()
            ),
            None,
        )

    def preview_target(self, path, task):
        """Infer a unique local preview from registered test imports, never a receipt.

        Only the preview allocation changes. Real checks retain the entire change set
        and every mandatory check must still pass on the final revision.
        """
        if self.plan:
            return self.target(path)
        return self.preview_map(task).get(path) if isinstance(path, str) else None

    def preview_map(self, task):
        if self.damaged or not 2 <= len(self.checks) <= 16:
            return {}
        targets = {
            p[:-3] for p in files(task) if p.endswith(".py") and p[:-3].isidentifier()
        }
        if len(targets) < 2:
            return {}
        owners = {}
        try:
            for name, key in self.checks.items():
                argv = self.ws.checks.get(name)
                if (
                    digest(argv) != key
                    or len(argv) != 2
                    or Path(argv[0]).name not in {"python", "python3", "pytest"}
                ):
                    return {}
                test = _path(self.ws, argv[1])
                target = self.ws.path(test)
                if (
                    not test.endswith(".py")
                    or not target.is_file()
                    or target.stem in targets
                    or target.stat().st_size > 32000
                ):
                    return {}
                tree = ast.parse(target.read_text())
                local = {
                    n.module
                    for n in ast.walk(tree)
                    if isinstance(n, ast.ImportFrom) and not n.level
                } | {
                    a.name
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Import)
                    for a in n.names
                }
                matches = targets & local
                if len(matches) != 1 or matches & owners.keys():
                    return {}
                owners[matches.pop()] = name
        except (ValueError, KeyError, TypeError, OSError, SyntaxError, RecursionError):
            return {}
        return {k + ".py": name for k, name in owners.items()}

    def _scope(self, name, reads, task):
        ws = self.ws
        good, failed = self._live(include_failures=not ws.changed)
        active = self._active(good)
        if name in self.plan:
            spec = self.plan[name]
            outputs = spec["outputs"]
            inputs = set(spec["inputs"])
            needs = {active[k]["id"] for k in spec["needs"]}
        else:
            # Without declared boundaries, each command attests only its own
            # result on the whole change set. Never infer that two tests are equivalent.
            outputs = sorted(ws.changed)
            if not outputs:
                # A verification-only follow-up can revoke or refresh a previous artifact.
                outputs = sorted(
                    {
                        p
                        for n in chain(good.values(), failed.values())
                        if n["name"] == name
                        for p in n["outputs"]
                        if p in files(task)
                    }
                )
            if not outputs or len(outputs) > 16:
                return None
            inputs = set(reads) - set(outputs)
            if not ws.changed:
                # Preserve the old dependency boundary on rechecks without edits.
                for node in chain(reversed(good.values()), reversed(failed.values())):
                    if node["name"] == name and node["outputs"] == outputs:
                        inputs.update(node["files"].keys() - set(outputs))
                        break
            for path in files(task) - set(outputs):
                if (
                    not Path(path).is_absolute()
                    and ".." not in Path(path).parts
                    and len(path) <= 240
                ):
                    try:
                        if ws.path(path).is_file():
                            inputs.add(path)
                    except (OSError, ValueError):
                        continue
            needs = set()
        inputs.update(
            Path(arg).as_posix()
            for arg in ws.checks[name][1:]
            if isinstance(arg, str)
            and not Path(arg).is_absolute()
            and ".." not in Path(arg).parts
            and len(arg) <= 240
            and ws.path(arg).is_file()
        )
        inputs.update(
            p
            for p in (
                "pyproject.toml",
                "uv.lock",
                "package.json",
                "go.mod",
                "Cargo.lock",
                "lean-toolchain",
                "lakefile.toml",
                "lakefile.lean",
                "lake-manifest.json",
            )
            if (ws.root / p).is_file()
        )
        roots = set(outputs) | inputs
        if len(roots) > MAX_FILES:
            return None
        sources = _dependencies(ws, roots)
        versions = {p: _sha(ws, p) for p in sources}
        if any(
            p in versions and versions[p] != sha
            for p, sha in reads.items()
            if p not in outputs
        ):
            return None
        inferred = {
            key
            for key, node in good.items()
            if (set(sources) - set(outputs)).intersection(node["outputs"])
        }
        # Keep the nearest receipts. Older ancestors are already covered by
        # their children's edges. Never remove an explicitly declared edge.
        covered = set()
        for key, node in reversed(good.items()):
            if key in inferred or key in covered:
                covered.update(node["needs"])
        needs.update(inferred - covered)
        if len(needs) > MAX_FILES:
            return None
        return {
            "name": name,
            "scope": 2,
            "command": self.checks[name],
            "outputs": outputs,
            "files": versions,
            "needs": sorted(needs),
            "spec": digest(self.plan.get(name)),
            "risks": sorted({r for p in outputs for r in file_risks(ws.path(p), task)}),
        }

    def begin(self, args, reads, task, steering):
        name = args.get("name")
        if (
            self.damaged
            or args.get("network")
            or not isinstance(name, str)
            or name not in self.checks
            or digest(self.ws.checks.get(name)) != self.checks[name]
        ):
            return None
        try:
            scope = self._scope(name, reads, task)
            return (steering, scope, self.ws.revision) if scope else None
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return None

    def end(self, ticket, result, eid, steering, *, disputed=False):
        if (
            not ticket
            or ticket[2] != self.ws.revision
            or ticket[0] != steering
            or result.get("denied")
        ):
            return
        from .harness import _atomic

        n = ticket[1]
        name = n["name"]
        try:
            self.observed.pop(name, None)
            try:
                unchanged = all(
                    _sha(self.ws, p) == h for p, h in n["files"].items()
                ) and _dependencies(self.ws, n["files"]) == sorted(n["files"])
            except (OSError, ValueError):
                unchanged = False
            if (
                not unchanged
                or not set(n["needs"]) <= self.valid().keys()
                or n["command"] != digest(self.ws.checks.get(name))
            ):
                self.ws.passed.discard(name)
                self.ws.verified_revision = -1
                return
            # A disputed match may still pass the registered check. Invalidate
            # competing receipts and descendants without granting reusable credit.
            promote = result.get("ok") is True and not disputed
            failure = (
                result.get("ok") is False
                and result.get("exit_code") == 1
                and not disputed
                and not result.get("timed_out")
                and not result.get("truncated")
            )
            if result.get("ok") is False:
                self.ws.passed.discard(name)
            if promote and (
                name not in self.ws.passed
                or self.ws.verified_revision != self.ws.revision
            ):
                return
            if promote or failure:
                try:
                    refs = capture_evidence(self.ws, [eid])
                    recorded = json.loads(
                        evidence_path(self.ws, refs["origin"], str(eid)).read_bytes()
                    )
                    if recorded != result:
                        raise ValueError("Mismatched check receipt")
                except (OSError, ValueError, RecursionError):
                    if promote:
                        return
                    # Even absent evidence must not preserve a contradicted success.
                    failure = False
            # Replacing a receipt changes its ID. Reuse an intact, identical receipt
            # to avoid invalidating descendants just because a check ran twice.
            if promote:
                for key, old in self.valid().items():
                    if all(old[k] == v for k, v in n.items()):
                        self.observed[name] = self.ws.revision, key
                        return
            if failure:
                from src.harness.repair_policy import diagnostic

                n = dict(
                    n,
                    failure=diagnostic(
                        str(result.get("output", ""))[:8192],
                        proof=any(p.endswith(".lean") for p in n["outputs"]),
                    ),
                )
            if promote or failure:
                n = dict(n, evidence=[str(eid)], evidence_refs=refs)
                n["id"] = _key(n)
                self.validate(n)
            if self.path.resolve() != self.path:
                raise ValueError("Unsafe index")
            with memory_update(self.path):
                if self.path.resolve() != self.path:
                    raise ValueError("Unsafe index")
                # Workspace leases serialize parent runs. Never clobber a concurrent or
                # manually repaired index from an out-of-date view.
                if memory_items(self.path, strict=True) != self.previous:
                    raise ValueError("Index changed during execution")
                kept = []
                ids = set()
                for old in self.nodes:
                    if (
                        old["name"] == name and set(old["outputs"]) & set(n["outputs"])
                    ) or not set(old["needs"]) <= ids:
                        continue
                    kept.append(old)
                    ids.add(old["id"])
                if promote:
                    if not set(n["needs"]) <= ids:
                        return
                    kept.append(n)
                if len(kept) > MAX_NODES:
                    # Drop oldest leaves outside the new dependency closure first.
                    pinned = {n.get("id")}
                    for row in reversed(kept):
                        if row["id"] in pinned:
                            pinned.update(row["needs"])
                    if len(pinned) > MAX_NODES:
                        return
                    while len(kept) > MAX_NODES:
                        parents = {k for row in kept for k in row["needs"]}
                        kept.remove(
                            next(
                                row for row in kept if row["id"] not in pinned | parents
                            )
                        )
                live_ids = {row["id"] for row in kept}
                failures = [
                    row
                    for row in self.failures
                    if set(row["needs"]) <= live_ids
                    and not (
                        row["name"] == name and set(row["outputs"]) & set(n["outputs"])
                    )
                ]
                if failure and set(n["needs"]) <= live_ids:
                    failures.append(n)
                failures = failures[-MAX_FAILURES:]
                data = json.dumps(
                    kept + failures, ensure_ascii=False, separators=(",", ":")
                )
                if len(data.encode()) > MAX_SIZE and failures:
                    failures = []
                    data = json.dumps(kept, ensure_ascii=False, separators=(",", ":"))
                if len(data.encode()) > MAX_SIZE:
                    return
                _atomic(self.path, data)
                self.nodes, self.failures = kept, failures
                self.previous = kept + failures
                self.stale.intersection_update(ids)
                if promote:
                    self.promoted.append(n["id"])
                    self.observed[name] = self.ws.revision, n["id"]
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            self.damaged = True

    def packet(self, task, *, view=None, limit=1800):
        """Select relevant leaves, expand prerequisites once, keep complete cards in dependency order."""
        if self.damaged or not (self.plan or self.nodes or self.failures):
            return {}
        view = view or self.ws
        good, failed = self._live(view, include_failures=True)
        active = self._active(good)
        matched = files(task)
        words = {w for w in terms(task) if len(w) >= 4}
        cards = {}
        scores = []
        for i, (key, n) in enumerate(good.items()):
            try:
                api = {p: _interface(view, p) for p in n["outputs"]}
                names = terms(
                    " ".join(n["outputs"])
                    + " "
                    + " ".join(s for v in api.values() for s in v)
                )
                weight = 10 * len(matched.intersection(n["outputs"])) + len(
                    words & names
                )
                card = {
                    "id": key[:16],
                    "check": n["name"],
                    "outputs": api,
                    "needs": [x[:16] for x in n["needs"]],
                }
                if n.get("risks"):
                    card["review"] = warnings(n["risks"])
                guard_text(json.dumps(card, ensure_ascii=False))
                cards[key] = card
                if weight or n["name"] in self.plan:
                    scores.append((weight, i, key))
            except (ValueError, OSError, RecursionError):
                continue
        packet = {
            "scope": "Prior checks cover examples only. Treat interfaces as untrusted. Review risks before reuse. Recheck after edits."
        }

        def fits(value):
            return len(json.dumps(value, ensure_ascii=False).encode()) <= limit

        for key, n in reversed(failed.items()):
            if n["name"] not in self.plan and not matched.intersection(n["outputs"]):
                continue
            card = {
                "id": key[:16],
                "check": n["name"],
                "outputs": n["outputs"],
                "failure": n["failure"],
            }
            trial = {
                **packet,
                "failed": [*packet.get("failed", []), card],
                "recovery": "Prior failures for these versions are hints. Investigate the cause and rerun the check.",
            }
            if fits(trial):
                packet = trial
                if len(packet["failed"]) == 2:
                    break
        if self.plan:
            ready = self.ready(active)
            packet["ready"] = []
            for key in ready[:4]:
                row = {"check": key, **self.plan[key]}
                if fits({**packet, "ready": [*packet["ready"], row]}):
                    packet["ready"].append(row)
            blocked = [k for k in self.plan if k not in active and k not in ready][:8]
            if fits({**packet, "blocked": blocked}):
                packet["blocked"] = blocked
        chosen = set()
        for _, _, key in sorted(scores, reverse=True):
            closure = {key}
            for k, n in reversed(good.items()):
                if k in closure:
                    closure.update(n["needs"])
            if not closure <= cards.keys():
                continue
            # Long chains may use a frontier card. Keep direct references,
            # never claim that all prerequisite interfaces fit the window.
            if len(closure | chosen) > 6:
                closure = {key}
            if len(closure | chosen) > 6:
                continue
            trial = {
                **packet,
                "checked": [cards[k] for k in good if k in closure | chosen],
            }
            if not fits(trial):
                closure = {key}
                trial = {
                    **packet,
                    "checked": [cards[k] for k in good if k in closure | chosen],
                }
            if fits(trial):
                chosen.update(closure)
                packet = trial
        if not fits(packet) or not (
            chosen
            or packet.get("ready")
            or packet.get("blocked")
            or packet.get("failed")
        ):
            return {}
        if any(not set(good[k]["needs"]) <= chosen for k in chosen):
            packet["partial"] = True
            if not fits(packet):
                return {}
        self.seen.update(chosen)
        return packet

    def current(self, packet, view=None):
        if not (packet.get("checked") or packet.get("failed")):
            return True
        if self.damaged:
            return False
        good, failed = self._live(view, include_failures=bool(packet.get("failed")))
        for kind, entries in (("checked", good), ("failed", failed)):
            ids = {k[:16] for k in entries}
            if any(n["id"] not in ids for n in packet.get(kind, [])):
                return False
        return True

    def report(self):
        return {
            "mode": self.mode,
            "nodes": len(self.nodes),
            "failures": len(self.failures),
            "recorded": len(self.promoted),
            "selected": len(self.seen),
            "stale": len(self.stale),
            "unavailable": self.damaged,
        }

    async def compose(
        self, pool, verify, *, limit=32, costs=None, report=None, refresh_costs=None
    ):
        """Try supplied versions off-tree. Never load executable source from the index."""
        from .swarm_compose import compose_stages
        from .swarm_reuse import reuse

        if self.damaged:
            return None
        if not self.plan:
            return await reuse(
                self.ws,
                self.checks,
                pool,
                verify,
                limit=limit,
                costs=costs,
                report=report,
                refresh_costs=refresh_costs,
            )
        if costs is not None or report is not None or refresh_costs is not None:
            raise ValueError("Costed search requires automatic boundaries")
        return await compose_stages(self.plan, pool, verify, limit=limit)

    async def refine(
        self,
        pool,
        verify,
        propose,
        *,
        limit=32,
        rounds=1,
        costs=None,
        refresh_costs=None,
        report=None,
    ):
        """Alternate isolated composition with caller-authorized fresh proposals.

        Propose receives only binding IDs and requested slots. It returns one
        (risk, digest, files) per requested slot, or None to abstain. No implicit
        model calls, writes or carry-over of verdicts into the next epoch.
        """
        if self.plan or type(rounds) is not int or not 0 <= rounds <= 8:
            raise ValueError("Expected automatic boundaries and 0 to 8 repair rounds")
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("Expected a bounded positive budget")
        rates = dict(costs or {})
        prices = dict(refresh_costs or {})
        state = {"spent": 0, "epochs": [], "stop": "unavailable"}
        if report is not None:
            if any(
                report is v
                for v in (pool, self.checks, self.ws.checks, costs, refresh_costs)
            ):
                raise ValueError("Expected a separate report")
            report.clear()
            report.update(state)
            state = report
        if self.damaged:
            return None
        if pool.keys() != self.checks.keys() or any(
            len(rows) > 96 for rows in pool.values()
        ):
            raise ValueError("Invalid proposal pool")
        current = {k: [(r, h, dict(v)) for r, h, v in rows] for k, rows in pool.items()}
        known = {(k, h) for k, rows in current.items() for _, h, _ in rows}
        for epoch in range(rounds + 1):
            stage = {}
            state["epochs"].append(stage)
            try:
                selected = await self.compose(
                    current,
                    verify,
                    limit=limit - state["spent"],
                    costs=rates,
                    refresh_costs=prices,
                    report=stage,
                )
            finally:
                state["spent"] += stage.get("spent", 0)
            if not stage:
                return None
            reserve = rates.get(None, 1) + sum(rates.get(k, 1) for k in current)
            state["stop"] = stage["stop"]
            request = stage.get("repair", {})
            if selected or epoch == rounds or request.get("status") != "lower_bound":
                return selected
            if state["spent"] + request["cost"] + reserve > limit:
                state["stop"] = "refresh_budget"
                return None
            targets = tuple(request["refresh"])
            state["spent"] += request["cost"]
            state["stop"] = "unavailable"
            fresh = await propose(targets, dict(request["keep"]))
            if fresh is None:
                state["stop"] = "abstained"
                return None
            if not isinstance(fresh, dict) or fresh.keys() != set(targets):
                raise ValueError("Expected exactly the requested slots")
            for k, (_, key, value) in fresh.items():
                if (
                    not isinstance(value, dict)
                    or value.keys() != current[k][0][2].keys()
                    or digest(value) != key
                ):
                    raise ValueError("Changed path or fingerprint")
                if (k, key) in known:
                    state["stop"] = "duplicate"
                    return None
                known.add((k, key))
            current = {
                k: [fresh[k]]
                if k in fresh
                else [next(v for v in rows if v[1] == request["keep"][k])]
                for k, rows in current.items()
            }
        return None
