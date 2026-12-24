"""Differential probes. Only the trusted host supplies domains and expected values."""

import ast
import hashlib
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from src.runtime import hitl
from src.security.integrity import require_integrity
from src.security.sensitive import guard_text

from .representation_check import _example, _identifier


@dataclass(frozen=True)
class Domain:
    """Inputs are public tuples of arguments. Never load a provider from task text.

    reference(*args) is a cheap, deterministic, host-owned function. observe
    optionally replaces the standalone Python sandbox, e.g. for an installed
    package or another language. It must isolate subjects and return JSON values.
    Preserve contract-relevant types before projecting a custom result into JSON.
    """

    path: str
    function: str
    seeds: tuple
    reference: object
    observe: object = None
    generate: object = None
    # Opt-in only for domains whose generated arguments and reference values
    # may be disclosed to a sibling. Never derive this permission from task text.
    share_witness: bool = False


def variations(args):
    """Single-coordinate edits. Providers with constrained domains override this."""
    for i, x in enumerate(args):
        if type(x) is int:
            choices = (0, 1, -1, x - 1, x + 1)
        elif type(x) in (str, list, tuple):
            choices = (
                x[:0],
                x[1:],
                x[:-1],
                x[::-1],
                x + x[:1],
                x[:1] + x,
                x[1:] + x[:1],
            )
        else:
            continue
        for y in choices:
            yield (*args[:i], y, *args[i + 1 :])


def encode(x):
    return json.dumps(
        x, ensure_ascii=True, separators=(",", ":"), allow_nan=False, sort_keys=True
    )


def panel(domain):
    from itertools import islice, zip_longest

    seeds = domain.seeds[:8]
    known = {encode(row) for row in seeds}
    for batch in islice(
        zip_longest(*((domain.generate or variations)(s) for s in seeds)), 32
    ):
        for row in batch:
            if row is None:
                continue
            key = encode(row)
            if key in known or len(key) > 400:
                continue
            known.add(key)
            yield row


def threshold(path, task, rows):
    """Infer a two-item boundary from an explicit inclusive/exclusive contract."""
    if not path.endswith(".py") or not _identifier(path[:-3]) or len(task) > 8000:
        return
    matches = re.findall(
        rf"(?:^|[.\n]\s*){re.escape(path)}\s+(\w+)\(\w+,\s*(\w+)\)\s+"
        r"(?:merges|combines|coalesces) (?:consecutive )?half-open (?:runs|intervals|ranges) "
        r"separated by (at most|less than) \2\b([^.\n]*)",
        task,
    )
    if len(matches) != 1 or task.count(path) != 1 or not 2 <= len(rows) <= 16:
        return
    fn, _, relation, tail = matches[0]
    if not _identifier(fn) or not re.fullmatch(
        r"(?: (?:False entries|units|positions))?(?:, transitively)?(?:, returning a list of tuples)?",
        tail,
    ):
        return

    def reference(xs, bound):
        result = []
        for a, b in xs:
            if result and a - result[-1][1] <= bound - (relation == "less than"):
                result[-1] = (result[-1][0], b)
            else:
                result.append((a, b))
        return result

    seeds = []
    for row in rows:
        parsed = _example(row, path[:-3], fn)
        if not parsed or len(parsed[0]) != 2 or parsed[2] or parsed[3] != "==":
            return
        try:
            xs, bound = map(ast.literal_eval, parsed[0])
            expected = ast.literal_eval(parsed[4])
        except (ValueError, SyntaxError, RecursionError):
            return
        if (
            type(bound) is not int
            or not 0 <= bound <= 10000
            or type(xs) is not list
            or any(
                type(p) is not tuple
                or len(p) != 2
                or any(type(i) is not int for i in p)
                or not 0 <= p[0] < p[1] <= 100000
                for p in xs
            )
            or any(p[1] > q[0] for p, q in pairwise(xs))
            or reference(xs, bound) != expected
        ):
            return
        if len(xs) == 2 and len(expected) == 1 and bound:
            seeds.append((xs, bound))

    def boundaries(args):
        ((a, b), (c, d)), bound = args
        for distance in (bound + 1, bound, bound + 2, bound - 1):
            if distance > 0:
                for offset in (0, 1):
                    yield (
                        [
                            (a + offset, b + offset),
                            (b + offset + distance, b + offset + distance + d - c),
                        ],
                        bound,
                    )

    if seeds:
        return Domain(path, fn, tuple(seeds), reference, generate=boundaries)


def invariant(path, task, rows):
    """Expand explicit order invariance without inventing any new expected value."""
    if not path.endswith(".py") or not _identifier(path[:-3]) or len(task) > 16000:
        return
    name = path[:-3]
    if f"{name} is permutation invariant" not in {
        line.strip().removesuffix(".") for line in task.splitlines()
    }:
        return
    seeds, answers = [], {}

    def key(seq):
        return type(seq), tuple(sorted(map(repr, seq)))

    for row in rows:
        parsed = _example(row, name, name)
        if not parsed or len(parsed[0]) != 1 or parsed[2] or parsed[3] != "==":
            return
        try:
            seq, answer = ast.literal_eval(parsed[0][0]), ast.literal_eval(parsed[4])
            if type(seq) not in (list, tuple) or len(seq) > 64:
                return
            encode(answer)
        except (ValueError, TypeError, SyntaxError, RecursionError):
            return
        if answers.setdefault(key(seq), answer) != answer:
            return
        seeds.append((seq,))

    def swaps(args):
        (seq,) = args
        for stride in (1, 2, len(seq) // 2):
            for i in range(len(seq) - stride):
                xs = list(seq)
                xs[i], xs[i + stride] = xs[i + stride], xs[i]
                yield (type(seq)(xs),)

    spec = Domain(
        path, name, tuple(seeds), lambda seq: answers[key(seq)], generate=swaps
    )
    if next(panel(spec), None) is not None:
        return spec


def typed_value(x):
    """Lossless for the supported Python values, before JSON erases tuples and keys."""
    kind = type(x)
    if kind in (list, tuple):
        return [kind.__name__, [typed_value(v) for v in x]]
    if kind is dict:
        return [
            "dict",
            sorted(
                [[typed_value(k), typed_value(v)] for k, v in x.items()],
                key=lambda row: json.dumps(row[0], allow_nan=False),
            ),
        ]
    if x is None or kind in (bool, int, float, str):
        return [kind.__name__, x]
    raise TypeError("Unsupported result representation")


def expected_digest(domain, value):
    return digest(typed_value(value) if domain.observe is None else value)


async def python_observe(domain, source, inputs):
    """Standalone, importable subjects only. No expected values inside sandbox."""
    from inspect import getsource

    from src.coding.harness import Workspace

    module = domain.path[:-3]
    if (
        not domain.path.endswith(".py")
        or not _identifier(module)
        or module in {"sys", "json", "probe"}
    ):
        return
    script = (
        "import sys,json\nsys.path.insert(0,'.')\n"
        + getsource(typed_value)
        + f"\nfrom {module} import {domain.function} as subject\n"
        + f"print(json.dumps([typed_value(subject(*args)) for args in {inputs!r}],allow_nan=False))\n"
    )
    with TemporaryDirectory() as td:
        root = Path(td).resolve()
        (root / domain.path).write_text(source)
        (root / "probe.py").write_text(script)
        ws = Workspace(root, root / ".sea" / "probe", {})
        try:
            result = await ws.command(
                [sys.executable, "-I", "-B", "probe.py"], timeout=3, clean_room=True
            )
        finally:
            ws._scratch.cleanup()
    if result.get("ok") and not any(
        result.get(k) for k in ("timed_out", "denied", "truncated")
    ):
        return json.loads(result["output"])


def select(inputs, candidate, expected, peers):
    """Among refutations maximize separated pairs, then minimize input size."""

    def score(i):
        counts = Counter(v[i] for v in (candidate, expected, *peers))
        return sum(n * n for n in counts.values()), len(encode(inputs[i])), i

    return min(
        (i for i in range(len(inputs)) if candidate[i] != expected[i]),
        key=score,
        default=None,
    )


def digest(x):
    return hashlib.sha256(encode(x).encode()).digest()


class Discovery:
    def __init__(self, domains):
        self.domains = domains
        self.history = {}
        self.offers = {}
        self.probed = set()
        self.hints = {}
        self.unverified = set()
        self.repairs = None

    @classmethod
    def bind(cls, search, task, checks):
        ws = getattr(search.o, "ws", None)
        cfg = search.o.harness.config
        if not search.verification or cfg.get("swarm_discovery", True) is not True:
            return
        domains = {}
        providers = getattr(ws, "experiment_domains", {})
        public = getattr(ws, "public_case_examples", None) or cfg.get(
            "public_case_examples"
        )
        for name in checks:
            spec = providers.get(name) if isinstance(providers, dict) else None
            if spec is None and isinstance(public, dict):
                paths = (
                    search.hierarchy.graph.plan.get(name, {}).get("outputs", [])
                    if search.hierarchy
                    else cfg.get("swarm_steps", {}).get(name, {}).get("outputs", [])
                    if isinstance(cfg.get("swarm_steps"), dict)
                    and isinstance(cfg["swarm_steps"].get(name), dict)
                    else []
                )
                rows = public.get(name)
                if (
                    isinstance(paths, (list, tuple))
                    and len(paths) == 1
                    and isinstance(paths[0], str)
                    and isinstance(rows, dict)
                    and 0 < len(rows) <= 16
                ):
                    examples = list(rows.values())
                    spec = threshold(paths[0], task, examples) or invariant(
                        paths[0], task, examples
                    )
                    # These two generators only transform operator-published cases.
                    if spec and cfg.get("swarm_case_witness") is True:
                        spec = replace(spec, share_witness=True)
            if isinstance(spec, Domain) and _identifier(spec.function):
                domains[name] = spec
        if domains:
            from .rebuild import Repairs

            instance = cls(domains)
            if cfg.get("swarm_rebuild", cfg.get("bounded_build", False)) is True:
                instance.repairs = Repairs()
            return instance

    async def probe(self, search, name, source, actor, *, include_seeds=False):
        """Return '' for consistency, None for abstention, or a confirmed public witness."""
        from src.coding.budget import BudgetExceeded

        domain = self.domains[name]
        ctl = search.o.control
        revision = getattr(getattr(search.o, "ws", None), "revision", None)
        if domain.share_witness is True:
            self.probed.add((name, actor))
        self.offers.pop((name, actor), None)

        def ready():
            return (
                hitl.full_auto()
                and not hitl.is_plan()
                and not ctl.pending
                and not ctl.version()
                and not ctl.pause
                and ctl.execution == "auto"
                and not ctl.is_cancelled("main")
                and (not ctl.deadline_at or ctl.deadline_at - time.time() >= 10)
            )

        async def sample(inputs):
            if not ready() or search.rep_left < 1:
                return
            require_integrity()
            search.rep_left -= 1
            observe = domain.observe or python_observe
            values = await ctl.call(lambda: observe(domain, source, inputs))
            if ready() and type(values) is list and len(values) == len(inputs):
                return tuple(map(digest, values))

        if not ready() or len(source.encode()) > 16000:
            return
        try:
            from copy import deepcopy
            from itertools import islice

            seeds = domain.seeds[:8] if include_seeds else ()
            inputs = tuple(seeds) + tuple(islice(panel(domain), 24 - len(seeds)))
            remembered = []
            if self.repairs and actor in {"live", "rebuild"}:
                remembered = self.repairs.witnesses.get(name, [])
                if any(
                    expected_digest(domain, domain.reference(*deepcopy(x))) != want
                    for x, want, _ in remembered
                ):
                    return
                # Never forget a prior refutation when the public suite turns green.
                if remembered:
                    required = {encode(x): x for x in seeds}
                    required.update({encode(x): x for x, _, _ in remembered})
                    inputs = (
                        tuple(required.values())
                        + tuple(x for x in inputs if encode(x) not in required)
                    )[:24]
            if not inputs:
                return
            expected = tuple(
                expected_digest(domain, domain.reference(*deepcopy(x))) for x in inputs
            )
            values = await sample(deepcopy(inputs))
            if not values:
                return
            key = (name, digest(inputs), expected)
            # Never transfer code or observations. Private drafts don't join the archive.
            peers = self.history.get(key, []) if actor == "live" else []
            index = select(inputs, values, expected, peers)
            if index is not None and remembered:
                old = {encode(x) for x, _, _ in remembered}
                # Prefer a new failure mode, but still reject any regression.
                fresh = [i for i, x in enumerate(inputs) if encode(x) not in old]

                def subset(v):
                    return [v[i] for i in fresh]

                other = select(
                    subset(inputs),
                    subset(values),
                    subset(expected),
                    [subset(v) for v in peers],
                )
                if other is not None:
                    index = fresh[other]
            search.record(
                "experiment-panel",
                check=name,
                actor=actor,
                size=len(inputs),
                peers=len(peers),
                split=index is not None,
            )
            if index is None:
                return ""
            # Only replicated counterexamples may guide future splits.
            args = inputs[index]
            answer = domain.reference(*deepcopy(args))
            if expected_digest(domain, answer) != expected[index] or await sample(
                (deepcopy(args),)
            ) != (values[index],):
                return
            note = f"Independent counterexample: {domain.function}{args!r} must return {answer!r}. Repair the general rule."
            if len(note.encode()) > 720:
                return
            guard_text(note)
            if self.repairs and actor in {"live", "rebuild"}:
                self.repairs.remember(name, args, expected[index], note)
            if actor == "live" and values not in peers:
                self.history[key] = [*peers[-3:], values]
            search.record("experiment-confirmed", check=name, actor=actor, index=index)
            if (
                domain.share_witness is True
                and revision is not None
                and revision == search.o.ws.revision
                and actor not in {"live", "rebuild", "local", "main"}
            ):
                # Only host data. Neither the worker output nor its private failure
                # message is a source of examples. Revalidate at the point of use.
                self.offers[name, actor] = (
                    domain,
                    revision,
                    digest(source),
                    deepcopy(args),
                    expected[index],
                )
            return note
        except BudgetExceeded:
            raise
        except (
            ValueError,
            TypeError,
            ArithmeticError,
            LookupError,
            RecursionError,
            OSError,
            TimeoutError,
        ):
            return

    async def live(self, search, name, result):
        path = self.domains[name].path
        ws = search.o.ws
        if (
            path not in ws.changed
            or "read" not in search.o.scheduler.nodes["main"].tools
        ):
            return result
        if result.get("ok"):
            self.unverified.add(name)
        target = ws.path(path)
        if (
            target != ws.root / path
            or not target.is_file()
            or target.stat().st_size > 16000
        ):
            return {**result, "swarm_disputed": True}
        data = target.read_bytes()
        if path.endswith(".py"):
            try:
                ast.parse(data.decode())
            except (SyntaxError, ValueError, RecursionError):
                return (
                    {**result, "swarm_disputed": True} if result.get("ok") else result
                )
        revision = ws.revision
        failed = result.get("ok") is False
        note = await self.probe(
            search, name, data.decode(), "live", include_seeds=failed
        )
        if (
            revision != ws.revision
            or target != ws.path(path)
            or not target.is_file()
            or target.stat().st_size > 16000
            or data != target.read_bytes()
        ):
            return {
                "ok": False,
                "swarm_disputed": True,
                "output": "Changed during experiment. Recheck.",
            }
        if self.repairs:
            self.repairs.failed.pop(name, None)
            self.repairs.reasons.pop(name, None)
            # A normal nonzero exit can precede any observable return value.
            # Allow a screened attempt, without manufacturing evidence of a mismatch.
            if note or (
                failed
                and result.get("exit_code", 1) > 0
                and not any(result.get(k) for k in ("timed_out", "denied", "truncated"))
            ):
                from .rebuild import failure_class

                self.repairs.failed[name] = (revision, hashlib.sha256(data).hexdigest())
                self.repairs.reasons[name] = (
                    "independent mismatch" if note else failure_class(result)
                )
        if failed:
            # Preserve public failure flags, including the original ledger and exit code.
            # A diagnostic can never promote the result or turn a failing check green.
            if note:
                self.hints[name] = note
                return {
                    **result,
                    "output": str(result.get("output", ""))[-700:] + "\n" + note,
                }
            return result
        file_hash = hashlib.sha256(data).hexdigest()
        if search.disputed(path, file_hash) and not note:
            return {
                "ok": False,
                "swarm_disputed": True,
                "output": self.hints.get(
                    name,
                    "Previously disputed module unchanged. Repair before retrying.",
                ),
            }
        if note == "":
            self.unverified.discard(name)
            self.hints.pop(name, None)
            return result
        if note is None:
            search.record("experiment-abstain", check=name)
            return {
                **result,
                "swarm_disputed": True,
                "output": str(result.get("output", ""))
                + "\nIndependent experiment inconclusive. Report this limitation.",
            }
        search.mark_disputed(file_hash, path=path)
        self.hints[name] = note
        return {"ok": False, "exit_code": 1, "output": note, "swarm_disputed": True}
