"""Task-local, bounded experiments. Only the host can accept an artifact."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass

from .probes import Law
from .recovery import fingerprint


def experiments(laws, round_index):
    """Deduce new inputs from explicit laws only. Never copy candidate strings."""
    plans = []
    for law in laws:
        if law.kind == "roundtrip":
            pair = isinstance(law.inputs[1][0], tuple)
            # Vary lengths, repetition and boundary characters in separate tests.
            atoms = ["\t", "\r", "\x00", "🙂", "%2B", "|"]
            for i in range(3):
                x = atoms[round_index * 3 + i]
                data = [x, "", x] if i == 0 else [x] if i == 1 else ["a", x, "a", ""]
                if pair:
                    data = list(zip(data, reversed(data)))
                plans.append(Law(law.kind, law.names, (data,)))
        elif law.kind in {"transform_batch", "predict_batch", "first", "smallest"}:
            for i in range(3):
                d = (1, 3, 5, 2, 4, 7)[3 * round_index + i]
                low = [-2.0] * d
                high = [float(2**j) for j in range(d)]
                x = (
                    [low, low, low]
                    if law.kind in {"first", "smallest"}
                    else [low, high, [0.0] * d]
                )
                z = [high, low, high, [12.0] * d]
                plans.append(Law(law.kind, law.names, ((x, [41, -8, 17], z),)))
    return tuple(plans)


@dataclass(frozen=True)
class Focus:
    targets: tuple[str, ...]
    request: str
    reset: bool = False


def diagnosis(plans, rows):
    """Maximize observed separated pairs. Missing observations cannot vote."""
    valid = [r for r in rows if r is not None]
    ranked = []
    for law in plans:
        yes = sum(law.label in r.passed for r in valid)
        no = sum(law.label in r.failed for r in valid)
        if no:
            ranked.append((yes * no, no, law))
    return max(ranked, key=lambda x: x[:2], default=None)


class Inquiry:
    """Two rounds, up to three distinct already checked candidates per round."""

    def __init__(self, laws, run, events):
        self.laws = laws
        self.run = run
        self.events = events
        self.round = 0
        self.cache = {}
        self.memory = {}
        self.calls = 0
        self.preferred = None

    async def observe(self, source, plans, current):
        key = (fingerprint(source), tuple(p.label for p in plans))
        if key not in self.cache:
            if self.calls >= 10 or not current():
                return None
            self.calls += 1
            r = await self.run(source, plans)
            if not current():
                return None
            # A malformed report must never trigger a topology change.
            labels = {p.label for p in plans}
            if r and (r.passed & r.failed or r.passed | r.failed != labels):
                raise ValueError("invalid experiment receipt")
            self.cache[key] = r
        return self.cache[key]

    async def regressions(self, source, current):
        if not self.memory:
            return ()
        result = await self.observe(source, tuple(self.memory.values()), current)
        if result is None:
            self.events.append({"kind": "inconclusive", "digest": fingerprint(source)})
            return None
        return tuple(sorted(result.failed))

    async def decide(self, best, others, current):
        self.preferred = None
        if self.round >= 2 or not self.run or not current():
            return None
        pool = {}
        for ev in [best, *reversed(others)]:
            s = ev.candidate.source
            if len(pool) == 3:
                break
            if not s.strip() or len(s.encode()) > 16000:
                continue
            try:
                tree = ast.parse(s)
            except (ValueError, SyntaxError, RecursionError):
                continue
            if any(isinstance(n, ast.FunctionDef) for n in tree.body):
                pool[fingerprint(s)] = s
        if not pool:
            return None
        head = fingerprint(best.candidate.source)
        if head not in pool:
            return None
        chosen = sorted(self.laws, key=lambda law: law.label not in best.failed)
        options = experiments(chosen, self.round)
        if not options:
            return None
        # Interleave families so one relation cannot consume the whole panel.
        plans = tuple(
            dict.fromkeys(
                [p.label for p in (*options[::3], *options[1::3], *options[2::3])]
            )
        )[:6]
        by_id = {p.label: p for p in options}
        panel = tuple(by_id[k] for k in plans)
        self.round += 1
        rows = []
        for s in pool.values():
            if not current():
                return None
            rows.append(await self.observe(s, panel, current))
        if not current():
            return None
        result = diagnosis(panel, rows)
        event = {
            "kind": "experiment",
            "panel": list(plans),
            "pool": list(pool),
            "observed": sum(r is not None for r in rows),
            "calls": self.calls,
        }
        self.events.append(event)
        if rows[0] is None or not result:
            event["gap"] = "inconclusive" if rows[0] is None else "no_witness"
            return None
        separated, failures, law = result
        self.memory[law.label] = law
        event.update(
            selected=law.label,
            separated=separated,
            failures=failures,
            failed=[
                k
                for k, r in zip(pool, rows, strict=True)
                if r and law.label in r.failed
            ],
        )
        sample = json.dumps(law.inputs[0], ensure_ascii=True, separators=(",", ":"))[
            :240
        ]
        if law.label in rows[0].failed:
            for digest, r in zip(pool, rows, strict=True):
                if r and law.label in r.passed:
                    self.preferred = digest
                    break
            event["gap"] = "boundary" if separated else "common_failure"
            return Focus(
                law.names,
                f"{law.kind} fails on {sample}. Recheck the contract for {', '.join(law.names)}.",
                not separated,
            )
        event["gap"] = "other_component"
        return Focus(
            (),
            f"Preserve {law.kind} for {', '.join(law.names)} at {sample}. Investigate the remaining failure.",
            True,
        )


def isolate(baseline, joint, singles):
    """Measured single-edit effects only. The same receipt must distinguish them."""
    if not joint or len(singles) < 2:
        return None
    for target, ev in singles.items():
        lost = baseline.passed & joint.failed & ev.failed
        for other, control in singles.items():
            overlap = lost & control.passed
            if target != other and overlap:
                return Focus(
                    (target,),
                    f"Changing {target} alone loses a previously passing check. The {other} edit alone preserves it. Keep that interface.",
                )
    # Partial credit for incomplete artifacts cannot certify a composition.
    shared = set.intersection(*(set(ev.passed) for ev in singles.values()))
    if shared & joint.failed:
        return Focus(
            (),
            "Each edit alone preserves a check that fails only in combination. Reconcile interfaces in one complete artifact.",
        )
    return None


def interfaces(source, task):
    """Check explicit plain Python headers. Offer a positional alias repair for review.

    Use a local assignment so the body and nested scopes are untouched. A new
    name must be fresh. This is a proposal, never a proof of equivalence.
    """
    import re

    rows = re.findall(
        r"(?m)^[ \t]*def ([A-Za-z_]\w{0,55})\(([A-Za-z_][\w ,]{0,150})\)(?=[ \t:.]|$)",
        task[:16000],
    )
    if not rows or len(rows) > 8 or len(dict(rows)) != len(rows):
        return (), None
    try:
        tree = ast.parse(source)
        failed = []
        changed = False
        for name, signature in rows:
            expected = [s.strip() for s in signature.rstrip(", ").split(",")]
            if len(set(expected)) != len(expected) or not all(
                s.isidentifier() for s in expected
            ):
                continue
            nodes = [
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == name
            ]
            if len(nodes) != 1:
                failed.append(f"def {name}({signature})")
                continue
            node = nodes[0]
            args = node.args
            actual = [a.arg for a in args.args]
            if actual == expected and not args.posonlyargs:
                continue
            failed.append(f"def {name}({signature})")
            if (
                node.decorator_list
                or args.posonlyargs
                or args.kwonlyargs
                or args.vararg
                or args.kwarg
                or args.defaults
                or len(actual) != len(expected)
            ):
                continue
            edits = [
                (a, b) for a, b in zip(args.args, expected, strict=True) if a.arg != b
            ]
            if any(
                re.search(r"\b" + re.escape(new) + r"\b", source) for _, new in edits
            ):
                continue
            aliases = []
            for arg, new in edits:
                aliases.append(ast.parse(f"{arg.arg} = {new}").body[0])
                arg.arg = new
            i = int(ast.get_docstring(node) is not None)
            node.body[i:i] = aliases
            changed = True
        if changed:
            candidate = ast.unparse(tree)
            compile(candidate, "<proposal>", "exec")
            return tuple(failed), candidate
        return tuple(failed), None
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return (), None
