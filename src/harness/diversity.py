"""Per-edit strategy diversity. Only host observations enter the controller."""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from dataclasses import replace

from .failure_feedback import symptom
from .probes import NAME, Law, compile_laws


def examples(task, laws):
    """Fill unused probe slots from explicit equations for declared functions."""
    from .refutation import bounded

    if len(laws) >= 6 or len(task) > 6000:
        return laws
    declared = set(re.findall(r"(?m)^\s*def " + NAME + r"\(", task))
    if not declared:
        return laws
    known = [law for law in laws if law.kind == "example"]
    pending = []
    conflicts = set()
    for line in task.splitlines():
        # Only a complete call and literal result. Never interpret model code,
        # doctest output on the following line or prose as a binding check.
        if len(line) > 320:
            continue
        match = re.fullmatch(
            r"(?:>>> )?(" + NAME + r"\(.*\))\s*(?:==>|->|==)\s*(.+)", line.strip()
        )
        if not match or match[2] not in declared:
            continue
        try:
            call = ast.parse(match[1], mode="eval").body
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.func.id != match[2]
                or call.keywords
                or "#" in line
            ):
                continue
            args = [ast.literal_eval(a) for a in call.args]
            answer = ast.literal_eval(match[3])
        except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
            continue
        if not bounded(args) or not bounded(answer):
            continue
        # No executable or non-UTF8 literals, even if they parse as Python.
        try:
            json.dumps([args, answer], ensure_ascii=False).encode()
        except UnicodeError:
            continue
        name = (match[2],)
        duplicate = False
        for other in known + pending:
            if other.names == name and other.inputs[0][0] == args:
                duplicate = True
                if other.inputs[0][1] != answer:
                    conflicts.add(name)
        if not duplicate:
            pending.append(Law("example", name, ([args, answer],)))
    return (*laws, *(p for p in pending if p.names not in conflicts))[:6]


def contract(task, enabled):
    laws = compile_laws(task)
    return examples(task, laws) if enabled else laws


def matrix(checks, rows, evidence=None):
    """Stable public order. Do not equate missing, extra or conflicting labels with failures."""
    if not checks or len(checks) != len(set(checks)):
        return {}
    ledger = getattr(evidence, "ledger", None)
    if ledger and ledger.unstable.intersection(checks):
        return {}
    invalid = getattr(evidence, "incomplete", ())
    labels = set(checks)
    return {
        src: tuple(k in ok for k in checks)
        for src, (ok, bad) in rows.items()
        if src not in invalid and not ok & bad and ok | bad == labels
    }


def order(checks, observations):
    """Maximize separated pairs first, then prior failures. Stable ties."""
    n = len(observations)
    counts = [
        sum(not row[i] for row in observations.values()) for i in range(len(checks))
    ]
    ranks = [(v * (n - v), v) for v in counts]
    return [
        checks[i]
        for i in sorted(range(len(checks)), key=ranks.__getitem__, reverse=True)
    ]


def alignment(checks, rows, source):
    """Resolve indices locally. No logs, task text or peer implementation."""
    row = rows.get(source)
    if not row or all(row):
        return None
    if len(row) <= 8 and all(
        isinstance(k, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", k) for k in checks
    ):
        return {
            "checks": dict(
                zip(checks, ("pass" if x else "fail" for x in row), strict=True)
            )
        }
    return {
        "count": len(row),
        "failed_indices_first_8": [i for i, x in enumerate(row) if not x][:8],
    }


METHODS = {
    "trace": "Locate the first wrong operation. Trace a minimal input through the fix and preserve passing behavior.",
    "boundary": "Partition the legal input domain. Check empty, singleton and transition cases before the general case.",
    "invariant": "Derive the invariant from the specification. Verify it independently at initialization, each transition and exit.",
    "reference": "Derive a simple independent reference on a small example. Cross-check an efficient implementation against it.",
    "numeric": "Derive dimensions, ranges and normalization. Compare a hand-computed small example and a limiting case.",
    "typed": "Match each input, return type and failure path to the declared API. Audit a non-default invocation.",
    "backward": "Work backwards from the goal using available lemmas. Check all remaining goals.",
    "structural": "Decompose the inductive data. Check base and successor cases separately, including binder dependencies.",
    "rewrite": "Normalize both sides by definitions and established rewrite rules. Check intermediate types.",
}


class Portfolio:
    """One local strategy history per revision. No raw text or cross-run learning."""

    def __init__(self):
        self.used = Counter()
        self.last = {}

    def choose(self, path, error, role, occupied, retry=False):
        kind = symptom(error, path.endswith(".lean"))["kind"]
        if path.endswith(".lean"):
            menu = ("backward", "structural", "rewrite")
        elif kind in {"shape", "numeric"}:
            menu = ("numeric", "reference", "boundary", "invariant")
        elif kind in {"api", "syntax", "types", "scope"}:
            menu = ("typed", "trace", "boundary", "reference")
        else:
            menu = (
                ("boundary", "trace", "invariant", "reference")
                if kind == "boundary"
                else ("trace", "invariant", "boundary", "reference")
            )
        blind = role in {"reason", "implement"}
        if blind:
            menu = menu[1:] + menu[:1]
        method = min(
            menu,
            key=lambda m: (
                m in occupied,
                self.used[kind, m],
                retry and m == self.last.get(role),
            ),
        )
        self.last[role] = method
        self.used[kind, method] += 1
        return method

    def worker(self, search, anchor, job, occupied):
        method = self.choose(search.path, anchor.error, job.role, occupied, True)
        occupied.add(method)
        packet = dict(job.context)
        issues = dict(packet.get("possible_issues", {}))
        form = "diagnostic"
        if job.role in {"reason", "implement"}:
            # Drop the common diagnosis before the model sees the problem.
            for k in ("draft", "failure"):
                packet.pop(k, None)
            for k in ("observed_failure", "focus", "avoid"):
                issues.pop(k, None)
            form = "contract"
        else:
            rows = matrix(search.checks, search.contract_checks, search.evidence)
            board = alignment(search.checks, rows, anchor.source)
            if board:
                issues["registered"] = board
                form = "table" if "checks" in board else "indices"
                peer = issues.get("peer_evidence", {})
                if "peer_passes" in peer and form == "table":
                    # Preserve sparse evidence, never fill in omitted peer results.
                    labels = {i: "reuse" for i in peer["peer_passes"]}
                    labels.update({i: "keep" for i in peer["preserve"]})
                    issues["peer_evidence"] = {
                        k: v
                        for k, v in peer.items()
                        if k not in {"peer_passes", "preserve"}
                    }
                    issues["peer_evidence"]["by_check"] = {
                        search.checks[i]: labels[i] for i in sorted(labels)
                    }
        if issues:
            packet["possible_issues"] = issues
        else:
            packet.pop("possible_issues", None)
        search.record("diverse-plan", role=job.role, method=method, representation=form)
        return replace(
            job, context=packet, instruction=job.instruction + " " + METHODS[method]
        )

    def owner(self, path, context, retry, record):
        failure = context.get("active_failure") or {}
        output = (
            failure.get("output", "")
            if failure.get("status") == "observed_failure"
            else ""
        )
        method = self.choose(path, str(output), "owner", set(), retry)
        clue = symptom(str(output), path.endswith(".lean")) if output else {}
        form = "goal" if path.endswith(".lean") else "source"
        if "actual" in clue or "unequal" in clue:
            form = "numeric"
        record("diverse-plan", role="owner", method=method, representation=form)
        return METHODS[method], clue if form == "numeric" else {}
