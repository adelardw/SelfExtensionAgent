"""Private, bounded observations for a single task revision. Never an acceptance oracle."""

from __future__ import annotations

import ast
import re
import textwrap
from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    total: int
    failed: frozenset[str]
    deselected: int
    cases: frozenset[str] | None = None

    def compatible(self, other):
        return (self.total, self.deselected, self.cases) == (
            other.total,
            other.deselected,
            other.cases,
        )


def sample(output, *, passed):
    """Recognize only a complete, unambiguous pytest summary. Treat logs as data."""
    # Stable replay logs redact elapsed time only. Keep the rest of the grammar strict.
    lines = [
        re.sub(r" in <duration>(?=[ =]*$)", " in 0s", line)
        for line in output[-12000:].splitlines()
    ]
    summaries = [
        line.strip().strip("= ")
        for line in lines
        if re.search(
            r"\b\d+ (?:failed|passed|skipped|errors?|xfailed)\b.* in [\d.]+s", line
        )
    ]
    if len(summaries) != 1:
        return None
    match = re.fullmatch(
        r"(?:(\d{1,6}) failed(?:, (\d{1,6}) passed)?|(\d{1,6}) passed)"
        r"(?:, (\d{1,6}) deselected)?(?:, \d{1,6} warnings?)? in [\d.]+s(?: \([\d:]+\))?",
        summaries[0],
    )
    if not match or bool(match[3]) != passed:
        return None
    failed = [
        line[7:].split(" - ", 1)[0].strip()
        for line in lines
        if line.startswith("FAILED ")
    ]
    if (
        len(failed) != int(match[1] or 0)
        or len(failed) > 64
        or len(set(failed)) != len(failed)
        or any("::" not in name or "..." in name or len(name) > 240 for name in failed)
    ):
        return None
    total = sum(int(n or 0) for n in match.groups()[:3])
    if not total or (not passed and not failed):
        return None
    return Sample(total, frozenset(failed), int(match[4] or 0))


def measurement(result):
    """Structured cases are supplied by the verifier, never parsed from candidate stdout."""
    if (
        any(result.get(k) for k in ("timed_out", "truncated", "denied"))
        or result.get("exit_code") == -1
    ):
        return None
    if "case_outcomes" not in result:
        return sample(str(result.get("output", "")), passed=result.get("ok") is True)
    cases = result["case_outcomes"]
    if (
        type(cases) is not dict
        or not 1 <= len(cases) <= 64
        or any(
            type(k) is not str
            or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}", k)
            or type(v) is not bool
            for k, v in cases.items()
        )
        or result.get("ok") is not all(cases.values())
        or result["ok"]
        and result.get("exit_code", 0) != 0
    ):
        return None
    return Sample(
        len(cases), frozenset(k for k, v in cases.items() if not v), 0, frozenset(cases)
    )


def compose(original, first, second):
    """Union of disjoint edits to aligned statements. Never merge lines by guesswork."""
    if max(len(x.encode()) for x in (original, first, second)) > 5000:
        return None

    def layout(body):
        tree = ast.parse(textwrap.dedent(body))
        if not tree.body or sum(1 for _ in ast.walk(tree)) > 700:
            raise ValueError
        statements = tree.body
        spans = []
        end = 0
        lines = body.splitlines(keepends=True)
        for node in statements:
            if (
                node.lineno <= end
                or node.col_offset
                or getattr(node, "decorator_list", ())
            ):
                raise ValueError
            spans.append((node.lineno - 1, node.end_lineno, ast.dump(node)))
            end = node.end_lineno
        return lines, spans

    try:
        lines, base = layout(original)
        changes = {}
        for variant in (first, second):
            other, spans = layout(variant)
            if len(base) != len(spans):
                return None
            added = False
            for (lo, hi, before), (start, stop, after) in zip(base, spans, strict=True):
                if before == after:
                    continue
                if lo in changes:
                    return None
                added = True
                replacement = "".join(other[start:stop]).rstrip("\n")
                changes[lo] = (
                    hi,
                    replacement + ("\n" if lines[hi - 1].endswith("\n") else ""),
                )
            if not added:
                return None
        for start, (end, code) in sorted(changes.items(), reverse=True):
            lines[start:end] = [code]
        combined = "".join(lines)
        layout(combined)
        return combined
    except (SyntaxError, ValueError, RecursionError):
        return None


def changed_coverage(result, baseline):
    """Report only a visible mismatch in pytest, not silence from other verifiers."""
    if result.get("ok") is not True:
        return False
    output = str(result.get("output", ""))
    row = measurement(result)
    if baseline.cases is not None and not row:
        return True
    if row:
        return not baseline.compatible(row)
    # A formerly failing test can silently become skipped or xfailed.
    return bool(
        re.search(
            r"(?m)^[= ]*\d+ (?:passed|skipped|xfailed|deselected)\b[^\n]* in [\d.]+s",
            output[-12000:],
        )
    )


class Ledger:
    """Compare only repeated executions of one registered check in the same search."""

    def __init__(self):
        self.baseline = {}
        self.rows = {}
        self.unstable = set()
        self.conflicts = set()

    def observe(self, source, check, result):
        if (
            any(result.get(f) for f in ("timed_out", "denied", "truncated"))
            or result.get("exit_code") == -1
        ):
            return None
        row = measurement(result)
        if not row and "case_outcomes" in result:
            self.unstable.add(check)
        if not row:
            return None
        base = self.baseline.setdefault(check, row)
        bucket = self.rows.setdefault(source, {})
        if check in bucket and bucket[check] != row:
            self.conflicts.add((source, check))
        if not base.compatible(row) or (source, check) in self.conflicts:
            self.unstable.add(check)
        bucket[check] = row
        return row

    def summary(self, source):
        data = []
        for check, row in self.rows.get(source, {}).items():
            if check in self.unstable:
                continue
            base = self.baseline[check]
            fixed = base.failed - row.failed
            regressions = row.failed - base.failed
            counts = {
                "fixed": len(fixed),
                "new_failures": len(regressions),
                "remaining": len(row.failed),
            }
            if fixed or regressions:
                data.append(counts)
        return data[:3]

    def delta(self, source, check):
        base = self.baseline.get(check)
        row = self.rows.get(source, {}).get(check)
        if not base or not row or check in self.unstable or not base.compatible(row):
            return "unknown"
        if row.failed - base.failed:
            return "regression"
        if not row.failed:
            return "passed"
        return "fewer_failures" if row.failed < base.failed else "stalled"

    def peers(self, source, check):
        if check in self.unstable or check not in self.rows.get(source, {}):
            return
        a = self.rows[source][check].failed
        # A and B have different remaining failures. Prefer the least overlap.
        if not a:
            return
        candidates = []
        for other, rows in self.rows.items():
            if check not in rows or other == source:
                continue
            b = rows[check].failed
            if a - b and b - a:
                candidates.append((len(a & b), len(b), other))
        for _, _, other in sorted(candidates, key=lambda x: x[:2])[:3]:
            yield other


def combine_subtrees(original, first, second):
    """Three-way AST merge at non-overlapping child positions, for a new preview only.

    Do not merge list insertions, ambiguous positions, shared edits, or competing
    replacements. Reparse and compare to reject precedence and scope changes.
    """

    # Unparsing drops comments, including directives. Keep those drafts intact.
    if any("#" in text for text in (original, first, second)):
        return None

    def equal(x, y):
        if type(x) is not type(y):
            return False
        if isinstance(x, ast.AST):
            return ast.dump(x) == ast.dump(y)
        if isinstance(x, list):
            return len(x) == len(y) and all(
                equal(a, b) for a, b in zip(x, y, strict=True)
            )
        return x == y

    def merge(base, left, right):
        if equal(base, left):
            return right
        if equal(base, right):
            return left
        if (
            type(base) is not type(left)
            or type(base) is not type(right)
            or equal(left, right)
        ):
            raise ValueError
        if isinstance(base, list):
            return [merge(a, b, c) for a, b, c in zip(base, left, right, strict=True)]
        if not isinstance(base, ast.AST):
            raise TypeError
        # Both parents changed this node. Only descend into corresponding
        # child trees. Never combine a field rename with an argument change.
        for key, x in ast.iter_fields(base):
            b, c = getattr(left, key), getattr(right, key)
            if not isinstance(x, (ast.AST, list)) and (
                not equal(x, b) or not equal(x, c)
            ):
                raise ValueError
            setattr(base, key, merge(x, b, c))
        return base

    if max(len(x.encode()) for x in (original, first, second)) > 5000:
        return None
    try:
        trees = [ast.parse(textwrap.dedent(x)) for x in (original, first, second)]
        for t in trees:
            if (
                not t.body
                or sum(1 for _ in ast.walk(t)) > 500
                or any(
                    isinstance(
                        n,
                        (
                            ast.ClassDef,
                            ast.FunctionDef,
                            ast.AsyncFunctionDef,
                            ast.Import,
                            ast.ImportFrom,
                        ),
                    )
                    for n in ast.walk(t)
                )
            ):
                return None
        if any(equal(trees[0], x) for x in trees[1:]):
            return None
        result = merge(*trees)
        code = ast.unparse(result)
        if not equal(result, ast.parse(code)):
            return None
        indent = re.match(r"[ \t]*", original.lstrip("\n"))[0]
        body = textwrap.indent(code, indent)
        return body if len(body.encode()) <= 5000 else None
    except (TypeError, ValueError, SyntaxError, RecursionError, OverflowError):
        return None
