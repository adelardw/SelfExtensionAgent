"""Small, line-anchored proposals. All writes still use the host edit protocol."""

from __future__ import annotations

import re
import textwrap

from pydantic import BaseModel, Field

from src.security.sensitive import guard_text


class Change(BaseModel, extra="forbid"):
    start: int = Field(strict=True, ge=1)
    end: int = Field(strict=True, ge=1)
    lines: list[str] = Field(max_length=80)


class Changes(BaseModel, extra="forbid"):
    edits: list[Change] = Field(min_length=1, max_length=8)

    def apply(self, region):
        original = textwrap.dedent(region.old).split("\n")
        out = []
        pos = 0
        for edit in self.edits:
            if not pos < edit.start <= edit.end <= len(original):
                raise ValueError("Invalid or overlapping replacement")
            if any(set(line) & set("\n\r\x00") for line in edit.lines):
                raise ValueError("Expected physical lines")
            out.extend(original[pos : edit.start - 1])
            out.extend(edit.lines)
            pos = edit.end
        out.extend(original[pos:])
        content = "\n".join(out)
        if len(content.encode()) > 16000:
            raise ValueError("Oversized replacement")
        guard_text(content)
        return region.replacement(content)


def body_only(region, text):
    """Unwrap only a complete outer wrapper. Never take a snippet from prose."""
    match = re.fullmatch(
        r"```(python|py|lean|lean4)?[ \t]*\n([\s\S]*?)\n```", text.strip()
    )
    lean = region.path.endswith(".lean")
    if match and (not match[1] or match[1].startswith("lean") == lean):
        text = match[2]
    if lean:
        text = text.removeprefix(region.prefix)
        text = re.sub(r"^\s*by(?:[ \t]*\n|[ \t]+)", "", text, count=1)
    return text


def numbered(region):
    return {
        str(i): line
        for i, line in enumerate(textwrap.dedent(region.old).split("\n"), 1)
    }


PATCH = (
    "Propose only the changed Python lines in edits. The numbered body starts at 1. "
    "Each edit replaces an inclusive start..end range in the ORIGINAL body, in ascending order, no overlaps. "
    "lines is an array of replacement source lines, one string per line, no numbers. "
    "Copy the relative indentation shown, including nesting. For an insertion include the adjacent line in the replacement. "
    "Preserve correct lines and fix all related defects. Do not copy the header."
)


def permits_tactics(task):
    return not re.search(
        r"(?i)\b(?:avoid|forbid\w*|must use|do not use|banned|only use|"
        r"without (?!admissions\b)|запрещ\w*|нельзя|без|не использ\w*)\b",
        task,
    )


async def local_proof(search, region, task, expected, fragment, name, schema, frontier):
    """Spend the same three recovery slots up front, checking pinned edits only."""
    import asyncio
    from types import SimpleNamespace

    from src.coding.control import Steered

    from .action_policy import Room
    from .failure_feedback import Feedback
    from .swarm_evidence import digest, exact_candidate

    owner = search.o
    ws = owner.ws
    state = search.joint
    if (
        state.local_attempts
        or not permits_tactics(task)
        or not owner.harness.config.get("swarm_methods", True)
        or name not in ws.checks
        or region.path in ws.checks[name][1:]
        or not expected
        or owner.control.version()
        or ws.changed
    ):
        return None
    search.epoch = state.epoch[1]
    if not search.current() or Room.read(owner).seconds < 8:
        return None
    old = region.prefix + region.old
    target = ws.path(region.path)
    if (
        target.is_symlink()
        or target.stat().st_size > 64000
        or ws.file_digest(region.path) != expected
    ):
        return None
    try:
        baseline = search.snapshot()
    except (OSError, ValueError):
        return None
    evidence = Feedback(
        SimpleNamespace(before=target.read_text(), old=old, joint=state), region
    )
    for proposal, method, _ in evidence.tactics():
        if state.local_attempts >= 3 or Room.read(owner).seconds < 8:
            break
        if not search.current() or owner.control.pending:
            raise Steered()
        args = {"path": region.path, "old": old, "new": proposal}
        region.validate(args)
        turn = schema.model_validate({"action": "tool", "tool": "edit", "args": args})
        if not frontier.allowed(turn):
            continue
        source = exact_candidate(ws, region.path, expected, args, fragment)
        state.local_attempts += 1
        try:
            async with asyncio.timeout(6):
                result = await owner.control.call(
                    lambda source=source: ws.preview_candidate(
                        name, region.path, source, expected=expected
                    )
                )
        except TimeoutError:
            search.record("local-proof", method=method, outcome="timeout")
            if search.snapshot() != baseline or not search.current():
                raise Steered()
            return None
        if (
            not search.current()
            or owner.control.pending
            or search.snapshot() != baseline
            or ws.file_digest(region.path) != expected
        ):
            raise Steered()
        complete = (
            not any(result.get(key) for key in ("denied", "timed_out", "truncated"))
            and result.get("exit_code", 0) != -1
        )
        ok = complete and result.get("ok") is True and result.get("exit_code", 0) == 0
        search.record(
            "local-proof",
            method=method,
            outcome="passed" if ok else "failed" if complete else "incomplete",
        )
        if not complete:
            break
        if ok:
            search.mark_disputed(digest(source), path=region.path)
            return turn
        state.failed_tactics.append(proposal.removeprefix(region.prefix).strip())
    return None


def loop_invariants(body):
    """Report loop-carried assignments that cannot distinguish inner positions.

    A hypothesis only. Never rewrite a variable or infer an expected output.
    """
    import ast

    if len(body) > 5000:
        return []
    try:
        tree = ast.parse(textwrap.dedent(body))
    except (SyntaxError, ValueError, RecursionError):
        return []
    observations = []
    for outer in ast.walk(tree):
        if not isinstance(outer, ast.For) or not isinstance(outer.target, ast.Name):
            continue
        i = outer.target.id
        initialized = set()
        for inner in outer.body:
            if isinstance(inner, ast.Assign) and isinstance(inner.value, ast.Constant):
                initialized.update(
                    t.id for t in inner.targets if isinstance(t, ast.Name)
                )
            if not isinstance(inner, ast.For) or not isinstance(inner.target, ast.Name):
                continue
            j = inner.target.id
            if i == j:
                continue
            for guard in inner.body:
                if not isinstance(guard, ast.If) or not isinstance(
                    guard.test, ast.Compare
                ):
                    continue
                indices = {
                    n.id
                    for item in ast.walk(guard.test)
                    if isinstance(item, ast.Subscript)
                    for n in ast.walk(item.slice)
                    if isinstance(n, ast.Name)
                }
                if not {i, j} <= indices:
                    continue
                for stmt in guard.body:
                    if (
                        isinstance(stmt, ast.Assign)
                        and isinstance(stmt.value, ast.Name)
                        and stmt.value.id == i
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and stmt.targets[0].id in initialized
                    ):
                        observations.append(
                            {
                                "line": stmt.lineno,
                                "state": stmt.targets[0].id,
                                "stored_outer": i,
                                "varying_inner": j,
                            }
                        )
                        if len(observations) == 3:
                            return observations
    return observations


def edit_format(region, invalid, retry, *, patch_enabled=False):
    """Prefer the simple schema. Change representation once, then fall back."""
    use_patch = (
        patch_enabled
        and not retry
        and region.path.endswith(".py")
        and len(region.old.splitlines()) >= 10
    )
    if use_patch:
        return "patch" if not invalid else "body" if invalid == 1 else "lines"
    return "lines" if invalid == 1 else "body"
