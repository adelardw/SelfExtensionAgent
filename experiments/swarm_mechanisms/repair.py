"""Diagnostic-only proposals. No writes or execution capability in the proposal rules."""

import ast
import re
from collections import deque


def typo(source, feedback):
    """Replace a unique Name load only with a nearby local declared in this module."""
    m = re.search(
        r"NameError: name '([a-zA-Z]\w*)' is not defined\. Did you mean: '([a-zA-Z]\w*)'\?",
        feedback,
    )
    if not m:
        return
    old, new = m.groups()
    if old == new or not old.isascii() or not new.isascii():
        return
    if not any(
        len(a) == len(b) + 1 and any(a[:i] + a[i + 1 :] == b for i in range(len(a)))
        for a, b in [(old, new), (new, old)]
    ):
        return
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return
    loads = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id == old and isinstance(n.ctx, ast.Load)
    ]
    if len(loads) != 1:
        return
    node = loads[0]
    funcs = [
        f
        for f in ast.walk(tree)
        if isinstance(f, ast.FunctionDef) and node in ast.walk(f)
    ]
    if len(funcs) != 1:
        return
    f = funcs[0]
    if any(
        isinstance(n, (ast.Lambda, ast.ClassDef, ast.AsyncFunctionDef, ast.FunctionDef))
        and n is not f
        for n in ast.walk(f)
    ):
        return
    if not any(
        isinstance(n, ast.Name)
        and n.id == new
        and isinstance(n.ctx, ast.Store)
        and n.lineno < node.lineno
        for n in ast.walk(f)
    ):
        return
    lines = source.encode().splitlines(keepends=True)
    line = lines[node.lineno - 1]
    if line[node.col_offset : node.end_col_offset] != old.encode():
        return
    lines[node.lineno - 1] = (
        line[: node.col_offset] + new.encode() + line[node.end_col_offset :]
    )
    yield "name-suggestion", b"".join(lines).decode()


def tactics(source, feedback, offset):
    """Keep the original witness, never add imports, declarations or assumptions."""
    lines = source.splitlines(keepends=True)
    m = re.search(r"Final\.lean:(\d+):\d+: error: ([^\n]*)", feedback)
    if not m:
        return
    index = int(m[1]) - 1 - offset
    if not 0 <= index < len(lines):
        return
    line = lines[index]
    indent = line[: len(line) - len(line.lstrip(" "))]
    stripped = line.strip()
    if len(indent) < 2 or not stripped or "--" in stripped or "/-" in stripped:
        return

    def replace(text):
        return "".join(
            lines[:index]
            + ([indent + text + "\n"] if text else [])
            + lines[index + 1 :]
        )

    if "unknown tactic" in m[2] and stripped.startswith("use "):
        yield (
            "witness-constructor",
            replace("refine ⟨" + stripped[4:].strip() + ", ?_⟩"),
        )
    if "Invalid simp theorem" in m[2] and stripped.startswith("simp only ["):
        yield "drop-invalid-simp", replace("")
    if "No goals to be solved" in m[2]:
        yield "remove-finished-suffix", "".join(lines[:index])
    if "failed to unfold" in m[2] and stripped.startswith("unfold "):
        yield "simplify-goal", "".join(lines[:index]) + indent + "simp_all\n"
    if stripped.startswith("rw [") and ("rewrite" in feedback or "pattern" in feedback):
        yield "reduce-before-rewrite", replace("dsimp only\n" + indent + stripped)
    if (
        "type mismatch" in feedback.lower()
        and "Bool" in feedback
        and "Prop" in feedback
    ) or ("Tactic `rfl` failed" in feedback and "&&" in feedback):
        for i, s in enumerate(lines):
            if s.lstrip().startswith("refine ⟨fun ") and " ∧ " in s and "--" not in s:
                yield (
                    "boolean-connective",
                    "".join(lines[:i] + [s.replace(" ∧ ", " && ")] + lines[i + 1 :]),
                )


async def search(source, verify, *, lean_offset=None, max_checks=4):
    """Re-check the saved submission first and cap additional public invocations."""
    if type(max_checks) is not int or not 0 <= max_checks <= 4:
        raise ValueError("Check limit")
    queue = deque([(source, [])])
    seen = set()
    trials = []
    while queue and len(trials) <= max_checks:
        code, path = queue.popleft()
        if code in seen:
            continue
        seen.add(code)
        check = await verify(code)
        if type(check.get("ok")) is not bool:
            raise RuntimeError("Unknown verification outcome")
        message = check.get("output", "")
        if re.search(
            r"timed out|timeout expired|sandbox unavailable", message, re.IGNORECASE
        ):
            raise RuntimeError("Inconclusive sandbox")
        trials.append({"path": path, "pass": check["ok"]})
        if check["ok"]:
            return code, trials
        proposals = (
            typo(code, message)
            if lean_offset is None
            else tactics(code, message, lean_offset)
        )
        for label, text in proposals:
            if len(text.encode()) <= 16000 and text not in seen:
                queue.append((text, path + [label]))
    return None, trials
