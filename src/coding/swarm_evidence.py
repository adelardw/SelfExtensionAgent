"""Local ranking for checked alternatives. Scores are hints, never acceptance."""

from __future__ import annotations

import ast
import re
from collections import Counter

from .swarm_context import excerpt
from .swarm_contracts import contract_risks, warnings


def diagnostic_rank(checks, message):
    """Prefer progress through the registered suite, then comparable numeric feedback."""
    score = re.search(
        r"(?im)^\s*(?:accuracy|score)\s*[:= ]\s*(0(?:\.\d+)?|1(?:\.0+)?)\s*$", message
    )
    tests = re.search(r"\b(\d+) passed\b", message)
    syntax = bool(
        re.search(
            r"\b(SyntaxError|IndentationError|unexpected token|invalid syntax)\b",
            message,
        )
    )
    runtime = bool(
        re.search(
            r"\b(NameError|TypeError|ImportError|AttributeError|IndexError|KeyError)\b",
            message,
        )
    )
    return (
        checks,
        not syntax,
        not runtime,
        int(tests[1][:8]) if tests else 0,
        float(score[1]) if score else -1,
    )


def python_risks(source, task):
    """A small linter for claims in the task. Warnings must be reviewed in context."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    query = task.casefold()
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    strings = [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    calls = attrs | names
    notes = warnings(contract_risks(tree, query))
    if (
        "ascii" in query
        and (
            calls & {"isdigit", "isdecimal", "isnumeric"}
            or any(r"\d" in s for s in strings)
        )
        and not calls & {"isascii", "ASCII"}
    ):
        notes.append(
            "Unicode digits can pass digit predicates and regex \\d. Verify ASCII restrictions."
        )
    if (
        "bool" in query
        and "isinstance" in names
        and "int" in names
        and "bool" not in names
    ):
        notes.append(
            "bool is a subclass of int. Check the type contract before accepting integers."
        )
    if (
        ("url" in query or "query string" in query)
        and "join" in attrs
        and "&" in strings
        and not calls & {"quote", "quote_plus", "urlencode"}
    ):
        notes.append(
            "Raw URL concatenation may change the meaning of reserved characters. Use a standard encoder."
        )
    if "groups" in attrs and any(re.search(r"\)[*+]", s) for s in strings):
        notes.append(
            "A repeated capture group retains the last occurrence. Check missing and repeated fields."
        )
    if (
        "duplicate" in query
        and "headers" in attrs
        and "get" in attrs
        and not calls & {"getlist", "get_all", "get_list", "multi_items", "raw"}
    ):
        notes.append(
            "A mapping lookup can join multiple header values. Check multiplicity before parsing."
        )
    if "date" in query and "timezone" in query and "strptime" in attrs:
        notes.append(
            "Check timezone awareness after parsing and the specified rounding for past dates."
        )
    if (
        "float" in names
        and "int" in names
        and re.search(r"\b(cap|clamp|unsigned)\b", query)
    ):
        notes.append(
            "Large integers may overflow or lose precision when cast to float. Check exact bounds."
        )
    if re.search(r"\breturn (?:a )?new\b", query):
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            params = {
                arg.arg
                for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)
            }
            if any(
                isinstance(n, ast.Return)
                and isinstance(n.value, ast.Name)
                and n.value.id in params
                for n in ast.walk(fn)
            ):
                notes.append(
                    "Check object identity on early returns. The contract may require a new object."
                )
                break
    if "one-pass" in query and "len" in names:
        notes.append("Verify no iterator is counted, indexed or consumed twice.")
    return notes[:4]


def interface_examples(text, limit=1200):
    """Surface imports and executable examples, not environment setup or sample answers."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return ""
    lines = text.splitlines()
    result = []
    for node in tree.body:
        if (
            isinstance(node, (ast.Import, ast.ImportFrom, ast.Assert))
            and node.end_lineno == node.lineno
            and 1 <= node.lineno <= len(lines)
            and len(lines[node.lineno - 1]) <= 200
        ):
            result.append(lines[node.lineno - 1])
    return excerpt("\n".join(result), limit)


def lean_body(task, target, editing):
    """Full files and replacements with arbitrary surrounding code are never rewritten as tactics."""
    return (
        not editing
        and not target.endswith(".lean")
        and "lean" in task.lower()
        and ":= by" in task
        and re.search(r"\b(?:tactics?|proof)\s+body\b", task, re.IGNORECASE) is not None
    )


def indent_proof(text):
    """Correct a provider dropping the initial spaces on a tactic block."""
    lines = text.strip("\n").splitlines()
    if not lines or not lines[0].strip():
        return text
    indentation = min(
        len(line) - len(line.lstrip(" ")) for line in lines if line.strip()
    )
    if indentation >= 2:
        return text
    return (
        "\n".join(
            " " * (2 - indentation) + line if line.strip() else "" for line in lines
        )
        + "\n"
    )


_IDENT = r"[A-Za-z_][A-Za-z0-9_']*"
_RULE = re.compile(rf"(?m)^(?:theorem|lemma) ({_IDENT}(?:\.{_IDENT})*)(?=\s)")


def lean_binders(header):
    args = []
    rest = header.strip()
    while rest and rest[0] in "({":
        stack = []
        for end, char in enumerate(rest):
            if char in "({":
                stack.append(")" if char == "(" else "}")
            elif char in ")}":
                if not stack or stack.pop() != char:
                    end = -1
                    break
                if not stack:
                    break
        if end < 0 or stack:
            break
        if rest[0] == "(":
            names, sep, _ = rest[1:end].partition(":")
            if (
                not sep
                or not names.strip()
                or not all(re.fullmatch(_IDENT, name) for name in names.split())
            ):
                break
            args.extend(names.split())
        rest = rest[end + 1 :].lstrip()
    if rest.startswith(":"):
        return args, rest[1:].strip()
    return None


def lean_applications(declarations):
    """Call shapes for explicit Lean binders. Skip ambiguous declarations rather than invent arguments."""
    hints = []
    for row in re.split(r"\n(?=\S)", declarations):
        match = _RULE.match(row)
        if not match or "." not in match[1]:
            continue
        parsed = lean_binders(row[match.end() :])
        if parsed and parsed[0]:
            hints.append(" ".join([match[1], *parsed[0]]))
    if not hints:
        return ""
    return excerpt(
        "Explicit argument order (replace formal names with terms in scope, omit implicit binders):\n"
        + "\n".join(hints[:6])
        + "\nApply a lemma yielding an existential before destructuring its result. "
        "Use .mpr on an iff to prove its left side. Prefer refine and exact in Lean Std.",
        600,
    )


def lean_tactics(declarations):
    """Try bounded backward chaining before more inference. Lean checks the whole result."""
    # Interpolate simple or qualified identifiers only. No raw excerpt is ever emitted as code.
    available = _RULE.findall(declarations)
    # Input arrives sorted by lean_focus, most relevant first.
    names = list(dict.fromkeys(available))[:6]
    if not names:
        return
    rules = ", ".join(names)
    # "only" excludes the default search hints. "*" includes local hypotheses.
    yield f"  solve_by_elim (maxDepth := 5) only [*, {rules}]\n"
    yield f"  solve_by_elim (maxDepth := 6) only [*, Exists.intro, And.intro, {rules}]\n"


def lean_focus(text, task, limit=1550):
    """Rank type signatures by goal overlap weighted by rarity across declarations."""
    from .swarm_context import signatures

    packet = signatures(text, task, limit=12000)
    rows = re.split(r"\n(?=\S)", packet)
    if not rows:
        return ""

    def tokens(value):
        return set(re.findall(r"\b\w{2,}\b", value)) - {
            "theorem",
            "lemma",
            "variable",
            "Type",
            "Nat",
            "List",
            "Bool",
            "Prop",
            "def",
            "true",
            "false",
            "by",
        }

    frequency = Counter(word for row in rows for word in tokens(row))
    goal = tokens(task.rsplit("theorem ", 1)[-1].split(":= by")[0])

    def score(row):
        return sum(len(t) / frequency[t] for t in sorted(tokens(row) & goal))

    selected = []
    for row in sorted(rows, key=score, reverse=True):
        if not score(row) or len(row.encode()) + 1 > limit:
            continue
        selected.append(row)
        limit -= len(row.encode()) + 1
    return "\n".join(selected) or excerpt(packet, limit)


def standard_apis(task):
    """Short reference cards chosen by the requested format, never the project name."""
    query = task.casefold()
    hints = []
    for pattern, hint in (
        (
            r"\b(url|uri|query string|urlencoded)\b",
            (
                "urllib.parse.parse_qsl(text, keep_blank_values=True) decodes to ordered pairs. "
                "urllib.parse.urlencode(pairs) escapes keys and values and keeps duplicates. "
                "Use urlsplit(s)._replace(query=...).geturl() to preserve the rest."
            ),
        ),
        (
            r"\b(http[ -]date|rfc 2822|rfc 5322|email date)\b",
            (
                "email.utils.parsedate_to_datetime(text) handles HTTP and mail dates. "
                "It can raise or return a naive datetime. Use aware datetime differences and math.ceil."
            ),
        ),
        (
            r"\b(ascii|digits?|regular expression|regex)\b",
            (
                "Use re.fullmatch with [0-9] for ASCII. Optional groups yield None. "
                "Check nonempty matches explicitly. bool subclasses int."
            ),
        ),
        (
            r"\b(csv|tsv|delimiter)\b",
            "csv.reader and csv.writer with io.StringIO preserve embedded delimiters and quotes.",
        ),
        (
            r"\b(decimal|currency|monetary)\b",
            "decimal.Decimal(text) avoids binary conversion. Check is_finite and quantize with explicit rounding.",
        ),
        (
            r"\b(duplicate|multiple)\b.{0,80}\bheaders?\b|\bheaders?\b.{0,120}\bduplicates?\b",
            (
                "Do not split a combined header on commas if an individual value may contain commas. "
                "Look up the multi-value accessor in the supplied API."
            ),
        ),
    ):
        if re.search(pattern, query):
            hints.append(hint)
    return excerpt("\n".join(hints), 900)


def lean_prefix(source):
    """Only the trailing body of one plain theorem with a fixed, explicit header."""
    matches = list(
        re.finditer(r"(?m)^(?:theorem|lemma) [A-Za-z_][A-Za-z0-9_']*\s", source)
    )
    if len(matches) != 1:
        return None
    start = matches[0].start()
    header, sep, body = source[start:].partition(":= by\n")
    if (
        not sep
        or ":=" in header
        or any(line and not line.startswith(" ") for line in header.splitlines()[1:])
        or not body.strip()
        or any(line.strip() and not line.startswith("  ") for line in body.splitlines())
    ):
        return None
    return source[:start] + header + sep


def crossovers(drafts, limit=2):
    """Swap exactly one named top-level function. No new imports, decorators or signatures."""

    if limit <= 0:
        return

    def definitions(text):
        try:
            module = ast.parse(text)
        except (ValueError, SyntaxError, RecursionError):
            return {}
        found = {}
        for node in module.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name in found:
                return {}
            if node.decorator_list or getattr(node, "type_params", ()):
                continue
            found[node.name] = node
        return found

    options = [(actor, source, definitions(source)) for actor, source in drafts]
    seen = {s for _, s in drafts}
    for owner, source, functions in options:
        if len(functions) < 2:
            continue
        lines = source.splitlines(keepends=True)
        for peer, donor, other in options:
            if peer == owner:
                continue
            for name, old in functions.items():
                new = other.get(name)
                if new is None:
                    continue
                try:
                    if (ast.dump(old.returns) if old.returns else None) != (
                        ast.dump(new.returns) if new.returns else None
                    ):
                        continue
                    if ast.dump(old.args) != ast.dump(new.args) or ast.dump(
                        old
                    ) == ast.dump(new):
                        continue
                except RecursionError:
                    continue
                replacement = donor.splitlines(keepends=True)[
                    new.lineno - 1 : new.end_lineno
                ]
                merged = (
                    "".join(lines[: old.lineno - 1] + replacement).rstrip("\r\n")
                    + "\n"
                    + "".join(lines[old.end_lineno :])
                )
                if merged in seen or len(merged.encode()) > 16000:
                    continue
                seen.add(merged)
                yield owner, peer, merged
                limit -= 1
                if limit <= 0:
                    return
