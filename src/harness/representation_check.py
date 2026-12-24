"""Bounded metamorphic diagnostics from affirmative contracts and public examples.

Generate code only for the host's isolated Python grader. Never import a subject
here. A match is consistency evidence, not proof: both sides can be wrong.
"""

import ast
import keyword
import math
import re

from src.security.sensitive import guard_text

_NAME = r"[A-Za-z][A-Za-z0-9_]{0,62}"
_ONE_PASS = r"(?:single[- ]pass|one[- ]pass|one[- ]shot)"
_CLAIM = re.compile(
    r"^(?:both )?([a-z][a-z0-9_]*(?:(?:,\s*(?:and )?| and )[a-z][a-z0-9_]*){0,6}) "
    r"(?:may be|can be|are|is) (?:an? )?"
    rf"(?:{_ONE_PASS}(?: (?:iterators?|iterables?|streams?))?|iterators?|iterables?)$",
    re.IGNORECASE,
)


def _identifier(name):
    return (
        type(name) is str and re.fullmatch(_NAME, name) and not keyword.iskeyword(name)
    )


def _example(source, module, function):
    try:
        return _parse(source, module, function)
    except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
        return None


def _parse(source, module, function):
    """Recognize only literal calls and a single public expected value."""
    if type(source) is not str or len(source) > 1600:
        return
    statements = ast.parse(source.strip()).body
    if len(statements) == 2:
        imp = statements.pop(0)
        if not (
            isinstance(imp, ast.ImportFrom)
            and not imp.level
            and imp.module == module
            and len(imp.names) == 1
            and imp.names[0].name == function
            and not imp.names[0].asname
        ):
            return
    if (
        len(statements) != 1
        or not isinstance(statements[0], ast.Assert)
        or statements[0].msg
    ):
        return
    expr = statements[0].test
    if not isinstance(expr, ast.Compare) or len(expr.ops) != 1:
        return
    expected = expr.comparators[0]
    op = "=="
    if (
        isinstance(expr.ops[0], ast.Is)
        and isinstance(expected, ast.Constant)
        and (expected.value is None or type(expected.value) is bool)
    ):
        op = "is"
    elif not isinstance(expr.ops[0], ast.Eq):
        return
    call = expr.left
    suffix = ""
    if (
        isinstance(call, ast.Subscript)
        and isinstance(call.slice, ast.Constant)
        and type(call.slice.value) is int
        and 0 <= call.slice.value < 16
    ):
        suffix = f"[{call.slice.value}]"
        call = call.value
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == function
        and not call.keywords
        and 1 <= len(call.args) <= 8
    ):
        return
    args = []
    sequences = {}
    for i, term in enumerate(call.args):
        wrapped = (
            isinstance(term, ast.Call)
            and isinstance(term.func, ast.Name)
            and term.func.id == "iter"
            and len(term.args) == 1
            and not term.keywords
        )
        if wrapped:
            term = term.args[0]
            if not isinstance(term, (ast.Tuple, ast.List)):
                return
        literal = _literal(term)
        if isinstance(term, (ast.List, ast.Tuple)):
            sequences[i] = term, wrapped
        args.append(f"iter({literal})" if wrapped else literal)
    return args, sequences, suffix, op, _literal(expected)


def _literal(node):
    # Reject calls, names, attributes, comprehensions, unpacking and non-finite numbers.
    for index, child in enumerate(ast.walk(node)):
        if index >= 128 or not isinstance(
            child,
            (
                ast.List,
                ast.Tuple,
                ast.Set,
                ast.Dict,
                ast.Load,
                ast.Constant,
                ast.UnaryOp,
                ast.USub,
                ast.UAdd,
            ),
        ):
            raise ValueError
        if isinstance(child, ast.Constant):
            value = child.value
            if type(value) not in (int, float, str, bool, type(None)) or (
                type(value) is float and not math.isfinite(value)
            ):
                raise ValueError
    ast.literal_eval(node)
    return ast.unparse(node)


def _empty(prefix, args, index):
    # Observe the whole return value. The public example's expected result
    # and result projection need not be valid for an invented empty input.
    def invoke(arg):
        return ", ".join([*args[:index], arg, *args[index + 1 :]])

    return (
        prefix
        + f"""def _observe(*args):
    try:
        return (True, _subject(*args))
    except Exception as exc:
        return (False, type(exc))
if _observe({invoke("[]")}) != _observe({invoke("iter([])")}):
    raise AssertionError("Empty iterable representations disagree")
"""
    )


def representation_checks(
    module, function, examples, *, positions, allow_empty=False, limit=4
):
    """Return bounded probes for explicitly equivalent sequence positions (zero-based)."""
    if not (
        _identifier(module)
        and _identifier(function)
        and type(examples) in (tuple, list)
        and type(positions) in (tuple, list)
        and 1 <= len(positions) <= 8
        and all(type(i) is int and 0 <= i < 8 for i in positions)
        and type(limit) is int
        and 1 <= limit <= 8
        and type(allow_empty) is bool
    ):
        return ()
    prefix = f"from {module} import {function} as _subject\n"
    probes = {}
    for source in examples[:16]:
        example = _example(source, module, function)
        if not example:
            continue
        args, sequences, suffix, op, expected = example
        for i in positions:
            if i not in sequences:
                continue
            term, wrapped = sequences[i]
            items = ast.unparse(ast.List(elts=term.elts, ctx=ast.Load()))
            primary = items if wrapped else f"iter({items})"
            alternatives = [primary]
            if not isinstance(term, ast.Tuple) or wrapped:
                alternatives.append(
                    ast.unparse(ast.Tuple(elts=term.elts, ctx=ast.Load()))
                )
            for rank, alt in enumerate(alternatives):
                call = ", ".join([*args[:i], alt, *args[i + 1 :]])
                code = (
                    prefix
                    + f'if not (_subject({call}){suffix} {op} {expected}):\n    raise AssertionError("Public example changed across iterable representations")\n'
                )
                probes.setdefault(code, (rank * 3 + int(not term.elts), i))
            if allow_empty and term.elts:
                probes.setdefault(_empty(prefix, args, i), (2, i))
    # Prefer one checked non-empty witness, then an empty one per position.
    chosen = []
    seen = set()
    for code, (rank, i) in sorted(probes.items(), key=lambda entry: entry[1]):
        bucket = (rank if rank >= 3 else min(rank, 1), i)
        if bucket in seen or len(code.encode()) > 4096:
            continue
        guard_text(code)
        seen.add(bucket)
        chosen.append(code)
        if len(chosen) == limit:
            break
    return tuple(chosen)


def derive_checks(path, task, examples, *, limit=4):
    """Infer low-risk diagnostics only for explicit, affirmative one-pass contracts.

    Only flat Python modules are eligible. A global input claim can apply to
    list-valued public parameters. Named claims require a matching signature.
    """
    if (
        type(path) is not str
        or not path.endswith(".py")
        or type(task) is not str
        or len(task) > 16000
    ):
        return ()
    module = path[:-3]
    if not _identifier(module):
        return ()
    names = set()
    for sentence in re.split(r"[.!\n]", task):
        match = _CLAIM.fullmatch(sentence.strip())
        if match:
            names.update(re.split(r",\s*(?:and )?| and ", match[1].casefold()))
    negative = r"\b(?:forbid|except|never|not|reject|exclude|unsupported|invalid|disallow)\w*\b"
    subject = rf"\b(?:iterators?|iterables?|{_ONE_PASS})\b"
    if not names or re.search(
        rf"{negative}[^.\n]{{0,60}}{subject}|{subject}[^.\n]{{0,60}}{negative}",
        task,
        re.IGNORECASE,
    ):
        return ()
    signatures = re.findall(rf"\b{module}\(([^()\n]{{1,160}})\)", task)
    positions = []
    if names & {"inputs", "input"}:
        # A tuple can encode a record with a fixed arity. Avoid probing that
        # position unless the contract explicitly identifies it as iterable.
        if type(examples) not in (tuple, list):
            return ()
        lists, records = set(), set()
        for source in examples[:16]:
            example = _example(source, module, module)
            if example:
                for i, (term, wrapped) in example[1].items():
                    (lists if wrapped or isinstance(term, ast.List) else records).add(i)
        positions = sorted(lists - records)
    elif len(signatures) == 1:
        params = [s.strip().casefold() for s in signatures[0].split(",")]
        positions = [
            i
            for i, p in enumerate(params)
            if _identifier(p) and (p in names or p + "s" in names)
        ]
    empty = not re.search(
        r"\b(?:non[- ]?empty (?:lists?|inputs?|iterables?|collections?|sequences?|iterators?|streams?|arrays?|batches?)"
        r"|(?:is|are|be) non[- ]?empty|at least (?:one|1)|not empty|positive length|forbid empty|reject empty)\b",
        task,
        re.IGNORECASE,
    )
    return representation_checks(
        module, module, examples, positions=positions, allow_empty=empty, limit=limit
    )
