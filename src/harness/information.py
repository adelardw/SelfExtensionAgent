"""Finite experiment design. Unknown outcomes never count as a vote."""

import ast
import json
from dataclasses import dataclass, replace
from itertools import combinations, islice

from .action_policy import Option, Room, rank
from .crosscheck import close, fingerprint, fresh, room, simple_source
from .verification import mutations


@dataclass(frozen=True)
class Plan:
    indices: tuple[int, ...]
    separated: int
    possible: int
    cost: int


def select(inputs, rows, eligible, *, minimum=1, budget=256):
    """Exact maximum pair coverage, then minimum JSON bytes, over one or two inputs."""
    if minimum not in (1, 2) or any(len(row) != len(inputs) for row in rows):
        raise ValueError("invalid experiment dimensions")
    pairs = list(combinations(rows, 2))
    masks = {}
    for i in sorted(set(eligible)):
        masks[i] = sum(
            1 << bit
            for bit, (a, b) in enumerate(pairs)
            if a[i] is not None and b[i] is not None and not close(a[i], b[i])
        )
    best = None
    for size in range(minimum, 3):
        for group in combinations(masks, size):
            mask = masks[group[0]] | masks[group[-1]]
            if not mask or any(not masks[i] for i in group):
                continue
            cost = len(json.dumps([inputs[i] for i in group], allow_nan=False).encode())
            if cost <= budget:
                key = (-mask.bit_count(), cost, group)
                if best is None or key < best:
                    best = key
    if best is None:
        return None
    return Plan(best[2], -best[0], len(pairs), best[1])


async def witnesses(
    search, spec, original, observe, rows, eligible, actor, *, localized=False
):
    """Reuse observations first. Extra alternatives are probes, never electors."""
    distinct = []

    def add(row):
        if row is not None and not any(close(row, old) for old in distinct):
            distinct.append(row)

    for row in rows:
        add(row)
    attempts = 0
    if len(distinct) < 3 and not spec.arrays:
        others = (p for p in search.passing if p != original)
        candidates = [*islice(others, 2)]
        if len(candidates) < 2:
            candidates.extend(
                p
                for _, p in mutations(original, (spec.name,), limit=2 - len(candidates))
            )
        for candidate in candidates:
            if not room(search, 1) or Room.read(search.o).seconds < 23:
                break
            attempts += 1
            add(await observe(candidate, "hypothesis"))
    plan = select(spec.inputs, distinct, eligible, minimum=2 if localized else 1)
    search.record(
        "information-plan",
        parent=actor,
        alternatives=len(distinct),
        extra_probes=attempts,
        eligible=len(eligible),
        separated_pairs=plan.separated if plan else 0,
        total_pairs=len(distinct) * (len(distinct) - 1) // 2,
        context_bytes=plan.cost if plan else 0,
        selected=len(plan.indices) if plan else 0,
        method="prediction" if localized else "implementation",
    )
    return plan.indices if plan else ()


def _call(node, name, count=1):
    return (
        isinstance(node, ast.Call)
        and not node.keywords
        and len(node.args) == count
        and not any(isinstance(x, ast.Starred) for x in node.args)
        and ast.unparse(node.func) == "np." + name
    )


def _root(term):
    if (
        isinstance(term, ast.Constant)
        and type(term.value) in (float, int)
        and term.value == 1
    ):
        return "1.0"
    if _call(term, "square"):
        return ast.unparse(term.args[0])
    if isinstance(term, ast.BinOp):
        if (
            isinstance(term.op, ast.Pow)
            and isinstance(term.right, ast.Constant)
            and term.right.value == 2
        ):
            return ast.unparse(term.left)
        if (
            isinstance(term.op, ast.Mult)
            and isinstance(term.left, ast.Name)
            and isinstance(term.right, ast.Name)
            and term.left.id == term.right.id
        ):
            return term.left.id


def _constant(term):
    return (
        isinstance(term, ast.Constant)
        and type(term.value) in (float, int)
        and 0 < term.value <= 1e100
    )


def _log_term(term):
    if _constant(term):
        return "0.0" if term.value == 1 else f"np.log({float(term.value)!r})"
    if _call(term, "exp"):
        return ast.unparse(term.args[0])
    if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult):
        for weight, exponent in ((term.left, term.right), (term.right, term.left)):
            if _constant(weight) and _call(exponent, "exp"):
                return f"(np.log({float(weight.value)!r}) + ({ast.unparse(exponent.args[0])}))"


def _sum_of_squares(node):
    if not _call(node, "sqrt"):
        return
    total = node.args[0]
    if not isinstance(total, ast.BinOp) or not isinstance(total.op, ast.Add):
        return
    a, b = map(_root, (total.left, total.right))
    if a and b:
        return a, b


def _identity(node, vector):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        # Rationalize a nearly cancelling norm difference without squaring
        # the small term or duplicating any calls in the input expression.
        parts = _sum_of_squares(node.left)
        if parts and _constant(node.right) and node.right.value == 1 and "1.0" in parts:
            other = parts[0] if parts[1] == "1.0" else parts[1]
            if other == vector:
                return f"({vector} * ({vector} / (np.hypot(1.0, {vector}) + 1.0)))"
    if (
        _call(node, "linalg.norm")
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == vector
    ):
        return f"np.hypot.reduce({vector})"
    if _call(node, "log1p") and _call(node.args[0], "exp"):
        return f"np.logaddexp(0.0, {ast.unparse(node.args[0].args[0])})"
    if parts := _sum_of_squares(node):
        return f"np.hypot({parts[0]}, {parts[1]})"
    if _call(node, "log"):
        total = node.args[0]
        if isinstance(total, ast.BinOp) and isinstance(total.op, ast.Add):
            a, b = map(_log_term, (total.left, total.right))
            if a and b and not (_constant(total.left) and _constant(total.right)):
                return f"np.logaddexp({a}, {b})"


def _valid_imports(modules):
    found = False
    for node in modules:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "numpy" and alias.asname == "np":
                    found = True
                elif (alias.asname or alias.name) == "np":
                    return False
        elif isinstance(node, ast.ImportFrom):
            if any((a.asname or a.name) in ("np", "*") for a in node.names):
                return False
        else:
            return False
    return found


def rewrite(source, name):
    """Suggest one algebraic identity for a real vector. No evaluation in the host."""
    if not simple_source(source, name):
        return
    tree = ast.parse(source)
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    if not _valid_imports(body[:-1]):
        return
    fn = body[-1]
    if (
        not isinstance(fn, ast.FunctionDef)
        or len(fn.args.args) != 1
        or fn.args.posonlyargs
    ):
        return
    vector = fn.args.args[0].arg
    # A direct asarray conversion preserves the vector dimension. No other
    # reassignment of the input is supported.
    conversions = {
        id(stmt.targets[0])
        for stmt in fn.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == vector
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == "np.asarray"
        and len(stmt.value.args) == 1
        and isinstance(stmt.value.args[0], ast.Name)
        and stmt.value.args[0].id == vector
        and all(
            k.arg == "dtype" and ast.unparse(k.value) in ("np.float64", "float")
            for k in stmt.value.keywords
        )
    }
    for node in ast.walk(fn):
        if isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.Lambda,
                ast.ClassDef,
                ast.Try,
                ast.TryStar,
                ast.Match,
            ),
        ):
            return
        if isinstance(node, ast.FunctionDef) and (node is not fn or node.name == "np"):
            return
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            return
        if isinstance(node, ast.arg) and node.arg == "np":
            return
        if (
            isinstance(node, ast.Name)
            and id(node) not in conversions
            and node.id in ("np", vector)
            and not isinstance(node.ctx, ast.Load)
        ):
            return
    # AST offsets count UTF-8 bytes. Preserve unrelated formatting and comments.
    lines = source.encode().splitlines(keepends=True)
    for statement in fn.body:
        for node in ast.walk(statement):
            if (
                isinstance(node, (ast.Call, ast.BinOp))
                and node.lineno == node.end_lineno
            ):
                replacement = _identity(node, vector)
                if replacement:
                    i = node.lineno - 1
                    lines[i] = (
                        lines[i][: node.col_offset]
                        + replacement.encode()
                        + lines[i][node.end_col_offset :]
                    )
                    proposal = b"".join(lines).decode()
                    if simple_source(proposal, name):
                        return proposal
                    return


def _lost_component(a, b, c, d):
    """Same coordinate twice. A shape mismatch or reversal cannot confirm loss."""
    if all(isinstance(v, list) for v in (a, b, c, d)):
        return len(a) == len(b) == len(c) == len(d) and any(
            _lost_component(*items) for items in zip(a, b, c, d, strict=True)
        )
    return (
        all(type(v) is float for v in (a, b, c, d))
        and a == c == 0.0
        and abs(b) > 1.0e-300
        and abs(d) > 1.0e-300
        and (b > 0) == (d > 0)
    )


async def investigate(search, spec, original):
    """Confirm a systematic zero on two adjacent scales before a local repair."""
    from .crosscheck import measure
    from .stress import SCALES

    proposal = rewrite(original, spec.name)
    if not proposal or search.digest_seen(proposal) or not fresh(search):
        return
    if Room.read(search.o).seconds < 32:
        return
    # Positive and negative, small and large. Both calculations must give
    # repeatable finite results in both orders, with valid public controls.
    inputs = tuple([scale * x for x in ray] for ray in SCALES for scale in (1.0, 0.5))
    extra = replace(spec, inputs=inputs)

    async def probe(code):
        return await search.o.control.call(
            lambda: measure(search, extra, code, "contrast")
        )

    before = await probe(original)
    if before is None or not fresh(search):
        return
    after = await probe(proposal)
    if after is None or not fresh(search):
        return
    losses = sum(
        _lost_component(before[i], after[i], before[i + 1], after[i + 1])
        for i in range(0, len(inputs), 2)
    )
    search.record("information-contrast", pairs=len(inputs) // 2, lost=losses)
    if losses:
        search.mark_disputed(fingerprint(original))
        return proposal


async def stabilize(search, spec, base, original, observe, *, proposal=None):
    """Only invoked after a real numeric risk. Every acceptance gate must pass."""
    from .stress import assess

    proposal = proposal or rewrite(original, spec.name)
    if not proposal or search.digest_seen(proposal) or not fresh(search):
        return
    available = Room.read(search.o)
    action = rank(
        search.record,
        "information",
        replace(available, workers=min(available.workers, search.capacity())),
        {
            "retain": Option(0.2),
            "identity": Option(0.95, seconds=14),
            "stabilize": Option(0.89, 5000, 1, 18),
        },
    )
    if action != "identity":
        return
    checks = await observe(proposal, "identity")
    if (
        not fresh(search)
        or checks is None
        or any(
            a is not None and not close(a, b) for a, b in zip(base, checks, strict=True)
        )
    ):
        search.record("information-retain", reason="ordinary-panel")
        return
    if await assess(search, proposal, "identity") != () or not fresh(search):
        search.record("information-retain", reason="stress-panel")
        return
    search.mark_disputed(fingerprint(proposal))
    await search.evaluate("identity", proposal)
    if proposal not in search.passing or not fresh(search):
        search.record("information-retain", reason="required-check")
        return
    search.record(
        "crosscheck-replace",
        actor="identity",
        method="identity",
        source=fingerprint(original),
        replacement=fingerprint(proposal),
    )
    return proposal


def assignment(search, history, localized):
    """Select an isolated role by usable responses, never by agreement with us."""
    available = Room.read(search.o)
    options = {
        "retain": Option(0.18),
        "implementation": Option(history.estimate("implementation", 0.79), 5000, 1, 18),
    }
    if localized:
        options["prediction"] = Option(
            history.estimate("prediction", 0.91), 5000, 1, 15
        )
    return rank(
        search.record,
        "confirmation",
        replace(available, workers=min(available.workers, search.capacity())),
        options,
    )
