"""Price information and follow-up work before asking another worker.

Only public definitions yield trusted expected values. Designers can propose data, never
a predicate, an expected answer or an executable action.
"""

from __future__ import annotations

import ast
import json
import math
import time
from dataclasses import asdict, dataclass

from .action_policy import Room
from .recovery_cost import Quote
from .reference_math import definitions, reference
from .references import Case


@dataclass(frozen=True)
class Plan:
    method: str
    detection: Quote
    repair: Quote
    score: float


def risks(sources, domain):
    flags = set()
    for source in sources.values():
        try:
            tree = ast.parse(source)
        except (ValueError, SyntaxError, RecursionError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.BinOp):
                if isinstance(n.op, (ast.Mult, ast.Pow, ast.Div)):
                    flags.add("range")
                if isinstance(n.op, ast.Sub):
                    flags.add("cancellation")
            if isinstance(n, (ast.Compare, ast.Subscript, ast.Slice)):
                flags.add("boundary")
            if isinstance(n, (ast.For, ast.While, ast.comprehension)):
                flags.add("order")
            if isinstance(n, ast.Call) and getattr(n.func, "attr", "") in (
                "exp",
                "log",
            ):
                flags.add("rounding")
    if "real" not in domain:
        flags -= {"cancellation", "rounding", "range"}
    return sorted(flags)


def choose(search, sources, domain, *, trusted, confirm=False, designed=False):
    """Ordinal value of additional evidence. Feasibility uses full follow-up cost."""
    from .recursive import Job
    from .repair_policy import RepairPolicy

    o = search.o
    router = search.router or RepairPolicy(search)
    policy = router.recovery
    room = Room.read(o)
    slots = min(room.workers, search.capacity())
    limit = o.harness.config.get("max_cost_usd")
    usd = (
        math.inf
        if limit is None
        else max(
            0,
            float(limit)
            - o.parent_usd
            - getattr(o.model, "cost", 0)
            - getattr(o.model, "reserved", 0),
        )
    )
    flags = risks(sources, domain)
    category = "numeric" if "real" in domain else "shared"
    draft = sources.get(search.path, "")
    job = Job("repair", {"draft": draft, "failure": "witness"}, "low", "")
    fix = policy.price(category, "repair", [job])
    if trusted and search.path.endswith(".py"):
        from .recovery_cost import numeric_edits

        for spec in list(definitions(search.task))[:4]:
            if (
                spec.domain == "real numbers"
                and spec.relation == "~="
                and next(
                    numeric_edits(draft, spec.name.split(".")[-1], joint=True), None
                )
            ):
                fix = Quote(0, 0, 6, 0.0)
                break
    # Confidence here is an ordinal risk indicator, not a probability.
    risk = min(0.95, (0.50 if trusted else 0.64) + 0.10 * len(flags))
    if confirm:
        risk = 1.0
    history = router.utilities(category, {"repair": 0.66})[0]["repair"]
    value = risk * (0.65 + 0.35 * max(0, history))
    options = (
        {"confirm": (1, 1.0)}
        if confirm
        else {"extremes": (0, 0.96)}
        if trusted
        else {"reference": (1, 0.76), "team": (2, 1.0 if flags else 0.84)}
    )
    if designed:
        options = {"reference": (1, 1.0)}
    plans, excluded = [], {}
    for method, (workers, coverage) in options.items():
        # Leave space for blind adjudication and one actual repair. The
        # integration reserve was removed independently by Room.read.
        count = workers + int(not trusted and not confirm)
        tokens = 5000 * count
        cfg = o.harness.config
        rate = max(
            float(cfg.get("max_input_usd_per_million", 0.3)),
            float(cfg.get("max_output_usd_per_million", 2)),
        )
        detect = Quote(tokens, count, 15 * count + 5, tokens * rate / 1e6)
        demands = (
            ("calls", detect.calls + fix.calls, slots),
            ("tokens", detect.tokens + fix.tokens, room.tokens),
            ("seconds", detect.seconds + fix.seconds, room.seconds),
            ("usd", detect.usd + fix.usd, usd),
        )
        reason = next((k for k, need, left in demands if need > left), None)
        if reason:
            excluded[method] = reason
            continue
        pressure = max(need / left if left else 0 for _, need, left in demands)
        score = value * coverage - 0.28 * pressure - 0.045 * count - tokens / 120000
        plans.append(Plan(method, detect, fix, round(score, 6)))
    best = max(plans, key=lambda p: p.score, default=None)
    selected = best.method if best and best.score > 0 else "retain"
    search.record(
        "joint-choice",
        selected=selected,
        risk=risk,
        classes=flags,
        alternatives=[asdict(p) for p in plans],
        excluded=excluded,
        repair=asdict(fix),
        slots=slots,
        tokens=room.tokens,
        seconds=None if math.isinf(room.seconds) else round(room.seconds, 3),
        usd=None if math.isinf(usd) else round(usd, 9),
    )
    return selected


def finite_input(v, domain):
    if domain == "integers":
        return type(v) is int and abs(v) <= 10000
    if domain == "real numbers":
        return type(v) in (float, int) and abs(v) <= 1e200 and math.isfinite(v)
    if domain.startswith("nonempty ") and not v:
        return False
    if domain.endswith(("integer lists", "real vectors")):
        base = "integers" if domain.endswith("lists") else "real numbers"
        return type(v) is list and len(v) <= 8 and all(finite_input(x, base) for x in v)
    if domain.endswith("strings"):
        return type(v) is str and len(v) <= 12 and v.isascii() and v.isprintable()
    return False


def inputs(text, domain, arity, existing):
    if not isinstance(text, str) or len(text) > 1600:
        return []
    try:
        cases = json.loads(text)
    except (ValueError, RecursionError):
        return []
    if not isinstance(cases, list) or len(cases) > 8:
        return []
    result = []
    for row in cases:
        if not isinstance(row, list) or len(row) != arity:
            continue
        if not all(finite_input(x, domain) for x in row):
            continue
        item = tuple(row)
        if item not in existing and item not in result:
            result.append(item)
    return result[:2]


def extremes(task, panel):
    """Use only the original definitions. Never remove an existing obligation."""
    space = 32 - sum(len(c.names) for c in panel)
    extra = []
    for spec in list(dict.fromkeys(definitions(task)))[:4]:
        if spec.domain != "real numbers":
            continue
        # Do not transfer a bound to a different function or an unsupported law.
        if not any(spec.name in c.names for c in panel):
            continue
        for power in (536, -540, 780, -55):
            for sign in (1, -1):
                if space <= 0 or len(extra) >= 12:
                    return extra
                x = sign * 2.0**power
                args = (x,) if len(spec.arguments) == 1 else (x, -x)
                value = reference(spec, dict(zip(spec.arguments, args, strict=True)))
                if value is None:
                    continue
                want, digits = value
                extra.append(
                    Case((spec.name,), args, want, spec.relation == "~=", digits)
                )
                space -= 1
    return extra


async def design(search, spec, domain, args, existing):
    from .crosscheck import propose

    reply = await propose(search, spec, "main", method="design", diagnosis=domain)
    if not reply:
        return []
    actor, text = reply
    cases = inputs(text, domain, len(args), existing)
    search.record("joint-design", actor=actor, accepted=len(cases))
    return cases


def snapshot(search):
    b = search.o.policy.budget
    return b.spent, b.aux_calls, time.monotonic(), getattr(search.o.model, "cost", 0.0)


def receipt(search, start, method, **observed):
    tokens, calls, elapsed, usd = (
        max(0, a - b) for a, b in zip(snapshot(search), start, strict=True)
    )
    search.record(
        "joint-result",
        method=method,
        tokens=tokens,
        calls=calls,
        seconds=round(elapsed, 3),
        usd=round(usd, 9),
        **observed,
    )
