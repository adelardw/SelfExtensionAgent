"""Cross-contract advice for Swarm. Trusted hosts supply probes and sharing policy.

Only fixed catalogue entries can cross a contract boundary. Neither source text,
probe contents, artifact ids nor an exact veto are communicated this way.
"""

import ast
from dataclasses import asdict, dataclass, replace

from .memory import Recall
from .recovery import encode, fingerprint
from .swarm import Swarm

# Patterns are hypotheses, never correctness checks. Keep deployment vocabulary
# versioned with the verifier. These facts must come from the target contract.
CATALOG = {
    "float": (
        "exact-int",
        "Keep intermediate results exact. Replace floating point division, logarithms and roots with integer comparisons, //, divmod or math.isqrt. Check adjacent large integers.",
    ),
    "reread": (
        "one-shot",
        "The input is consumed after one traversal. Accumulate in one pass or buffer once before a second traversal if space permits.",
    ),
}


def risks(source):
    """Conservative vocabulary, deliberately incomplete. Never execute source."""
    if not isinstance(source, str) or len(source.encode()) > 16000:
        return set()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return set()
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Div) or (
            isinstance(node, ast.Constant) and type(node.value) is float
        ):
            found.add("float")
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in {"float", "log", "log2", "log10", "sqrt"}:
                found.add("float")
        if isinstance(node, ast.FunctionDef):
            args = {a.arg for a in node.args.args + node.args.posonlyargs}
            consumed = set()
            for item in ast.walk(node):
                if isinstance(item, (ast.For, ast.comprehension)):
                    value = item.iter
                elif (
                    isinstance(item, ast.Call)
                    and item.args
                    and getattr(item.func, "id", None)
                    in {
                        "sum",
                        "min",
                        "max",
                        "sorted",
                        "list",
                        "tuple",
                        "set",
                        "enumerate",
                        "any",
                        "all",
                        "dict",
                    }
                ):
                    value = item.args[0]
                else:
                    continue
                if isinstance(value, ast.Name) and value.id in args:
                    if value.id in consumed:
                        found.add("reread")
                    consumed.add(value.id)
    return found


@dataclass(frozen=True)
class Lesson:
    scope: str
    contract: str
    pattern: str
    evidence: str


def derive(
    scope, contract, facts, before, after, *, witness, challenge, regression, check
):
    """Validate a proposed repair on independent host-supplied public inputs.

    check(source, probe) must return exactly True/False for decisive observations,
    None for infrastructure errors. At most six sandbox checks per pair.
    """
    if not scope or not contract or len({witness, challenge, regression}) != 3:
        raise ValueError("need a sharing scope, source contract and distinct probes")
    removed = risks(before) - risks(after)
    matches = [p for p in removed if CATALOG[p][0] in facts]
    if len(matches) != 1:
        return None
    for probe, expected in ((witness, False), (challenge, False), (regression, True)):
        if check(before, probe) is not expected or check(after, probe) is not True:
            return None
    return Lesson(
        scope,
        contract,
        matches[0],
        fingerprint([before, after, witness, challenge, regression]),
    )


@dataclass(frozen=True)
class Advice(Recall):
    rule: str = ""


@dataclass(frozen=True)
class Transfer:
    """Immutable host-approved snapshot. Explicit recipient pair for every edge."""

    scope: str
    recipients: frozenset[tuple[str, str]]
    lessons: tuple[Lesson, ...]
    reactive: bool = False

    def select(self, actor, target, contract, facts, patterns=None):
        if not self.scope or (actor, target) not in self.recipients:
            return ""
        supported = {
            r.pattern
            for r in self.lessons
            if r.scope == self.scope
            and r.contract != contract
            and r.pattern in CATALOG
            and CATALOG[r.pattern][0] in facts
            and (not self.reactive or (patterns and r.pattern in patterns))
        }
        # Ambiguous advice is withheld, not concatenated.
        return CATALOG[next(iter(supported))][1] if len(supported) == 1 else ""


class TransferSwarm(Swarm):
    """Swarm with optional advisory transfer. Normal verifier and veto are unchanged."""

    def __init__(self, initial, *, transfer, contract, memory, resolve=None, **options):
        if transfer.reactive and resolve is None:
            raise ValueError("reactive mode requires a local artifact resolver")
        self.transfer = transfer
        self.resolve = resolve
        self.target_contract = contract
        # The receipt binds the active vocabulary, policy and the approved
        # snapshot. A different snapshot requires a new run, never silent replay.
        binding = fingerprint(
            [
                contract,
                CATALOG,
                transfer.scope,
                transfer.reactive,
                sorted(transfer.recipients),
                [asdict(r) for r in transfer.lessons],
            ]
        )
        if not contract or memory is None:
            raise ValueError("versioned contract and typed memory required")
        super().__init__(initial, contract=binding, memory=memory, **options)

    def _invoke(self, fn, arg, kind, current, reserve=0):
        if kind == "worker":
            spec = self.experience.spec
            interface = spec.interfaces[arg.target]
            packet = dict(arg.context)
            if (
                not arg.memory.artifact
                and set(interface.needs) <= packet.keys()
                and (arg.actor, arg.target) in self.transfer.recipients
            ):
                patterns = None
                if self.transfer.reactive:
                    source = self.resolve(packet[arg.target])
                    if source and fingerprint(source) == packet[arg.target]:
                        patterns = risks(source)
                rule = self.transfer.select(
                    arg.actor,
                    arg.target,
                    self.target_contract,
                    interface.facts,
                    patterns,
                )
                if rule:
                    hint = Advice(**asdict(arg.memory), rule=rule)
                    if len(encode(asdict(hint)).encode()) <= spec.max_bytes:
                        arg = replace(arg, memory=hint)
                        self.events.append(("advice", arg.ticket, arg.target))
        return super()._invoke(fn, arg, kind, current, reserve)


def learn_repair(
    swarm, target, *, scope, contract, resolve, challenge, regression, check
):
    """Export at most one lesson after a successful Swarm run.

    Keep the local evidence private. Only compare the last attributed failure
    and the final pass, with identical dependency fingerprints in this run.
    """
    if not swarm.finished or not swarm.experience:
        return None
    exp = swarm.experience
    key = exp.key(target, swarm.state)
    local = exp.rows[len(swarm.prior["memory"]) :]
    rows = [r for r in local if r["key"] == key]
    if not rows or not rows[-1]["ok"] or rows[-1]["ref"] != swarm.state[target]:
        return None
    failure = next((r for r in reversed(rows) if not r["ok"]), None)
    if not failure:
        return None
    old = next(
        (
            answer
            for _, answer, _ in reversed(swarm.tape)
            if isinstance(answer, str) and fingerprint(answer) == failure["ref"]
        ),
        None,
    )
    if not old:
        return None
    before, after = resolve(old), resolve(swarm.state[target])
    if (
        not before
        or not after
        or fingerprint(before) != old
        or fingerprint(after) != swarm.state[target]
    ):
        return None
    # The caller binds the recorded witness to a trusted local probe identifier.
    return derive(
        scope,
        contract,
        exp.spec.interfaces[target].facts,
        before,
        after,
        witness=failure["witness"],
        challenge=challenge,
        regression=regression,
        check=check,
    )
