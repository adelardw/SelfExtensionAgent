"""Opt-in local expression tools for Swarm. No generated plug-in is imported.

The host owns the pattern, contract facts, pure input types, probes and verifier.
Model replies supply an expression only. A rewrite is always a new proposal.
"""

import ast
import copy
import json
import re
from dataclasses import asdict, dataclass

from .recovery import encode, fingerprint
from .swarm import Issue, Swarm

# Keep the expression language small. Operators are interpreted only by the
# host's sandboxed candidate verifier, never by the controller.
_ALLOWED = (
    ast.Load,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.USub,
    ast.Pow,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.And,
    ast.Or,
)


def _parse(text):
    if not isinstance(text, str) or not text or len(text) > 300 or not text.isascii():
        raise ValueError("invalid expression")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid syntax") from exc


def _validate(root, pattern=False):
    nodes = list(ast.walk(root))
    if len(nodes) > 64:
        raise ValueError("expression budget")
    bound = set()

    def visit(n):
        if isinstance(n, ast.Name):
            if n.id not in {"X", "Y"}:
                raise ValueError("free variable")
            bound.add(n.id)
        elif isinstance(n, ast.Constant):
            if not (
                (type(n.value) is int and n.value in (0, 1, 2))
                or (
                    isinstance(n.value, str)
                    and len(n.value) == 1
                    and n.value.isprintable()
                )
            ):
                raise ValueError("literal")
        elif isinstance(n, ast.Call):
            if n.keywords:
                raise ValueError("keyword")
            f = n.func
            if (
                isinstance(f, ast.Attribute)
                and f.attr in ("isascii", "isdigit")
                and not n.args
            ):
                visit(f.value)
                return
            names = {"int", "math.isqrt"}
            if pattern:
                names.update({"math.sqrt", "math.floor", "math.ceil"})
            if ast.unparse(f) not in names or len(n.args) != 1:
                raise ValueError("call")
            visit(n.args[0])
        elif isinstance(n, _ALLOWED) or (pattern and isinstance(n, ast.Div)):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
                if not isinstance(n.right, ast.Constant) or n.right.value != 2:
                    raise ValueError("only a square is permitted")
                if any(isinstance(v, ast.Pow) for v in ast.walk(n.left)):
                    raise ValueError("nested powers")
            for child in ast.iter_child_nodes(n):
                visit(child)
        else:
            raise ValueError("unsupported operation")

    visit(root)
    return bound


@dataclass(frozen=True)
class Rule:
    fact: str
    match: str
    replacement: str

    @classmethod
    def parse(cls, fact, pattern, answer):
        if (
            not isinstance(answer, str)
            or not re.fullmatch(r"[a-z0-9._-]{1,48}", fact)
            or len(answer) > 650
        ):
            raise ValueError("invalid tool")
        left = _parse(pattern)
        head, sep, tail = answer.partition("=>")
        if sep and ast.dump(_parse(head)) != ast.dump(left):
            raise ValueError("changed detector")
        right = _parse(tail if sep else head)
        names = _validate(left, True)
        if not names or isinstance(left, ast.Name) or names != _validate(right):
            raise ValueError("placeholder mismatch")
        if ast.dump(left) == ast.dump(right):
            raise ValueError("no change")
        return cls(fact, ast.unparse(left), ast.unparse(right))

    @property
    def id(self):
        return fingerprint(asdict(self))


def _pure(node):
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Constant):
        return type(node.value) is int
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
    ):
        return _pure(node.left) and _pure(node.right)
    if isinstance(node, ast.Subscript):
        return isinstance(node.value, ast.Name) and _pure(node.slice)
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and _pure(node.operand)
    )


def _matches(pattern, node, bindings):
    if isinstance(pattern, ast.Name) and pattern.id in {"X", "Y"}:
        return (
            isinstance(node, ast.expr)
            and _pure(node)
            and ast.dump(bindings.setdefault(pattern.id, node)) == ast.dump(node)
        )
    if type(pattern) is not type(node):
        return False
    if isinstance(pattern, ast.AST):
        return all(
            _matches(getattr(pattern, k), getattr(node, k), bindings)
            for k in pattern._fields
        )
    if isinstance(pattern, list):
        return len(pattern) == len(node) and all(
            _matches(a, b, bindings) for a, b in zip(pattern, node, strict=True)
        )
    return pattern == node


def rewrite(rule, source):
    """Only for host-approved pure operands. Never modify the original artifact."""
    if not source or len(source.encode()) > 16000:
        return None
    try:
        if Rule.parse(rule.fact, rule.match, rule.replacement) != rule:
            return None
        tree = ast.parse(source)
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
            return None
        fn = tree.body[0]
        if fn.decorator_list or fn.args.defaults or any(fn.args.kw_defaults):
            return None
        left, right = _parse(rule.match), _parse(rule.replacement)
        if "math." in rule.replacement and not any(
            isinstance(st, ast.Import)
            and any(a.name == "math" and not a.asname for a in st.names)
            for st in fn.body
        ):
            return None

        class Patch(ast.NodeTransformer):
            count = 0

            def visit(self, n):
                b = {}
                if isinstance(n, ast.expr) and _matches(left, n, b):
                    self.count += 1

                    class Bind(ast.NodeTransformer):
                        def visit_Name(self, v):
                            return copy.deepcopy(b.get(v.id, v))

                    return Bind().visit(copy.deepcopy(right))
                return super().visit(n)

        patch = Patch()
        fn.body = [patch.visit(st) for st in fn.body]
        if not 1 <= patch.count <= 8:
            return None
        candidate = ast.unparse(tree)
        return candidate if len(candidate.encode()) <= 16000 else None
    except (ValueError, SyntaxError, RecursionError):
        return None


class Library:
    """Private Journal-backed authority. Only the trusted host writes verdicts."""

    def __init__(self, journal, scope, verifier, epoch=1):
        if not scope or not verifier:
            raise ValueError("missing scope")
        self.journal = journal
        self.verifier = verifier
        self.epoch = epoch
        self.space = fingerprint(["actions-v1", scope, verifier, epoch])
        with journal.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS actions(
              space TEXT, id TEXT, body TEXT, source TEXT, evidence TEXT,
              revoked TEXT, PRIMARY KEY(space,id))""")

    def admit(self, rule, origin, source, *, witness, challenge, regression, check):
        if (
            not origin
            or len({fingerprint(v) for v in (witness, challenge, regression)}) != 3
        ):
            raise ValueError("distinct public checks required")
        proposal = rewrite(rule, source)
        if not proposal:
            return False
        for probe, expected in (
            (witness, False),
            (challenge, False),
            (regression, True),
        ):
            if (
                check(source, probe) is not expected
                or check(proposal, probe) is not True
            ):
                return False
        receipt = fingerprint([source, proposal, witness, challenge, regression])
        with self.journal.transaction() as db:
            return (
                db.execute(
                    "INSERT OR IGNORE INTO actions VALUES(?,?,?,?,?,NULL)",
                    (
                        self.space,
                        rule.id,
                        encode(asdict(rule)),
                        fingerprint(origin),
                        receipt,
                    ),
                ).rowcount
                == 1
            )

    def discover(
        self,
        origin,
        fact,
        pattern,
        source,
        *,
        propose,
        check,
        witness,
        challenge,
        regression,
        attempts=2,
    ):
        """One bounded synthesis batch. Only the public witness goes to the proposer."""
        if type(attempts) is not int or not 1 <= attempts <= 8:
            raise ValueError("synthesis budget")
        seen = set()
        records = []
        for i in range(attempts):
            reply = propose(fact, pattern, witness, i)
            try:
                rule = Rule.parse(fact, pattern, reply)
            except ValueError:
                records.append(("invalid", None))
                continue
            if rule.id in seen:
                records.append(("duplicate", rule.id))
                continue
            seen.add(rule.id)
            accepted = self.admit(
                rule,
                origin,
                source,
                witness=witness,
                challenge=challenge,
                regression=regression,
                check=check,
            )
            records.append(("admitted" if accepted else "rejected", rule.id))
        return records

    def snapshot(self, contract):
        with self.journal.transaction() as db:
            rows = db.execute(
                "SELECT id,body FROM actions WHERE space=? AND source!=? AND revoked IS NULL ORDER BY id LIMIT 128",
                (self.space, fingerprint(contract)),
            ).fetchall()
        rules = []
        for key, body in rows:
            rule = Rule(**json.loads(body))
            if (
                rule.id != key
                or Rule.parse(rule.fact, rule.match, rule.replacement) != rule
            ):
                raise ValueError("corrupt tool")
            rules.append(rule)
        return tuple(rules)

    def active(self, key):
        with self.journal.transaction() as db:
            return (
                db.execute(
                    "SELECT 1 FROM actions WHERE space=? AND id=? AND revoked IS NULL",
                    (self.space, key),
                ).fetchone()
                is not None
            )

    def current(self, rules):
        if not rules:
            return True
        keys = tuple(rule.id for rule in rules)
        with self.journal.transaction() as db:
            slots = ",".join("?" for _ in keys)
            count = db.execute(
                "SELECT COUNT(*) FROM actions WHERE space=? AND revoked IS NULL AND id IN ("
                + slots
                + ")",
                (self.space, *keys),
            ).fetchone()[0]
        return count == len(keys)

    def audit(self, rule, source, probe, check):
        """Retire only after a reproduced regression on a previously correct input."""
        if not self.active(rule.id):
            return False
        candidate = rewrite(rule, source)
        if not candidate:
            return False
        for _ in range(2):
            if check(source, probe) is not True or check(candidate, probe) is not False:
                return False
        with self.journal.transaction() as db:
            return (
                db.execute(
                    "UPDATE actions SET revoked=? WHERE space=? AND id=? AND revoked IS NULL",
                    (fingerprint([source, probe]), self.space, rule.id),
                ).rowcount
                == 1
            )


class ActionSwarm(Swarm):
    """Use one worker slot for a local action on a current, attributed failure."""

    def __init__(
        self,
        initial,
        *,
        library,
        recipients,
        resolve,
        store,
        contract,
        memory,
        **options,
    ):
        if (
            not contract
            or not memory
            or not memory.negative
            or library.verifier != memory.verifier
            or library.epoch != options.get("epoch", 1)
        ):
            raise ValueError("incompatible action policy")
        self.library = library
        self.recipients = frozenset(recipients)
        owners = options.get("owners") or {}
        facts = {
            tag
            for k, interface in memory.interfaces.items()
            if (owners.get(k, k), k) in self.recipients
            for tag in interface.facts
        }
        self.rules = tuple(r for r in library.snapshot(contract) if r.fact in facts)
        self.resolve, self.store = resolve, store
        binding = fingerprint(
            [
                contract,
                library.space,
                sorted(self.recipients),
                [r.id for r in self.rules],
            ]
        )
        super().__init__(initial, contract=binding, memory=memory, **options)

    def solve(self, verify, worker, *, current=lambda: True):
        def valid():
            return current() and self.library.current(self.rules)

        def act(turn):
            issue = self.pending[turn.ticket]
            k = turn.target
            state = dict(turn.context)
            interface = self.experience.spec.interfaces[k]
            if (
                (turn.actor, k) in self.recipients
                and turn.mode != "review"
                and isinstance(issue, Issue)
                and issue.scope == (k,)
                and issue.counterexample
                and set(issue.needs) == set(interface.needs)
                and not turn.memory.artifact
            ):
                source = self.resolve(state[k])
                if source and fingerprint(source) == state[k]:
                    options = {}
                    for rule in self.rules:
                        if rule.fact in interface.facts:
                            patch = rewrite(rule, source)
                            if patch and not self.experience.veto(
                                k, state, fingerprint(patch)
                            ):
                                options[patch] = rule.id
                    if len(options) == 1:
                        patch, key = options.popitem()
                        ref = self.store(patch)
                        if ref != fingerprint(patch):
                            raise ValueError("non-immutable artifact")
                        self.events.append(("action", turn.ticket, k, key, ref))
                        return ref
            return worker(turn)

        result = super().solve(verify, act, current=valid)
        return result if valid() else None
