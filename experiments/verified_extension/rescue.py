"""Online, reserve-backed extension. No cross-arm state or access to future outcomes."""

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice, pairwise
from types import MappingProxyType

from . import search as a
from .controller import Outcome
from .search import HERE, LIMIT, old

BINS = ("bin", "bin-exact")
LEARN = {"old_learn": old.ARMS, "rank_learn": a.PROPOSALS, "expand": a.PROPOSALS + BINS}
CONTROLS = {
    "first": None,
    "resume": "resume",
    "manual": a.PROPOSALS[0],
    "fixed_bin": BINS[0],
}
HALF = 16


def check_design():
    a.check_design()
    for line in (HERE / "followup.sha256").read_text().splitlines():
        h, path = line.split()
        if sha256((HERE / path).read_bytes()).hexdigest() != h:
            raise ValueError(f"Changed input {path}")


def cohorts():
    used = a.previous()
    for _, rows in a.cohorts():
        used.update(map(old.signature, rows))
    for name, start, cuts in (("main", 21, 2), ("shift", 31, 3)):
        rows = []
        for i in range(4096):
            rng = random.Random(f"fh-rescue-1/{name}/{i}")
            b, c = 4 + i % 4, start + i % 11
            while True:
                w = []
                for _ in range(b):
                    end = [0, *sorted(rng.sample(range(1, c), cuts)), c]
                    w.extend(y - x for x, y in pairwise(end))
                rng.shuffle(w)
                spec = {"capacity": c, "bins": b, "weights": w}
                sig = old.signature(spec)
                if sig not in used:
                    used.add(sig)
                    rows.append(spec)
                    break
        yield name, rows


def bins(s, exact):
    """Branch on completions of one bin, keeping original item identities."""
    w = s["weights"]
    cap = s["capacity"]
    answer = [-1] * len(w)
    order = tuple(sorted(range(len(w)), key=lambda i: -w[i]))

    def visit(free, b, space, start):
        yield None  # charge the ordering / anchor choice
        if space == cap:
            options = free[:1]
        else:
            options = sorted(
                (i for i in free if i >= start),
                key=lambda i: (w[order[i]] > space, exact and w[order[i]] != space),
            )
        seen = set()
        for i in options:
            weight = w[order[i]]
            if weight in seen:
                continue
            seen.add(weight)
            if weight > space:
                yield None
                continue
            answer[order[i]] = b
            rest = tuple(j for j in free if i != j)
            yield (
                answer.copy()
                if not rest and space == weight and b + 1 == s["bins"]
                else None
            )
            if rest:
                if space == weight:
                    if b + 1 < s["bins"]:
                        yield from visit(rest, b + 1, cap, 0)
                else:
                    yield from visit(rest, b, space - weight, i + 1)
            answer[order[i]] = -1

    yield from visit(tuple(range(len(order))), 0, cap, 0)


def take(s, stream, cap):
    if cap < 1:
        raise ValueError("Missing terminal slot")
    cost = 1
    for hit in islice(stream, cap - 1):
        cost += 1
        if hit is not None:
            if not a.verify(s, hit):
                raise ValueError("Bad witness")
            return Outcome(True, cost)
    return Outcome(False, cost)


def second(s, action, suspended, cap):
    if action == "resume":
        stream = suspended
    elif action in BINS:
        stream = bins(s, action == "bin-exact")
    elif action in old.ARMS:
        stream = (ans for _, _, ans in old.solver.steps(s, action))
    elif isinstance(action, a.Recipe):
        stream = a.events(s, action, 1)
    else:
        raise ValueError("Unknown rescue policy")
    return take(s, stream, cap)


def reserve(menu):
    return len(menu) + 2 + HALF * LIMIT * (len(menu) + 3)


def learn(failures, menu, tree):
    if len(failures) != 2 * HALF or not menu:
        raise ValueError("Expected calibration and validation halves")

    def grade(tasks, policy):
        solved = spent = 0
        for row in tasks:
            stream = None
            if policy == "resume":
                stream = a.incumbent(row, tree)
                prefix = take(row, stream, LIMIT)
                if prefix.accepted:
                    raise ValueError("Not a replayable miss")
                spent += prefix.spent
            result = second(row, policy, stream, LIMIT)
            spent += result.spent
            solved += result.accepted
        return solved, spent

    scores = [grade(failures[:HALF], policy) for policy in menu]
    index = max(range(len(scores)), key=lambda j: (scores[j][0], -scores[j][1]))
    checks = [grade(failures[HALF:], p) for p in ("resume", menu[index])]
    bill = len(menu) + 2 + sum(work for _, work in scores + checks)
    if bill > reserve(menu):
        raise ValueError("Exhausted development reserve")
    promoted = checks[1][0] > checks[0][0]
    return (menu[index] if promoted else "resume"), {
        "bill": bill,
        "index": index,
        "validation": checks,
        "promoted": promoted,
        "scores": scores,
    }


@dataclass
class Account:
    credit: int = 0
    spent: int = 0
    n: int = 0

    def charge(self, cost):
        if type(cost) is not int or not 0 <= cost <= self.credit:
            raise ValueError("No borrowing")
        self.credit -= cost
        self.spent += cost

    def settle(self, first, extra=None):
        first.checked(LIMIT)
        if extra is not None:
            if first.accepted:
                raise ValueError("Cannot replace a checked success")
            self.charge(extra.checked(LIMIT).spent)
        self.n += 1
        self.credit += LIMIT
        self.charge(first.spent)
        if self.spent + self.credit != self.n * LIMIT:
            raise ValueError("Account imbalance")


def simulate(rows, method, tree):
    if method not in LEARN and method not in CONTROLS:
        raise ValueError("Unrecognised method")
    menu = LEARN.get(method, ())
    action = "resume" if menu else CONTROLS[method]
    balance = Account()
    failures = []
    log = None
    labels = []
    extra_hits = 0
    tries = Counter()
    for i, s in enumerate(rows):
        if (
            menu
            and log is None
            and len(failures) == 2 * HALF
            and balance.credit >= reserve(menu)
        ):
            action, log = learn(failures, menu, tree)
            log.update(
                after=i,
                credit_before=balance.credit,
                source_digest=old.digest([dict(s) for s in failures]),
            )
            balance.charge(log["bill"])
        stream = a.incumbent(s, tree)
        first = take(s, stream, LIMIT)
        extra = None
        if not first.accepted:
            if menu and len(failures) < 2 * HALF:
                failures.append(MappingProxyType({**s, "weights": tuple(s["weights"])}))
            if action is not None and balance.credit:
                extra = second(s, action, stream, min(balance.credit, LIMIT))
                tries[str(action)] += 1
                extra_hits += extra.accepted
        balance.settle(first, extra)
        labels.append("1" if first.accepted or (extra and extra.accepted) else "0")
    return {
        **asdict(balance),
        "hits": labels.count("1"),
        "additional": extra_hits,
        "labels": "".join(labels),
        "training": log,
        "attempts": dict(tries),
    }


def experiment():
    check_design()
    tree = json.loads((old.HERE / "search.json").read_text())["policies"]["1"][
        "adaptive"
    ][2]
    result = {
        "actions": {
            n: [asdict(p) if isinstance(p, a.Recipe) else p for p in menu]
            for n, menu in LEARN.items()
        }
    }
    for name, rows in cohorts():
        data = {method: simulate(rows, method, tree) for method in (*CONTROLS, *LEARN)}
        union = "".join(
            "1" if any(old.solve(s, p, 256)[0] for p in old.ARMS) else "0" for s in rows
        )
        for arm in data.values():
            if a.relative(arm["labels"], data["first"]["labels"])["losses"]:
                raise ValueError("Regressed on initial pass")
            arm["vs_resume"] = a.relative(arm["labels"], data["resume"]["labels"])
            arm["outside"] = a.relative(arm["labels"], union)["wins"]
        result[name] = {"inputs": old.digest(rows), "runs": data, "union256": union}
    return result
