"""Generate and run bounded, data-only search extensions."""

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from itertools import islice, pairwise, product
from pathlib import Path

from experiments.foundation_bounds import evaluate as old

from .controller import Outcome, deploy, select

HERE = Path(__file__).resolve().parent
LIMIT = 128
RANKS = ("tight", "loose", "exact")


@dataclass(frozen=True)
class Recipe:
    rank: str
    guard: str

    def __post_init__(self):
        if self.rank not in RANKS or self.guard not in old.ARMS:
            raise ValueError("Unknown instruction")

    def order(self, free, w):
        def key(j):
            c = free[j]
            if c < w:
                return 1, 0
            return (
                0,
                c
                if self.rank == "tight"
                else -c
                if self.rank == "loose"
                else int(c != w),
            )

        return sorted(range(len(free)), key=key)


PROPOSALS = tuple(Recipe(*p) for p in product(RANKS, old.ARMS))


def check_design():
    for line in (HERE / "design.sha256").read_text().splitlines():
        h, path = line.split()
        if sha256((HERE / path).read_bytes()).hexdigest() != h:
            raise ValueError(f"Changed input {path}")


def previous():
    train = list(old.solver.fresh())
    used = {
        old.signature(r["spec"])
        for part in json.loads(old.solver.search.OLD.read_text()).values()
        for r in part["inputs"]
    }
    used.update(old.signature(s) for _, s in old.solver.search.tasks())
    used.update(map(old.signature, train))
    for _, rows in old.generate(train):
        used.update(map(old.signature, rows))
    return used


def cohorts():
    used = previous()
    for name, start, cuts in (("main", 21, 2), ("shift", 31, 3)):
        rows = []
        for i in range(4096):
            rng = random.Random(f"fh-expand-1/{name}/{i}")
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


def verify(s, answer):
    # Independent of the search state, in original item order.
    if len(answer) != len(s["weights"]) or any(
        type(j) is not int or not 0 <= j < s["bins"] for j in answer
    ):
        return False
    return all(
        sum(w for w, j in zip(s["weights"], answer, strict=True) if j == b)
        == s["capacity"]
        for b in range(s["bins"])
    )


def events(s, recipe, price):
    weights = s["weights"]
    items = sorted(range(len(weights)), key=lambda i: -weights[i])
    free = [s["capacity"]] * s["bins"]
    assign = [-1] * len(items)
    mode = recipe.guard
    if mode in ("changed", "all"):
        sums = [1] * (len(items) + 1)
        for i in range(len(items) - 1, -1, -1):
            sums[i] = sums[i + 1] | (sums[i + 1] << weights[items[i]])
            yield None

    def visit(depth):
        i = items[depth]
        w = weights[i]
        seen = set()
        for _ in range(price):
            yield None
        for j in recipe.order(free, w):
            c = free[j]
            if c in seen:
                continue
            seen.add(c)
            if c < w:
                yield None
                continue
            assign[i] = j
            free[j] -= w
            last = depth + 1 == len(items)
            yield assign.copy() if last else None
            if not last:
                keep = True
                if mode == "min":
                    yield None
                    keep = not (0 < free[j] < weights[items[-1]])
                elif mode != "bare":
                    for residual in free if mode == "all" else (free[j],):
                        yield None
                        if not ((sums[depth + 1] >> residual) & 1):
                            keep = False
                            break
                if keep:
                    yield from visit(depth + 1)
            free[j] = c

    yield from visit(0)


def incumbent(spec, tree):
    while isinstance(tree, list):
        q, left, right = tree
        tree = right if old.question(spec, q) else left
        yield None
    for _, _, answer in old.solver.steps(spec, old.ARMS[tree]):
        yield answer


def run(s, action, cap, *, tree, price):
    if cap < 1 or price not in (1, 2):
        raise ValueError("No verification slot or invalid price")
    stream = incumbent(s, tree) if action is None else events(s, action, price)
    spent = 1
    for answer in islice(stream, cap - 1):
        spent += 1
        if answer is not None:
            if not verify(s, answer):
                raise ValueError("Invalid witness")
            return Outcome(True, spent)
    return Outcome(False, spent)


def attempt(rows, action, runner, bill=0, carry=False):
    budget = len(rows) * LIMIT
    caps = Counter()
    spent = bill
    labels = []
    for cap, out in deploy(rows, action, runner, budget=budget, bill=bill, carry=carry):
        caps[cap] += 1
        spent += out.spent
        labels.append("1" if out.accepted else "0")
    if spent > budget or len(labels) != len(rows):
        raise ValueError("Overspend or missing outcome")
    return {
        "hits": labels.count("1"),
        "bill": bill,
        "spent": spent,
        "caps": {str(k): v for k, v in sorted(caps.items())},
        "labels": "".join(labels),
    }


def relative(a, b):
    pairs = Counter(zip(a, b, strict=True))
    return {"wins": pairs["1", "0"], "losses": pairs["0", "1"]}


def cell(rows, train, tree, price, union=None, full=False):
    runner = partial(run, tree=tree, price=price)
    pick = select(train, None, PROPOSALS, runner, cap=LIMIT, budget=LIMIT * len(rows))
    table = {
        "old": attempt(rows, None, runner),
        "paid": attempt(rows, pick.action, runner, pick.bill),
    }
    if full:
        table.update(
            sham=attempt(rows, None, runner, pick.bill),
            manual=attempt(rows, PROPOSALS[0], runner),
            free=attempt(rows, pick.action, runner),
            old_carry=attempt(rows, None, runner, carry=True),
            paid_carry=attempt(rows, pick.action, runner, pick.bill, True),
        )
    for key, row in table.items():
        base = table["old_carry" if key.endswith("_carry") else "old"]
        row.update(relative(row["labels"], base["labels"]))
        if union is not None and not key.endswith("_carry"):
            row["outside"] = relative(row["labels"], union)["wins"]
    report = {"selection": asdict(pick), "runs": table}
    if full:
        report["posthoc"] = [attempt(rows, p, runner)["hits"] for p in PROPOSALS]
    return report


def experiment():
    check_design()
    train = list(islice(old.solver.fresh(), 96))
    tree = json.loads((old.HERE / "search.json").read_text())["policies"]["1"][
        "adaptive"
    ][2]
    result = {
        "recipes": [asdict(p) for p in PROPOSALS],
        "training": old.digest(train),
        "tree": tree,
    }
    for name, rows in cohorts():
        # Generous comparator: even the terminal slot is free for this upper bound.
        union = "".join(str(int(min(r) <= LIMIT)) for r in old.measure(rows))
        result[name] = {
            "inputs": old.digest(rows),
            "old_union": union,
            "base": cell(rows, train, tree, 1, union, True),
            "sensitivity": cell(rows, train, tree, 2, union, True),
            "prefixes": {
                str(n): cell(rows[:n], train, tree, 1, union[:n])
                for n in (512, 1024, 2048)
            },
        }
    return result
