"""Cross-check the old ceiling with an iterative stack and verify escaping assignments."""

import json
from itertools import batched, islice

from . import rescue, search


def original_cost(spec, guard, cap=256):
    """No generator or code shared with the recursive reference search."""
    ordered = sorted(spec["weights"], reverse=True)
    tails = []
    cost = 0
    if guard in ("changed", "all"):
        sums = {0}
        for item in reversed(ordered):
            tails.append(sums)
            sums = sums | {v + item for v in sums}
            cost += 1
        tails.reverse()
    # Stack stores individual placements, before charging a probe.
    room = (spec["capacity"],) * spec["bins"]
    stack = [(room, 0, 0)]
    while stack and cost < cap:
        free, d, j = stack.pop()
        cost += 1
        residual = free[j] - ordered[d]
        if residual < 0:
            continue
        if d + 1 == len(ordered):
            return cost
        after = (*free[:j], residual, *free[j + 1 :])
        if guard == "min":
            cost += 1
            if 0 < residual < ordered[-1]:
                continue
        if guard in ("changed", "all"):
            valid = True
            for value in after if guard == "all" else (residual,):
                cost += 1
                if value not in tails[d]:
                    valid = False
                    break
            if not valid:
                continue
        for index in reversed(range(len(after))):
            if after[index] not in after[:index]:
                stack.append((after, d + 1, index))
    return None


def audit(report):
    result = []
    for name, rows in rescue.cohorts():
        table = report[name]
        data = table["runs"]
        if search.old.digest(rows) != table["inputs"]:
            raise ValueError("Input mismatch")
        if any(
            len(r["labels"]) != len(rows)
            or set(r["labels"]) - {"1", "0"}
            or r["spent"] + r["credit"] != len(rows) * 128
            or r["hits"] != r["labels"].count("1")
            for r in data.values()
        ):
            raise ValueError("Invalid run totals")
        policy = data["expand"]
        log = policy["training"]
        if not log["promoted"] or report["actions"]["expand"][log["index"]] != "bin":
            raise ValueError("Witness export requires a promoted bin search")
        tree = json.loads((search.HERE / "search.json").read_text())["tree"]
        credit = 0
        count = 0
        for i, (s, oldhit) in enumerate(zip(rows, table["union256"], strict=True)):
            if log["after"] == i:
                if credit != log["credit_before"] or credit < log["bill"]:
                    raise ValueError("Invalid funding")
                credit -= log["bill"]
            costs = [original_cost(s, guard) for guard in search.old.ARMS]
            if str(int(any(costs))) != oldhit:
                raise ValueError("Old ceiling mismatch")
            q = 0
            branch = tree
            while isinstance(branch, list):
                index, no, yes = branch
                q += 1
                branch = yes if search.old.question(s, index) else no
            path = (costs[branch] or 257) + q
            if (path <= 127) != (data["first"]["labels"][i] == "1"):
                raise ValueError("First-pass outcome mismatch")
            early = path <= 127
            hit = early
            if not early and credit > 0:
                available = min(credit, 128)
                if i < log["after"]:
                    hit = path <= 127 + available - 1
                    debit = min(available, path - 127 + 1)
                else:
                    debit = 1
                    for answer in islice(rescue.bins(s, False), available - 1):
                        debit += 1
                        if answer is not None:
                            hit = True
                            if oldhit == "0":
                                result.append(
                                    {"cohort": name, "row": i, "answer": answer, **s}
                                )
                                count += 1
                            break
                credit -= debit
            credit += 128 - min(128, 1 + path)
            if credit < 0 or hit != (policy["labels"][i] == "1"):
                raise ValueError(f"Different ledger or answer on {name} row {i}")
        if credit != policy["credit"] or count != policy["outside"]:
            raise ValueError("Escapes or charges mismatch")
    return result


def lean_input(records):
    # All literals generated internally from typed inputs, never from user text.
    def nat(n):
        if type(n) is not int or n < 0:
            raise ValueError("Expected a natural number")
        return str(n)

    def vector(ns):
        return "[" + ",".join(map(nat, ns)) + "]"

    lines = ["namespace Extension", "set_option maxHeartbeats 3000000"]
    for i, chunk in enumerate(batched(records, 12)):
        vals = [
            f"⟨{vector(r['weights'])},{nat(r['bins'])},{nat(r['capacity'])},{vector(r['answer'])}⟩"
            for r in chunk
        ]
        lines.extend(
            [
                f"def packet{i} : List Fill := [" + ",\n".join(vals) + "]",
                f"theorem pass{i} : packet{i}.all validFill = true := by decide +kernel",
                f"#print axioms pass{i}",
            ]
        )
    return "\n".join([*lines, "end Extension", ""])
