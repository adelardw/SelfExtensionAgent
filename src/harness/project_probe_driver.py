"""Isolated relation runner. Receives only validated opcodes and synthetic inputs."""

import copy
import importlib
import json
import math
import os
import sys


def finite_number(x):
    return type(x) in (float, int) and math.isfinite(x)


def equal(a, b, approximate):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return (
            (approximate or type(a) is type(b))
            and len(a) == len(b)
            and all(equal(u, v, approximate) for u, v in zip(a, b))
        )
    if approximate and type(a) in (float, int) and type(b) in (float, int):
        if not (finite_number(a) and finite_number(b)):
            return False
        return math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-7)
    return bool(a == b)


def calculate(node, inputs, functions):
    op, *args = node
    if op == "const":
        return args[0]
    if op == "var":
        x = inputs[args[0]]
        return copy.deepcopy(x)
    values = [calculate(term, inputs, functions) for term in args]
    if op == "+":
        return values[0] + values[1]
    if op == "-":
        return values[0] - values[1]
    if op == "*":
        if not all(finite_number(x) for x in values):
            raise TypeError
        return values[0] * values[1]
    return functions[op](*values)


def observe(law, inputs, functions, reverse):
    left, relation, right = law
    try:
        if reverse:
            b = calculate(right, inputs, functions)
            a = calculate(left, inputs, functions)
        else:
            a = calculate(left, inputs, functions)
            b = calculate(right, inputs, functions)
        if relation == "<=":
            return int(not bool(a <= b))
        return int(not equal(a, b, relation == "~="))
    except Exception:  # noqa: BLE001 - exceptions from candidate functions are observations
        return 2


def main():
    with open("plan.json", encoding="utf8") as f:
        laws, cases, modules = json.load(f)
    sys.path.insert(0, os.path.abspath("code"))
    sys.path.append(os.path.abspath("runtime"))
    functions = {
        "sum": sum,
        "len": len,
        "abs": abs,
        "min": min,
        "max": max,
        "sorted": sorted,
    }
    for name, module in modules.items():
        imported = importlib.import_module(module)
        path = os.path.abspath(os.path.join("code", *module.split(".")) + ".py")
        if getattr(imported, "__file__", None) != path:
            raise ImportError("unexpected module origin")
        functions[name] = getattr(imported, name.split(".")[-1])
    statuses = [observe(laws[i], inputs, functions, False) for i, inputs in cases]
    for j in reversed(range(len(cases))):
        i, inputs = cases[j]
        if statuses[j] != observe(laws[i], inputs, functions, True):
            statuses[j] = 3
    print(json.dumps(statuses))


if __name__ == "__main__":
    main()
