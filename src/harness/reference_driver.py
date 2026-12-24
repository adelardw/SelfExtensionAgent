"""Executed only inside an offline workspace. Never receives expected outputs."""

import copy
import importlib
import json
import math
import os
import sys


def encode(value, depth=0):
    if depth > 4:
        raise ValueError
    if type(value) in (tuple, list) and len(value) <= 64:
        return [encode(x, depth + 1) for x in value]
    if type(value) is str and len(value) <= 200 or type(value) is bool:
        return value
    if type(value) is int and value.bit_length() <= 1024:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ArithmeticError
        return value
    raise ValueError


def observe(fn, args):
    try:
        value = fn(*copy.deepcopy(args))
    except Exception:  # noqa: BLE001 - record status, never transmit exception details
        return [1, None]
    try:
        clean = encode(value)
        if len(json.dumps(clean, allow_nan=False)) <= 720:
            return [0, clean]
    except ArithmeticError:
        return [1, None]
    except ValueError:
        pass
    return [2, None]


def main():
    with open("requests.json", encoding="utf-8") as f:
        requests = json.load(f)
    sys.path.insert(0, os.path.abspath("code"))
    sys.path.append(os.path.abspath("runtime"))
    calls = []
    for module, name, args in requests:
        mod = importlib.import_module(module)
        file = os.path.abspath(os.path.join("code", *module.split(".")) + ".py")
        if getattr(mod, "__file__", None) != file:
            raise ImportError
        calls.append((getattr(mod, name), args))
    values = [observe(fn, args) for fn, args in calls]
    for i in reversed(range(len(calls))):
        if observe(*calls[i]) != values[i]:
            values[i] = [2, None]
    print(json.dumps(values, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
