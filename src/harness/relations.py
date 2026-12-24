"""Bounded metamorphic tests generated from explicit universally quantified properties."""

from __future__ import annotations

import itertools
import re

from .probes import Law

_FN = r"([a-zA-Z][a-zA-Z0-9_]{0,55})"
_RULES = (
    ("length", rf"len\({_FN}\(x\)\) == len\(x\)"),
    ("permutation", rf"sorted\({_FN}\(x\)\) == sorted\(x\)"),
    ("idempotent", rf"{_FN}\(\1\(x\)\) == \1\(x\)"),
    ("reverse", rf"{_FN}\(x\) == \1\(x\[::\-1\]\)"),
    ("equivalent", rf"{_FN}\(x\) == {_FN}\(x\)"),
    ("concatenate", rf"{_FN}\(x \+ y\) == \1\(x\) \+ \1\(y\)"),
    ("monotone", rf"{_FN}\(x\) == sorted\(\1\(x\)\)"),
)


def relations(task):
    """No evaluation of instructions. Only identifiers and finite JSON inputs enter the sandbox."""
    rules = {}
    for line in task[:16000].splitlines():
        if len(line) > 240:
            continue
        expression, sep, domain = (
            line.strip().removesuffix(".").partition(" for all lists of ")
        )
        if not sep or domain not in ("integers", "strings"):
            continue
        for kind, pattern in _RULES:
            match = re.fullmatch(pattern, expression)
            if not match:
                continue
            atoms = (0, 1, -1) if domain == "integers" else ("", "a", "é")
            edge = (
                [2**31, -(2**31), 0, 0]
                if domain == "integers"
                else ["\n", "\t", ",", "\u0000", "a"]
            )
            # Generate in increasing length so the first failure is small.
            base = [
                list(xs) for n in range(4) for xs in itertools.product(atoms, repeat=n)
            ]
            cases = [*base, edge, list(reversed(edge)), list(atoms) * 5]
            if kind == "concatenate":
                cases = [
                    [x[:i], x[i:]] for x in cases for i in {0, len(x) // 2, len(x)}
                ]
                cases.sort(key=lambda pair: (len(pair[0]) + len(pair[1]), len(pair[0])))
            law = Law("relation_" + kind, match.groups(), tuple(cases))
            rules[law.label] = law
            if len(rules) == 6:
                return tuple(rules.values())
            break
    return tuple(rules.values())


DRIVER = """
def relation(kind,names,data):
    f=getattr(candidate,names[0])
    x=copy.deepcopy(data)
    if kind=='relation_concatenate':
        a,b=x
        return f(a+b)==f(a)+f(b)
    v=f(x)
    if kind=='relation_length':
        return len(v)==len(data)
    if kind=='relation_permutation':
        return sorted(v)==sorted(data)
    if kind=='relation_idempotent':
        return f(copy.deepcopy(v))==v
    if kind=='relation_reverse':
        return f(data[::-1])==v
    if kind=='relation_equivalent':
        return getattr(candidate,names[1])(copy.deepcopy(data))==v
    if kind=='relation_monotone':
        return v==sorted(v)
    raise ValueError('unknown relation')
"""
