"""Bounded public input contrasts for prospective, falsifiable worker assignments."""

import ast
from collections import Counter
from dataclasses import replace

from .peer_examples import public_line


def shapes(line, name):
    """Only return vocabulary from this module. Never execute example text."""
    if not line or not line.startswith("assert "):
        return None
    try:
        tree = ast.parse(line)
    except (ValueError, SyntaxError, RecursionError):
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    calls = [
        n
        for n in ast.walk(tree.body[0].test)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == name
    ]
    if len(calls) != 1:
        return None
    tags = set()
    for i, arg in enumerate(calls[0].args[:6], 1):
        for node in ast.walk(arg):
            tag = None
            if isinstance(node, (ast.List, ast.Set, ast.Tuple, ast.Dict)):
                n = len(node.keys if isinstance(node, ast.Dict) else node.elts)
                tag = ("empty container", "singleton container", "multiple elements")[
                    min(n, 2)
                ]
            elif isinstance(node, ast.Constant):
                if type(node.value) in (float, int):
                    tag = "zero" if not node.value else "nonzero number"
                elif type(node.value) is str and not node.value:
                    tag = "empty string"
                elif node.value is None:
                    tag = "None"
            elif isinstance(node, ast.USub):
                tag = "unary minus"
            if tag:
                tags.add(f"argument {i} contains {tag}")
    return tags


def split(search, cases):
    if (
        not cases
        or not 2 <= len(cases) <= 64
        or not getattr(search.joint, "witnesses", False)
    ):
        return None
    name = search.checks[0]
    owner = getattr(search, "o", None)
    catalog = getattr(getattr(owner, "ws", None), "public_case_examples", None)
    if catalog is None:
        catalog = getattr(getattr(owner, "harness", None), "config", {}).get(
            "public_case_examples"
        )
    rows = catalog.get(name) if type(catalog) is dict else None
    if type(rows) is not dict:
        return None
    labels = {}
    for key in cases:
        tags = shapes(public_line(rows.get(key)), name)
        if tags is None:
            return None
        for tag in tags:
            labels.setdefault(tag, set()).add(key)
    choices = [
        (abs(2 * len(ids) - len(cases)), tag)
        for tag, ids in labels.items()
        if ids != cases
    ]
    if choices:
        _, tag = min(choices)
        left = frozenset(labels[tag])
        return tag, (left, cases - left)
    return None


class Conjectures:
    """Session-local evidence. No identifiers, examples or answers enter the logs."""

    def __init__(self):
        self.trials = Counter()
        self.useful = Counter()
        self.pending = None

    def price(self, search, category, cases, batches, values, plans, support):
        self.pending = None
        # No worker sees private case IDs. The repairer should preserve
        # working behavior even where public checks give no coverage.
        for action, jobs in batches.items():
            batches[action] = [
                replace(
                    j,
                    instruction=j.instruction
                    + " Minimize the diff. Preserve working branches and numerical precision."
                    " Check degenerate inputs and ties against the full specification.",
                )
                if j.role == "repair"
                else j
                for j in jobs
            ]
        if "pair" not in values:
            return
        contrast = split(search, cases)
        plan = plans.get("pair")
        diverse = bool(plan and len({p.kind for p in plan.probes}) == 2)
        key = (category, bool(contrast), diverse)
        n = self.trials[key]
        # One exploration allowance, replacing three overlapping width bonuses.
        # The second slot can add coverage or rescue a failed first attempt.
        prior = 0.6 if contrast and diverse else 0.32 if diverse else 0.12
        marginal = (2 * prior + self.useful[key]) / (2 + n)
        adjustment = (0.50 * marginal - 0.15 - 0.06 / (2 + n) ** 0.5) / (
            1 + support
        ) ** 0.5
        values["pair"] += adjustment
        if contrast:
            tag, masks = contrast
            batches["pair"] = [
                replace(
                    j,
                    instruction=j.instruction
                    + f" Falsify the hypothesis that the defect occurs when this condition is {truth}: {tag}."
                    " Check the opposite case too. Repair the general contract.",
                )
                for j, truth in zip(batches["pair"], ("true", "false"), strict=True)
            ]
        else:
            masks = None
        self.pending = key, masks
        search.record(
            "marginal-worker",
            contrast=bool(contrast),
            diverse=diverse,
            comparable=n,
            adjustment=round(adjustment, 5),
        )

    def observe(self, search, parent, children):
        if not self.pending or len(children) != 2 or not parent:
            return
        key, masks = self.pending
        self.pending = None
        gains = [parent - child if child <= parent else set() for child in children]
        unique = [len(gains[i] - gains[1 - i]) for i in range(2)]
        hits = [len(g & m) for g, m in zip(gains, masks, strict=True)] if masks else []
        self.trials[key] += 1
        self.useful[key] += unique[1] / len(parent)
        search.record(
            "contrast-result",
            unique=unique,
            predicted_hits=hits,
            targets=[len(m) for m in masks] if masks else [],
        )
