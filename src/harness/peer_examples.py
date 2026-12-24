"""Small public witnesses for a directed comparison, never candidate output."""

import re

from src.security.sensitive import SecurityViolation, guard_text


def public_line(value):
    """Keep printable examples, or remove one simple matching import."""
    if type(value) is not str or len(value) > 240 or len(value.encode()) > 240:
        return None
    try:
        guard_text(value)
    except SecurityViolation:
        return None
    if "\n" in value:
        header, line = value.split("\n", 1)
        match = re.fullmatch(r"from ([a-zA-Z]\w*) import \1", header, re.ASCII)
        if not match or not line.startswith(f"assert {match[1]}("):
            return None
        value = line
    return value if value.isprintable() and value.strip() else None


def public_delta(search, name, fixed, protect):
    if not getattr(getattr(search, "joint", None), "witnesses", False):
        return {}
    owner = getattr(search, "o", None)
    catalog = getattr(getattr(owner, "ws", None), "public_case_examples", None)
    if catalog is None:
        catalog = getattr(getattr(owner, "harness", None), "config", {}).get(
            "public_case_examples"
        )
    rows = catalog.get(name) if type(catalog) is dict else None
    if type(rows) is not dict:
        return {}
    # Only operator-published input/output examples. Avoid sending imports and
    # diagnostic metadata. Never expose a case ID, traceback or sibling code.
    for field, items in (("fix", fixed), ("keep", protect)):
        available = []
        for key in items:
            line = public_line(rows.get(key))
            if not line or not line.startswith("assert ") or len(line.encode()) > 110:
                continue
            available.append(line[7:])
        if available:
            return {field: min(available, key=lambda s: (len(s.encode()), s))}
    return {}
