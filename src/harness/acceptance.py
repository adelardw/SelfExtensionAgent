"""One decision for delivery and reuse. No model output is evidence by itself."""

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import IntEnum


class Verdict(IntEnum):
    BLOCKED = 0
    PROVISIONAL = 1
    ACCEPTED = 2
    REUSABLE = 3


@dataclass(frozen=True)
class Evidence:
    finished: bool
    fresh: bool
    registered: bool
    independent: bool
    disputed: bool
    strict: bool
    learning: bool
    recovered: bool

    def decide(self):
        if not self.finished or not self.fresh:
            return Verdict.BLOCKED
        if self.disputed or not self.registered or not self.independent:
            return Verdict.BLOCKED if self.strict else Verdict.PROVISIONAL
        if self.learning and not self.recovered:
            return Verdict.REUSABLE
        return Verdict.ACCEPTED


def contract_id(refs):
    if not refs:
        return None
    content = json.dumps(
        {p: asdict(r) for p, r in refs.items()}, sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(content.encode()).hexdigest()


def read_contract(path, root):
    """The operator supplies inert samples outside the agent's working tree."""
    from .verification import Reference

    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 65536
        or path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError(
            "Expected a regular reference file outside the workspace (up to 64 KiB)"
        )

    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate reference field")
        return dict(items)

    data = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(data, dict) or not 1 <= len(data) <= 4:
        raise ValueError("Expected one to four module references")
    refs = {}
    for name, spec in data.items():
        if (
            not name.endswith(".py")
            or any(p in {"", ".", ".."} for p in name.split("/"))
            or not isinstance(spec, dict)
            or set(spec) != {"function", "samples"}
            or not isinstance(spec["function"], str)
            or not spec["function"].isidentifier()
            or not isinstance(spec["samples"], list)
            or not 3 <= len(spec["samples"]) <= 24
            or any(
                not isinstance(row, list)
                or len(row) != 2
                or not isinstance(row[0], list)
                for row in spec["samples"]
            )
        ):
            raise ValueError(
                "Expected module.py with function and 3..24 [args, expected] samples"
            )
        rows = spec["samples"]
        if len(
            {json.dumps(x, sort_keys=True, allow_nan=False) for x, _ in rows}
        ) != len(rows):
            raise ValueError("Repeated sample input")
        refs[name] = Reference(spec["function"], tuple(rows))
    return refs


def tree_digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def normalize_check(result):
    code = result.get("exit_code", 0)
    if (
        result.get("ok") is not True
        or type(code) is not int
        or code != 0
        or any(
            result.get(k) for k in ("timed_out", "denied", "truncated", "needs_input")
        )
    ):
        return {**result, "ok": False}
    return result
