"""Line proposal to an existing exact edit. Only for wholly read small modules."""

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class Module:
    path: str
    old: str

    def replacement(self, content):
        try:
            ast.parse(content)
        except (SyntaxError, RecursionError) as exc:
            raise ValueError(
                f"Invalid Python edit at line {getattr(exc, 'lineno', None)}"
            ) from exc
        return {"old": self.old, "new": content, "path": self.path}
