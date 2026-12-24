"""Compile explicit paired affine dataflow into two isolated worker interfaces."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Pipeline:
    fit: str
    predict: str
    query: str
    scale_spec: str
    estimator_spec: str

    def request(self, target):
        if target == self.fit:
            return (
                f"Implement only def {target}(X): returning (offset, divisor) for "
                "column-wise (data - offset) / divisor. Use NumPy on training X of shape "
                "(n,d), axis=0. Return two scalars or vectors of length d. For division "
                "alone offset is 0. The host applies the map and handles zero divisors. "
                "Do not return transformed data. No second argument. Compute these statistics: "
                + self.scale_spec
            )
        if target == self.predict:
            return (
                f"Implement only def {target}(X, y, {self.query}): for ALREADY transformed "
                f"training X (n,d), labels y (n,), queries {self.query} (m,d). "
                "The host already applies preprocessing. No calls to other functions "
                "from this module. Return m original labels, one per query. "
                "NumPy only. Keep inputs unchanged. Estimator: " + self.estimator_spec
            )
        raise ValueError("unrecognized pipeline stage")

    def adapt(self, target, reply):
        """Wrap only the narrow, advertised argument list. Never execute a reply here."""
        if not reply or len(reply.encode()) > 16000:
            return ""
        try:
            tree = ast.parse(reply)
            if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
                return ""
            fn = tree.body[0]
            args = ["X"] if target == self.fit else ["X", "y", self.query]
            if (
                target not in (self.fit, self.predict)
                or fn.name != target
                or fn.decorator_list
                or ast.unparse(fn.args) != ", ".join(args)
                or any(
                    isinstance(n, (ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom))
                    or (isinstance(n, ast.Name) and n.id in (self.fit, self.predict))
                    for n in ast.walk(fn)
                )
            ):
                return ""
            if target == self.fit:
                wrapper = ast.parse(
                    f"def {self.fit}(X, Z):\n"
                    "    import numpy as np\n"
                    "    offset, divisor = _fit(X)\n"
                    "    divisor = np.where(np.asarray(divisor) == 0, 1, divisor)\n"
                    "    return (X - offset) / divisor, (Z - offset) / divisor"
                ).body[0]
                fn.name = "_fit"
                wrapper.body.insert(0, fn)
                return ast.unparse(wrapper)
            stmt = ast.parse(f"X, {self.query} = {self.fit}(X, {self.query})").body[0]
            fn.body.insert(0, stmt)
            return ast.unparse(fn)
        except (ValueError, SyntaxError, RecursionError, TypeError):
            return ""


def pipeline(task, laws, units):
    """Only opt in for an explicit, unambiguous producer-consumer contract."""
    fits = [law.names[0] for law in laws if law.kind == "transform_batch"]
    uses = [law.names[0] for law in laws if law.kind == "predict_batch"]
    if len(fits) != 1 or len(uses) != 1 or len(units) != 2 or len(task) > 6000:
        return None
    fit, predict = fits[0], uses[0]
    signatures = {u.name: u.signature for u in units}
    if (
        fit == predict
        or {fit, predict} & {"X", "Z", "y", "np", "X_test"}
        or signatures.get(fit) != "X, Z"
    ):
        return None
    query = re.fullmatch(r"X, y, (X_test|Z)", signatures.get(predict, ""))
    if not query or fit == query[1]:
        return None
    lines = [
        line.strip() for line in task.splitlines() if line.strip().startswith("def ")
    ]
    if len(lines) != 2 or max(map(len, lines)) > 450:
        return None
    feature = f"def {fit}(X, Z) returns two matrices after "
    classifier = f"def {predict}(X, y, {query[1]}) uses {fit} and "
    if not lines[0].startswith(feature) or not lines[1].startswith(classifier):
        return None
    spec = lines[0][len(feature) :]
    if not (
        spec.startswith(
            ("subtracting the training ", "dividing each column by the training ")
        )
        and "dividing" in spec
        and re.search(
            r"\b(?:use one for zero (?:divisors|range)|replacing zero divisors with one)\b",
            spec,
            re.IGNORECASE,
        )
        and not re.search(
            r"\b(?:then|log|round|except|unless|clip)\b",
            spec.removesuffix(" Never clip."),
            re.IGNORECASE,
        )
    ):
        return None
    return Pipeline(fit, predict, query[1], spec, lines[1][len(classifier) :])
