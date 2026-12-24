import ast
import textwrap

import pytest

from src.harness.repair_ledger import combine_subtrees


@pytest.mark.parametrize(
    "old,a,b,out",
    [
        (
            "    return (f(a), g(b))",
            "    return (a, g(b))",
            "    return (f(a), b)",
            "    return (a,b)",
        ),
        (
            "    if not x:\n        y = 0",
            "    if x:\n        y = 0",
            "    if not x:\n        y = 1",
            "    if x:\n        y = 1",
        ),
        (
            "    for i in range(1):\n        send(i)",
            "    for i in range(3):\n        send(i)",
            "    for i in range(1):\n        emit(i)",
            "    for i in range(3):\n        emit(i)",
        ),
    ],
)
def test_nested_ast_merge(old, a, b, out):
    for x, y in ((a, b), (b, a)):
        code = combine_subtrees(old, x, y)
        assert code.startswith("    ")
        assert ast.dump(ast.parse(textwrap.dedent(code))) == ast.dump(
            ast.parse(textwrap.dedent(out))
        )


@pytest.mark.parametrize(
    "left,right",
    [
        ("return x", "return y"),
        ("return g(a,1)", "return g(a,2)"),
        ("return f(a)", "return f(a,2)"),
        ("return f(b,1)", "return f(b,1)"),
        ("return f(a,1)", "return f(a,2)"),
        ("return f(b,1)", "return f(a,)\nreturn a"),
        ("return (", "return b"),
        ("return f(b,1)", "import sys\nreturn f(a,2)"),
    ],
)
def test_reject_conflicts(left, right):
    assert combine_subtrees("return f(a,1)", left, right) is None
