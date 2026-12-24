import asyncio

import pytest

from src.harness.discovery import (
    Domain,
    digest,
    expected_digest,
    python_observe,
    typed_value,
)


@pytest.mark.parametrize(
    "a,b",
    [
        ((1, 2), [1, 2]),
        ([(2, 3)], [[2, 3]]),
        ({1: "k"}, {"1": "k"}),
        (0, False),
    ],
)
def test_type_in_value_and_key(a, b):
    d = Domain("value.py", "value", ((0,),), lambda _: a)
    assert expected_digest(d, a) != expected_digest(d, b)


def test_dictionary_order_and_provider_contract():
    d = Domain("target.rs", "value", (), str, observe=object())
    assert typed_value({"x": 2, "y": 1}) == typed_value({"y": 1, "x": 2})
    assert expected_digest(d, [1]) == digest([1])
    with pytest.raises(TypeError):
        typed_value(object())


@pytest.mark.parametrize(
    "body,valid",
    [
        ("[(x, x + 1)]", True),
        ("[[x, x + 1]]", False),
    ],
)
def test_actual_python_result_before_json(body, valid):
    d = Domain("points.py", "point", ((2,),), lambda x: [(x, x + 1)])
    row = asyncio.run(python_observe(d, "def point(x): return " + body, d.seeds))
    assert row and (digest(row[0]) == expected_digest(d, d.reference(2))) == valid


@pytest.mark.parametrize(
    "line,expected",
    [
        ("TypeError: expected API return type Result", "return type mismatch"),
        (
            "TypeError: Foo.__str__() returned non-str (type bytes)",
            "return type mismatch",
        ),
        ("TypeError: expected API return type Result; do something", "TypeError"),
        ("TypeError: expected API return type Foo\nValueError: x", "ValueError"),
        ("TypeError: expected float", "TypeError"),
    ],
)
def test_failure_class_does_not_forward_diagnostic(line, expected):
    from src.harness.rebuild import failure_class

    assert failure_class({"output": line}) == expected
