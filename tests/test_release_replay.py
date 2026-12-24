import ast
from types import SimpleNamespace as NS

import pytest

from experiments.release_replay.run import apply
from src.harness.body_edit import Region
from src.harness.compact_edit import body_only
from src.harness.failure_feedback import Feedback


@pytest.mark.parametrize("compact", [False, True])
def test_plain_and_delegated_full_function(compact):
    region = Region(
        "a.py", "def f(x=0):\n    # [docstring omitted]\n", "    return 0", "    "
    )
    search = NS(old=region.old, record=lambda *a, **kw: None, joint=NS(compact=compact))
    feedback = Feedback(search, region)
    raw = "def f( x = 0 ):\n    return x"
    expected = region.replacement("return x")
    assert feedback.normalize("w", raw) == expected["new"]
    if compact:
        raw = "\x60\x60\x60python\n" + raw + "\n\x60\x60\x60"
        raw = body_only(region, raw)
    assert region.replacement(raw) == expected
    region.validate(expected)
    assert feedback.normalize("w", "def f(x=0):\n    return x\nside_effect()") is None


@pytest.mark.parametrize(
    "text",
    [
        "def f(y=0):\n    return y",
        "def f(x=1):\n    return x",
        "def f(x=0):\n    return 0",
        "def g(x=0):\n    return x",
        "def f(x=0):\n    return x\na=1",
        "@decorate\ndef f(x=0):\n    return x",
        "async def f(x=0):\n    return x",
        "def f(x=0): return x",
        'def f(x=0):\n    return """a\nb"""',
    ],
)
def test_wrapper_does_not_change_contract(text):
    r = Region("a.py", "def f(x=0):\n", "    return 0", "    ")
    with pytest.raises(ValueError):
        r.replacement(body_only(r, text))


def test_nested_helper_and_async_multiline():
    r = Region("a.py", "async def f(\n    x,\n):\n", "    return 0", "    ")
    code = "def inner(x):\n    return 2*x\nreturn inner(x)"
    patch = r.replacement(code)
    assert patch == r.replacement("async def f(x):\n" + patch["new"])
    assert len(ast.parse(r.prefix + patch["new"]).body[0].body) == 2


def test_line_ranges_are_atomic():
    edits = [
        {"start": 1, "end": 2, "text": "x=0"},
        {"start": 3, "end": 3, "text": "return x"},
    ]
    assert apply("a\nb\nc", "edit", {"edits": edits}) == "x=0\nreturn x"
    assert not apply("a\nb\nc", "edit", {"edits": edits + edits})
