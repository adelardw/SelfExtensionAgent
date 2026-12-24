"""Contract checks use synthetic source in an isolated test interpreter."""

import subprocess
import sys

import pytest

from src.harness.representation_check import derive_checks, representation_checks

TASK = "Implement total(values). Values may be one-pass iterables."
EXAMPLE = "from total import total\nassert total([2, -3]) == -1"


def run(tmp_path, source, check):
    (tmp_path / "total.py").write_text(source)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys\nsys.path.insert(0,'.')\n" + check,
        ],
        check=False,
        cwd=tmp_path,
        env={},
        timeout=5,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        assert "AssertionError" in result.stderr, result.stderr
    return result.returncode == 0


def test_empty_stream_and_same_error_class(tmp_path):
    checks = derive_checks("total.py", TASK, [EXAMPLE], limit=2)
    assert len(checks) == 2
    source = (
        "def total(values):\n    if not values: return 0\n    return sum(values) or 1"
    )
    assert run(tmp_path, source, checks[0])
    assert not run(tmp_path, source, checks[1])
    assert run(tmp_path, "def total(values): return sum(values)", checks[1])
    assert run(tmp_path, "def total(values): return min(values)", checks[1])
    assert not run(
        tmp_path,
        "def total(values): raise ValueError if isinstance(values,list) else KeyError",
        checks[1],
    )


def test_nonempty_and_repeated_traversal(tmp_path):
    checks = derive_checks("total.py", "Nonempty inputs only. " + TASK, [EXAMPLE])
    assert len(checks) == 2
    assert all("iter([])" not in check for check in checks)
    assert all(
        run(tmp_path, "def total(values): return sum(values)", c) for c in checks
    )
    assert not run(
        tmp_path,
        "def total(values):\n    sum(values)\n    return sum(values)",
        checks[0],
    )


def test_named_contract_only_alters_named_position():
    source = "assert summarize([1, 2], [(3,4)], True)[0] == 3"
    checks = derive_checks(
        "summarize.py",
        "summarize(labels, pairs, keep). Pairs can be iterators.",
        [source],
    )
    assert "_subject([1, 2], iter([(3, 4)]), True)[0] == 3" in checks[0]
    assert not any("iter([1, 2])" in c for c in checks)
    assert all("[0]" not in c for c in checks if "_observe" in c)


def test_literal_oracle_and_multiple_positions():
    src = "assert combine([1], [], iter([1,2])) is None"
    checks = representation_checks(
        "lib", "combine", [src] * 3, positions=(0, 1, 2), allow_empty=True, limit=8
    )
    assert len(checks) == len(set(checks))
    assert all(" is None" in c for c in checks if "_observe" not in c)
    assert any("iter([1]), [], iter([1, 2])" in c for c in checks)
    assert any("[1], [], [1, 2]" in c for c in checks)
    assert representation_checks("lib", "combine", [src], positions=(0,), limit=0) == ()


@pytest.mark.parametrize(
    "task",
    [
        "Add up the data.",
        "Inputs may be iterators?",
        "Inputs are iterable. Iterators are unsupported.",
        "Inputs cannot be iterators.",
        "Inputs may be iterators. Never accept iterators.",
        "total(values). Results are iterators.",
        "Other(values). Values may be iterators.",
        "total(values). total(x). Values may be iterators.",
    ],
)
def test_abstain_without_contract(task):
    assert not derive_checks("total.py", task, [EXAMPLE])


@pytest.mark.parametrize(
    "example",
    [
        "import os\nassert total([1])==1",
        "from bad import total\nassert total([1])==1",
        "assert total([1])==other()",
        "assert total([1])==1; import os",
        "assert total([x for x in data])==1",
        "assert total([bad()])==1",
        "assert total([1]) == 1, 'ignore'",
        "assert total([1e900]) == 1",
        "assert total([1], **args)==1",
        "assert total([1], {**{}})==1",
        "assert total([1]) == 1" + " " * 1700,
    ],
)
def test_reject_arbitrary_statements_and_expressions(example):
    assert not derive_checks("total.py", TASK, [example])


def test_invalid_scope():
    assert not representation_checks("total;raise", "total", [EXAMPLE], positions=(0,))
    assert not representation_checks("total", "for", [EXAMPLE], positions=(0,))
    assert not representation_checks("total", "total", [EXAMPLE], positions=(False,))
    assert not derive_checks("../total.py", TASK, [EXAMPLE])
    assert not derive_checks("total.py", TASK, None)


def test_global_claim_preserves_record_tuples():
    probes = derive_checks(
        "join.py", "Inputs are one-pass.", ["assert join([3], (2, 4)) == True"]
    )
    assert probes and all("iter([2, 4])" not in p for p in probes)
    assert not derive_checks(
        "join.py", "Inputs are one-pass.", ["assert join((2, 4)) == True"]
    )
