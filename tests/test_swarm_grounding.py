from src.coding.swarm_grounding import exports, move_import, proof_plans


def test_relocate_sibling_preserves_alias_and_peers():
    symbols = exports(
        "pkg/index.py", "def find(x):\n return x\ndef later(\n", "use find", ""
    )
    assert symbols == {"find": "pkg.index"}
    observation = "ImportError: cannot import name 'find' from 'pkg.api'"
    source = "from .api import exists, find as f\nx=f(3)\n"
    assert move_import(source, observation, symbols, "pkg/run.py") == (
        "from .api import exists\nfrom .index import find as f\nx=f(3)\n"
    )
    for unsafe in [{}, {"find": None}, {"find": "other.helper"}, {"find": "pkg.api"}]:
        assert move_import(source, observation, unsafe, "pkg/run.py") is None
    assert move_import(source, "bad", symbols, "pkg/run.py") is None
    assert move_import(source * 2, observation, symbols, "pkg/run.py") is None
    assert move_import(source, observation, symbols, "run.py") is None
    assert (
        move_import("from .api import find; x=1", observation, symbols, "pkg/run.py")
        is None
    )


def test_local_forward_and_backward_calls_are_bounded():
    declarations = """
theorem signal (mode : Bool) (x : Nat) (hyp : Ready mode x) : Good x ∧ Safe x
theorem bogus; command (x : Nat) : Good x ∧ Good x
inductive Alive where
  | advance : Alive a → Valid a → Alive (next a)
theorem bound (p : Valid a) : next a ≤ maxVal
theorem extend (a : Alive v) (b : v ≤ maxVal) : Alive (next v)
"""
    goal = "theorem arbitrary (x : Nat) (valid : Valid x) : Alive (next x) := by"
    plans = list(proof_plans(declarations, goal))
    assert plans == ["  exact extend (Alive.advance x valid) (bound valid)\n"]
    goal = "theorem goalB (x : Nat) (h : Ready false x) : Good x := by"
    assert list(proof_plans(declarations, goal, 1)) == [
        "  have := signal false x (by grind)\n  grind\n"
    ]
    assert not list(proof_plans(declarations, goal, 0))
    assert not list(proof_plans(declarations, "invalid header"))


def test_task_named_interface_shares_the_original_read_budget(tmp_path):
    import asyncio
    import json

    from src.coding.harness import Workspace
    from src.coding.source_prefetch import prefetch_sources

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/filters.py").write_text(
        "# unrelated\n" * 110
        + "def token(x,\n y=None):\n return x\n\ndef other(): pass\n"
    )
    directory = tmp_path / ".sea"
    directory.mkdir()
    ws = Workspace(tmp_path, directory, {})
    result = asyncio.run(
        prefetch_sources(
            ws,
            "use token from pkg/filters.py",
            420,
            permitted={"tree", "read"},
            focus_api=True,
        )
    )
    text = result["reads"]["pkg/filters.py"]
    assert "pkg.filters.token" in text and "y=None" in text
    assert "other" not in text and "unrelated" not in text
    assert len(json.dumps(result["reads"], ensure_ascii=False).encode()) <= 420
    assert result["hashes"]["pkg/filters.py"] == ws.file_digest("pkg/filters.py")
    assert result["records"][0]["evidence_id"]


def test_candidate_retains_a_consumed_item_and_requires_the_iteration_shape():
    from src.coding.swarm_grounding import retain_first

    src = (
        "from itertools import groupby\n"
        "for k, itr in groupby(data):\n"
        "    first = normalize(next(iter(itr)))\n"
        "    items.append((first, list(itr))) # original group\n"
    )
    modified = retain_first(src)
    assert "normalize((_sw_first := next(iter(itr))))" in modified
    assert "[_sw_first, *itr])) # original group" in modified
    assert retain_first(modified) is None
    assert retain_first(src.replace("next(iter(itr))", "next(itr)"))
    assert retain_first(src + "    consume(itr)\n") is None
    assert retain_first(src.replace("itertools", "custom")) is None
    assert retain_first(src.replace("normalize", "_sw_first")) is None
    assert retain_first(src.replace("list(itr)", "list(another)")) is None
    assert retain_first(src.replace("normalize", "False and normalize")) is None
    assert retain_first(src[:-30] + "???") is None
