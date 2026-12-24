from types import SimpleNamespace as NS

from src.harness.body_edit import Region
from src.harness.coevolution import Joint
from src.harness.failure_feedback import Feedback, structural_splits


def test_structural_proof_respects_joint_policy_and_edit_boundary():
    header = "theorem e (xs ys : List Nat) : xs ++ ys = xs ++ ys := by\n"
    region = Region("Example.lean", header, "  fail", "  ")
    old = header + region.old

    def attempts(**kwargs):
        config = {"swarm_diversity": True, **kwargs}
        state = NS(before=old, old=old, o=NS(harness=NS(config=config)))
        state.joint = Joint(state)
        proposals = list(Feedback(state, region).tactics())[:3]
        for new, _, _ in proposals:
            region.validate({"path": region.path, "old": old, "new": new})
        return proposals

    on = attempts()
    off = attempts(swarm_structural_proof=False)
    assert on[0] == off[0]
    assert on[1:] == [
        (header + "  cases xs <;> cases ys <;> " + k, "cases-" + k, None)
        for k in ("simp", "rfl")
    ]
    for config in (
        {"swarm_methods": False, "swarm_compact_edit": False},
        {"swarm_diversity": False},
        {"swarm_structural_proof": False},
    ):
        assert not any(key.startswith("cases-") for _, key, _ in attempts(**config))


def test_structural_split_fail_closed():
    for clause in (
        "(xs : List Nat) : xss = []",
        "(x; skip : Array Nat) : x = x",
        "(x y z : List Nat) : x = y ++ z",
        "(end : String) : end = end",
        "(x : Nat) : x = x",
    ):
        assert not structural_splits("theorem ex " + clause + " := by")
    assert not structural_splits("x" * 1201 + " (y : List Nat) : y = []")
    assert (
        structural_splits("theorem ex {x' : Option α} : x' = x' := by")[0][0]
        == "cases x' <;> simp"
    )
