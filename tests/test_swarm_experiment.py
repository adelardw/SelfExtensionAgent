from itertools import permutations, product

from experiments.swarm_policy.analyze import holm, sign_tail, summarize
from experiments.swarm_policy.offline import assess, encode
from experiments.swarm_policy.train import ROLES, waves


def test_replay_preserves_all_wave_shapes_and_early_stopping():
    row = {"hits": ["reason"], "bytes": {k: 300 for k in ROLES}}
    for g in product(permutations(ROLES), range(4), range(4)):
        assert waves(encode(waves(g))) == waves(g)
    grouped = assess([["repair", "reason"], ["implement"]], row)
    assert grouped["workers"] == 2 and grouped["context_bytes"] == 600
    assert grouped["hit"] == 1 and grouped["rounds"] == 1
    assert assess([], row)["utility"] == 0


def test_paired_statistics_exclude_ties_and_control_multiple_comparisons():
    assert sign_tail(0, 0) == 1
    assert sign_tail(2, 1) == 0.5
    assert sign_tail(6, 0) == 1 / 64
    assert holm({"x": 0.1, "y": 0.11, "z": 0.9}) == {
        "x": 0.1 * 3,
        "y": 0.1 * 3,
        "z": 0.9,
    }
    assert not summarize([])["strict_consistency"]
    assert not summarize([])["all_holm_below_005"]
