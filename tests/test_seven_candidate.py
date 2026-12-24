import asyncio
from types import SimpleNamespace as NS

from test_evolution_runtime import policy

from experiments.seven.audit import audit
from src.harness.coevolution import SPACE, Joint, distance


def test_separate_profile():
    legacy, unified, private, ephemeral = asyncio.run(audit())
    for row in (legacy, unified):
        assert [x["samples"] for x in row["sessions"]] == [0, 1]
    for row in (private, ephemeral):
        assert not any(x["persistent"] for x in row["sessions"])
    assert {x["graph"] for x in unified["sessions"]} == {"session"}


def test_inherited_tie(tmp_path):
    s = policy(tmp_path, "case").search
    s.stage_preview = True
    s.hierarchy = NS(stage="task", hints=[])
    joint = Joint(s)
    for role, topology in (("group", None), ("repair", 0)):
        seed = joint.select("main", role, topology=topology)
        for g in SPACE:
            s.hierarchy.hints = [{"genes": "".join(map(str, g))}]
            result = joint.select("main", role, topology=topology)
            admissible = topology is None or g[0] == topology
            assert result == (g if admissible and distance(seed, g) == 1 else seed)
        s.hierarchy.hints = []
    g = (*seed[:-1], 1 - seed[-1])
    s.hierarchy.hints = [{"genes": "".join(map(str, g))}]
    assert joint.select("main", "repair") == g
    joint.observe("main", "repair", "test", g, "regression")
    assert joint.select("main", "repair") != g
