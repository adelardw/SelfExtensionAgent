"""Two new seeded faults, crossed by model and arm. No substitution of failed jobs."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

from experiments.repair_ledger import run as t

ROOT = Path(__file__).parent.resolve() / "trial"
ARMS = t.ARMS
jobs = t.jobs
base = t.base
repair = t.repair
CASES = {
    "closure": t.scope.FunctionFault(
        "networkx",
        "swe",
        t.graph.target,
        t.graph.suite,
        "    TC = G.copy()\n\n    if reflexive not in {None, True, False}:\n",
        '\n\n@not_implemented_for("undirected")\n@nx._dispatchable(preserve_all_attrs=True, returns_graph=True)\ndef transitive_closure_dag',
        (
            ("nx.descendants(G, v) | {v}", "nx.descendants(G, v)"),
            ("if e[1] not in TC[v]", "if e[1] != v and e[1] not in TC[v]"),
        ),
        "transitive_closure loses some self-loops. Restore all three documented reflexivity modes for graphs and multigraphs without changing existing edges.",
    ),
    "agreement": t.scope.FunctionFault(
        "sklearn",
        "ml",
        t.metric.target,
        t.metric.suite,
        "    contingency = pair_confusion_matrix(labels_true, labels_pred)\n",
        "\n\n@validate_params(",
        (
            ("contingency.diagonal().sum()", "contingency[1, 1]"),
            ("        return 1.0", "        return 0.0"),
        ),
        "rand_score gives incorrect pair agreement for partially matching clusters and degenerate partitions. Preserve validation and the API.",
    ),
}


async def grade(c, body, root, full):
    driver = t.prior._driver
    if c is CASES["closure"]:
        driver = (
            driver.replace("dag_longest_path", "transitive_closure")
            .replace("fn.decorator_list[:1]", "[]")
            .replace(
                "TestDagLongestPath and test_weighted",
                "test_transitive_closure and not dag_to_branching and not closure_dag",
            )
        )
    elif c is CASES["agreement"]:
        driver = driver.replace("adjusted_rand_score", "rand_score").replace(
            "test_non_consecutive_labels", "test_rand_score and not edge_cases"
        )
    else:
        raise ValueError("unregistered task")
    with patch.object(base, "DRIVER", driver):
        return await base.grade(c, body, root, full)


def settings(arm, model):
    return {
        **t.settings("solo" if arm == "solo" else "recursive", model),
        "swarm_range_guard": arm == "recursive",
        "swarm_checked_finish": arm == "recursive",
    }


def study():
    stack = t.ExitStack()
    for k, v in (
        ("ROOT", ROOT),
        ("ARMS", ARMS),
        ("CASES", CASES),
        ("settings", settings),
    ):
        stack.enter_context(patch.object(base, k, v))
    stack.enter_context(base.study())
    stack.enter_context(patch.object(repair, "grade", grade))
    return stack


def manifest():
    frozen = base.manifest()
    for p in (
        Path(__file__),
        Path(t.__file__),
        Path(t.prior.__file__),
        Path(t.scope.__file__),
    ):
        frozen["scripts"][str(p.relative_to(ROOT.parents[1]))] = (
            t.field.core.fingerprint(p.read_text())
        )
    frozen["criterion"] = (
        "Exploratory. New faults in known modules. Same caps. All assignments including failures. No claims of significance."
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        plan = ROOT / "manifest.json"
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            await repair.controls()
            t.field.core.freeze(plan, manifest())
            return
        if not plan.is_file():
            raise ValueError("prepare first")
        t.field.core.freeze(plan, manifest())
        if args == ["score"]:
            return await repair.score()
        if args != ["--live"]:
            raise ValueError("use prepare, --live or score")

        async def shard(i):
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", __spec__.name, "--live", str(i)
            )
            return await proc.wait()

        if any(await asyncio.gather(*(shard(i) for i in range(4)))):
            raise ValueError("incomplete trial")


async def worker(index):
    with study():
        if not (ROOT / "manifest.json").is_file() or index not in range(4):
            raise ValueError("unprepared")
        t.field.core.freeze(ROOT / "manifest.json", manifest())
        for job in [j for i in range(len(CASES)) for j in jobs(i)][index::4]:
            await repair.live(*job)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--live":
        asyncio.run(worker(int(sys.argv[2])))
    else:
        asyncio.run(main())
