"""Fresh release faults plus one separate diagnostic. Never rerun or replace an assignment."""

import asyncio
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from experiments.failure_feedback import run as prior
from experiments.failure_feedback.run import (
    Fault,
    base,
    field,
    jobs,
    repair,
    scope,
    sources,
)

ROOT = Path(__file__).parent.resolve() / "trial"
ARMS = ("solo", "previous", "recursive")
KNOWN = {"measure": prior.NEW["measure"]}
graph = prior.KNOWN["longest"]
metric = prior.KNOWN["adjusted"]
proof = prior.KNOWN["filtermap"]
NEW = {
    "period": scope.FunctionFault(
        "networkx",
        "swe",
        graph.target,
        graph.suite,
        "    s = arbitrary_element(G)\n    levels = {s: 0}\n",
        "\n\n@nx._dispatchable(preserve_all_attrs=True, returns_graph=True)\ndef transitive_closure",
        (
            ("levels[u] - levels[v] + 1", "levels[u] - levels[v]"),
            ("return g == 1", "return g <= 1"),
        ),
        "is_aperiodic misclassifies directed cycles and the case with no cycle. Compute whether the greatest common divisor of cycle lengths is one. Preserve all documented exceptions and linear complexity.",
    ),
    "pairwise": scope.FunctionFault(
        "sklearn",
        "ml",
        metric.target,
        metric.suite,
        "    c = c.astype(np.int64, copy=False)\n    tk = np.dot(c.data, c.data) - n_samples\n",
        "\n\n@validate_params(",
        (("c.sum(axis=1)", "c.sum(axis=0)"), ("np.sqrt(tk / qk)", "np.sqrt(pk / qk)")),
        "fowlkes_mallows_score is asymmetric under exchanging true and predicted labels. Restore the geometric mean of pairwise precision and recall. Preserve sparse inputs, integer range, and the zero-pair convention.",
    ),
    "positive": Fault(
        "lean",
        "lean",
        proof.target,
        "List.countP_pos_iff",
        "theorem countP_pos_iff {p} : 0 < countP p l ↔ ∃ a ∈ l, p a := by\n",
        "\n@[simp] theorem one_le_countP_iff",
        (
            (
                "  simp only [countP_eq_length_filter, length_pos_iff_exists_mem, mem_filter]\n",
                "  rfl\n",
            ),
        ),
        "Restore the proof of countP_pos_iff using existing imports only. Keep the statement fixed, no admissions.",
    ),
}
CASES = {**NEW, **KNOWN}


async def grade(c, body, root, full):
    if c is KNOWN["measure"] or c.domain == "lean":
        return await prior.grade(c, body, root, full)
    driver = prior._driver
    if c is NEW["period"]:
        driver = (
            driver.replace("dag_longest_path", "is_aperiodic")
            .replace("fn.decorator_list[:1]", "[]")
            .replace(
                "TestDagLongestPath and test_weighted",
                "test_is_aperiodic_cycle or test_is_aperiodic_single_node",
            )
        )
    elif c is NEW["pairwise"]:
        driver = driver.replace("adjusted_rand_score", "fowlkes_mallows_score").replace(
            "test_non_consecutive_labels",
            "test_fowlkes_mallows_score and not properties",
        )
    else:
        raise ValueError("unregistered task")
    with patch.object(base, "DRIVER", driver):
        return await base.grade(c, body, root, full)


def settings(arm, model):
    return {
        **prior.settings("solo" if arm == "solo" else "recursive", model),
        "swarm_repair_ledger": arm == "recursive",
    }


def study():
    stack = ExitStack()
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
    for path in (Path(__file__), Path(prior.__file__), Path(scope.__file__)):
        frozen["scripts"][str(path.relative_to(ROOT.parents[1]))] = (
            field.core.fingerprint(path.read_text())
        )
    frozen.update(
        known=list(KNOWN),
        fresh=list(NEW),
        criterion="Exploratory. Fresh tasks separately, diagnostic measure excluded. No retries. Recursive arms differ only in swarm_repair_ledger. Same maximum budgets. Report final checks and coverage by model, count all assigned runs.",
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for repo in sorted({c.repo for c in CASES.values()}):
                sources.prepare(repo)
            await repair.controls()
            field.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").is_file():
            raise ValueError("prepare first")
        field.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await repair.score()
            return
        if len(args) != 2 or args[1] != "--live":
            raise ValueError("--live required")
        shards = 6
        if args[0] == "live":

            async def shard(i):
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.repair_ledger.run",
                    str(i),
                    "--live",
                )
                return await proc.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(shards)))):
                raise ValueError("incomplete shard")
        elif args[0] in map(str, range(shards)):
            for job in [j for i in range(len(CASES)) for j in jobs(i)][
                int(args[0]) :: shards
            ]:
                await repair.live(*job)
        else:
            raise ValueError("invalid shard")


if __name__ == "__main__":
    asyncio.run(main())
