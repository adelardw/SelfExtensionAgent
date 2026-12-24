"""One fixed-budget comparison on original and unseen faults in release copies."""

import asyncio
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from experiments.external_plus import releases as base
from experiments.external_plus import scope
from experiments.external_plus.releases import (
    Fault,
    field,
    jobs,
    repair,
    sources,
)

ROOT = Path(__file__).parent.resolve() / "trial"
ARMS = ("solo", "previous", "recursive")
KNOWN = {**scope.CASES, "filtermap": base.CASES["filtermap"]}
NEW = {
    "closure": scope.FunctionFault(
        "networkx",
        "swe",
        KNOWN["longest"].target,
        KNOWN["longest"].suite,
        "    TC = G.copy()\n\n    if reflexive not in {None, True, False}:\n",
        "\n\n@not_implemented_for",
        (
            ("elif reflexive is True:", "elif reflexive is False:"),
            (
                "elif reflexive is False:\n            TC.add_edges_from((v, e[1])",
                "elif reflexive is True:\n            TC.add_edges_from((v, e[1])",
            ),
        ),
        "transitive_closure mishandles self loops. True requires a loop on every node, False only for nontrivial cycles and None should add none. Preserve existing edges, attributes, and support multigraphs.",
    ),
    "measure": scope.FunctionFault(
        "sklearn",
        "ml",
        KNOWN["adjusted"].target,
        KNOWN["adjusted"].suite,
        "    entropy_C = entropy(labels_true)\n    entropy_K = entropy(labels_pred)\n",
        "\n\n@validate_params(",
        (
            ("MI / (entropy_C) if entropy_C", "MI / (entropy_K) if entropy_C"),
            ("beta * homogeneity + completeness", "homogeneity + beta * completeness"),
        ),
        "homogeneity_completeness_v_measure reports wrong homogeneity and wrong weighted V scores on partially matching partitions. Restore the normalized information measures and the documented beta weighting, including zero entropy cases.",
    ),
    "length": Fault(
        "lean",
        "lean",
        KNOWN["filtermap"].target,
        "List.countP_le_length",
        "theorem countP_le_length : countP p l ≤ l.length := by\n",
        "\ngrind_pattern countP_le_length",
        (
            (
                "  simp only [countP_eq_length_filter]\n  apply length_filter_le\n",
                "  rfl\n",
            ),
        ),
        "Restore the proof of countP_le_length using declarations available in the prelude. Keep imports and theorem statement unchanged. No admissions.",
    ),
}
CASES = {**KNOWN, **NEW}
_baseline = base.settings
_driver = base.DRIVER


async def grade(c, body, root, full):
    # The unmodified upstream module is used for hidden scoring. Only the public
    # pytest subset and the injected function vary across Python targets.
    driver = _driver
    if c is NEW["closure"]:
        driver = (
            driver.replace("dag_longest_path", "transitive_closure")
            .replace("fn.decorator_list[:1]", "[]")
            .replace(
                "TestDagLongestPath and test_weighted",
                "test_reflexive_transitive_closure",
            )
        )
    if c is NEW["measure"]:
        driver = driver.replace(
            "adjusted_rand_score", "homogeneity_completeness_v_measure"
        ).replace(
            "test_non_consecutive_labels",
            "test_beta_parameter or test_homogeneous_but_not_complete_labeling",
        )
    with patch.object(base, "DRIVER", driver):
        return await base.grade(c, body, root, full)


def settings(arm, model):
    return {
        **_baseline("solo" if arm == "solo" else "recursive", model),
        "repair_paging": True,
        "repair_body": True,
        "swarm_failure_feedback": arm == "recursive",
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
    for path in (Path(__file__), Path(scope.__file__)):
        frozen["scripts"][str(path.relative_to(ROOT.parents[1]))] = (
            field.core.fingerprint(path.read_text())
        )
    frozen.update(
        known=list(KNOWN),
        fresh=list(NEW),
        criterion="Exploratory. No pooling across splits. Compare recursive vs previous with only swarm_failure_feedback toggled. No retries. Report counts for equal initial preview hashes separately. Solo receives the same body proposal interface.",
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for repo in sorted({c.repo for c in CASES.values()}):
                print(repo, sources.prepare(repo), flush=True)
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
                    "experiments.failure_feedback.run",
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
