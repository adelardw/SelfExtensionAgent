"""One fixed allocation per release/model/arm, with independent scoring after inference."""

import ast
import asyncio
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from experiments.external_plus.scope import FunctionFault
from experiments.repair_ledger import run as previous
from experiments.repair_ledger.run import Fault, base, field, repair, sources
from experiments.swarm_holdout import transfer

ROOT = Path(__file__).resolve().parent / "trial"
ARMS = ("solo", "previous", "recursive")
MODELS = base.MODELS
HEADER = (
    "theorem head_cons_tail (x : List α) (h : x ≠ []) : x.head h :: x.tail = x := by\n"
)
CASES = {
    "mutual": FunctionFault(
        "networkx",
        "swe",
        "networkx/algorithms/reciprocity.py",
        "networkx/algorithms/tests/test_reciprocity.py",
        "    n = G.nbunch_iter(nodes)\n",
        "\n\n@not_implemented_for",
        (("pred & succ", "pred | succ"), ("2 * len(overlap)", "len(overlap)")),
        "Fix _reciprocity_iter for partially reciprocated directed graphs. Report the fraction of incident edges having a reverse edge for each selected vertex, preserving isolated vertices and iteration order.",
    ),
    "joint_area": FunctionFault(
        "sklearn",
        "ml",
        "sklearn/metrics/cluster/_bicluster.py",
        "sklearn/metrics/cluster/tests/test_bicluster.py",
        "    intersection = ",
        "\n\ndef _pairwise_similarity",
        (
            (" * (a_cols * b_cols).sum()", " + (a_cols * b_cols).sum()"),
            ("a_size + b_size - intersection", "a_size + b_size + intersection"),
        ),
        "Restore _jaccard for two biclusters defined by Boolean masks over rows and columns. Use the Jaccard coefficient over cells. Avoid constructing dense matrices.",
    ),
    "all_equal": Fault(
        "lean",
        "lean",
        "src/Init/Data/List/Count.lean",
        "List.count_eq_length",
        "theorem count_eq_length {l : List α} : count a l = l.length ↔ ∀ b ∈ l, a = b := by\n",
        "\n@[simp] theorem count_replicate_self",
        (
            (
                "  refine ⟨fun h b hb => Eq.symm ?_, fun h b hb => ?_⟩\n  · simpa using h b hb\n  · rw [h b hb, beq_self_eq_true]",
                "  rfl",
            ),
        ),
        "Restore count_eq_length in the original Lean prelude. Keep its binders and imports. Prove both directions without admissions.",
    ),
    "slug": FunctionFault(
        "django",
        "swe",
        "django/utils/text.py",
        "tests/utils_tests/test_text.py",
        "    value = str(value)\n    if allow_unicode:",
        "\n\ndef camel_case_to_spaces",
        (
            ('normalize("NFKD", value)', 'normalize("NFC", value)'),
            ('r"[-\\s]+"', 'r"\\s"'),
            ('.strip("-_")', '.strip("-")'),
        ),
        "Fix slugify in ASCII and Unicode modes. Preserve transliterable accented letters in ASCII, collapse runs of separators to a dash, and strip boundary separators and underscores as documented.",
    ),
    "holdout": FunctionFault(
        "keras",
        "ml",
        "keras/src/utils/dataset_utils.py",
        "keras/src/utils/dataset_utils_test.py",
        "    if not validation_split:\n        return samples, labels\n",
        "\n\ndef labels_to_dataset",
        (
            ("labels[:-num_val_samples]", "labels[-num_val_samples:]"),
            ("samples[-num_val_samples:]", "samples[:num_val_samples]"),
        ),
        "Fix get_training_or_validation_split. Training takes the prefix and validation the trailing fraction. Preserve sample and label alignment including missing labels and the original validation rules.",
    ),
    "decompose": Fault(
        "mathlib",
        "lean",
        "Mathlib/Data/List/Basic.lean",
        "head_cons_tail",
        HEADER,
        "\ntheorem head_eq_getElem_zero",
        (("  cases x <;> simp at h ⊢", "  rfl"),),
        "Restore the proof of head_cons_tail. The checker extracts the fixed theorem in Lean Std. Preserve the statement and use ordinary tactics without admissions.",
    ),
}
# The Python grader extracts the target from its original module. No answer is executed on the host.
SETUP = {
    "networkx": ("_reciprocity_iter", "import networkx as nx\n"),
    "sklearn": ("_jaccard", "import numpy as np\n"),
    "django": ("slugify", "import re,unicodedata\n"),
    "keras": (
        "get_training_or_validation_split",
        "from types import SimpleNamespace\nio_utils=SimpleNamespace(print_msg=lambda msg: None)\n",
    ),
}
PUBLIC = {
    "networkx": """G=nx.DiGraph([(0,1),(1,0),(1,2)])
assert dict(_reciprocity_iter(G,None))=={0:1.,1:2/3,2:0.}
""",
    "sklearn": """r,c=np.array([1,0,1]),np.array([1,1,1])
assert _jaccard(r,c,r,c)==1.
""",
    "django": """assert slugify(' Crème  -- brûlée__')=='creme-brulee'
""",
    "keras": """a=list(range(8))
assert get_training_or_validation_split(a,a,.25,'training')==(a[:6],a[:6])
assert get_training_or_validation_split(a,a,.25,'validation')==(a[6:],a[6:])
""",
}
HIDDEN = {
    "networkx": """import itertools
for mask in range(64):
 G=nx.DiGraph()
 G.add_nodes_from(range(4))
 G.add_edges_from(e for i,e in enumerate(itertools.permutations(range(3),2)) if mask>>i&1)
 for nodes in (None,[2,0],[3]):
  assert list(_reciprocity_iter(G,nodes))==list(reference(G,nodes))
""",
    "sklearn": """import itertools
def masks(n):
 return [np.array(x,dtype=bool) for x in itertools.product((0,1),repeat=n) if any(x)]
for args in itertools.product(masks(3),masks(2),masks(3),masks(2)):
 assert abs(_jaccard(*args)-reference(*args))<1e-12
""",
    "django": """for text in ['__À á---B__','___','foo---bar','東京  -- Café', 'Ａ_B ß', 'ℌ 42!!','___abc_-','a\\tb  c',123]:
 for mode in [True,False]:
  assert slugify(text,mode)==reference(text,mode)
""",
    "keras": """for n in (7,11,101):
 for frac in (0.,.2,.5,.75):
  for part in ('training','validation'):
   for labels in (None,list(reversed(range(n)))):
    args=(list(range(n)),labels,frac,part)
    assert get_training_or_validation_split(*args)==reference(*args)
try:get_training_or_validation_split([1,2],None,.5,'bad')
except ValueError:pass
else:raise AssertionError
""",
}


def python_case(c, source):
    name, prefix = SETUP[c.repo]
    (fn,) = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    return prefix + ast.get_source_segment(source, fn) + "\n", name


async def grade(c, body, root, full):
    if c.repo == "lean":
        return await base.LEAN_GRADE(c, body, root, full)
    return await transfer.grade(c, body, root, full)


def settings(arm, model):
    cfg = previous.settings("solo" if arm == "solo" else "recursive", model)
    cfg.update(
        provider_only=[],
        swarm_exchange="auto",
        swarm_evolution=True,
        swarm_coevolution=arm == "recursive",
    )
    return cfg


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
    stack.enter_context(patch.dict(sources.SOURCES, transfer.RELEASES))
    stack.enter_context(patch.object(repair, "grade", grade))
    for k, v in (
        ("HEADER", HEADER),
        ("PUBLIC", PUBLIC),
        ("HIDDEN", HIDDEN),
        ("python_case", python_case),
    ):
        stack.enter_context(patch.object(transfer, k, v))
    return stack


def manifest():
    frozen = base.manifest()
    for p in (
        Path(__file__),
        Path(transfer.__file__),
        Path(previous.__file__),
        Path(previous.prior.__file__),
        Path(previous.scope.__file__),
    ):
        frozen["scripts"][str(p.relative_to(ROOT.parents[1]))] = field.core.fingerprint(
            p.read_text()
        )
    frozen["criterion"] = (
        "Exploratory, fixed seeded release faults. Require positive by domain and model against both baselines and exact two-sided task-cluster sign tests p<.025 per baseline. Six tasks cannot establish significance. No exclusions, no retries."
    )
    return frozen


async def main():
    args = sys.argv[1:]
    with study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            for c in CASES.values():
                if c.repo == "mathlib":
                    transfer.prepare_mathlib()
                else:
                    sources.prepare(c.repo)
            await repair.controls()
            field.core.freeze(ROOT / "manifest.json", manifest())
            return
        if not (ROOT / "manifest.json").is_file():
            raise ValueError("prepare first")
        field.core.freeze(ROOT / "manifest.json", manifest())
        if args == ["score"]:
            await repair.score()
            return
        if args == ["live", "--live"]:

            async def shard(i):
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "experiments.joint_swarm.run",
                    str(i),
                    "--live",
                )
                return await process.wait()

            if any(await asyncio.gather(*(shard(i) for i in range(4)))):
                raise RuntimeError("Incomplete assignments")
        elif len(args) == 2 and args[0] in ("0", "1", "2", "3") and args[1] == "--live":
            for job in [j for i in range(len(CASES)) for j in base.jobs(i)][
                int(args[0]) :: 4
            ]:
                await repair.live(*job)
        else:
            raise ValueError("prepare, score or live --live")


if __name__ == "__main__":
    asyncio.run(main())
