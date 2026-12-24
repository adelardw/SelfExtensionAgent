"""Fresh fault panel. Share the grading protocol but never reopen a prior attempt."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.field_trial.repair import Fault

from . import transfer

ROOT = Path(__file__).parent / "recheck"
HEADER = "theorem unzip_swap (l : List (α × β)) : unzip (l.map Prod.swap) = (unzip l).swap := by\n"
CASES = {
    "radix": Fault(
        "django",
        "swe",
        "django/utils/http.py",
        "tests/utils_tests/test_http.py",
        '    char_set = "0123456789abcdefghijklmnopqrstuvwxyz"\n',
        "    return b36\n",
        (
            ("if i < 36:", "if i <= 36:"),
            ("b36 = char_set[n] + b36", "b36 = b36 + char_set[n]"),
        ),
        "In int_to_base36, conversions break at the first two-digit boundary and produce reversed digits for longer inputs. Keep the existing digit alphabet, negative input validation and integer arithmetic.",
    ),
    "categorical": Fault(
        "keras",
        "ml",
        "keras/src/utils/numerical_utils.py",
        "keras/src/utils/numerical_utils_test.py",
        '    x = np.array(x, dtype="int64")\n    input_shape = x.shape\n',
        "    return categorical\n",
        (
            (
                "input_shape = tuple(input_shape[:-1])",
                "input_shape = tuple(input_shape[1:])",
            ),
            ("num_classes = np.max(x) + 1", "num_classes = np.max(x)"),
        ),
        "Repair the NumPy branch of to_categorical. Inferred class count must accommodate the maximum zero-based label. Remove only a trailing singleton label axis for rank greater than one. Preserve the batch dimensions, explicit class count and tensor branch.",
    ),
    "swap": Fault(
        "mathlib",
        "lean",
        "Mathlib/Data/List/Zip.lean",
        "unzip_swap",
        HEADER,
        "\n@[congr]",
        (("  simp only [unzip_eq_map, map_map]\n  rfl", "  rfl"),),
        "Restore the missing proof of unzip_swap. Prove that unzipping swapped pairs exchanges projections. The checker extracts the declaration with the fixed statement and open List in Std. Use ordinary Lean tactics without admissions.",
    ),
}
PUBLIC = {
    "django": """assert int_to_base36(36)=='10'
assert int_to_base36(71)=='1z'
""",
    "keras": """a=to_categorical([[0],[2]])
np.testing.assert_equal(a,[[1.,0.,0.],[0.,0.,1.]])
""",
}
HIDDEN = {
    "django": """for n in [*range(1500),36**9,36**90-36**62+2]:
 assert int_to_base36(n)==reference(n)
try:int_to_base36(-1)
except ValueError:pass
else:raise AssertionError
""",
    "keras": """for batch in ([0],[[0],[0],[1]],[[[2],[1]],[[0],[2]]],[[2,1],[0,2]],1,[1,5,0]):
 for count in (None,8):
  np.testing.assert_array_equal(to_categorical(batch,count),reference(batch,count))
""",
}


def python_case(c, source):
    if c.repo == "django":
        return source[
            source.index("def int_to_base36(") : source.index(
                "def urlsafe_base64_encode("
            )
        ], "int_to_base36"
    setup = "import numpy as np\nfrom types import SimpleNamespace\nbackend=SimpleNamespace(is_tensor=lambda x: False)\n"
    return setup + source[
        source.index("def to_categorical(") : source.index(
            "def encode_categorical_inputs("
        )
    ], "to_categorical"


original_grade = transfer.grade


async def grade(c, body, root, full):
    if c.domain != "lean":
        return await original_grade(c, body, root, full)
    transfer.require_integrity()
    if not transfer.valid(c, body):
        return {"ok": False, "output": "Use ordinary indented tactics."}
    with TemporaryDirectory(dir=root) as d:
        case = Path(d).resolve()
        ws = transfer.Workspace(root, root / ".sea" / "logs", {})
        try:
            assert c.parts()[0].endswith(HEADER)
            (root / "lean-toolchain").write_text("leanprover/lean4:v4.33.1\n")
            (case / "Proof.lean").write_text(
                "import Std\nopen List\nvariable {α : Type u} {β : Type v}\n"
                + HEADER
                + body
                + "\n"
            )
            result = await asyncio.wait_for(
                transfer.verify(ws, "lean:" + case.name + "/Proof.lean#" + c.suite), 40
            )
        finally:
            ws._scratch.cleanup()
        out = transfer.clean(
            result["output"].replace(str(root), "ROOT").replace(case.name, "CASE")
        )
        if any(
            s in out for s in ("sandbox_apply", "sandbox-exec:", "unavailable offline")
        ):
            raise RuntimeError("checker unavailable")
        return {"ok": bool(result["ok"]), "output": out[-1300:]}


def protocol():
    spec = original()
    spec["scripts"]["recheck"] = transfer.core.fingerprint(Path(__file__).read_text())
    return spec


original = transfer.run.manifest


async def main():
    with (
        patch.object(transfer, "ROOT", ROOT),
        patch.object(transfer, "CASES", CASES),
        patch.object(transfer, "PUBLIC", PUBLIC),
        patch.object(transfer, "HIDDEN", HIDDEN),
        patch.object(transfer, "python_case", python_case),
        patch.object(transfer.run, "manifest", protocol),
        patch.object(transfer, "grade", grade),
    ):
        await transfer.main()


if __name__ == "__main__":
    asyncio.run(main())
