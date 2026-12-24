"""Replication on unseen releases. Preserve the frozen core and the same three arms."""

import argparse
import asyncio
import hashlib
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import urlopen

from experiments.field_trial import analysis, repair, run, sources
from experiments.field_trial.checks import clean
from experiments.field_trial.repair import Fault, valid
from experiments.field_trial.run import ARMS, MODELS, core
from src.coding.harness import Workspace
from src.coding.lean import verify
from src.security.integrity import require_integrity

ROOT = Path(__file__).parent / "unseen"
RELEASES = {
    "django": (
        "django/django",
        "5.2.1",
        "07387d6874e47225804bc589282165af137b9d3214e1b55590b2d33201f36c70",
    ),
    "keras": (
        "keras-team/keras",
        "v3.10.0",
        "366273f844417f1aecc39dab9c352e846c911907780847406e33e58c367cbadc",
    ),
    "mathlib": (
        "leanprover-community/mathlib4",
        "v4.19.0",
        "fd6bd32a498dcf50a28df78270838ae7b995f25cbd03beec4b3b79f31c3df550",
    ),
}


def prepare_mathlib():
    repo, tag, digest = RELEASES["mathlib"]
    archive = sources.DATA / "mathlib.tar.gz"
    if not archive.exists():
        with urlopen(
            f"https://codeload.github.com/{repo}/tar.gz/refs/tags/{tag}", timeout=300
        ) as r:
            data = r.read(140000000)
        assert hashlib.sha256(data).hexdigest() == digest
        archive.write_bytes(data)
    if not __debug__ or hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("archive mismatch")
    root = sources.tree("mathlib")
    expected = set()
    with tarfile.open(archive) as a:
        for member in a:
            path = Path(*Path(member.name).parts[1:])
            if not (
                member.isfile()
                and path.parts[:2] == ("Mathlib", "Data")
                and path.suffix == ".lean"
            ):
                continue
            p = root / path
            assert p.resolve() == p and p.is_relative_to(root)
            data = a.extractfile(member).read()
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as f:
                    f.write(data)
            assert p.read_bytes() == data
            expected.add(p)
    assert expected and expected == {p for p in root.rglob("*") if p.is_file()}
    return len(expected)


HEADER = """theorem _root_.Decidable.List.eq_or_ne_mem_of_mem [DecidableEq α]
    {a b : α} {l : List α} (h : a ∈ b :: l) : a = b ∨ a ≠ b ∧ a ∈ l := by
"""
CASES = {
    "duration": Fault(
        "django",
        "swe",
        "django/utils/duration.py",
        "tests/utils_tests/test_duration.py",
        "def duration_iso_string(duration):\n",
        "\n\ndef duration_microseconds",
        (
            (
                "duration *= -1",
                "duration = -duration if duration.days < -1 else duration",
            ),
            ('if microseconds else ""', 'if microseconds >= 1000 else ""'),
        ),
        "The ISO serializer sometimes returns a negative day component and loses fractional precision. Preserve the documented absolute components with a single leading sign, including durations just below zero. Keep the existing format for exact seconds.",
    ),
    "padding": Fault(
        "keras",
        "ml",
        "keras/src/utils/sequence_utils.py",
        "keras/src/utils/sequence_utils_test.py",
        "    x = np.full((num_samples, maxlen) + sample_shape, value, dtype=dtype)\n",
        "    return x\n",
        (
            ('if truncating == "pre":', 'if padding == "pre" and truncating == "pre":'),
            ('elif truncating == "post":', 'elif truncating in ("pre", "post"):'),
            ("x[idx, -len(trunc) :] = trunc", "x[idx, : len(trunc)] = trunc"),
        ),
        "pad_sequences mixes up the side used to trim long examples and the side used to pad short ones. Honor independent pre/post options including vector inputs, empty samples and custom fill values. Preserve validation.",
    ),
    "membership": Fault(
        "mathlib",
        "lean",
        "Mathlib/Data/List/Basic.lean",
        "Decidable.List.eq_or_ne_mem_of_mem",
        HEADER,
        "\nlemma mem_pair",
        (
            (
                "  · exact ((List.mem_cons.1 h).elim Or.inl (fun h => Or.inr ⟨hab, h⟩))",
                "  · exact Or.inr ⟨hab, h⟩",
            ),
        ),
        "Fix the proof body of Decidable.List.eq_or_ne_mem_of_mem. The non-equality case uses the wrong membership proof. The public checker extracts this declaration with the original statement and checks it against Std only. Use ordinary Lean tactics without admissions.",
    ),
}

PUBLIC = {
    "django": """from datetime import timedelta
assert duration_iso_string(timedelta(microseconds=-1))=='-P0DT00H00M00.000001S'
assert duration_iso_string(timedelta(hours=26))=='P1DT02H00M00S'
""",
    "keras": """a=pad_sequences([[1,2,3],[4],[]],2,padding='post',truncating='pre')
np.testing.assert_array_equal(a,[[2,3],[4,0],[0,0]])
""",
}
HIDDEN = {
    "django": """for d in (-1000,-2,-1,0,1,13):
 for t in (0,1,41,999,1001,410000,999999):
  for s in (0,59,3600,86399):
   v=timedelta(days=d,seconds=s,microseconds=t)
   assert duration_iso_string(v)==reference(v)
""",
    "keras": """for p in ('pre','post'):
 for t in ('pre','post'):
  for n in (1,2,5,None):
   for batch in ([[1],[2,3,4],[],[5,6]], [[],[[1,2]],[[3,4],[5,6],[7,8]]]):
    k=dict(maxlen=n,padding=p,truncating=t,value=-2.5,dtype='float64')
    expected=reference(batch,**k)
    actual=pad_sequences(batch,**k)
    assert actual.dtype==expected.dtype
    np.testing.assert_array_equal(actual,expected)
for k in (dict(padding='x'),dict(truncating='x')):
 try:pad_sequences([[1,2]],**k)
 except ValueError:pass
 else:raise AssertionError
""",
}


def python_case(c, source):
    if c.repo == "django":
        return source, "duration_iso_string"
    return "import numpy as np\n" + source[
        source.index("def pad_sequences(") :
    ], "pad_sequences"


async def grade(c, body, root, full):
    require_integrity()
    if not valid(c, body):
        return {
            "ok": False,
            "output": "Only the affected body may change. No new imports, declarations, or admissions.",
        }
    left, original, _, right = c.parts()
    with TemporaryDirectory(dir=root) as d:
        case = Path(d).resolve()
        ws = Workspace(root, root / ".sea" / "logs", {})
        try:
            if c.domain == "lean":
                (root / "lean-toolchain").write_text("leanprover/lean4:v4.33.1\n")
                assert left.endswith(HEADER)
                (case / "Proof.lean").write_text(
                    "import Std\nvariable {α : Type u}\n" + HEADER + body + "\n"
                )
                result = await asyncio.wait_for(
                    verify(ws, "lean:" + case.name + "/Proof.lean#" + c.suite), 40
                )
            else:
                program, fn = python_case(c, left + body + right)
                tests = PUBLIC[c.repo]
                if full:
                    reference, _ = python_case(c, left + original + right)
                    program = reference + "\nreference=" + fn + "\n" + program
                    tests += HIDDEN[c.repo]
                (case / "grade.py").write_text(
                    program + "\n" + tests + "\nprint('FINISHED_TESTS')\n"
                )
                result = await ws.command(
                    [sys.executable, "-I", "-B", case.name + "/grade.py"],
                    timeout=20,
                    clean_room=True,
                )
                if result["ok"] and not result["output"].strip().endswith(
                    "FINISHED_TESTS"
                ):
                    result["ok"] = False
        finally:
            ws._scratch.cleanup()
        out = clean(
            result["output"].replace(str(root), "ROOT").replace(case.name, "CASE")
        )
        if any(
            s in out for s in ("sandbox_apply", "sandbox-exec:", "unavailable offline")
        ):
            raise RuntimeError("checker unavailable")
        return {"ok": bool(result["ok"]), "output": out[-1300:]}


base = repair.settings


def settings(arm, model):
    return {**base(arm, model), "reproduce_first": True, "check_receipt": True}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "score", *map(str, range(9))])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with (
        patch.dict(sources.SOURCES, RELEASES, clear=True),
        patch.dict(repair.CASES, CASES, clear=True),
        patch.dict(run.CASES, CASES, clear=True),
        patch.object(repair, "ROOT", ROOT),
        patch.object(repair, "settings", settings),
        patch.object(repair, "grade", grade),
    ):
        if args.action == "prepare":
            for key in RELEASES:
                print(
                    key, prepare_mathlib() if key == "mathlib" else sources.prepare(key)
                )
            await repair.controls()
        elif not (ROOT / "manifest.json").exists():
            parser.error("prepare first")
        protocol = run.manifest()
        for module in (repair, analysis):
            protocol["scripts"][Path(module.__file__).stem] = core.fingerprint(
                Path(module.__file__).read_text()
            )
        protocol["scripts"]["transfer"] = core.fingerprint(Path(__file__).read_text())
        protocol["config"] = {m: {a: settings(a, m) for a in ARMS} for m in MODELS}
        protocol["prompt"] = (
            "Fixed edit and reproduce instructions in repair.live. Public examples then differential checks or Lean kernel."
        )
        protocol["criterion"] = (
            "Secondary descriptive transfer panel. Report separately. No significance claim."
        )
        core.freeze(ROOT / "manifest.json", protocol)
        if args.action == "score":
            await repair.score()
        elif args.action != "prepare":
            if not args.live:
                parser.error("pass --live for paid calls")
            i, j = divmod(int(args.action), 3)
            for job in list(run.jobs(i))[3 * j : 3 * j + 3]:
                await repair.live(*job)


if __name__ == "__main__":
    asyncio.run(main())
