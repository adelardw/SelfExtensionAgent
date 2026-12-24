"""Public failure selection, clean-room verifier, separate held-out panels."""

import ast
import asyncio
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

from experiments.contrast import generate as g, prospective, replication, score

HERE = Path(__file__).resolve().parent
QUIX = Path("data/eval/contrast-quix.zip")
PIN = "0926648bc8bb4a027428785c5fbb8e36acae4555e4beec181934859d53298c62"
COLLECT = {"flatten", "kheapsort"}
# Each submitted module is in a separate sandbox. The comparison stays on the host.
DRIVER = (
    score.DRIVER.replace(
        "from attempt",
        """
import signal, resource
resource.setrlimit(resource.RLIMIT_CPU, (4,5))
def interrupt(*args):
    raise TimeoutError()
signal.signal(signal.SIGALRM, interrupt)
from attempt""",
    )
    .replace(
        "out.append([encode(target(*x))])",
        """
        signal.setitimer(signal.ITIMER_REAL, .35)
        out.append([encode(target(*x))])""",
    )
    .replace(
        "out.append([])",
        """out.append([])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)""",
    )
)


def match(k, x, got, ref):
    if k == "sqrt":
        return (
            type(got) in (float, int) and math.isfinite(got) and abs(got - ref) <= x[-1]
        )
    return got == ref


async def check(k, fn, source, tests):
    if not fn.isidentifier() or score.validate(
        SimpleNamespace(domain="swe", case=""), source
    ):
        return "invalid", [False] * len(tests)
    if k in COLLECT:
        source += f"\ndef collect(*args): return list({fn}(*args))\n"
        fn = "collect"
    with tempfile.TemporaryDirectory() as d:
        path = Path(d).resolve()
        (path / "attempt.py").write_text(source)
        (path / "inputs.json").write_text(
            json.dumps([x for x, _ in tests], allow_nan=False)
        )
        (path / "check.py").write_text(DRIVER.replace("ENTRY", fn))
        ws = score.Workspace(path, path / ".sea" / "logs", {})
        try:
            dest = ws.scratch / "results.json"
            result = await ws.command(
                [sys.executable, "-I", "-B", "check.py", str(dest)],
                timeout=6,
                clean_room=True,
            )
            if result.get("denied") or "sandbox_apply" in result["output"]:
                raise RuntimeError("no sandbox")
            if (
                not result["ok"]
                or dest.is_symlink()
                or not dest.is_file()
                or dest.stat().st_size > 5000000
            ):
                return "process", [False] * len(tests)
            raw = json.loads(dest.read_bytes())
            if (
                type(raw) is not list
                or len(raw) != len(tests)
                or any(type(y) is not list or len(y) > 1 for y in raw)
            ):
                raise ValueError()
            return "checked", [
                bool(y) and match(k, x, score.decode(y[0]), ref)
                for y, (x, ref) in zip(raw, tests, strict=True)
            ]
        except (
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            RecursionError,
            IndexError,
        ):
            return "malformed", [False] * len(tests)
        finally:
            ws._scratch.cleanup()


def quix():
    if g.sha(QUIX.read_bytes()) != PIN:
        raise ValueError("unrecognized QuixBugs release")
    with zipfile.ZipFile(QUIX) as z:
        prefix = z.namelist()[0]
        for p in sorted(z.namelist()):
            if "/json_testcases/" not in p or not p.endswith(".json"):
                continue
            k = Path(p).stem
            tests = []
            for line in z.read(p).splitlines():
                if not line.strip():
                    continue
                x, y = json.loads(line)
                if (k == "knapsack" and x[0] == 6404180) or (
                    k == "levenshtein" and x[0] == "amanaplanacanalpanama"
                ):
                    continue
                if k == "hanoi":
                    y = list(map(tuple, y))
                if (x, y) not in tests:
                    tests.append((x, y))
            seed = z.read(prefix + f"python_programs/{k}.py").decode()
            ref = z.read(prefix + f"correct_python_programs/{k}.py").decode()
            yield k, seed, ref, tests


def failures():
    for part, load in [
        ("", g.cases),
        ("replication", replication.fresh),
        ("prospective", prospective.cohort),
    ]:
        path = g.HERE / part
        tasks = load()
        for k, r in json.loads((path / "grades.json").read_text()).items():
            banks = r["banks"]
            if set(banks) == set(g.MODELS) and all(
                b["status"][0][0] == "ok" and b["classes"][0] != b["classes"][-1]
                for b in banks.values()
            ):
                seeds = {
                    m: json.loads((path / "bank" / f"{k}-{m}-0.json").read_text())[
                        "source"
                    ]
                    for m in g.MODELS
                }
                yield k, tasks[k], seeds


def encode(tests):
    return [[x, repr(v)] for x, v in tests]


def decode(encoded):
    return [(x, ast.literal_eval(y)) for x, y in encoded]


async def prepare():
    score.require_integrity()
    public = {}
    controls = {}
    sem = asyncio.Semaphore(3)

    async def bug(k, seed, ref, tests):
        async with sem:
            st, control = await check(k, k, ref, tests)
            status, out = await check(k, k, seed, tests)
            controls[k] = dict(
                control=st, passed=sum(control), total=len(tests), seed=status
            )
            if not all(control) or all(out) or status != "checked" or len(tests) < 3:
                return
            # One known failing case plus a positive example when available.
            ids = [out.index(False), out.index(True) if any(out) else 1]
            probes = [tests[i] for i in ids]
            status, passed = await check(k, k, seed, probes)
            if status != "checked" or all(passed):
                return
            public[k] = dict(
                fn=k,
                prompt="Repair the function according to its original contract.",
                seeds={m: seed for m in g.MODELS},
                tests=encode(probes),
                ids=ids,
                passed={m: passed for m in g.MODELS},
                held=len(tests) - len(ids),
            )

    async def generated(k, r, seeds):
        async with sem:
            fn = r["entry_point"]
            x, held = g.split(r)
            st, truth = await score.execute(
                r["prompt"] + r["canonical_solution"], fn, x
            )
            if st != "ok" or not truth:
                raise ValueError(k)
            tests = list(zip(x, truth, strict=True))
            passed = {}
            for m, source in seeds.items():
                status, passed[m] = await check(k, fn, source, tests)
                if status != "checked" or all(passed[m]):
                    raise ValueError((k, m, status))
            public[k] = dict(
                fn=fn,
                prompt=r["prompt"],
                seeds=seeds,
                tests=encode(tests),
                passed=passed,
                held=len(held),
            )

    await asyncio.gather(
        *(bug(*a) for a in quix()), *(generated(*a) for a in failures())
    )
    for k, item in public.items():
        assert item["held"] > 0 and decode(item["tests"]) == decode(
            json.loads(json.dumps(item["tests"]))
        )
    print(
        "included",
        len(public),
        "exclusions",
        {k: v for k, v in controls.items() if k not in public},
    )
    for name, obj in [("public", public), ("controls", controls)]:
        path = HERE / (name + ".json")
        if not path.exists():
            g.write(path, obj)
        elif json.loads(path.read_text()) != obj:
            raise ValueError("preflight drift " + name)
    with zipfile.ZipFile(QUIX) as z:
        (HERE / "QuixBugs.LICENSE").write_bytes(z.read(z.namelist()[0] + "LICENSE"))


if __name__ == "__main__":
    asyncio.run(prepare())
