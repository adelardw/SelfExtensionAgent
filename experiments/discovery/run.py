"""Fresh owner turns, frozen package snapshots, no seeded buggy drafts or replay."""

import ast
import asyncio
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.hierarchical.run import config as hierarchy
from experiments.project_compare.evaluate import validate
from experiments.project_compare.projects import VERSIONS, Project, copy_package, digest
from experiments.project_compare.run import (
    COMMON,
    CONTRACT,
    MAX_CALLS,
    ProjectLab,
    TrialModel,
)
from experiments.scale30.run import MODELS
from src.coding.harness import CodingHarness, Workspace
from src.harness.discovery import Domain, panel
from src.harness.recovery import fingerprint
from src.runtime import hitl, run_context
from src.security.integrity import require_integrity, source_hashes

HERE = Path(__file__).parent
# Replace a method body by a call into an entirely missing module.
# Input adapters also serve as documentation for public probes.
TASKS = {
    "click": (
        "utils.py",
        "make_default_short_help",
        "shorten(help,max_length)",
        """Restore Click short help. Strings and positive integer limits. Use only the first paragraph (split on two newlines), collapse whitespace, ignore a leading standalone backspace marker. Stop at the first word ending in a period that fits. When truncation is necessary, keep the longest whole-word prefix fitting with a directly attached three-dot suffix. Return just three dots if necessary. No suffix when all words fit. Empty text yields an empty string.""",
        "return shorten(help,max_length)",
        "from click.utils import make_default_short_help as call",
        (("two words", 9), ("Done. Rest", 8), ("a big elephant", 9)),
        (
            ("", 5),
            ("abc", 1),
            ("123 456 789", 7),
            ("a\t b \n\nmore", 20),
            ("\b\nSave. Next", 6),
            ("x y. now", 4),
            ("word other", 5),
            ("long\nmulti line", 12),
            ("foo. bar.", 3),
        ),
    ),
    "starlette": (
        "datastructures.py",
        "remove_query_params",
        "without(url,keys)",
        """Restore URL.remove_query_params. Your function receives the Starlette URL object and a single string key or list of string keys. Return a new URL object. Drop all pairs for removed keys. Preserve order and duplicates of retained pairs, including blanks. Decode then form-encode the query even for absent keys. Keep other URL components and do not mutate inputs. Probe notation uses string URLs.""",
        "return without(self,keys)",
        "from starlette.datastructures import URL\ndef call(url,keys): return str(URL(url).remove_query_params(keys))",
        (
            ("https://a.test/p?q=123&b=2#f", "q"),
            ("/?id=&a=x&id=y&a=2", ["id"]),
            ("/?x=%2B&long=1", "long"),
        ),
        (
            ("/path?a=1&b=2&a=3&c=4#top", ["c", "c"]),
            ("/a?a&b=&c=%20#x", "a"),
            ("/?abc=x&a=x&c=y", "abc"),
            ("/?a=b&a=d", "a"),
            ("/?q=%2B&z+x=y%20z", []),
            ("/?a=1&=b", ""),
            ("/?b=1%26x&fr=11", "x"),
            ("/#f", ["absent"]),
        ),
    ),
    "httpx": (
        "_models.py",
        "get_list",
        "lookup(headers,key,split_commas)",
        """Restore Headers.get_list. Your function receives the Headers object, a string key, and a boolean. Return a list of matching string values in original order with duplicates, ignoring ASCII key case. For missing keys return an empty list. If split_commas is true split each value at every comma and strip each part keeping even empty parts. Otherwise preserve whitespace and commas. Probe notation represents Headers by a list of name/value pairs.""",
        "return lookup(self,key,split_commas)",
        "from httpx import Headers\ndef call(headers,key,split_commas): return Headers(headers).get_list(key,split_commas)",
        (
            ([["x", "a"], ["X", "b"]], "x", False),
            ([["X", " a, b "]], "X", True),
            ([["Y", ""]], "Y", False),
        ),
        (
            ([], "X", True),
            ([["x", " a "], ["y", "!"], ["X", "b,c"]], "x", False),
            ([["a", "b,,c,"], ["A", " d, e"]], "A", True),
            ([["ab", "one"]], "a", True),
            ([["X", ""], ["X", ","]], "X", True),
            ([["x", " z , y"]], "x", False),
            ([["X", "a,b"], ["x", "c,d"]], "x", True),
        ),
    ),
}


def reference(case):
    if case == "click":
        from click.utils import make_default_short_help

        return make_default_short_help
    if case == "httpx":
        from httpx import Headers

        return lambda rows, key, split: Headers(rows).get_list(key, split)
    from starlette.datastructures import URL

    return lambda url, keys: str(URL(url).remove_query_params(keys))


def generate(case):
    def candidates(seed):
        if case == "click":
            text, limit = seed
            for n in (limit - 1, limit + 1, max(1, limit // 2)):
                yield text, n
            for sep in ("\n\n", "\t", "  "):
                yield text.replace(" ", sep), limit
        if case == "starlette":
            url, keys = seed
            for new in ([], ["id", "b"], "x", "missing", "long"):
                yield url, new
            yield url.replace("?", "?q=&q=two+words&"), keys
        if case == "httpx":
            rows, key, split = seed
            for seq in (rows, rows[::-1], rows + rows):
                yield seq, key.swapcase(), not split
                yield seq, key, split

    return candidates


def project(case):
    path, _, sig, goal, *_ = TASKS[case]
    return Project(
        case,
        "swe",
        goal + " Implement " + sig + " in a new helper module.",
        case + "/_candidate.py",
        case + "/" + path,
    )


def populate(root, p):
    copy_package(root, p.case)
    file = root / p.reference
    text = file.read_text()
    _, name, sig, _, body, *_ = TASKS[p.case]
    (node,) = [
        n
        for n in ast.walk(ast.parse(text))
        if isinstance(n, ast.FunctionDef) and n.name == name
    ]
    lines = text.splitlines(keepends=True)
    indent = " " * node.body[0].col_offset
    lines[node.body[0].lineno - 1 : node.end_lineno] = [
        indent + "from ._candidate import " + sig.split("(")[0] + "\n",
        indent + body + "\n",
    ]
    file.write_text("".join(lines))


def public_script(case):
    *_, adapter, public, _ = TASKS[case]
    ref = reference(case)
    return (
        adapter
        + "\n"
        + "\n".join(f"assert call(*{x!r}) == {ref(*x)!r}" for x in public)
        + "\n"
    )


async def observe(p, source, inputs):
    # The child never sees expected answers. Isolate even the import phase.
    reason = validate(p, source)
    if reason:
        raise ValueError(reason)
    with TemporaryDirectory() as td:
        root = Path(td).resolve()
        populate(root, p)
        (root / p.target).write_text(source)
        (root / "observe.py").write_text(
            "import sys,json\nsys.path.insert(0,'.')\n"
            + TASKS[p.case][5]
            + f"\nprint(json.dumps([call(*x) for x in {inputs!r}]))\n"
        )
        ws = Workspace(root, root / ".sea/check", {})
        try:
            row = await ws.command(
                [sys.executable, "-I", "-B", "observe.py"], timeout=5, clean_room=True
            )
        finally:
            ws._scratch.cleanup()
    if not row.get("ok") or any(
        row.get(k) for k in ("timed_out", "denied", "truncated")
    ):
        raise ValueError(
            "Isolated execution failed. "
            + row.get("output", "").replace(str(root), "PROJECT")[-340:]
        )
    values = json.loads(row["output"])
    if type(values) != list or len(values) != len(inputs):
        raise ValueError("Invalid observations")
    return values


def domain(p):
    async def sample(d, source, inputs):
        return await observe(p, source, inputs)

    return Domain(
        p.target,
        TASKS[p.case][2].split("(")[0],
        TASKS[p.case][6],
        reference(p.case),
        sample,
        generate(p.case),
    )


async def grade(p, source, hidden=False):
    inputs = TASKS[p.case][7 if hidden else 6]
    try:
        actual = await observe(p, source, inputs)
        expected = [reference(p.case)(*x) for x in inputs]
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            if a != b:
                raise ValueError(
                    f"Failed example {i + 1} in public.py"
                    if not hidden
                    else "Hidden mismatch"
                )
        return {"ok": True, "output": "passed", "exit_code": 0}
    except ValueError as exc:
        return {"ok": False, "output": str(exc), "exit_code": 1}


class Lab(ProjectLab):
    async def preview_candidate(self, name, path, source, *, expected=None):
        if path != self.project.target or name != "public" or expected:
            return {"ok": False, "exit_code": -1, "output": "Unavailable"}
        return await grade(self.project, source)

    async def snapshot_check(self, name, network=False):
        file = self.path(self.project.target)
        if name != "public" or network or not file.is_file():
            return {"ok": False, "output": "Create " + self.project.target + " first."}
        return await grade(self.project, file.read_text())


def config(model, arm):
    cfg = hierarchy({"modules": {"public": None}}, model, "shared")
    cfg.pop("swarm_steps")
    cfg["orchestration"]["allocation"]["max_model_calls"] = MAX_CALLS
    return {
        **COMMON,
        **cfg,
        "max_turns": MAX_CALLS,
        "max_wall_seconds": 240,
        "max_failed_checks": 5,
        "swarm_discovery": arm == "search",
        "swarm_control": True,
    }


def jobs():
    for r in range(2):
        for i, case in enumerate(TASKS):
            for m in range(2):
                for a in range(2):
                    yield case, r, m, ("prior", "search")[(r + i + m + a) % 2]


def manifest():
    require_integrity()
    packages = {}
    for case in TASKS:
        with TemporaryDirectory() as td:
            root = Path(td)
            populate(root, project(case))
            packages[case] = [
                VERSIONS[case],
                fingerprint(
                    {
                        str(x.relative_to(root)): digest(x.read_bytes())
                        for x in sorted(root.rglob("*.py"))
                    }
                ),
            ]
    return dict(
        version=fingerprint(source_hashes()),
        script=fingerprint(Path(__file__).read_text()),
        drivers={
            file: fingerprint((HERE.parent / file).read_text())
            for file in (
                "project_compare/run.py",
                "project_compare/projects.py",
                "project_compare/evaluate.py",
                "hierarchical/run.py",
            )
        },
        packages=packages,
        jobs=list(jobs()),
        configs=[config(MODELS[m], a) for _, _, m, a in jobs()],
        protocol="One owner model slot per assignment. Predeclared public, generated, disjoint withheld tests. "
        "Solved iff done, registered pass, hidden pass, within budgets and no error. Include all trials. "
        "Two repeats per project/model, exploratory. Compare identical Swarm with experiment flag off vs on.",
    )


async def preflight():
    for case, item in TASKS.items():
        p = project(case)
        domain_spec = domain(p)
        controls = item[6]
        generated = list(panel(domain_spec))
        assert generated and not any(x in controls or x in generated for x in item[7])
        # A constant helper checks reachability of the real call site only.
        value = "sentinel" if case != "httpx" else ["sentinel"]
        source = "def " + item[2] + ": return " + repr(value)
        inputs = [*controls, *generated, *item[7]]
        assert await observe(p, source, inputs) == [value] * len(inputs)
        for args in inputs:
            reference(case)(*args)
        print(case, len(generated), len(item[7]))


async def run_one(case, r, m, arm):
    require_integrity()
    p = project(case)
    cfg = config(MODELS[m], arm)
    model = TrialModel(cfg, asyncio.Semaphore(1))
    with (
        TemporaryDirectory() as td,
        run_context.request_scope(f"{case}-{r}-{m}-{arm}", "trial"),
    ):
        root = Path(td).resolve()
        populate(root, p)
        (root / "public.py").write_text(public_script(case))

        def factory(*args):
            ws = Lab(*args)
            ws.project = p
            ws.experiment_domains = {"public": domain(p)}
            return ws

        hitl.set_work_mode("auto")
        engine = CodingHarness(
            root,
            model=model,
            config=cfg,
            workspace_factory=factory,
            system_prompt=CONTRACT,
        )
        query = (
            p.goal
            + " Source reference: "
            + p.reference
            + ". Inspect public.py for examples. "
            + "Create "
            + p.target
            + " and run check public, repair as needed. Only that file may change."
        )
        start = time.monotonic()
        result = {}
        error = ""
        try:
            result = await engine.run(query, reasoning="low", session_id="project")
        except Exception as exc:
            error = type(exc).__name__
        elapsed = time.monotonic() - start
        ws = engine.workspace
        candidate = (root / p.target).read_text() if (root / p.target).is_file() else ""
        usage = model.usage()
        events = ws.directory / "supervisor.jsonl"
        events = (
            [json.loads(line) for line in events.read_text().splitlines()]
            if events.is_file()
            else []
        )
        probes = [
            e["text"]
            for e in events
            if e["kind"] == "swarm-search" and e["text"].startswith("experiment-")
        ]
        hidden = await grade(p, candidate, True)
        public = await grade(p, candidate)
        within = (
            usage["tokens"] <= cfg["max_total_tokens"]
            and usage["cost"] <= cfg["max_cost_usd"]
            and elapsed <= cfg["max_wall_seconds"]
            and len(model.admissions) <= MAX_CALLS
        )
        registered = "public" in ws.passed
        solved = bool(
            result.get("status") == "done"
            and registered
            and hidden["ok"]
            and public["ok"]
            and within
            and not error
        )
        return dict(
            case=case,
            rep=r,
            model=MODELS[m],
            arm=arm,
            status=result.get("status", "exception"),
            error=error,
            seconds=round(elapsed, 3),
            admitted=model.admissions,
            problems=model.problems,
            peak=model.parallel,
            experiments=probes,
            within=within,
            solved=solved,
            public=public["ok"],
            registered=registered,
            hidden=hidden["ok"],
            candidate=digest(candidate.encode()),
            usage={
                k: usage[k]
                for k in (
                    "tokens",
                    "tokens_in",
                    "tokens_out",
                    "cost",
                    "cost_estimated",
                    "calls",
                )
            },
        )


def save(file, record):
    with file.open("x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")


async def main(action):
    folder = HERE / "trial"
    path = folder / "manifest.json"
    if action == "freeze":
        await preflight()
        folder.mkdir(exist_ok=True)
        save(path, manifest())
        return
    if action != "live" or json.loads(path.read_text()) != json.loads(
        json.dumps(manifest())
    ):
        raise ValueError("Invalid campaign")
    gate = asyncio.Semaphore(3)

    async def job(case, r, m, arm):
        async with gate:
            stem = folder / f"{case}-{r}-{m}-{arm}"
            if (
                stem.with_suffix(".started").exists()
                or stem.with_suffix(".json").exists()
            ):
                return
            stem.with_suffix(".started").touch(exist_ok=False)
            try:
                row = await run_one(case, r, m, arm)
            except Exception as exc:
                row = {"error": type(exc).__name__, "solved": False}
            save(stem.with_suffix(".json"), row)
            print(
                stem.name,
                row.get("status"),
                row.get("error"),
                row.get("solved"),
                row.get("experiments"),
            )

    await asyncio.gather(*(job(*j) for j in jobs()))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
