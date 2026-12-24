"""Diagnostic A–D runs on two released source trees. Explicit --live uses OpenRouter."""

import argparse
import asyncio
import hashlib
import json
import random
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

from src.coding.harness import CodingHarness, Workspace
from src.coding.workflows import automatic_swarm
from src.runtime import hitl

MODELS = ("qwen/qwen3.5-9b", "ibm-granite/granite-4.2-8b")
CHECK = ["@sea-python", "-m", "pytest", "-q", "--tb=short"]
PROJECTS = {
    "zipp": (
        "4.1.0",
        "zipp/glob.py",
        (
            "In zipp/glob.py make a complete **/ glob segment match ZERO or more "
            "directories anywhere. zipp.Path.glob and rglob must include direct files. "
            "Preserve single-segment *, ?, character classes, literal dots, trailing "
            "directory matches, standalone **, and rejection of embedded **."
        ),
        """import re
from zipp.glob import Translator
def test_root():
    rx = re.compile(Translator('/').translate('**/*.txt'))
    assert rx.fullmatch('a.txt')
    assert rx.fullmatch('x/y/a.txt')
    assert not rx.fullmatch('axtxt')
def test_glob():
    assert not re.fullmatch(Translator('/').translate('*.txt'), 'a/b.txt')
""",
        """import re, io, zipfile, zipp
from zipp.glob import Translator
f=zipfile.ZipFile(io.BytesIO(), 'w')
for p in ['a.txt','x/b.txt','x/y/c.txt','z.bin','x/abc']:
    f.writestr(p,b'')
r=zipp.Path(f)
assert {p.at for p in r.rglob('*.txt')} == {'a.txt','x/b.txt','x/y/c.txt'}
assert {p.at for p in (r/'x').glob('**/[bc].txt')} == {'x/b.txt','x/y/c.txt'}
tr=Translator('/')
for pattern,yes,no in [('x/**/?.txt','x/b.txt','x/bb.txt'),('**/abc','abc/','xabc'),
                      ('x/**/y/**/c.txt','x/y/c.txt','xy/c.txt'),('**','a/b',''),
                      ('a*.txt','a.txt','a/b.txt'),('**/a.txt','p/a.txt','p/axtxt')]:
    rx=re.compile(tr.translate(pattern))
    assert rx.fullmatch(yes)
    if no: assert not rx.fullmatch(no)
try: tr.translate('foo**')
except ValueError: pass
else: raise AssertionError
""",
    ),
    "python-dotenv": (
        "1.2.2",
        "dotenv/variables.py",
        (
            "In dotenv/variables.py add the interpolation syntax ${NAME-default} "
            "for simple shell identifiers (letter or underscore followed by letters, "
            "digits or underscores). The first hyphen separates a literal fallback. "
            "Only missing keys use it. Empty strings and None resolve to empty text. "
            "Keep existing ${NAME:-default}, ${NAME}, adjacent literals and non-braced text working."
        ),
        """from dotenv.variables import parse_variables
def expand(s, env):
    return ''.join(a.resolve(env) for a in parse_variables(s))
def test_missing():
    assert expand('x${A-word}y', {}) == 'xwordy'
def test_present():
    assert expand('${A-word}', {'A':'set'}) == 'set'
    assert expand('${A:-old}', {}) == 'old'
""",
        r"""from io import StringIO
from dotenv import dotenv_values
from dotenv.variables import parse_variables
def expand(s, env):
    return ''.join(a.resolve(env) for a in parse_variables(s))
for name in ['K', '_TEST2', 'Long3_name']:
    expr = '${'+name+'-fall-back:42}'
    for env, expected in [({},'fall-back:42'),({name:''},''),({name:None},''),({name:'ok'},'ok')]:
        assert expand('!'+expr+expr+'$', env)=='!'+expected*2+'$'
assert expand('${A:-a-b}:${A}:${A-}:$A',{})=='a-b:::$A'
assert expand('${A:-alt}', {'A':''})==''
data=dotenv_values(stream=StringIO("SEA_EX_A=\nSEA_EX_B=${SEA_EX_A-text}\nSEA_EX_C=${SEA_EX_MISS-42}\n"))
assert data['SEA_EX_B']=='' and data['SEA_EX_C']=='42'
""",
    ),
}


def tree(name):
    version, entry, _, public, _ = PROJECTS[name]
    dist = distribution(name)
    if dist.version != version:
        raise ValueError(f"Expected {name}=={version}")
    files = {
        str(f): dist.locate_file(f).read_bytes()
        for f in dist.files
        if f.parts[0] == entry.split("/")[0]
        and ".." not in f.parts
        and f.suffix == ".py"
    }
    assert entry in files
    files["tests/test_contract.py"] = public.encode()
    files["pyproject.toml"] = b"[tool.pytest.ini_options]\n"
    return files


def install(root, files):
    for p, data in files.items():
        target = root / p
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)


async def grade(files, hidden):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        install(root, files)
        ws = Workspace(root, root / ".sea")
        try:
            checks = [
                CHECK,
                [
                    "@sea-python",
                    "-I",
                    "-c",
                    "import sys\nsys.path.insert(0,'.')\n" + hidden,
                ],
            ]
            return [
                (await ws.command(argv, timeout=12))["exit_code"] for argv in checks
            ]
        finally:
            ws._scratch.cleanup()


def settings(model, arm):
    team = arm in "CD"
    return automatic_swarm(
        {
            "backend": "openrouter",
            "model": model,
            "action_protocol": "tools",
            "planning": "adaptive",
            "max_wall_seconds": 100,
            "timeout_seconds": 30,
            "max_total_tokens": 48000,
            "cloud_context_tokens": 32768,
            "context_chars": 18000,
            "max_turns": 12,
            "max_output_tokens": 1400,
            "max_cost_usd": 0.008,
            "max_input_usd_per_million": 0.15,
            "max_output_usd_per_million": 0.5,
            "provider_retries": 0,
            "learn": False,
            "allow_web": False,
            "project_tools": "off",
            "trajectory_logging": False,
            "checks": {"pytest": CHECK},
            "required_checks": ["pytest"],
            "context_policy": "bounded" if arm == "A" else "adaptive",
            "swarm_exchange": "auto" if arm == "D" else "isolated",
            "orchestration": {
                "enabled": True,
                "local_slots": 1,
                "cloud_slots": 1,
                "max_nodes": 5 if team else 1,
                "max_depth": 3 if arm == "D" else 1,
                "channels": arm == "D",
                "allocation": {
                    "enabled": True,
                    "max_model_calls": 9,
                    "integration_calls": 4,
                },
            },
        }
    )


async def attempt(name, arm, model):
    _, entry, goal, _, hidden = PROJECTS[name]
    files = tree(name)

    from src.coding.orchestration import Orchestrator

    from .limits import TOOLS, allowed

    class Restricted(Workspace):
        async def execute(self, name, args, readonly=False):
            if not allowed(name, args, entry):
                return {"ok": False, "denied": True, "output": "Outside this task"}
            return await super().execute(name, args, readonly=readonly)

        async def preview_candidate(self, name, path, source, *, expected=None):
            if path != entry:
                raise ValueError("Outside task")
            return await self.snapshot_check(name, candidate=(path, source, expected))

    class Scoped(Orchestrator):
        async def prepare(self, task):
            await super().prepare(task)
            self.scheduler.nodes["main"].ceiling &= TOOLS

    with (
        tempfile.TemporaryDirectory() as work,
        patch("src.coding.orchestration.Orchestrator", Scoped),
    ):
        root = Path(work).resolve()
        install(root, files)
        host = CodingHarness(
            root, config=settings(model, arm), workspace_factory=Restricted
        )
        result = await host.run(
            goal
            + " Work only in "
            + entry
            + ". Inspect the implementation, verify using the registered pytest check. "
            "Do not modify tests or configuration."
        )
        submitted = host.workspace.path(entry).read_bytes()
        files[entry] = submitted
        grades = await grade(files, hidden)
        rt = result.get("swarm_runtime", {})
        trace = result.get("swarm_search", [])
        completion = result["completion"]
        budget = result["token_budget"]
        ok = (
            result["status"] == "done"
            and "pytest" in result["checks_passed"]
            and grades == [0, 0]
            and not result.get("failed_requests")
            and budget["accounted"] <= 48000
            and result.get("cost", 0) <= 0.008
            and result.get("calls", 0) <= 9
        )
        return dict(
            case=name,
            arm=arm,
            model=model,
            digest=hashlib.sha256(submitted).hexdigest(),
            status=result["status"],
            stop=completion["state"],
            grades=grades,
            accepted=ok,
            agents=len(result["agents"]),
            search=rt.get("search"),
            hierarchy=rt.get("hierarchy"),
            plans=sum(e["kind"] == "joint-plan" for e in trace),
            inherited=sum(
                e.get("inherited", 0) for e in trace if e["kind"] == "joint-plan"
            ),
            edges=rt.get("returned_edges"),
            scope=completion.get("verification_scope"),
            http=(result.get("provider_error") or {}).get("status"),
            budget=budget,
            **{
                k: result.get(k) for k in ("calls", "tokens", "cost", "failed_requests")
            },
        )


async def main(live):
    rng = random.Random(1903)
    with patch.object(hitl, "_work_mode", {"": "auto"}):
        for name, (_, _, _, _, hidden) in PROJECTS.items():
            files = tree(name)
            grades = await grade(files, hidden)
            print(
                json.dumps(
                    {
                        "preflight": name,
                        "grades": grades,
                        "tree": hashlib.sha256(
                            b"".join(files[k] for k in sorted(files))
                        ).hexdigest(),
                    }
                ),
                flush=True,
            )
            if grades != [1, 1]:
                raise RuntimeError("Unexpected baseline")
        if live:
            from src.llm.llm import api_key, openrouter_base_url

            if openrouter_base_url() != "https://openrouter.ai/api/v1" or not (
                api_key() or ""
            ).startswith("sk-or-"):
                raise ValueError("OpenRouter credentials required")
            for model in MODELS:
                for name in PROJECTS:
                    for arm in rng.sample("ABCD", 4):
                        row = await attempt(name, arm, model)
                        print(json.dumps(row), flush=True)
                        if not row["calls"] or row["http"]:
                            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    asyncio.run(main(parser.parse_args().live))
