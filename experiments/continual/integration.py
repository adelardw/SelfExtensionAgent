"""Post-hoc integration on the 12 known tasks. One warm v2 run per model/task."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

from src.harness.continual import Profile

from . import run as v1

ROOT = Path(__file__).parent.resolve() / "integration"


def manifest():
    spec = v1.manifest()
    spec["scripts"]["continual/integration.py"] = v1.core.fingerprint(
        Path(__file__).read_text()
    )
    spec["criterion"] = (
        "Known release cases. Descriptive end-to-end rerun with online transport selection. No tuning. Compare against archived v1 warm (non-concurrent)."
    )
    return spec


async def execute(args):
    with patch.multiple(v1, DATA=ROOT, ARMS=("recursive",)), v1.study():
        if args == ["prepare"]:
            ROOT.mkdir(exist_ok=True)
            v1.core.freeze(ROOT / "manifest.json", manifest())
            return
        if v1.load(ROOT / "manifest.json") != json.loads(json.dumps(manifest())):
            raise ValueError("drift")
        if args == ["live", "--live"]:
            children = [
                await asyncio.create_subprocess_exec(
                    sys.executable, "-u", "-m", __spec__.name, str(i), "--live"
                )
                for i in range(len(v1.MODELS))
            ]
            if any(await asyncio.gather(*(p.wait() for p in children))):
                raise ValueError("incomplete")
        elif args in (["0", "--live"], ["1", "--live"]):
            await v1.lane(int(args[0]))
        elif args == ["score"]:
            await v1.r.repair.score()
        elif args == ["report"]:
            rows = v1.load(ROOT / "scores.json")["rows"]
            if len(rows) != len(v1.d.CASES) * len(v1.MODELS):
                raise ValueError("missing")
            result = {}
            for m in v1.MODELS:
                history = Profile(m, v1.scope(m))
                selected = []
                for case in v1.d.CASES:
                    (grade,) = [
                        x
                        for x in rows
                        if x["model"] == m
                        and x["case"] == case
                        and x["arm"] == "recursive"
                    ]
                    path = v1.r.repair.path_for(case, m, "recursive")
                    row = v1.load(path)
                    ok = bool(
                        grade["artifact"]
                        and row["status"] == "done"
                        and row["public"]
                        and v1.r.repair.analysis.within(row)
                    )
                    if (
                        not path.with_suffix(".started").exists()
                        or v1.core.fingerprint(row) != grade["hash"]
                        or row["usage"]["model"] != m
                        or ok != grade["ok"]
                    ):
                        raise ValueError("assignment")
                    events = row["events"]
                    starts = [e for e in events if e["kind"] == "profile-input"]
                    if events and (
                        len(starts) != 1
                        or starts[0]["digest"] != v1.core.fingerprint(history.rows)
                    ):
                        raise ValueError("memory")
                    wires = [
                        e["selected"]
                        for e in events
                        if e["kind"] == "profile-transport"
                    ]
                    selected.append(
                        dict(
                            case=case,
                            ok=ok,
                            domain=grade["domain"],
                            wires=wires,
                            **{k: row["usage"][k] for k in ("cost", "calls", "tokens")},
                        )
                    )
                    v1.advance(history, row)
                result[m] = {"passed": sum(x["ok"] for x in selected), "rows": selected}
            print(json.dumps(result, indent=2))
        else:
            raise ValueError("prepare, live --live, score, report")


if __name__ == "__main__":
    asyncio.run(execute(sys.argv[1:]))
