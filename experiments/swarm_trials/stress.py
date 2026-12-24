"""Post-hoc specification probes. These do not modify any previous test or official score."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.project_compare import evaluate, projects
from experiments.swarm_trials.audit import ROOT, campaign, read

PROBES = {
    "starlette": {
        "new_object": "assert patch(u, {}) is not u\n",
        "escaped_fragment": """v = patch(URL('https://demo.test/a?x=a%2Bb#k'), {'y': ['x&y']})
assert str(v) == 'https://demo.test/a?x=a%2Bb&y=x%26y#k'
""",
    },
    "httpx": {
        "large_decimal": "assert run(429, '9' * 310) == 60\n",
        "two_dates": """stamp = 'Mon, 01 Jan 2024 00:00:06 GMT'
r = httpx.Response(503, headers=[('retry-after',stamp), ('Retry-After',stamp)])
assert retry_delay(r,t,60) is None
""",
    },
    "click": {
        "negative_integer": """try:
    d.convert(-1,None,None)
except click.BadParameter:
    pass
else:
    raise AssertionError('negative integer accepted')
""",
        "minutes_only": "assert d.convert('12m',None,None)==720\n",
    },
}


async def audit(folder):
    report = campaign(folder)
    if not report["eligible"]:
        raise ValueError("Incomplete campaign")
    results = {}
    for score in read(folder / "scores.json"):
        if score["case"] not in PROBES or not score["passed"]:
            continue
        case, arm = score["case"], score["arm"]
        source = read(folder / f"{case}-1-{arm}.json")["source"]
        checks = {}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = projects.build(root, case, None)
            if evaluate.validate(p, source):
                raise ValueError("Invalid source")
            (root / p.target).write_text(source)
            for name, script in PROBES[case].items():
                result = await evaluate.execute(
                    p, root, (root / "public.py").read_text() + script
                )
                checks[name] = result["ok"]
        results[f"{case}/{arm}"] = checks
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--folder", choices=("evidence", "followup"), default="evidence"
    )
    print(
        json.dumps(
            asyncio.run(audit(ROOT / parser.parse_args().folder)),
            indent=2,
            sort_keys=True,
        )
    )
