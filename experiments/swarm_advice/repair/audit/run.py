"""Offline sensitivity analysis. No model calls, all cases kept."""

import json
from functools import lru_cache
from types import SimpleNamespace

from ..hidden import REF, probe
from ..run import (
    ARMS,
    CASES,
    CATALOG,
    ROOT,
    Advice,
    buffered_candidate,
    check,
    engine,
    fingerprint,
    inspect,
)


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=256)
def test(source, condition):
    return bool(source) and check(source, "True\nimport itertools\nassert " + condition)


def run():
    if inspect()["status"] != "verified":
        raise RuntimeError("integrity")
    for f, h in read(ROOT / "manifest.json")["files"].items():
        assert fingerprint((ROOT.parents[2] / f).read_text()) == h
    rows = read(ROOT / "selection.json")
    records = {p.stem: read(p) for p in (ROOT / "calls").glob("*.json")}
    fallback = []
    for r in rows:
        if r["arm"] != "none":
            continue
        name = r["name"]
        ref = r["calls"][0]
        src = engine.extract(records[ref]["source"], "unit", ("unit",), ("unit",))[
            "unit"
        ].body
        public = CASES[name][1]
        failed = not test(src, public)
        if failed:
            # Positive control for the same action, replacing the learned gate
            # with a contract-wide host rule, no history needed.
            t = SimpleNamespace(
                context=(("unit", fingerprint(src)),),
                target="unit",
                memory=Advice(avoid=(public,), rule=CATALOG["reread"][1]),
            )
            src = buffered_candidate(t, src, max_items=64)
            assert src
        fallback.append(
            {
                "name": name,
                "arm": "always_after_failure",
                "calls": [ref],
                "source": src if test(src, public) else "",
                "actions": ["generate", "buffer"] if failed else ["generate"],
            }
        )
    report = {}
    for arm in (*ARMS, "always_after_failure"):
        members = [r for r in rows + fallback if r["arm"] == arm]
        assert len(members) == len(CASES)
        stats = {
            "tokens": sum(
                records[k]["usage"]["tokens"] for r in members for k in r["calls"]
            ),
            "patches": sum("buffer" in r["actions"] for r in members),
            "original": [],
            "exhaustive": [],
            "large": [],
        }
        for r in members:
            src, name = r["source"], r["name"]
            if test(src, probe(name)):
                stats["original"].append(name)
                small = f"all(unit(iter(xs),0)==({REF[name]}) for n in range(6) for xs in itertools.product((-2,-1,0,1,2),repeat=n))"
                large = f"all(unit(iter(xs),0)==({REF[name]}) for xs in ([2**90-1,2**90+1],[-2**90-1,-2**90+1],[10**400,10**400+2],list(range(-32,32))))"
                if test(src, small):
                    stats["exhaustive"].append(name)
                    if test(src, large):
                        stats["large"].append(name)
        if arm in ARMS:
            assert stats["original"] == read(ROOT / "report.json")[arm]["passed"]
        report[arm] = stats
    engine.freeze(ROOT / "audit" / "report.json", report)
    for k, r in report.items():
        print(
            k,
            r["tokens"],
            r["patches"],
            len(r["original"]),
            len(r["exhaustive"]),
            len(r["large"]),
            sorted(set(r["original"]) - set(r["large"])),
        )


if __name__ == "__main__":
    run()
