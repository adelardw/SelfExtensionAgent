"""Recompute accounting, eligibility, observed delivery, and paired outcomes offline."""

import json
from collections import Counter
from itertools import product

from .confirm import confirmation
from .final import final_spec
from .run import HERE, base, manifest
from .tasks import CASES


def read(path):
    return json.loads(path.read_bytes())


def require(test, label):
    if not test:
        raise ValueError(f"Inconsistent evidence: {label}")


def summarize(rows):
    totals = Counter()
    for row in rows:
        totals.update(row)
    totals["usd"] = round(totals["usd"], 9)
    return dict(totals)


def evaluate(folder, revision, spec=None):
    path = HERE / folder
    if spec:
        expected = json.loads(json.dumps({**spec, "version": revision}))
        require(expected == read(path / "manifest.json"), folder)
        jobs = list(base.jobs())
    else:
        fork = read(path / "protocol.json")
        require(
            fork
            == {
                "script": base.fingerprint((HERE / "fork.py").read_text()),
                "runtime": revision,
                "tasks": base.fingerprint(CASES),
            },
            folder,
        )
        jobs = list(
            product(
                CASES, range(len(base.MODELS)), ("vertical", "broadcast", "addressed")
            )
        )
    scores = read(path / "scores.json")
    require(sorted(tuple(r["job"]) for r in scores) == sorted(jobs), folder)
    table = {}
    for score in scores:
        task, index, arm = key = tuple(score["job"])
        file = path / f"{task}-{index}-{arm}.json"
        data = read(file)
        require(
            data["job"] == list(key)
            and file.with_suffix(".started").exists()
            and score["receipt"] == base.fingerprint(data),
            key,
        )
        u = data["usage"]
        require(
            u["model"] == base.MODELS[index] and u["calls"] == data["admitted"], key
        )
        events = data["events"]
        done = data["status"] == "done"
        within = (
            data["admitted"] + data["owner"] <= base.LIMIT
            and data["seconds"] <= 320
            and u["tokens"] <= 96000
            and u["cost"] <= 0.018
        )
        ok = bool(done and within and not data["error"] and score["hidden"])
        if spec:
            require(score["ok"] == ok and score["within"] == within, key)
            # The post-hoc receipt guard cannot change learning on these
            # traces. No replayed worker was scored as a real provider.
            require(
                all(
                    e.get("wire") or e["status"] == "unavailable"
                    for e in events
                    if e["kind"] == "draft-channel"
                ),
                key,
            )
        else:
            require(
                score["status"] == data["status"]
                and score["usage"] == u
                and score["error"] == data["error"],
                key,
            )
            require(len(score["sent"]) == 3 and u["calls"] == 1, key)
            require(
                [r["mode"] for r in score["sent"]]
                == ["control", "control", "continuation"],
                key,
            )
            require(
                data["owner"] + sum(e["kind"] == "draft-channel" for e in events)
                <= base.LIMIT,
                key,
            )
            require(
                sum(
                    e["kind"] == "draft-channel" and bool(e.get("wire")) for e in events
                )
                == 1,
                key,
            )
        counts = Counter(
            jobs=1,
            solved=int(ok),
            done=int(done),
            over=int(not within),
            false_done=int(done and not score["hidden"]),
            tokens=u["tokens"],
            usd=u["cost"],
            calls=u["calls"],
            estimated=int(u["cost_estimated"]),
            failures=u["failed_requests"],
        )
        for event in events:
            kind = event["kind"]
            if kind == "stage-source":
                counts["source_" + event["shape"]] += 1
            if kind == "recursive-group":
                counts["depth_" + str(event["level"])] += 1
            if kind == "recursive-peer-market":
                counts["markets"] += 1
                counts["offers"] += event["offers"]
                counts["priced"] += bool(event["offers"])
            if kind == "graph-dispatch":
                counts["targeted"] += sum(x & 1 for x in event["targets"])
            if kind == "exchange-input":
                counts[event["edge"]] += 1
            if kind == "peer-result":
                counts["scored"] += 1
                counts["positive"] += event["gain"] > 0
            if kind == "draft-channel" and event.get("wire"):
                counts[event["wire"] + "_" + event["status"]] += 1
            if kind in {"dependency-dispute", "case-witness"}:
                counts[kind] += 1
        for _, error, _ in data["issues"]:
            counts[error] += 1
        if not spec:
            counts["compact_example"] = sum("fix" in r["fields"] for r in score["sent"])
        table[key] = counts
    arms = sorted({a for _, _, a in jobs})
    return {
        "total": summarize(table.values()),
        "arms": {
            arm: summarize(v for k, v in table.items() if k[2] == arm) for arm in arms
        },
        "models": {
            model: summarize(v for k, v in table.items() if k[1] == m)
            for m, model in enumerate(base.MODELS)
        },
        "pairs": {
            f"{t}-{m}": {a: table[t, m, a]["solved"] for a in arms}
            for t, m in product(CASES, range(len(base.MODELS)))
        },
    }


def report():
    from experiments.collective_runtime.audit import undo

    base.require_integrity()
    first, compact, final, receipts = [
        read(HERE / p / "versions.json")
        for p in (".", "compact", "integration", "receipts")
    ]
    require(
        first["after"] == compact["before"]
        and compact["after"] == final["before"]
        and final["after"] == receipts["before"]
        and base.fingerprint(undo(base.source_hashes(), "control")) == receipts["after"],
        "version chain",
    )
    result = {
        "trial": evaluate("trial", first["after"], manifest()),
        "repeat": evaluate("repeat", compact["after"], confirmation()),
        "final": evaluate("final", final["after"], final_spec()),
        "fork": evaluate("fork", compact["after"]),
        "final_fork": evaluate("final/fork", final["after"]),
        "confirmed_fork": evaluate("receipts/fork", receipts["after"]),
    }
    diagnostics = [
        read(HERE / "diagnostic" / f"{i}-{m}-{f}.json")
        for i, m, f in product(range(2), ("auto", "text"), ("body", "lines"))
    ]
    result["billing"] = summarize(
        [
            {
                k: b["total"][k]
                for k in ("calls", "tokens", "usd", "failures", "estimated")
            }
            for b in result.values()
        ]
        + [{"calls": 1, "tokens": d["tokens"], "usd": d["cost"]} for d in diagnostics]
    )
    rows = read(HERE / "regression.json")
    result["posthoc"] = dict(
        Counter(f"hidden={r['hidden']},dispute={r['dispute']}" for r in rows)
    )
    checked = read(HERE / "recheck.json")
    require(
        len(checked)
        == sum(
            result[k]["total"]["jobs"]
            for k in (
                "trial",
                "repeat",
                "final",
                "fork",
                "final_fork",
                "confirmed_fork",
            )
        ),
        "recheck count",
    )
    result["retrospective_dependencies"] = dict(
        Counter(
            f"hidden={r['hidden']},unreferenced={bool(r['unreferenced'])}"
            for r in checked
            if r["cohort"] in ("trial", "repeat", "final") and r["done"]
        )
    )
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
