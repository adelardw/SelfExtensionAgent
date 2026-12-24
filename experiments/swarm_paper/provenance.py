"""Check both cohorts and attribute transfer replacements using only saved local records."""

import hashlib
import json
from collections import Counter

if __package__:
    from .replicate import ROOT, load
else:
    from replicate import ROOT, load


def reduce_row(cohort, row, score, stress=None):
    if row["sha"] != score.get("sha", row["sha"]):
        raise ValueError("Scored a different source")
    events = row["trace"]
    kinds = Counter(e["kind"] for e in events)
    branches = [e for e in events if e["kind"] == "branch"]
    replaced = [e for e in events if e["kind"] == "selection" and e["replaced"]]
    usage = row["usage"]
    strict = score["passed"]
    item = {
        "cohort": cohort,
        **{
            k: row[k]
            for k in (
                "case",
                "domain",
                "arm",
                "rep",
                "status",
                "stop",
                "sha",
                "admitted",
            )
        },
        "public": row["public"],
        "work": row["public"] and row["status"] == "done",
        "passed": strict,
        "accepted": score["accepted"],
        "stress": -1 if stress is None else stress,
        "rejected": row["public"] and not score["accepted"],
        "worker_bytes": sum(e["context_bytes"] for e in branches),
        "workers": len(branches),
        "delegated": bool(branches),
        "worker_solved": bool(branches) and strict,
        "previews": kinds["preview"],
        "policy": int(kinds["policy"] > 0),
        "first_pass": any(
            e["kind"] == "preview" and e["actor"] == "main" and e["ok"] for e in events
        ),
        "local_proof": kinds["local-proof"],
        "selected": bool(replaced),
        "retained": strict and any(e["selected"] == row["sha"] for e in replaced),
        "seconds_ms": round(row["seconds"] * 1000),
        "tokens": usage["tokens"],
        "calls": usage["calls"],
        "cost_e9": round(usage["cost"] * 10**9),
        "estimated": usage["cost_estimated"],
        "truncated": usage["truncated_outputs"],
        "problems": bool(
            row["problems"] or usage["failed_requests"] or row["status"] == "exception"
        ),
    }
    return {k: int(v) if isinstance(v, bool) else v for k, v in item.items()}


def replacement(row):
    """Match a failed parent to a specific branch, preview, selection, and saved file."""
    failed, workers, passed = None, set(), {}
    for e in row["trace"]:
        if e["kind"] == "branch" and failed:
            workers.add(e["actor"])
        if e["kind"] == "preview":
            if e["actor"] == "main" and not e["ok"]:
                failed = e["digest"]
                workers.clear()
                passed.clear()
            if e["ok"] and e["actor"] in workers:
                passed[e["digest"]] = e["actor"]
        if e["kind"] == "selection" and e["replaced"]:
            sha = e["selected"]
            if failed and sha != failed and sha in passed and sha == row["sha"]:
                return {"parent": failed, "actor": passed[sha], "final": sha}
            raise ValueError("No matching public worker preview")
    return None


def records():
    """Never import or execute the recorded model outputs."""
    home = ROOT.parent if (ROOT / "runs").exists() else ROOT / "experiments"
    for cohort, directory in (("pilot", "swarm_policy"), ("transfer", "swarm_paper")):
        path = home / directory
        audit = (
            json.loads((path / "audit.json").read_bytes())
            if cohort == "pilot"
            else None
        )
        sums = json.loads((path / "summary.json").read_bytes())["sha256"]
        manifest = json.loads((path / "manifest.json").read_bytes())
        scores = json.loads((path / "scores.json").read_bytes())
        files = {
            "scores.json": path / "scores.json",
            "manifest.json": path / "manifest.json",
        }
        files.update({p.name: p for p in (path / "runs").glob("*.json")})
        if {
            k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()
        } != sums:
            raise ValueError("Archive hashes disagree")
        for job, grade in zip(manifest["plan"], scores, strict=True):
            name = "-".join(map(str, job))
            data = json.loads(files[name + ".json"].read_bytes())
            sha = hashlib.sha256(data["source"].encode()).hexdigest()
            if (
                job != grade["job"]
                or job != [data["rep"], data["case"], data["arm"]]
                or sha != data["sha"]
                or grade.get("sha", sha) != sha
                or data["usage"]["model"] != "qwen/qwen3.5-9b"
                or set(data["usage"]["endpoints_used"]) - {"PrimeIntellect"}
            ):
                raise ValueError("Invalid trial identity")
            stress = None
            if audit is not None:
                if (
                    audit[name]["sha"] != sha
                    or audit[name]["strict"] != grade["passed"]
                ):
                    raise ValueError("Pilot challenge inconsistent")
                stress = (
                    grade["passed"] and audit[name]["additional_check"] is not False
                )
            yield (
                reduce_row(cohort, data, grade, stress),
                replacement(data) if cohort == "transfer" else None,
            )


def inspect_records():
    witnesses = {}
    for csvrow, (saved, link) in zip(load(), records(), strict=True):
        if csvrow != saved:
            raise ValueError("CSV differs from artifact")
        if link:
            key = "-".join(str(saved[k]) for k in ("rep", "case", "arm"))
            witnesses[key] = {
                **link,
                "domain": saved["domain"],
                "work": saved["work"],
                "strict": saved["passed"],
            }
    return witnesses


if __name__ == "__main__":
    print(json.dumps(inspect_records(), indent=2, sort_keys=True))
