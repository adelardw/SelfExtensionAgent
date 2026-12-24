"""Bundle the first independently checked solution per case from the follow-ups."""

import json
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .audit import OUT, read
from .projects import CASES, MAPS, PROOFS, ROOT, SWE, VERSIONS, digest


def choose(folders):
    results = {}
    for folder in folders:
        audit = json.loads((folder / "audit.json").read_bytes())
        for name, row, score in read(folder):
            case = row["case"]
            if case in results or not score["passed"] or row["arm"] != "evolved":
                continue
            check = audit[name]
            if check["sha"] != row["sha"] or not check["strict"]:
                raise ValueError("Audit mismatch")
            if case not in PROOFS and check["additional_check"] is not True:
                continue
            source = row["source"]
            if case in PROOFS:
                library, ns, goal = PROOFS[case]
                target = f"{case}/Final.lean"
                source = (
                    (ROOT.parent / library).read_text()
                    + "\nnamespace "
                    + ns
                    + "\n"
                    + goal
                    + "\n"
                    + source
                    + "\nend "
                    + ns
                    + "\n#print axioms "
                    + ns
                    + ".projectGoal\n"
                )
            elif case in SWE:
                target = f"{case}/" + (
                    "packaging/channels.py"
                    if case == "packaging"
                    else "jinja2/group_runs.py"
                )
            elif case in MAPS:
                target = f"{case}/predictor.py"
            else:
                raise ValueError("Unknown task")
            results[case] = (
                target,
                source,
                {
                    "external_plan": folder.name == "guided",
                    "trial": folder.name + "/runs/" + name + ".json",
                    "source_sha256": row["sha"],
                    "file_sha256": digest(source.encode()),
                    "metrics": score["metrics"],
                    "axioms": score["axioms"],
                    "additional_check": check["additional_check"],
                    "file": target,
                    "local_proof_search": any(
                        e["kind"] == "local-proof" for e in row["trace"]
                    ),
                },
            )
    # Offline repairs are only eligible when independent scoring and the live gate agreed.
    folder = ROOT / "local_repair"
    for record in json.loads((folder / "summary.json").read_bytes())["replayed"]:
        r = json.loads((folder / record["file"]).read_bytes())
        case = r["case"]
        if case in results or case != "jinja2" or not record["passed"]:
            continue
        if not (
            r["passed"]
            and r["accepted"]
            and r["extra"]
            and r["sha"] == digest(r["source"].encode())
            and r["archive_sha"] == json.loads((ROOT / r["origin"]).read_bytes())["sha"]
            and any(
                e.get("selected") == r["sha"] and e.get("replaced") for e in r["trace"]
            )
        ):
            raise ValueError("Invalid offline repair")
        target = case + "/jinja2/group_runs.py"
        results[case] = (
            target,
            r["source"],
            {
                "external_plan": r["origin"].startswith("guided/"),
                "trial": r["origin"],
                "replay": "local_repair/" + record["file"],
                "source_sha256": r["archive_sha"],
                "file_sha256": r["sha"],
                "additional_check": True,
                "file": target,
                "local_iterator_repair": True,
            },
        )
    return results


def bundle(folders):
    chosen = choose(folders)
    index = {
        "selection": "First accepted evolved attempt in follow-up order with additional checks. This is a union across attempts.",
        "missing": [k for k in CASES if k not in chosen],
        "versions": VERSIONS,
        "results": {k: v[2] for k, v in chosen.items()},
    }
    content = {p: s for p, s, _ in chosen.values()}
    content["index.json"] = json.dumps(index, indent=2, sort_keys=True) + "\n"
    content["README.md"] = """# Checked research examples

The files come from separate runs. Any Jinja2 solution marked external_plan received an explicit algorithmic outline. A local_iterator_repair entry required an additional offline repair by the harness. See index.json for provenance, versions and any missing cases.
Review generated code before reuse. These are additions to projects, not production releases.

* For package extensions, overlay the directory inside the named case on a clean source checkout
  of the pinned distribution. The packaging entry point is choose(tags, spec, allow_pre=False).
  The Jinja2 entry point is install(env).
* Both spatial prediction modules expose predict(X, y, X_test). X and X_test are two-column
  NumPy arrays of grid coordinates. The elevation task predicts real values. The coast task
  predicts the supplied integer class codes. Reported metrics cover the sample grids only.
* Each Lean file includes the local library and theorem, followed by an axiom report.
  Check it with lean -DwarningAsError=true Final.lean using Lean 4.33.1.
* The repository command python -m experiments.swarm_policy.audit replays the original
  and first follow-up checks in the sandbox. The command python -m experiments.swarm_policy.replay_repair
  reruns the local iterator repair.
"""
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for path, body in sorted(content.items()):
            archive.writestr(ZipInfo(path), body.encode(), compress_type=ZIP_DEFLATED)
    path = ROOT / "solutions.zip"
    if path.exists():
        if path.read_bytes() != stream.getvalue():
            raise ValueError("Existing bundle differs")
    else:
        with path.open("xb") as file:
            file.write(stream.getvalue())
    with ZipFile(path) as archive:
        for record in index["results"].values():
            if digest(archive.read(record["file"])) != record["file_sha256"]:
                raise ValueError("Export mismatch")
    print("Exported", sorted(chosen), "missing", index["missing"])


if __name__ == "__main__":
    bundle([OUT, ROOT / "focus", ROOT / "repair", ROOT / "guided"])
