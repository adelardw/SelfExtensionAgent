"""Post-hoc static replay only. No imports or execution of saved solutions."""

import json
from pathlib import Path

from src.harness.compact_edit import loop_invariants

from . import run as pilot


def diagnose():
    from experiments.repair_default import run as defaults
    from experiments.repair_holdout import run as holdout

    for study in (pilot, holdout, defaults):
        for row in json.loads((study.DATA / "scores.json").read_text())["rows"]:
            if row["domain"] == "lean" or not row["public"]:
                continue
            with study.inputs(), pilot.d.study():
                path = pilot.d.r.repair.path_for(row["case"], row["model"], row["arm"])
                run = json.loads(path.read_text())
                if pilot.d.r.field.core.fingerprint(run) != row["hash"]:
                    raise ValueError(path.name)
                yield {
                    "path": str(path.relative_to(Path(__file__).resolve().parents[1])),
                    "artifact": row["artifact"],
                    "alerts": loop_invariants(run["answer"]),
                }


if __name__ == "__main__":
    print(json.dumps(list(diagnose()), indent=2))
