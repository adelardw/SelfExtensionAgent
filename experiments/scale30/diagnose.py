"""Post-hoc paired stage counts. No model calls, no execution of submissions."""

import json
from collections import Counter

from .report import load, report, require
from .run import DATA, MODELS, d, inputs, r


def diagnose(rows):
    pairs = {}
    counts = {m: Counter() for m in MODELS}
    for row in rows:
        case, model, arm = (row[k] for k in ("case", "model", "arm"))
        run = load(r.repair.path_for(case, model, arm))
        events = run["events"]
        preview = any(e["kind"] == "preview" for e in events)
        edit = bool(run["activity"].get("edit"))
        require(not row["ok"] or (preview and edit), "delivery stages")
        key = (case, arm)
        pair = pairs.setdefault(key, {})
        require(model not in pair, "duplicate model")
        pair[model] = (preview, row["ok"])
        c = counts[model]
        c["runs"] += 1
        c["preview"] += preview
        c["edited"] += edit
        c["verified"] += row["ok"]
        if not preview:
            c["no_preview"] += 1
            c["no_preview_with_workers"] += row["workers"] > 0
            c["no_preview_stop_" + run["stop"]] += 1
            formats = [
                e["representation"] for e in events if e["kind"] == "edit-format"
            ]
            c["no_preview_format_" + "_".join(formats)] += 1
    cross = Counter()
    for pair in pairs.values():
        (p9, ok9), (p30, ok30) = (pair[m] for m in MODELS)
        group = "both" if p9 and p30 else "9b" if p9 else "30b" if p30 else "neither"
        outcome = "tie" if ok9 == ok30 else "9b" if ok9 else "30b"
        cross[f"preview={group} winner={outcome}"] += 1
    return {"stages": counts, "paired": cross}


if __name__ == "__main__":
    with inputs(), d.study():
        report()  # Check the protocol, scores and receipt hashes first.
        rows = load(DATA / "scores.json")["rows"]
        result = {arm: diagnose([v for v in rows if v["arm"] == arm]) for arm in d.ARMS}
        result["all"] = diagnose(rows)
        print(json.dumps(result, indent=2, sort_keys=True))
