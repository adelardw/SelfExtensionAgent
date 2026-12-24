"""Reconcile accepted recursive answers with their producers, offline."""

from collections import Counter
from hashlib import sha256

from .report import PANELS, ROOT, demand, panel, read, run


def sources(name):
    # Validate all recorded arms, budgets, fingerprints and paired scores first.
    demand(panel(name) == read(ROOT / "audit.json")[name or "initial"], name)
    rows = read(ROOT / name / "scores.json")["rows"]
    accepted = {(r["case"], r["model"], r["arm"]) for r in rows if r["ok"]}
    repair = name in {"unseen", "recheck"}
    for row in rows:
        if row["arm"] != "recursive" or not row["ok"]:
            continue
        case, model = row["case"], row["model"]
        filename = f"{case}-{run.MODELS.index(model)}-recursive.json"
        log = read(ROOT / name / ("" if repair else "runs") / filename)
        if repair:
            entry = read(ROOT / "repair_digests.json")[name][filename]
            demand(entry["record"] == row["hash"], filename)
            digest = entry["file"]
        else:
            digest = sha256(log["answer"].encode()).hexdigest()
        events = log["events"]
        demand(
            any(e["kind"] == "selection" and e["selected"] == digest for e in events),
            filename,
        )
        authors = {
            e["actor"]
            for e in events
            if e["kind"] == "preview" and e["ok"] and e["digest"] == digest
        }
        # A shared digest cannot identify the original author.
        demand(len(authors) == 1, filename)
        author = authors.pop()
        if author == "main":
            source = "main"
        elif author in log["actors"]:
            source = "worker"
        else:
            demand(
                row["domain"] == "lean"
                and any(e["kind"] == "local-proof" for e in events)
                and author in {"local-tactic", "lean-0"},
                filename,
            )
            source = "local-proof"
        exclusive = all((case, model, arm) not in accepted for arm in ("solo", "flat"))
        yield case, model, source, row["workers"], exclusive


if __name__ == "__main__":
    total, unique = Counter(), Counter()
    for series in PANELS:
        for task, model, source, workers, exclusive in sources(series):
            total[source] += 1
            if exclusive:
                unique[source] += 1
            print(
                series or "initial",
                task,
                model,
                source,
                f"workers={workers}",
                f"recursive_only={exclusive}",
            )
    print("All accepted recursive answers", dict(total))
    print("Accepted only by recursive", dict(unique))
