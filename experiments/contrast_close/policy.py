"""Public-only eligibility for the one-check intervention."""

from pathlib import Path

from experiments.contrast_repair.report import fingerprint, read, require, sha

HERE = Path(__file__).resolve().parent
STUDIES = {
    "D": ("repair", "repair", 360),
    "F": ("admission", "peer", 572),
    "G": ("followup", "followup", 134),
    "H": ("capacity", "followup", 134),
    "I": ("fork", "fork", 840),
}


def directory(name):
    return HERE.parent / ("contrast_" + name)


def reason(row, cfg):
    if row["status"] == "interrupted":
        return "interrupted"
    if row["status"] != "paused" or row["stop"] != "turn_limit":
        return "other_stop"
    use = row["usage"]
    if row["problems"] or use["failed_requests"]:
        return "error"
    if not (
        0 <= row["peak"] <= 1
        and len(row["actors"]) <= 6
        and 0 <= use["calls"] <= 6
        and 0 <= use["tokens"] <= cfg["max_total_tokens"]
        and 0 <= use["cost"] <= cfg["max_cost_usd"]
        and 0 <= row["seconds"] < cfg["max_wall_seconds"]
    ):
        return "budget"
    final = row["final"]
    if not final or final == row["seed"] or row["public"]:
        return "no_new_file"
    if any(p["kind"] == "live" and p["digest"] == final for p in row["probes"]):
        return "checked"
    return "eligible"


def records():
    for study, (name, panel, n) in STUDIES.items():
        root = directory(name)
        seal = read(root / "seal.json")
        plan = read(root / "plan.json")
        public = read(directory(panel) / "public.json")
        require(len(seal) == len(plan["jobs"]) == n, "sample size")
        require(set(seal) == {"-".join(j) for j in plan["jobs"]}, "jobs")
        for key in sorted(seal):
            path = root / "runs" / (key + ".json")
            require(sha(path.read_bytes()) == seal[key], key)
            row = read(path)
            k, m, label = row["job"]
            require("-".join(row["job"]) == key, "identity")
            arm = label[0] if study == "I" else label
            cfg = plan["config"][m][arm]
            if row.get("final"):
                require(
                    fingerprint(row["sources"][row["final"]]) == row["final"], "file"
                )
            yield study, key, arm, row, cfg, public[k]
