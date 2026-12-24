"""Generate reviewable, per-assignment CSVs from sealed D, F, G and H receipts."""

import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[1]))
from experiments.contrast_admission import report as f
from experiments.contrast_capacity import report as h
from experiments.contrast_followup import report as g
from experiments.contrast_repair import report as d


def ledger():
    studies = (
        ("D", d.HERE, d.rows()),
        ("F", f.HERE, f.rows()),
        ("G", g.HERE, g.validated_rows(g.HERE, 938101, f.HERE, 1500)[2]),
        ("H", h.HERE, g.validated_rows(h.HERE, 274915, g.HERE, 3000)[2]),
    )
    for study, path, rows in studies:
        config = d.read(path / "plan.json")["config"]
        for (k, m, a), r in sorted(rows.items()):
            v = d.read(path / "runs" / f"{k}-{m}-{a}.json")
            yield {
                "study": study,
                "problem": k,
                "endpoint": m,
                "arm": a,
                "max_output_tokens": config[m][a]["max_output_tokens"],
                "seed_sha256": v["seed"],
                "final_sha256": v["final"] or "",
                "strict": r["strict"],
                "public_delivery": r["live"],
                "passed_file_seen": r["any_good"],
                "within_caps": r["within"],
                "attempts": r["requests"],
                "packed_requests": len(v["packets"]),
                "tokens": r["tokens"],
                "cached_tokens": r["cached_tokens"],
                "usd_e9": r["usd_e9"],
                "estimated": r["estimated"],
                "seconds": r["seconds"],
                "worker_attempts": r["worker_requests"],
                "depth": r["maxdepth"],
                "sibling_messages": r["peer"],
                "parent_messages": r["parent"],
                "rate_limited": r["limited"],
                "output_limit": r["truncated"],
                "receipt_sha256": d.sha(
                    (path / "runs" / f"{k}-{m}-{a}.json").read_bytes()
                ),
            }


def render():
    buf = io.StringIO()
    rows = list(ledger())
    d.require(len(rows) == 1200, "assignment coverage")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


if __name__ == "__main__":
    sys.stdout.buffer.write(render())
