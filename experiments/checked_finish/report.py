"""Audit every assignment and separate original from secondary outcomes."""

import hashlib
import json
from unittest.mock import patch

from experiments.external_plus import report as audit
from experiments.collective_runtime.audit import checked_finish_version

from . import run as t


def totals(rows):
    return {
        key: round(sum(r["usage"][key] for r in rows), 8)
        for key in ("calls", "tokens", "cost", "failed_requests")
    }


def report():
    with patch.dict(audit.VERSIONS, {t: checked_finish_version}):
        rows = audit.audit(t)
    raw = audit.read(t.ROOT.parent / "probes.json")
    result = {}
    for arm in t.ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        events = [e for r in subset for e in r["events"]]
        result[arm] = {
            "n": len(subset),
            "usage": totals(subset),
            "public": sum(r["public"] for r in subset),
            "full": sum(r["artifact"] for r in subset),
            "done_with_full": sum(r["ok"] for r in subset),
            "within": sum(r["within"] for r in subset),
            "finish_events": sum(e["kind"] == "repair-finish" for e in events),
            "widen_events": sum(e["kind"] == "repair-widen" for e in events),
            "passed_secondary": sum(
                raw[r["case"]][f"{r['case']}-{t.base.MODELS.index(r['model'])}-{arm}"][
                    "errors"
                ]
                == 0
                for r in subset
            ),
        }
    pairs = audit.read(t.ROOT / "scores.json")["paired"]
    for entry in pairs.values():
        entry["domain_delta"].pop("lean")
        entry.pop("met")
    return {
        "arms": result,
        "overall": totals(rows),
        "paired": pairs,
        "diagnostic_code_sha256": hashlib.sha256(
            (t.ROOT.parent / "probes.py").read_bytes()
        ).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
