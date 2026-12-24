"""Reproduce the two offline analyses and check the Lean declarations."""

import argparse
import asyncio
import json
import re
import subprocess
from pathlib import Path

from . import audit
from . import evaluate as e

PROOFS = (
    "Address.selective",
    "Address.fixed_lower",
    "Address.fixed_upper",
    "Address.adaptive_lower",
    "upper",
    "attainable",
    "ask_iff",
    "accounting",
    "fee_identity",
    "merge_iff",
    "stop_if_expensive",
    "exact_iff",
    "four_gaps",
    "complement",
    "pairwise",
    "qwen",
)


def check_archive(rows, source):
    """Match both Lean tables with the actual paired verdicts before compiling."""
    for by in ("case", "domain"):
        groups = [
            [
                sum(hit << i for i, hit in enumerate(row["hits"]))
                for row in rows
                if row[by] == value
            ]
            for value in sorted({row[by] for row in rows})
        ]
        decl = f"def {by}Masks : List (List Nat) := {json.dumps(groups)}"
        if decl not in source.splitlines():
            raise ValueError(f"Lean {by} table differs from the original verdicts")


def check_lean(projects):
    check_archive(projects["rows"], (e.HERE / "Harness.lean").read_text())
    output = subprocess.check_output(
        ["lean", "-DwarningAsError=true", "Harness.lean"], cwd=e.HERE, text=True
    )
    for name in PROOFS:
        match = re.search(
            rf"^'Harness\.{re.escape(name)}' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])$",
            output,
            re.MULTILINE,
        )
        allowed = {"propext", "Quot.sound"}
        if name.startswith("Address."):
            # Used by Std list lemmas, including List.nodup_range.
            allowed.add("Classical.choice")
        if not match or (match[1] and set(match[1].split(", ")) - allowed):
            raise ValueError(f"Check #print axioms for {name}\n{output}")
    print(output.strip())


def verify(data=None):
    if not __debug__:
        raise RuntimeError("Run without -O so all consistency checks are active")
    e.check_inputs()
    raw = json.dumps(e.experiment(), sort_keys=True, separators=(",", ":")) + "\n"
    if raw != (e.HERE / "search.json").read_text():
        raise ValueError("Search replay differs from search.json")
    report = audit.audit(json.loads(raw))
    if (
        json.dumps(report, indent=2, sort_keys=True) + "\n"
        != (e.HERE / "audit.json").read_text()
    ):
        raise ValueError("Independent audit differs from audit.json")
    for split in ("train", "test", "shift"):
        row = report[split]["1"]
        print(split, row["union"], "-", row["gaps"], "=", row["deployed"])
    check_lean(report["qwen"])
    print("Both reports reproduced. Verified 54 archived run records.")
    if data is not None:
        asyncio.run(audit.regrade(data))
        print("Regraded 54 submissions against the project checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        help="Also regrade the 54 submissions inside the project sandbox using the original datasets",
    )
    verify(parser.parse_args().data)
