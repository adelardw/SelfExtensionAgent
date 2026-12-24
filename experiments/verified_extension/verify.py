"""Reproduce the study and check formal results. No live model or generated code."""

import argparse
import json
import re
import subprocess
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import audit, rescue, search, symbols
from .search import HERE

PROOFS = (
    "lineage",
    "feasible",
    "optimal_exists",
    "one_step_iff",
    "rejected_no_gain",
    "needs_two",
    "shift_counterexample",
    "prefix_budget",
    "protected_exact",
    "competitive",
    "tight",
    "exact_lookup",
    "net_gain",
    "no_safe_switch",
    "batch_valid",
)


def run_lean(witnesses):
    base = (HERE / "Extension.lean").read_text()

    def compile_text(code):
        return subprocess.run(
            ["lean", "-DwarningAsError=true", "--stdin"],
            cwd=HERE,
            input=base + "\n" + code,
            text=True,
            capture_output=True,
            check=False,
            timeout=120,
        )

    proc = compile_text(audit.lean_input(witnesses))
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr)[:2000])
    output = proc.stdout.splitlines()
    for name in PROOFS:
        line = next((x for x in output if x.startswith(f"'Extension.{name}' ")), "")
        if line.endswith("does not depend on any axioms"):
            continue
        match = re.fullmatch(r"'Extension\.\w+' depends on axioms: \[(.*)\]", line)
        if not match or set(match[1].split(", ")) - {
            "propext",
            "Quot.sound",
            "Classical.choice",
        }:
            raise ValueError(f"Unverified declaration {name}")
    batches = (len(witnesses) + 11) // 12
    for i in range(batches):
        if f"'Extension.pass{i}' does not depend on any axioms" not in output:
            raise ValueError(f"Missing kernel result on batch {i}")
    corrupt = {**witnesses[0], "answer": [0] * len(witnesses[0]["weights"])}
    bad = compile_text(audit.lean_input([corrupt]))
    if bad.returncode == 0 or "is false" not in bad.stdout:
        raise ValueError("Unexpected negative control " + bad.stdout[-500:])
    print(
        f"Lean checked {len(PROOFS)} declarations, {len(witnesses)} assignments, and rejected the negative control.",
        flush=True,
    )


def check(name, data):
    if (HERE / name).read_bytes() != (
        json.dumps(data, sort_keys=True, indent=2) + "\n"
    ).encode():
        raise ValueError(f"Replay differs from {name}")


def verify(skip_symbols=False):
    if not __debug__:
        raise RuntimeError("Run without -O")
    rescue.check_design()
    check("search.json", search.experiment())
    print("A: cold build replayed, including sensitivity and prefixes.", flush=True)
    result = rescue.experiment()
    check("rescue.json", result)
    records = audit.audit(result)
    raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    if raw.encode() != (HERE / "witnesses.jsonl").read_bytes():
        raise ValueError("Unexpected witness set")
    print(
        "C: online replay, independent old-search audit and ledger matched.", flush=True
    )
    run_lean(records)
    if not skip_symbols:
        check("symbols.json", symbols.experiment())
        print("B: source digests, answers and operation counts reproduced.", flush=True)


def pack(output: Path):
    root = HERE.parents[1]
    sources = [
        *[
            HERE / p
            for p in (
                "__init__.py",
                "controller.py",
                "search.py",
                "symbols.py",
                "timing.py",
                "rescue.py",
                "audit.py",
                "verify.py",
                "test_extension.py",
                "Extension.lean",
                "README.md",
                "protocol.md",
                "rescue_protocol.md",
                "design.sha256",
                "followup.sha256",
                "witnesses.jsonl",
                "search.json",
                "rescue.json",
                "symbols.json",
                "timing.json",
                "lean-toolchain",
            )
        ],
        *[
            HERE.parent / "foundation_bounds" / p
            for p in ("__init__.py", "evaluate.py", "search.json")
        ],
        *[
            HERE.parent / "feedback_timing" / p
            for p in ("pruning.py", "search.py", "prepare.py")
        ],
        HERE.parent / "certified_portfolio" / "packing_results.json",
        root / "src/coding/probe_search.py",
    ]
    if any(p.resolve() != p for p in sources):
        raise ValueError("Unexpected symlink in source tree")
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(sources)}
    files["SHA256SUMS"] = "".join(
        f"{sha256(b).hexdigest()}  {p}\n" for p, b in files.items()
    ).encode()
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for path, data in files.items():
            z.writestr(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-symbols",
        action="store_true",
        help="Run A, C and Lean without installed library fixtures",
    )
    parser.add_argument(
        "--pack",
        type=Path,
        help="Create a new source and results archive after verification",
    )
    opts = parser.parse_args()
    verify(opts.skip_symbols)
    if opts.pack:
        pack(opts.pack)
