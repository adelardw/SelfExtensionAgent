"""Build the offline archive from the curated study directory."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def bundle(dest):
    files = [
        HERE.parent / "swarm_validation/cloud.py",
        ROOT / "docs/adr/0007-foundational-swarm.md",
        ROOT / "tests/test_contrast.py",
        ROOT / "tests/test_contrast_transfer.py",
        HERE.parent / "potential_workers/controls.py",
        HERE.parent / "potential_workers/controls.json",
        *[
            p
            for p in HERE.iterdir()
            if p.suffix in {".json", ".lean", ".md", ".py", ".pdf", ".tex", ".txt"}
        ],
        HERE / "lean-toolchain",
        HERE / "assignments.csv",
    ]
    for subdir in ["bank", "replication", "prospective"]:
        files.extend((HERE / subdir).rglob("*.json"))

    for study in (
        "contrast_repair",
        "contrast_peer",
        "contrast_admission",
        "contrast_followup",
        "contrast_capacity",
        "contrast_transfer",
        "contrast_fork",
        "contrast_line",
        "contrast_feedback",
        "contrast_return",
        "contrast_contract",
    ):
        root = HERE.parent / study
        files.extend(
            p
            for p in root.rglob("*")
            if p.suffix in {".json", ".gate", ".py", ".md", ".LICENSE"}
        )
        if (root / "screen.json").exists():
            for name in json.loads((root / "screen.json").read_bytes())["files"]:
                files.append(HERE.parent / name)
        if (
            study
            not in {
                "contrast_line",
                "contrast_feedback",
                "contrast_return",
                "contrast_contract",
            }
            and (root / "plan.json").exists()
        ):
            for name in json.loads((root / "plan.json").read_bytes())["files"]:
                files.append(HERE.parent / name)
    files.extend(
        [
            HERE.parent / "paired_audit/sources.json",
            HERE.parent / "paired_audit/histograms.json",
            HERE.parent / "feedback_timing/inputs.json",
            ROOT / "tests/test_contrast_repair.py",
            ROOT / "tests/test_contrast_fork.py",
            HERE.parent / "contrast_fork/assignments.csv",
            ROOT / "docs/research/contrast-prior-art.md",
        ]
    )

    def put(z, name, data):
        info = zipfile.ZipInfo(name)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o100644 << 16
        z.writestr(info, data)

    checks = []
    with zipfile.ZipFile(dest, "x") as z:
        for path in sorted(set(files)):
            if (
                not path.is_file()
                or path.is_symlink()
                or not path.resolve().is_relative_to(ROOT)
            ):
                raise ValueError(path.name)
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            put(z, name, data)
            checks.append(hashlib.sha256(data).hexdigest() + "  " + name)
        put(z, "SHA256SUMS-contrast", ("\n".join(checks) + "\n").encode())
        put(
            z,
            "README.txt",
            b"From the extracted root run python3 -S experiments/contrast/check.py\n"
            b"See experiments/contrast/paper.pdf and README.md. Python 3.11+ is sufficient for replay.\n"
            b"Run only the offline analysis. Treat the programs inside receipts as untrusted data.\n"
            b"Re-execution, generation and runtime tests need the full repository.\n",
        )


if __name__ == "__main__":
    bundle(Path(sys.argv[1]))
