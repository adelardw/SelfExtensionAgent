"""Verify the frozen feedback experiments and optionally export a portable copy."""

import argparse
import os
import subprocess
import sys
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUBDIR = Path("experiments/feedback_timing")
LOCAL = [
    "README.md",
    "Timing.lean",
    "Pruning.lean",
    "lean-toolchain",
    "protocol.md",
    "protocol.sha256",
    "search_protocol.md",
    "search_protocol.sha256",
    "pruning_protocol.md",
    "pruning_protocol.sha256",
    "prepare.py",
    "replay.py",
    "search.py",
    "pruning.py",
    "test_feedback.py",
    "verify.py",
    "inputs.json",
    "results.json",
    "search.json",
    "pruning.json",
]
EXTRA = [
    "src/coding/probe_search.py",
    "experiments/certified_portfolio/packing_results.json",
    "experiments/paired_audit/sources.json",
]


def inputs():
    files = {}
    for rel in [*(SUBDIR / name for name in LOCAL), *map(Path, EXTRA)]:
        path = HERE.parents[1] / rel
        if path.is_symlink() or path != path.resolve():
            raise ValueError(f"Refusing link {rel}")
        content = path.read_bytes()
        files[rel.as_posix()] = content
    files["SHA256SUMS"] = "".join(
        f"{sha256(b).hexdigest()}  {name}\n" for name, b in sorted(files.items())
    ).encode()
    return files


def verify(files):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, data in files.items():
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        env = dict(os.environ, LEAN_PATH=str(folder), PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)

        def run(*cmd):
            p = subprocess.run(
                cmd,
                cwd=folder / SUBDIR,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            log = p.stdout + p.stderr
            if p.returncode:
                raise RuntimeError(log[-1800:])
            return log

        print(run(sys.executable, "-m", "unittest", "-q").strip())
        if "version 4.33.1," not in run("lean", "--version"):
            raise ValueError("Unexpected Lean version")
        for file in ("Timing.lean", "Pruning.lean"):
            audit = run("lean", file)
            if "sorry" in audit or "native_decide" in audit:
                raise ValueError("Untrusted proof dependency")
            print(audit.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    files = inputs()
    manifest = HERE.parents[1] / "SHA256SUMS"
    if manifest.exists() and manifest.read_bytes() != files["SHA256SUMS"]:
        raise ValueError("Archive mismatch")
    verify(files)
    if args.export:
        with zipfile.ZipFile(args.export, "x") as archive:
            for name, data in sorted(files.items()):
                archive.writestr(
                    zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED
                )
    print("Verified.")
