"""Run one offline replication in an empty directory or export a deterministic ZIP."""

import argparse
import os
import subprocess
import sys
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = [
    "README.md",
    "theory.md",
    "protocol.md",
    "protocol.sha256",
    "sources.json",
    "histograms.json",
    "audit.py",
    "extract.py",
    "bounds.py",
    "sensitivity.py",
    "scaling.py",
    "test_audit.py",
    "verify.py",
    "results.json",
    "sensitivity.json",
    "scaling.json",
    "mixtures.json",
    "conditional.json",
    "lean-toolchain",
    "Gap.lean",
    "Mixtures.lean",
    "Theorem.lean",
    "Scaling.lean",
]


def inputs():
    files = {}
    for name in FILES:
        path = HERE / name
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Unexpected linked file {name}")
        files[name] = path.read_bytes()
    if (
        files["protocol.sha256"].decode().split()[0]
        != sha256(files["protocol.md"]).hexdigest()
    ):
        raise ValueError("Protocol lock mismatch")
    files["SHA256SUMS"] = "".join(
        f"{sha256(b).hexdigest()}  {n}\n" for n, b in sorted(files.items())
    ).encode()
    return files


def verify(files):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, data in files.items():
            (folder / name).write_bytes(data)
        env = dict(os.environ, LEAN_PATH=str(folder), PYTHONNOUSERSITE="1")
        env.pop("PYTHONPATH", None)

        def call(*args):
            return subprocess.check_output(
                args, cwd=folder, env=env, stderr=subprocess.STDOUT
            )

        try:
            py = sys.executable
            for name in ("test_audit", "audit", "bounds", "sensitivity", "scaling"):
                result = call(py, name + ".py")
                if name in ("scaling", "sensitivity"):
                    if result != files[name + ".json"]:
                        raise ValueError(f"{name} mismatch")
                else:
                    print(result.decode().strip())
            version = call("lean", "--version")
            if b"version 4.33.1," not in version:
                raise ValueError("Use the pinned Lean version")
            for name in ("Mixtures", "Gap", "Theorem", "Scaling"):
                out = call("lean", "-s", "65536", "-o", name + ".olean", name + ".lean")
                if b"sorry" in out or b"native_decide" in out:
                    raise ValueError("Unexpected proof dependency")
                print(name, "OK", out.decode().strip(), flush=True)
        except subprocess.CalledProcessError as e:
            print(e.output.decode(errors="replace")[-2000:], file=sys.stderr)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="write to a new file after full verification"
    )
    args = parser.parse_args()
    files = inputs()
    manifest = HERE / "SHA256SUMS"
    if manifest.exists() and manifest.read_bytes() != files["SHA256SUMS"]:
        raise SystemExit("Packaged checksums changed")
    verify(files)
    if args.export:
        with zipfile.ZipFile(args.export, "x") as archive:
            for n, data in sorted(files.items()):
                archive.writestr(
                    zipfile.ZipInfo(n), data, compress_type=zipfile.ZIP_DEFLATED
                )
    print("Offline verification passed.")
