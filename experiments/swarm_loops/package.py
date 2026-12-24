"""Build a deterministic anonymous analysis packet with explicit file selection."""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .verify import ROOT, verify


def packet():
    files = {}

    def add(source, name=None):
        target = name or source.relative_to(ROOT.parents[1]).as_posix()
        if source.is_symlink() or ".." in Path(target).parts or target.startswith("/"):
            raise ValueError("Invalid archive entry")
        payload = source.read_bytes()
        if source.suffix != ".pdf":
            text = payload.decode()
            if target == "experiments/project_compare/run.py":
                # A guard checks the generic temporary directory prefix.
                text = text.replace("'/private/" + "var/folders/' in serialized", "")
            if re.search(
                r"/[U]sers/|/[h]ome/|/[p]rivate/var/(?=\w)|s[k]-or-v1-|Bearer [\w.-]{16,}|[\w.-]+@[\w.-]+\.[a-zA-Z]{2,}",
                text,
            ):
                raise ValueError(f"Inspect {target} before sharing")
        files[target] = payload

    names = """README.md Routing.lean analyze.py census.py figures.py package.py
    recheck.py replay.py stress.py verify.py manifest.json replay.json report.json
    scores.json selections.json stress.json swarm.tex controller.pdf witness.pdf"""
    for name in names.split():
        add(ROOT / name)
    add(ROOT / "README.md", "README.md")
    for folder in ("calls", "census", "selection"):
        for path in (ROOT / folder).glob("*.json"):
            add(path)
    for name in json.loads((ROOT / "manifest.json").read_bytes())["files"]:
        add(ROOT.parent / name)
    for name in (
        "src/harness/loops.py",
        "src/harness/pruned.py",
        "src/coding/swarm_components.py",
        "tests/test_harness_loops.py",
    ):
        add(ROOT.parents[1] / name)
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    ).encode()
    return files


def main():
    verify()
    output = ROOT.parents[1] / "output/pdf"
    output.mkdir(parents=True, exist_ok=True)
    target = output / "foundational-swarm-replication.zip"
    files = packet()
    with ZipFile(target, "w") as archive:
        for name, payload in sorted(files.items()):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload, compress_type=ZIP_DEFLATED)
    print(len(files), "files", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
