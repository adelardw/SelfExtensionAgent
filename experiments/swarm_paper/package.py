"""Build a deterministic anonymous analysis packet with explicit file selection."""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .verify_packet import ROOT, audit


def packet():
    files = {}

    def add(source, name=None):
        target = name or source.relative_to(ROOT.parents[1]).as_posix()
        if source.is_symlink() or ".." in Path(target).parts or target.startswith("/"):
            raise ValueError("Invalid archive entry")
        payload = source.read_bytes()
        if source.suffix != ".pdf":
            text = payload.decode()
            if re.search(
                r"/Users/|/home/|/private/var/|sk-or-v1-|Bearer [\w.-]{16,}|[\w.-]+@[\w.-]+\.[a-zA-Z]{2,}",
                text,
            ):
                raise ValueError(f"Inspect {target} before sharing")
        files[target] = payload

    for name in [
        "verify_packet.py",
        "replicate.py",
        "provenance.py",
        "sensitivity.py",
        "frontier.py",
        "ablation.py",
        "trials.csv",
        "results.json",
        "ablation.json",
        "frontier.json",
        "probes.json",
        "Audit.lean",
        "paper.tex",
        "abstract.tex",
        "transfer.tex",
        "analysis.tex",
        "references.tex",
        "figures.py",
        "flow.pdf",
        "matrix.pdf",
    ]:
        add(ROOT / name, name)
    add(ROOT / "packet.md", "README.md")
    pilot = ROOT.parent / "swarm_policy"
    add(pilot / "Policy.lean", "Policy.lean")
    for folder in [
        ROOT,
        pilot,
        *(pilot / n for n in ("followup", "focus", "guided", "repair")),
    ]:
        for filename in ["summary.json", "manifest.json", "scores.json"]:
            add(folder / filename)
        if folder != ROOT:
            add(folder / "audit.json")
        for path in (folder / "runs").glob("*.json"):
            add(path)
    for name in json.loads((ROOT / "manifest.json").read_bytes())["files"]:
        add(ROOT.parent / name)
    for path in [
        pilot / "protocol.md",
        pilot / "offline.py",
        pilot / "audit.py",
        ROOT / "probes.py",
        ROOT / "collect.py",
        ROOT / "fetch.py",
    ]:
        add(path)
    for name in (
        "src/coding/swarm_policy.py",
        "src/coding/swarm_portfolio.json",
        "src/coding/lean.py",
        "experiments/swarm_trials/Graph.lean",
        "experiments/swarm_trials/Selection.lean",
        "experiments/delegation/Reserve.lean",
        "experiments/verified_extension/Extension.lean",
        "experiments/component_search/Reuse.lean",
        "experiments/project_compare/evaluate.py",
        "experiments/project_compare/projects.py",
    ):
        add(ROOT.parents[1] / name)
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    ).encode()
    return files


def main():
    audit()
    output = ROOT.parents[1] / "output/pdf"
    output.mkdir(parents=True, exist_ok=True)
    target = output / "swarm-supplement.zip"
    files = packet()
    with ZipFile(target, "w") as archive:
        for name, payload in sorted(files.items()):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload, compress_type=ZIP_DEFLATED)
    print(len(files), "files", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
