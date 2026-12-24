"""Read-only Python source subsets from pinned PyPI sdists. No installation."""

import hashlib
import tarfile
from pathlib import Path

from experiments.field_trial.sources import DATA

ARCHIVES = {
    "networkx": (
        "networkx-3.5.tar.gz",
        "d4c6f9cf81f52d69230866796b82afbccdec3db7ae4fbd1b65ea750feed50037",
    ),
    "sklearn": (
        "scikit_learn-1.5.2.tar.gz",
        "b4237ed7b3fdd0a4882792e68ef2545d5baa50aca3bb45aa7df468138ad8f94d",
    ),
}


def tree(repo):
    return DATA / ("before-" + repo)


def prepare(repo):
    name, sha = ARCHIVES[repo]
    source = DATA / name
    if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
        raise ValueError(name)
    root = tree(repo)
    root.mkdir(exist_ok=True)
    expected = set()
    with tarfile.open(source) as archive:
        for entry in archive:
            parts = Path(entry.name).parts[1:]
            if (
                not entry.isfile()
                or not parts
                or parts[0] != repo
                or entry.size > 1_000_000
            ):
                continue
            path = root.joinpath(*parts)
            if path.suffix not in {".py", ".pyx", ".pxd"} or any(
                x.startswith(".") for x in parts
            ):
                continue
            if path.resolve() != path or not path.is_relative_to(root):
                raise ValueError("invalid archive")
            data = archive.extractfile(entry).read()
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(data)
            if path.is_symlink() or path.read_bytes() != data:
                raise ValueError("source changed")
            expected.add(path)
    if expected != {x for x in root.rglob("*") if x.is_file()}:
        raise ValueError("unexpected files")
    return len(expected)


if __name__ == "__main__":
    for repo in ARCHIVES:
        print(repo, prepare(repo))
