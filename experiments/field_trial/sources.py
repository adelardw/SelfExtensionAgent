"""Public release snapshots. No installation or execution from an archive."""

import hashlib
import tarfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data" / "fieldtrial"
SOURCES = {
    "sympy": (
        "sympy/sympy",
        "sympy-1.14.0",
        "e20a1ac5d42d7f3fdeccf32815702f77b2814295ef9903fe9e2ae5798f39e40b",
    ),
    "pandas": (
        "pandas-dev/pandas",
        "v2.3.3",
        "1e262a8eedefc1a258f6009554fca7153f1af9dcce1bae5d7f06ce10bf1bda37",
    ),
    "sklearn": (
        "scikit-learn/scikit-learn",
        "1.6.1",
        "88c1816c89d2b27f2506d155e1195d71fc9d935bbe1968ce02b0e9ddd659b2ff",
    ),
    "lean": (
        "leanprover/lean4",
        "v4.33.1",
        "561b500da16419aec0baeba5dc47ad11979b5bdcd30a02aafc88c3eed599b766",
    ),
}


def tree(key):
    return DATA / ("src-" + key)


def prepare(key):
    repo, tag, digest = SOURCES[key]
    archive = DATA / (("lean-complete" if key == "lean" else key) + ".tar.gz")
    DATA.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        with urlopen(
            f"https://codeload.github.com/{repo}/tar.gz/refs/tags/{tag}", timeout=300
        ) as r:
            body = r.read(140_000_000)
        assert hashlib.sha256(body).hexdigest() == digest
        archive.write_bytes(body)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("archive mismatch")
    root = tree(key)
    expected = {}
    with tarfile.open(archive) as a:
        for member in a:
            path = Path(*Path(member.name).parts[1:])
            if (
                not member.isfile()
                or not path.parts
                or path.is_absolute()
                or any(p.startswith(".") for p in path.parts)
            ):
                continue
            if key == "lean":
                if path.parts[0] != "src" or path.suffix != ".lean":
                    continue
            elif path.suffix not in {".py", ".pyx", ".pxd", ".md", ".rst", ".toml"}:
                continue
            if member.size > 1_000_000:
                continue
            data = a.extractfile(member).read()
            p = root / path
            assert p.resolve() == p and p.is_relative_to(root)
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as f:
                    f.write(data)
            assert p.read_bytes() == data
            expected[str(path)] = len(data)
    if not __debug__ or sorted(expected) != sorted(
        str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
    ):
        raise RuntimeError("tree changed")
    return len(expected), sum(expected.values())


if __name__ == "__main__":
    for key in SOURCES:
        print(key, prepare(key))
