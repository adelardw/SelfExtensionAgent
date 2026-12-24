"""Portable offline receipts for large paired series. Never execute, overwrite or extract paths."""

import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "receipts.jsonl.gz"
PATTERN = re.compile(
    r"(stream|code|wire)/(?:[01]-[0-9]{4}-(?:body|lines)\.(?:json|started)|grade-[0-9a-f]{64}\.json|block-[01]-[0-9]{4}\.json)"
)


def paths():
    for name in ("code", "stream", "wire"):
        for path in sorted((ROOT / name).iterdir()):
            if PATTERN.fullmatch(path.relative_to(ROOT).as_posix()):
                if path.is_symlink() or path.resolve() != path:
                    raise ValueError("unexpected symlink")
                yield path


def pack():
    with (
        ARCHIVE.open("xb") as file,
        gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as out,
    ):
        for path in paths():
            out.write(
                (
                    json.dumps([path.relative_to(ROOT).as_posix(), path.read_text()])
                    + "\n"
                ).encode()
            )


def restore():
    count = 0
    with gzip.open(ARCHIVE, "rt") as file:
        for line in file:
            name, text = json.loads(line)
            if not PATTERN.fullmatch(name) or not isinstance(text, str):
                raise ValueError("unexpected record")
            path = ROOT / name
            if path.resolve() != path or path.is_symlink():
                raise ValueError("unexpected symlink")
            if path.exists():
                if path.read_text() != text:
                    raise ValueError("receipt mismatch")
            else:
                with path.open("x") as out:
                    out.write(text)
            count += 1
    print(count, "records")


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        pack()
    elif sys.argv[1:] == ["restore"]:
        restore()
    else:
        raise SystemExit("pack or restore")
