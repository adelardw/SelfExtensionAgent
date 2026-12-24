"""Fetch the two pinned datasets explicitly. Never execute archive contents."""

import hashlib
from urllib.request import urlopen

from .cases import CACHE, SOURCES


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, (tag, digest) in SOURCES.items():
        path = CACHE / f"{name}.jsonl.gz"
        if path.exists():
            data = path.read_bytes()
        else:
            url = f"https://github.com/evalplus/{name.lower()}_release/releases/download/{tag}/{path.name}"
            with urlopen(url, timeout=60) as response:
                data = response.read(4_000_000)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} checksum mismatch")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        print(name, tag, digest)


if __name__ == "__main__":
    fetch()
