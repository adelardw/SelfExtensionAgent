"""Download three public fixtures and require the frozen SHA-256 before use."""

import hashlib
from urllib.request import urlopen

from .projects import DATA, ML


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (file, expected, *_) in ML.items():
        path = DATA / file
        base = (
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.6.1/sklearn/datasets/data/"
            if name == "digits"
            else "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"
        )
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(base + file, timeout=30) as f:
                data = f.read(2_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} checksum mismatch")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        print(name, "verified", expected)


if __name__ == "__main__":
    main()
