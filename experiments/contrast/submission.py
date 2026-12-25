"""Pack only the editable manuscript, its rendering, highlights and draft letter."""

import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = (
    "paper.tex",
    "transfer.tex",
    "fork-figure.tex",
    "paper.pdf",
    "highlights.txt",
    "cover-letter.txt",
)


def bundle(dest):
    bullets = (HERE / "highlights.txt").read_text().splitlines()
    if not 3 <= len(bullets) <= 5 or any(
        not line.startswith("- ") or len(line) > 85 for line in bullets
    ):
        raise ValueError("Check highlights and length")
    with zipfile.ZipFile(dest, "x") as archive:
        for name in FILES:
            content = (HERE / name).read_bytes()
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED)


if __name__ == "__main__":
    bundle(Path(sys.argv[1]))
