"""Vector figure for the manuscript. Reads only the two replay tables."""

import json
from itertools import pairwise
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
BLUE = "#155478"
RED = "#AF421C"
INK = "#143047"
GRAY = "#425968"
FAINT = "#D6E2E7"


def figure():
    c = Canvas(str(HERE / "audit-curve.pdf"), pagesize=(492, 196), invariant=True)
    c.setTitle("Expected false deliveries by number of labels")
    c.setAuthor("")
    audit = json.loads((HERE / "audit.json").read_text())
    lazy = json.loads((HERE / "lazy.json").read_text())

    def text(x, y, msg, color=INK, size=9, bold=False, align="left"):
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.setFillColor(HexColor(color))
        {
            "left": c.drawString,
            "center": c.drawCentredString,
            "right": c.drawRightString,
        }[align](x, y, msg)

    def line(x, y, u, v, color=FAINT, w=0.6):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(w)
        c.line(x, y, u, v)

    def mark(x, y, color):
        c.setFillColor(HexColor(color))
        if color == RED:
            c.rect(x - 2.4, y - 2.4, 4.8, 4.8, fill=1, stroke=0)
        else:
            c.circle(x, y, 2.6, fill=1, stroke=0)

    text(0, 184, "False deliveries per 100 gradable banks", size=10, bold=True)
    for x, name, color in [
        (291, "Pool, split, audit", BLUE),
        (400, "Lazy, uniform", RED),
    ]:
        line(x, 187, x + 16, 187, color, 1.5)
        mark(x + 8, 187, color)
        text(x + 20, 184, name, color)
    for col, key in enumerate(("initial", "replication")):
        x0 = col * 250 + 21
        n = audit[key]["summary"]["banks"]
        text(
            x0,
            161,
            ("A    Initial" if not col else "B    Follow-up") + f"    /    {n} banks",
            size=10,
            bold=True,
        )
        for y in range(0, 26, 5):
            v = 33 + 4.6 * y
            line(x0, v, x0 + 212, v)
            text(x0 - 5, v - 3, str(y), GRAY, 8, align="right")
        for x in range(0, 17, 4):
            text(x0 + 13.25 * x, 20, str(x), GRAY, 8, align="center")
        for table, color, keys in [
            (lazy[key], RED, ["1", "2", "4", "8", "all"]),
            (audit[key]["audit"], BLUE, ["0", "1", "2", "4", "8", "all"]),
        ]:
            points = [
                (x0 + 13.25 * table[k]["labels"] / n, 33 + 460 * table[k]["false"] / n)
                for k in keys
            ]
            for a, b in pairwise(points):
                line(*a, *b, color, 1.4)
            for x, y in points:
                mark(x, y, color)
    text(246, 2, "Mean reference labels per bank", align="center")
    c.save()


if __name__ == "__main__":
    figure()
