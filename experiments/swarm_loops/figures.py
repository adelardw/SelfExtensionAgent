"""Vector figures for the manuscript. Requires ReportLab for regeneration."""

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
INK, TEAL, GOLD, MUTED = "#153149", "#006A66", "#99500F", "#475F72"
BLUE, GREEN, SAND = "#EAF0F5", "#DDF2EC", "#FBECD8"


def sheet(name, h):
    c = Canvas(str(ROOT / f"{name}.pdf"), pagesize=(504, h), invariant=1)
    c.setAuthor("")
    c.setTitle(name)
    return c


def label(c, x, y, text, size=10, color=INK, bold=False, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[
        align
    ](x, y, text)


def box(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.roundRect(x, y, w, h, 3, stroke=0, fill=1)


def loop():
    c = sheet("controller", 147)
    for x, name, a, b, color in [
        (0, "01   Draft", "Isolated workers", "Two initial roles", BLUE),
        (130, "02   Store", "Version each body", "Record dependencies", GREEN),
        (260, "03   Observe", "Check local scopes", "Try joint execution", BLUE),
        (390, "04   Return", "Submit only after", "a whole-file pass", GREEN),
    ]:
        box(c, x, 89, 114, 55, color)
        label(c, x + 8, 127, name, 11, INK, True)
        label(c, x + 8, 112, a, 10)
        label(c, x + 8, 99, b, 10)
        if x:
            label(c, x - 13, 113, ">", 14, TEAL, True)
    c.setLineWidth(1.3)
    for x, y, color, txt in (
        (187, 54, TEAL, "VERTICAL    Repair a failed group, then merge"),
        (57, 17, GOLD, "HORIZONTAL    Return to a fresh draft on repeated feedback"),
    ):
        c.setStrokeColor(HexColor(color))
        c.line(317, 89, 317, y)
        c.line(317, y, x, y)
        c.line(x, y, x, 85)
        c.line(x, 85, x - 4, 79)
        c.line(x, 85, x + 4, 79)
        box(c, x + 10, y - 10, 494 - x, 20, "#FFFFFF")
        label(c, x + 14, y - 3, txt, 10.4, color, True)
    c.save()


def versions():
    c = sheet("witness", 129)
    label(c, 0, 116, "FUNCTION", 10, MUTED, True)
    for j, k in enumerate(["Draft 1", "Draft 2", "Draft 3", "Draft 4", "Selected"]):
        label(c, 122 + 83 * j, 116, k, 10, TEAL if j == 4 else MUTED, True, "center")
    for i, (name, workers, pick) in enumerate(
        [("decode", [3, 4], 4), ("touch", [1], 1), ("tally", [2, 4], 4)]
    ):
        y = 85 - 28 * i
        label(c, 1, y + 7, name, 12, INK, True)
        for j in range(1, 5):
            x = 122 + (j - 1) * 83
            ok = j in workers
            box(c, x - 37, y, 74, 22, (SAND if i == 1 else GREEN) if ok else BLUE)
            label(
                c,
                x,
                y + 7,
                "used" if ok else "-",
                10.5,
                (GOLD if i == 1 else TEAL) if ok else MUTED,
                ok,
                "center",
            )
        box(c, 417, y, 74, 22, INK)
        label(c, 454, y + 7, "Draft " + str(pick), 10.5, "#FFFFFF", True, "center")
    label(
        c,
        1,
        6,
        "Used in at least one of the four passing mixtures. All depend on the same state transition.",
        11,
        MUTED,
    )
    c.save()


if __name__ == "__main__":
    loop()
    versions()
