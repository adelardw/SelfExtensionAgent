"""Vector figures for the manuscript. Requires ReportLab for regeneration."""

import json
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


def flow():
    c = sheet("flow", 112)
    label(c, 0, 100, "GENERATION     /     public feedback only", 10, TEAL, True)
    label(c, 504, 100, "OFFLINE     /     fixed submissions", 10, GOLD, True, "right")
    for x, w, color, heading, lines in [
        (0, 99, BLUE, "Parent", ["Draft one file", "Run preview"]),
        (
            114,
            132,
            GREEN,
            "Controller",
            ["Stop, repair locally", "or schedule workers"],
        ),
        (261, 120, BLUE, "Integration", ["Select and write", "Run project check"]),
        (396, 108, SAND, "Final evaluator", ["Restore project", "Test saved file"]),
    ]:
        box(c, x, 27, w, 62, color)
        label(c, x + 9, 70, heading, 12, INK, True)
        for i, line in enumerate(lines):
            label(c, x + 9, 54 - i * 14, line, 10.5)
        if x:
            c.setStrokeColor(HexColor(MUTED))
            for a, b in [(x - 13, 57), (x - 6, 60), (x - 6, 54)]:
                c.line(a, b, x - 2, 57)
    label(c, 0, 6, "One shared budget for all model calls", 10, MUTED)
    label(c, 504, 6, "No return path to the model", 10, GOLD, True, "right")
    c.save()


def matrix(report):
    c = sheet("matrix", 224)
    blocks = [
        ("SOFTWARE", ["requests", "markupsafe", "idna"]),
        ("PREDICTION", ["digits", "penguins", "mpg"]),
        ("LEAN", ["ancestor", "lineage", "charge"]),
    ]
    label(c, 0, 212, "Strict successes across two attempts per task", 11.5, INK, True)
    for i, arm in enumerate(("solo", "flat", "adaptive", "evolved")):
        x = 183 + 91 * i
        label(
            c, x, 191, arm.capitalize(), 11, TEAL if i == 3 else MUTED, True, "center"
        )
    for b, (name, tasks) in enumerate(blocks):
        for j, t in enumerate(tasks):
            y = 168 - 61 * b - 18 * j
            if j == 0:
                label(c, 0, y + 4, name, 9.5, TEAL, True)
            label(c, 72, y + 4, t, 10.5)
            for i, arm in enumerate(("solo", "flat", "adaptive", "evolved")):
                n = report["by_task"][t][arm]
                x = 183 + 91 * i
                box(c, x - 43, y, 86, 16, ("#F0F3F6", GREEN, TEAL)[n])
                label(
                    c, x, y + 4, str(n), 11, (MUTED, INK, "#FFFFFF")[n], True, "center"
                )
    c.save()


if __name__ == "__main__":
    flow()
    if (ROOT / "results.json").exists():
        matrix(json.loads((ROOT / "results.json").read_bytes())["transfer"]["primary"])
