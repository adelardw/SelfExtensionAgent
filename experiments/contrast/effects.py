"""Vector plot of planned contrasts, generated from the offline repair reports."""

import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent


def estimates():
    for name, pairs in [
        (
            "repair",
            [
                ("open-single", "D    Open vs Single"),
                ("open-masked", "D    Open vs Masked"),
            ],
        ),
        (
            "peer",
            [
                ("static", "E    Routed vs Static"),
                ("fresh", "E    Routed vs Fresh"),
                ("retain", "E    Routed vs Retain"),
            ],
        ),
        (
            "admission",
            [
                ("masked-single", "F    Masked vs Single"),
                ("deferred-masked", "F    Deferred vs Masked"),
                ("relay-deferred", "F    Relay vs Deferred"),
            ],
        ),
    ]:
        report = json.loads(
            (HERE.parent / ("contrast_" + name) / "report.json").read_bytes()
        )
        for k, title in pairs:
            s = report["comparisons"][k]
            yield title, s["diff"], s["ci"], s["n"]


def draw():
    points = list(estimates())
    c = Canvas(str(HERE / "effects.pdf"), pagesize=(490, 192), invariant=True)
    c.setAuthor("")
    c.setTitle("Planned assignment-level differences in strict delivery")
    blue = "#154A72"
    green = "#006A66"
    ink = "#153149"
    light = "#D7E3EB"

    def label(x, y, msg, color=ink, bold=False, right=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", 9)
        (c.drawRightString if right else c.drawString)(x, y, msg)

    def line(x, y, r, z, color, width):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x, y, r, z)

    bound = max(
        15, 5 * int((max(abs(v) for _, _, ci, _ in points for v in ci) + 4.9999) // 5)
    )

    def pos(t):
        return 277 + 112 * t / bound

    label(1, 180, "Policy contrast", bold=True)
    label(148, 180, "N", bold=True, right=True)
    label(166, 180, "Difference in strict success (percentage points)", bold=True)
    label(488, 180, "95% range", bold=True, right=True)
    for k in range(-bound, bound + 1, 5):
        x = pos(k)
        label(x - 7, 4, str(k))
        line(x, 17, x, 170, light if k else "#66869B", 0.55 if k else 1)
    for i, (name, delta, (lo, hi), n) in enumerate(points):
        y = 161 - i * 17 - (i >= 2) * 6 - (i >= 5) * 6
        color = green if name[0] == "F" else blue
        if i in (2, 5):
            line(1, y + 11, 489, y + 11, light, 0.6)
        label(1, y - 3, name, color, True)
        label(148, y - 3, str(n), right=True)
        line(pos(lo), y, pos(hi), y, color, 1.3)
        for t in (lo, hi):
            line(pos(t), y - 3, pos(t), y + 3, color, 0.9)
        c.setFillColor(HexColor(color))
        c.circle(pos(delta), y, 2.7, fill=1, stroke=0)
        label(488, y - 3, f"{delta:+.1f}  [{lo:.1f}, {hi:.1f}]", color, right=True)
    c.showPage()
    c.save()


if __name__ == "__main__":
    draw()
