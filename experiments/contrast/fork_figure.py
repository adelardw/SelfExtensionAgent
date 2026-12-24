"""Generate the transfer forest plot as deterministic, dependency-free LaTeX."""

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {
    "FA": "Adaptive vs owner",
    "CB": "Remove transcript",
    "DC": "Add sibling evidence",
    "ED": "Nesting and parent cards",
    "FE": "Enable local adaptation",
}


def render():
    comparisons = json.loads((HERE.parent / "contrast_fork/report.json").read_bytes())[
        "contrasts"
    ]
    limit = 5 * math.ceil(
        max(abs(x) for v in comparisons.values() for x in v["ci_pp"]) / 5
    )
    limit = max(limit, 10)

    def x(v):
        return 226 + 83 * v / limit

    lines = [
        r"\begingroup\sffamily\footnotesize\setlength{\unitlength}{1pt}",
        r"\begin{picture}(442,145)",
    ]

    def text(a, b, width, label, align="l"):
        lines.append(rf"\put({a:.2f},{b}){{\makebox({width},10)[{align}]{{{label}}}}}")

    text(0, 132, 135, r"\textbf{Study I contrast}")
    text(140, 132, 172, r"\textbf{Strict difference (pp)}", "c")
    text(314, 132, 128, r"\textbf{Mean [95\% interval]}", "r")
    for v in (-limit, -limit / 2, 0, limit / 2, limit):
        pos = x(v)
        color = "muted" if not v else "muted!25"
        text(pos - 16, 0, 32, f"${v:g}$", "c")
        lines.append(
            rf"\put({pos:.2f},13){{\color{{{color}}}\rule{{0.45pt}}{{115pt}}}}"
        )
    for idx, (pair, label) in enumerate(LABELS.items()):
        comp = comparisons[pair]
        low, high = comp["ci_pp"]
        mid = comp["pp"]
        y = 115 - 22 * idx - (6 if idx else 0)
        color = "teal" if idx == 0 else "ink"
        text(0, y - 5, 136, rf"\textbf{{{pair[0]}$-${pair[1]}}}  {label}")
        text(314, y - 5, 128, f"${mid:+.2f}\\ [{low:+.2f},{high:+.2f}]$", "r")
        lines.append(
            rf"\put({x(low):.2f},{y}){{\color{{{color}}}\rule{{{x(high) - x(low):.2f}pt}}{{1pt}}}}"
        )
        for value in (low, high):
            lines.append(
                rf"\put({x(value):.2f},{y - 2}){{\color{{{color}}}\rule{{0.8pt}}{{5pt}}}}"
            )
        lines.append(
            rf"\put({x(mid) - 2.5:.2f},{y - 2}){{\color{{{color}}}\rule{{5pt}}{{5pt}}}}"
        )
    lines.extend([r"\end{picture}", r"\endgroup"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
