"""Generate closed 32-bit adder networks. No model text is executed or compiled."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from .run import digest, save

HERE = Path(__file__).parent
OUT = HERE / "rtl"
DESIGNS = list(
    product(
        (1, 2, 4, 8, 16), ("linear", "dense", "fanout"), ("linear", "balanced"), (0, 1)
    )
)
WIDTH = 32


def circuit(key):
    size, level, reduce, select = key
    if key not in DESIGNS:
        raise ValueError(key)
    lines = ["module top(input [31:0] a,b,output [32:0] y);"]

    def wire(expr):
        label = f"n{len(lines)}"
        lines.append(f"wire {label} = {expr};")
        return label

    def merge(lo, hi):
        g, p = lo
        h, q = hi
        return wire(f"{h} | ({q} & {g})"), wire(f"{p} & {q}")

    def block(items):
        if len(items) == 1:
            return items[0]
        k = len(items) - 1 if reduce == "linear" else len(items) // 2
        return merge(block(items[:k]), block(items[k:]))

    bits = [(wire(f"a[{i}] & b[{i}]"), wire(f"a[{i}] ^ b[{i}]")) for i in range(WIDTH)]
    groups = [block(bits[i : i + size]) for i in range(0, WIDTH, size)]
    if level == "linear":
        for i in range(1, len(groups)):
            groups[i] = merge(groups[i - 1], groups[i])
    else:
        stride = 1
        while stride < len(groups):
            old = groups.copy()
            for i in range(stride, len(groups)):
                if level == "dense" or i & stride:
                    start = (
                        i - stride if level == "dense" else (i // stride) * stride - 1
                    )
                    groups[i] = merge(old[start], old[i])
            stride *= 2
    for i in range(0, WIDTH, size):
        carry = "1'b0" if i == 0 else groups[i // size - 1][0]
        alternatives = ["1'b0", "1'b1"]
        for j in range(i, i + size):
            g, p = bits[j]
            if select and i:
                v = [wire(f"{p} ^ {c}") for c in alternatives]
                lines.append(f"assign y[{j}] = {carry} ? {v[1]} : {v[0]};")
                alternatives = [wire(f"{g} | ({p} & {c})") for c in alternatives]
            else:
                lines.append(f"assign y[{j}] = {p} ^ {carry};")
                carry = wire(f"{g} | ({p} & {carry})")
    lines.extend([f"assign y[32] = {groups[-1][0]};", "endmodule"])
    return "\n".join(lines) + "\n"


def measure(text):
    spec = """module miter(input [31:0] a,b, output bad);
wire [32:0] y;
top dut(a,b,y);
assign bad = (y != ({1'b0,a}+{1'b0,b}));
endmodule
"""
    # Prove equivalence of the mapped implementation, including carry.
    flow = "read_verilog add.v; synth -flatten -top top -noabc; abc -g simple; clean; write_json cells.json; read_verilog miter.v; prep -top miter -flatten; sat -verify -prove bad 0 -set-def-inputs"
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "add.v").write_text(text)
        (path / "miter.v").write_text(spec)
        p = subprocess.run(
            [shutil.which("yosys"), "-Q", "-p", flow],
            cwd=path,
            capture_output=True,
            timeout=35,
            check=False,
        )
        if (
            p.returncode
            or b"SAT proof finished - no model found: SUCCESS!" not in p.stdout
        ):
            raise ValueError(p.stderr[-200:] or p.stdout[-180:])
        net = json.loads((path / "cells.json").read_text())["modules"]["top"]
    cells = net["cells"]
    depths = {x: 0 for port in ("a", "b") for x in net["ports"][port]["bits"]} | {
        "0": 0,
        "1": 0,
    }
    left = list(cells.values())
    while left:
        tail = []
        for c in left:
            ins = [
                x
                for k, xs in c["connections"].items()
                if c["port_directions"][k] == "input"
                for x in xs
            ]
            if any(x not in depths for x in ins):
                tail.append(c)
                continue
            depths[c["connections"]["Y"][0]] = 1 + max(depths[x] for x in ins)
        if len(tail) == len(left):
            raise ValueError("unresolved net")
        left = tail
    depth = max(depths[b] for b in net["ports"]["y"]["bits"])
    return {
        "gates": len(cells),
        "depth": depth,
        "kinds": dict(Counter(c["type"] for c in cells.values())),
        "sat": True,
    }


def prepare():
    OUT.mkdir(exist_ok=True)
    file = OUT / "networks.json"
    if file.exists():
        raise FileExistsError(file)
    bad = circuit(DESIGNS[0]).replace("assign y[0] = ", "assign y[0] = ~")
    # Invert one output after mapping a simple base design.
    try:
        measure(bad)
    except ValueError as exc:
        if "proof did fail" not in str(exc):
            raise
    else:
        raise ValueError("negative control passed")
    results = {}
    for i, key in enumerate(DESIGNS):
        row = measure(circuit(key))
        results[str(i)] = {"key": key, **row}
        print(i, key, row["gates"], row["depth"], flush=True)
    save(
        file,
        {
            "version": subprocess.check_output(
                [shutil.which("yosys"), "-V"], text=True
            ).strip(),
            "script": digest(Path(__file__)),
            "negative_rejected": True,
            "results": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", action="store_true")
    if p.parse_args().prepare:
        prepare()
