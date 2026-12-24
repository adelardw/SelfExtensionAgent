"""One-way transmission, no recipient access to donor history by default."""

import json
from src.harness.case_witness import select
from src.harness.repair_ledger import measurement
from src.harness.peer_examples import public_line
from experiments.contrast import generate as g
from experiments.contrast_repair.run import examples, verdict

ARMS = ("fresh", "static", "routed", "retain")


def select_lines(passed, lines):
    sample = measurement(verdict(passed, lines))
    if not sample or not sample.failed:
        return None
    chosen = select(sample, [], lines)
    if not chosen:
        return None
    first = next(v for v in lines.values() if public_line(v))
    failed = next(c["example"] for c in chosen if not c["passed"])
    return first, failed


def messages(d, source, pair, arm):
    if arm not in ARMS:
        raise ValueError("arm")
    prompt = g.message(dict(prompt=d["prompt"], entry_point=d["fn"]), 1)
    if arm == "fresh":
        return prompt
    obj = json.loads(prompt[1]["content"])
    obj["required_example"] = pair[0] if arm == "static" else pair[1]
    if arm == "retain":
        obj["rejected_source"] = source
    prompt[1]["content"] = json.dumps(obj)
    return prompt


def assignment(k, d, status, passed, source):
    if status != "checked" or all(passed):
        return None
    witnesses = select_lines(passed, examples(k, d))
    if not witnesses:
        return None
    return {a: messages(d, source, witnesses, a) for a in ARMS}
