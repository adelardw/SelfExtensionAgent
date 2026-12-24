"""Diagnostic replay only. The proposals must match the two logged file digests."""

import asyncio
import hashlib
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from src.harness.body_edit import region
from src.harness.failure_feedback import reversions
from src.harness.swarm_evidence import focus_body

from . import run as t


def drafts(broken):
    first = broken[: broken.rindex("    return")] + (
        "    return 2.0 * (tp * tn - fp * fn) / ((tp + fp) * (tp + fn) + (tn + fp) * (tn + fn))"
    )
    second = first.replace(
        "tn, fp, fn, tp = tn, fp, fn, tp",
        "tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)",
    )
    return first, second


async def replay():
    receipt = Path(__file__).parent / "diagnostics/adjusted-0-recursive.json"
    previews = [
        e for e in json.loads(receipt.read_text())["events"] if e["kind"] == "preview"
    ]
    results = []
    with t.study(), TemporaryDirectory() as d:
        root = Path(d).resolve()
        t.repair.copy_deps(root)
        c = t.KNOWN["adjusted"]
        left, _, broken, right = c.parts()
        file = left + broken + right
        chunk = region(
            c.target, focus_body(f"FILE {c.target} (EOF)\n{file}", c.goal(), c.target)
        )
        for raw, draft in zip(previews[:2], drafts(broken), strict=True):

            def render(body):
                chunk.validate({"path": c.target, "old": chunk.old, "new": body})
                return file.replace(chunk.old, body, 1)

            digest = hashlib.sha256(render(draft).encode()).hexdigest()
            if digest != raw["digest"] or raw["ok"]:
                raise ValueError("unmatched diagnostic proposal")
            checks = []
            for v in (draft, *islice(reversions(chunk.old, draft), 3)):
                piece = t.repair.piece(c, render(v))
                ok = (await t.grade(c, piece, root, False))["ok"]
                checks.append(ok)
                if ok:
                    break
            # Only evaluate the initial and selected edits on the full suite afterwards.
            before = (await t.grade(c, t.repair.piece(c, render(draft)), root, True))[
                "ok"
            ]
            after = (await t.grade(c, piece, root, True))["ok"] if ok else None
            results.append(
                {
                    "actor": raw["actor"],
                    "digest": digest,
                    "public": checks,
                    "full_before": before,
                    "full_selected": after,
                }
            )
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2))
