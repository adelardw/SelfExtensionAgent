"""Resume only outstanding frozen jobs after an abstention crashed evaluation."""

import json
from concurrent.futures import ProcessPoolExecutor

from .caller import study as s


def main():
    s.require_integrity()
    new = s.manifest()
    delta = s.read(s.ROOT.parents[1] / "abstain" / "versions.json")
    old = s.read(s.ROOT / "manifest.json")
    assert old["files"] == delta["before"] and new["files"] == delta["after"]
    assert json.loads(json.dumps(new)) == dict(old, files=new["files"])
    todo = s.ROOT.parent / "resume.json"
    if not todo.exists():
        s.tr.save(
            todo,
            {
                "runtime": new["files"],
                "completed": {
                    p.name: s.tr.run.fingerprint(p.read_text())
                    for p in s.ROOT.glob("*.json")
                },
            },
        )
    for name, digest in s.read(todo)["completed"].items():
        assert s.tr.run.fingerprint((s.ROOT / name).read_text()) == digest
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(s.worker, new["jobs"]))


if __name__ == "__main__":
    main()
