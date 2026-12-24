import asyncio
import hashlib

import pytest

from src.coding.task_router import TaskRouter


def roots(base):
    for p in ["a", "b", "a/sub"]:
        (base / p).mkdir()
    return {"main": base / "a", "b": base / "b", "sub": base / "a" / "sub"}


def test_parallel_and_steering(tmp_path):
    projects = roots(tmp_path)
    seen = {}

    async def work(root, text, session, control, resume):
        assert not resume
        seen[text] = control
        await asyncio.sleep(0.03)
        control.drain()
        return {"status": "done", "final_answer": text}

    async def run():
        router = TaskRouter(tmp_path / "store", projects, work, policy="plan", slots=2)
        for k in ("main", "sub", "b"):
            event = {"id": k, "op": "submit", "project": k, "text": k}
            router.event(event)
            assert router.event(event)["status"] == "queued"
        pump = asyncio.create_task(router.drain())
        while len(seen) < 2:
            await asyncio.sleep(0)
        assert set(seen) == {"main", "b"}
        for _ in range(2):
            router.event({"op": "refine", "id": "main", "event": "m2", "text": "more"})
        assert seen["main"].version() == 1 and not seen["b"].version()
        router.event({"op": "pause", "id": "b"})
        await pump
        assert router.event({"op": "status", "id": "b"})["status"] == "paused"
        assert router.event({"op": "result", "id": "sub"})["answer"] == "sub"
        assert seen["main"].history[0]["origin"] == "user"
        router.close()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_recovery(tmp_path):
    projects = roots(tmp_path)
    state = tmp_path / "state"
    seen = []

    async def work(root, text, session, control, resume):
        path = (
            root / ".sea" / "coding" / hashlib.sha256(session.encode()).hexdigest()[:24]
        )
        path.mkdir(parents=True, exist_ok=True)
        control.bind(path / "steering.jsonl", resume=resume)
        (path / "state.json").write_text("{}")
        seen.append((text, resume, control.version()))
        control.drain()
        return {"status": "paused"}

    r = TaskRouter(state, projects, work, policy="plan")
    for event in [
        {"op": "submit", "text": "a", "id": "x", "project": "../b"},
        {"op": "submit", "text": "a", "id": "x", "root": "."},
        {"op": "refine", "id": "x", "event": "1", "text": "a"},
    ]:
        with pytest.raises(ValueError):
            r.event(event)
    r.event({"op": "submit", "text": "a", "id": "x"})
    r.event({"op": "refine", "text": "specifics", "id": "x", "event": "one"})
    asyncio.run(r.drain())
    r.change("x", "running")
    r.close()
    changed = TaskRouter(state, projects, work, policy="auto")
    with pytest.raises(ValueError):
        changed.event({"op": "resume", "id": "x"})
    changed.close()
    r = TaskRouter(state, projects, work, policy="plan")
    asyncio.run(r.drain())
    assert r.job("x")["state"] == "interrupted" and len(seen) == 1
    r.event({"op": "refine", "text": "new", "id": "x", "event": "two"})
    r.event({"op": "resume", "id": "x"})
    asyncio.run(r.drain())
    assert seen == [("a", False, 1), ("a", True, 2)]
    r.close()


def test_reject_in_workspace(tmp_path):
    with pytest.raises(ValueError):
        TaskRouter(tmp_path / "a" / "store", roots(tmp_path), None, policy="plan")
