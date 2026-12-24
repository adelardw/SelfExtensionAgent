import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from src.coding.model import OutputBudgetExceeded
from src.coding.swarm_search import Draft
from src.harness.body_edit import Region, propose
from src.harness.continual import Controller, Profile
from src.security.sensitive import SecurityViolation


def controller(root, model="a", mode="project"):
    host = NS(
        config={"swarm_continual": mode},
        model=NS(name=model),
        swarm_graph=NS(path=root / "swarm-graph.json", mode="project", damaged=False),
    )
    return Controller(NS(o=NS(harness=host), record=lambda *a, **k: None))


def test_profile_scope_merge_and_decay(tmp_path):
    a = controller(tmp_path)
    b = controller(tmp_path)
    for c in (a, b):
        c.note("py", "body", "schema")
        c.commit()
    c = controller(tmp_path)
    assert len(c.profile.rows) == 2
    assert c.profile.choose("py") == "lines"
    assert c.profile.choose("worker-py") == "body"
    assert not controller(tmp_path, "b").profile.rows
    assert not controller(tmp_path, mode="session").profile.rows
    for _ in range(150):
        c.note("py", "body", "valid")
    c.commit()
    assert len(controller(tmp_path).profile.rows) == 128
    with pytest.raises(ValueError):
        Profile("b", "stream", c.profile.rows)


def test_corrupt_store_and_symlink(tmp_path):
    c = controller(tmp_path)
    p = c.path
    p.write_text("[{}]")
    assert controller(tmp_path).path is None
    c.note("py", "body", "invalid")
    c.commit()
    assert p.read_text() == "[{}]"
    other = tmp_path / "other"
    p.rename(other)
    p.symlink_to(other)
    assert controller(tmp_path).path is None


def test_rejection_hint_no_raw_error(tmp_path):
    c = controller(tmp_path)
    chunk = Region("x.py", "def f():\n", "    return 0", "    ")

    async def invalid():
        raise OutputBudgetExceeded({}, "private")

    with pytest.raises(OutputBudgetExceeded):
        asyncio.run(c.observe(invalid, "py", "body", chunk))
    choice, reason = c.select(chunk, "body", 0)
    assert (choice, reason) == ("lines", "truncated")

    async def model(messages, schema, effort):
        assert "exceeded the output limit" in messages[0]["content"]
        assert "private" not in json.dumps(messages)
        return schema(lines=["return 1"])

    result = asyncio.run(
        propose(
            model,
            chunk,
            "fix",
            {"recent": [{"error": "private"}]},
            NS(model_validate=lambda obj: obj),
            "low",
            "",
            representation=choice,
            adapter=c,
            rejection=reason,
        )
    )
    assert result["args"]["new"] == "    return 1"
    assert c.profile.rows[-1]["status"] == "valid"
    assert c.last is None

    async def blocked():
        raise SecurityViolation("blocked")

    with pytest.raises(SecurityViolation):
        asyncio.run(c.observe(blocked, "py", "body", chunk))
    assert len(c.profile.rows) == 2


def test_noop_does_not_count_as_format_success(tmp_path):
    c = controller(tmp_path)
    chunk = Region("x.py", "def f():\n", "    return 0", "    ")

    async def model(*args):
        return Draft(content="return 0")

    with pytest.raises(ValueError, match="Unchanged"):
        asyncio.run(
            propose(
                model,
                chunk,
                "fix",
                {},
                None,
                "low",
                "",
                representation="body",
                adapter=c,
            )
        )
    assert c.last[2] == "invalid"


def test_transport_gated_by_receiver_and_evidence():
    p = Profile("demo", "stream")
    for result in ("truncated", "invalid"):
        p.observe("py", "default-api", result)
    assert not p.prefer_text("py")
    p.observe("py", "default-api", "schema")
    assert p.prefer_text("py")
    assert not p.prefer_text("worker-py")
    for _ in range(32):
        p.observe("py", "text-api", "valid")
    assert not p.prefer_text("py")
    assert p.choose("py") == "body"


def test_transport_scoped_and_enforced(monkeypatch, tmp_path):
    from test_openrouter_coding_model import completion_transport

    from src.coding.model import OpenRouterModel, draft_text_transport

    requests = completion_transport(
        monkeypatch,
        {"message": {"content": '{"content":"xyz"}'}},
        {"prompt_tokens": 25, "completion_tokens": 10, "cost": 0.00001},
    )
    model = OpenRouterModel({"model": "cheap", "action_protocol": "tools"})
    model.ready = True
    model.supported_parameters = ["structured_outputs", "tools"]
    c = controller(tmp_path)
    c.search.o.harness.model = model
    c = Controller(c.search)
    for _ in range(2):
        c.note("py", "default-api", "invalid")

    async def work():
        await asyncio.sleep(0)
        return await model(
            [
                {"role": "system", "content": "JSON"},
                {"role": "user", "content": "example"},
            ],
            Draft,
            "low",
        )

    async def run():
        await asyncio.gather(c.observe(work, "py", "body"), work())
        assert not draft_text_transport.get()
        assert len(requests) == 2
        assert sum("response_format" in x for x in requests) == 1
        assert all("tools" not in x for x in requests)
        model.config["structured_output"] = "json_schema"
        await c.observe(work, "py", "body")
        assert requests[-1]["response_format"]["type"] == "json_schema"

        async def fail():
            raise SecurityViolation("blocked")

        with pytest.raises(SecurityViolation):
            await c.observe(fail, "py", "body")
        assert not draft_text_transport.get()

    asyncio.run(run())


def test_preserve_working_format_and_respect_patch_setting(tmp_path):
    c = controller(tmp_path)
    for _ in range(10):
        c.note("py", "body", "valid")
    chunk = Region("x.py", "def f():\n", "    pass\n" * 11, "    ")
    assert c.select(chunk, "body", 0) == ("body", None)
    c.commit()
    assert controller(tmp_path).select(chunk, "body", 0) == ("body", None)
    c.last = (chunk, "body", "invalid")
    for _ in range(8):
        c.note("py", "lines", "invalid")
    assert c.select(chunk, "body", 1) == ("lines", "invalid")
    assert c.profile.choose("worker-py") == "body"
    for _ in range(10):
        c.note("worker-py", "body", "invalid")
    assert c.profile.choose("worker-py") == "lines"
