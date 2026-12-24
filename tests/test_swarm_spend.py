import asyncio
import json

import httpx
import pytest
from test_shared_token_budget import MESSAGES, Answer, cloud, transport

from experiments.architecture_review.audit import Planner
from src.coding.budget import (
    BudgetExceeded,
    TokenBudget,
    integration_scope,
    token_scope,
)
from src.coding.budget_store import bind
from src.coding.control import SessionControl
from src.coding.harness import CodingHarness
from src.coding.model import ProviderUnavailable, SourcePatch
from src.runtime import hitl


def test_project_pending_and_reconciliation(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    control = SessionControl()
    control.set_deadline(600)
    budget = TokenBudget(2000)
    bind(budget, one, "project", control, resume=False, usd_limit=0.01)
    budget.protect(None, calls=5, main=2, tokens=0, usd=0)
    with integration_scope(), budget.reserve(300, usd=0.002) as settled:
        settled.sent = True
        settled.usage({"prompt_tokens": 70, "completion_tokens": 30, "cost": 0.001})
    pending = budget.reserve(500, usd=0.003)
    pending.sent = True
    restarted = TokenBudget(2000)
    later = SessionControl()
    bind(restarted, two, "project", later, resume=False, usd_limit=0.01)
    assert later.deadline_at == control.deadline_at
    assert (
        restarted.spent,
        restarted.estimated,
        restarted.main_calls,
        restarted.aux_calls,
    ) == (600, 500, 1, 1)
    assert restarted.usd == pytest.approx(0.004)
    with pytest.raises(BudgetExceeded, match="spend"):
        restarted.reserve(100, usd=0.007)
    with pytest.raises(BudgetExceeded, match="token"):
        restarted.reserve(1401)
    after = TokenBudget(2000)
    bind(after, two, "project", later, resume=True, previous="project")
    assert after.spent == 600 and after.usd == restarted.usd


@pytest.mark.parametrize("scope", ["session", "project", "run"])
def test_resume_and_new_session(tmp_path, monkeypatch, scope):
    monkeypatch.setattr(hitl, "_work_mode", {"": "auto"})

    async def turn(name, resume=False):
        h = CodingHarness(
            tmp_path,
            model=Planner(),
            config={
                "max_turns": 1,
                "max_total_tokens": 2000,
                "model": "fixture",
                "budget_scope": scope,
                "orchestration": {"enabled": True},
            },
        )
        return (await h.run("Fix x.py", resume=resume, session_id=name))[
            "token_budget"
        ]["remaining"]

    assert asyncio.run(turn("one")) == 1900
    assert asyncio.run(turn("one", True)) == (1900 if scope == "run" else 1800)
    assert asyncio.run(turn("two")) == (1700 if scope == "project" else 1900)


def test_invalid_ledger_cannot_reset_on_resume(tmp_path):
    def resume(scope="session"):
        bind(
            TokenBudget(90),
            tmp_path,
            scope,
            SessionControl(),
            resume=True,
            previous="session",
        )

    with pytest.raises(ValueError, match="Missing"):
        resume()
    path = tmp_path / "spend.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="ledger"):
        resume()
    with pytest.raises(ValueError, match="change"):
        resume("run")
    path.unlink()
    path.symlink_to(tmp_path / "other.json")
    with pytest.raises(ValueError, match="Unsafe"):
        resume()


def test_timeout_not_replayed(tmp_path, monkeypatch):
    async def handler(request):
        raise httpx.ReadTimeout("secret", request=request)

    transport(monkeypatch, handler)
    m = cloud()
    with token_scope(2000) as budget:
        bind(budget, tmp_path, "session", SessionControl(), resume=False)
        with pytest.raises(ProviderUnavailable) as caught:
            asyncio.run(m(MESSAGES, Answer, "low"))
        assert "secret" not in str(caught.value)
        assert m.failed_requests == 1 and budget.spent == budget.estimated > 0
        assert budget.usd == m.cost > 0
        assert json.loads((tmp_path / "spend.json").read_text())["pending"] == 0


def test_cloud_source_transport_is_data_only(monkeypatch):
    async def handler(request):
        body = json.loads(request.content)
        assert "tools" not in body and "response_format" not in body
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "x = 1"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4, "cost": 0.00001},
            },
        )

    transport(monkeypatch, handler)
    assert asyncio.run(cloud()(MESSAGES, SourcePatch, "low")).text == "x = 1"


def test_budget_or_provider_does_not_poison_format_history(tmp_path):
    from test_continual_profile import controller

    c = controller(tmp_path)

    async def unavailable():
        raise ProviderUnavailable("unavailable")

    with pytest.raises(ProviderUnavailable):
        asyncio.run(c.observe(unavailable, "module-py", "body"))
    assert not c.profile.rows


def test_resume_cannot_buy_extra_calls(tmp_path):
    control = SessionControl()
    for i in range(3):
        budget = TokenBudget(1000)
        bind(
            budget,
            tmp_path,
            "session",
            control,
            resume=i > 0,
            previous="session" if i else None,
        )
        budget.protect(None, calls=2, main=1, tokens=0, usd=0)
        with integration_scope():
            if i == 2:
                with pytest.raises(BudgetExceeded, match="call limit"):
                    budget.reserve(30)
            else:
                with budget.reserve(30) as r:
                    r.sent = True
