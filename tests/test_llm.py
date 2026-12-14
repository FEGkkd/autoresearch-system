import json

import httpx
import pytest
from sqlalchemy import select

from rae.config import Settings
from rae.db.models import LLMCall
from rae.db.session import session_scope
from rae.llm.client import BudgetExceeded, LLMClient
from rae.llm.providers import LLMUnavailable, OpenAICompatibleProvider
from tests.test_extract import FakeProvider


def test_cache_and_ledger():
    prov = FakeProvider({"ok": True})
    c = LLMClient(provider=prov, budget_usd=10)
    a = c.complete_json("t", "sys", "prompt", {"type": "object"})
    b = c.complete_json("t", "sys", "prompt", {"type": "object"})
    assert a == b == {"ok": True} and prov.n == 1
    with session_scope() as s:
        calls = s.scalars(select(LLMCall)).all()
    assert [x.cached for x in calls] == [False, True]
    assert calls[0].cost_usd == pytest.approx((1000 * 4 + 200 * 20) / 1e6)


def test_budget_guard_blocks_before_spending():
    prov = FakeProvider({"ok": True})
    c = LLMClient(provider=prov, budget_usd=0.0001)
    with pytest.raises(BudgetExceeded):
        c.complete_json("t", "sys", "x" * 10000, {"type": "object"})
    assert prov.n == 0


def test_null_provider():
    c = LLMClient()
    assert not c.enabled
    with pytest.raises(LLMUnavailable):
        c.complete_json("t", "s", "p", {})


def test_openai_compatible_provider_request_shape():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        seen["url"] = str(req.url)
        return httpx.Response(200, json={"model": "llama-test", "choices": [{"message": {"content": "{\"a\": 1}"}}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 2}})

    s = Settings(llm_provider="openai_compatible", llm_base_url="http://local.test/v1", llm_model="llama-test")
    p = OpenAICompatibleProvider(s, transport=httpx.MockTransport(handler))
    r = p.complete_json("sys", "hi", {"type": "object"}, 100)
    assert r.text == '{"a": 1}' and r.input_tokens == 5
    assert seen["url"].endswith("/chat/completions") and seen["body"]["model"] == "llama-test"
