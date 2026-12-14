"""Offline metering tests using real chat parsing and a local HTTPX transport."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from public_agent.planner import DynamicTaskPlanner, PlanTask, ReActDecisionAgent
from public_agent.schemas import CriticVerdict
from public_agent.sop.skill_engine import ProgressiveSkillRouter, SkillRegistry
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.tools.model_router import CostAccumulator, ModelCatalogRouter


def gateway(monkeypatch, handler):
    monkeypatch.delenv("CFM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "")
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    return OpenLuxClient(base_url="https://offline.invalid", api_key="offline-test")


def reply(content, usage, tool=False):
    message = {"content": content}
    if tool:
        message = {"tool_calls": [{"function": {"name": "submit_execution_plan", "arguments": content}}]}
    return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})


async def plan(client, costs, tools=False):
    planner = DynamicTaskPlanner(client, llm_model="offline", use_openai_tool_calling=tools)
    return await planner.plan("task", None, "", [], [], {}, cost_accumulator=costs)


@pytest.mark.parametrize("tools", [False, True])
def test_bad_json_keeps_reported_usage(monkeypatch, tools):
    client = gateway(monkeypatch, lambda _: reply("malformed", {"input_tokens": 2000, "output_tokens": 20}, tools))
    costs = CostAccumulator()
    with pytest.raises(json.JSONDecodeError):
        asyncio.run(plan(client, costs, tools))
    assert costs.llm_calls == 1
    assert costs.total_prompt_tokens == 2000 and costs.total_completion_tokens == 20
    assert costs.total_cost_usd == 0.00103
    assert costs.breakdown[0]["phase"] == "dynamic_planner"
    assert "malformed" not in costs.model_dump_json()


def test_repair_failure_accounts_for_fallback_model(monkeypatch):
    calls = []

    def handle(request):
        calls.append(json.loads(request.content)["model"])
        if len(calls) == 1:
            return httpx.Response(503)
        return reply("malformed", {"prompt_tokens": 2000})

    client = gateway(monkeypatch, handle)
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "backup")
    agent = ReActDecisionAgent(client, llm_model="offline")
    costs = CostAccumulator()
    with pytest.raises(json.JSONDecodeError):
        asyncio.run(agent.decide_repair(
            PlanTask(task_id="title", title="title", tool_name="generate_text_artifact", goal="title"),
            CriticVerdict(target="text", passed=False, score=0),
            SimpleNamespace(build_pinned_guard_context=lambda: ""), 1, [], cost_accumulator=costs,
        ))
    assert calls == ["offline", "backup"]
    assert costs.llm_calls == 1 and costs.total_cost_usd == 0.001
    assert costs.breakdown[0]["model"] == "backup"


def test_bad_plan_schema_charged_once(monkeypatch):
    client = gateway(monkeypatch, lambda _: reply('{"tasks":[]}', {"prompt_tokens": 2000}))
    costs = CostAccumulator()
    with pytest.raises(ValueError, match="tasks"):
        asyncio.run(plan(client, costs))
    assert costs.llm_calls == 1 and costs.total_cost_usd == 0.001


def test_timeout_retry_only_counts_received_usage(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("simulation", request=request)
        return reply("malformed", {"prompt_tokens": 2000})

    client = gateway(monkeypatch, handle)
    costs = CostAccumulator()
    with pytest.raises(json.JSONDecodeError):
        asyncio.run(plan(client, costs))
    assert len(calls) == 2
    assert costs.llm_calls == 1 and costs.total_cost_usd == 0.001


@pytest.mark.parametrize("invalid", [-50, "unknown", float("nan"), float("inf"), {}, True])
def test_bad_token_field_cannot_erase_other_counts(invalid):
    costs = CostAccumulator()
    usage = {"prompt_tokens": invalid, "completion_tokens": 100}
    costs.record_llm("test", "offline", usage, ModelCatalogRouter())
    assert costs.total_prompt_tokens == 0
    assert costs.total_completion_tokens == 100
    assert costs.total_cost_usd == 0.00015
    assert costs.breakdown[0]["prompt_tokens"] == 0


def test_tiny_calls_are_summed_before_rounding():
    costs = CostAccumulator()
    router = ModelCatalogRouter()
    for _ in range(20):
        costs.record_llm("test", "offline", {"prompt_tokens": 1}, router)
    assert costs.total_cost_usd == pytest.approx(0.00001)
    assert sum(row["cost_usd"] for row in costs.breakdown) == pytest.approx(0.00001)


def test_routing_fallback_keeps_usage_even_when_error_is_handled(monkeypatch):
    client = gateway(monkeypatch, lambda _: reply("malformed", {"prompt_tokens": 2000}))
    router = ProgressiveSkillRouter(SkillRegistry(Path(__file__).resolve().parents[1] / "skills"), client, "offline")
    costs = CostAccumulator()
    bundle = asyncio.run(router.route_and_compose(
        "task", cost_accumulator=costs, model_router=ModelCatalogRouter()
    ))
    assert bundle.primary_skill
    assert costs.llm_calls == 1 and costs.total_cost_usd == 0.001
    assert costs.breakdown[0]["phase"] == "skill_router"


def test_parallel_requests_do_not_mix_ledgers(monkeypatch):
    async def handle(request):
        model = json.loads(request.content)["model"]
        await asyncio.sleep(0)
        return reply("malformed", {"prompt_tokens": 1000 if model == "first" else 2000})

    client = gateway(monkeypatch, handle)

    async def one(model):
        costs = CostAccumulator()
        with pytest.raises(json.JSONDecodeError):
            await DynamicTaskPlanner(client, llm_model=model).plan("task", None, "", [], [], {}, cost_accumulator=costs)
        return costs.total_prompt_tokens

    async def both():
        return await asyncio.gather(one("first"), one("second"))

    assert asyncio.run(both()) == [1000, 2000]


def test_missing_usage_does_not_invent_cost(monkeypatch):
    client = gateway(monkeypatch, lambda _: reply("malformed", None))
    costs = CostAccumulator()
    with pytest.raises(json.JSONDecodeError):
        asyncio.run(plan(client, costs))
    assert costs.total_cost_usd == 0 and costs.breakdown == []
