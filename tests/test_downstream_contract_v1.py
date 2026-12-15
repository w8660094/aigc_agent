"""Portable v1 consumer checks. Run this same file against each proposed core.

All inputs, state and outputs live under pytest's temporary directory. No model,
checkout-relative content, credentials or application services are required.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from public_agent.batch_runner import AsyncBatchRunner, BatchSKUItem
from public_agent.kb import KnowledgeBaseRegistry
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.schemas import ToolExecutorType
from public_agent.sop.skill_engine import SkillRegistry


@pytest.fixture
def consumer(tmp_path: Path):
    """Model a separate application's entry point without editing the core."""
    product = tmp_path / "product.json"
    product.write_text(json.dumps({
        "platform": "coupang", "product_id": "demo", "item_id": "blue",
        "category_path": ["home"], "title": "Test bowl",
    }), encoding="utf-8")
    image = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), "blue").save(image)
    sku = BatchSKUItem(sku_id="sample", product_json_path=product, main_image_path=image)
    skills = tmp_path / "skills"
    skill = skills / "example" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    outputs = tmp_path / "runs"
    calls = []

    async def lookup(params):
        calls.append(params["sku"])
        return {"label": "local-" + params["sku"]}

    def register(tools):
        tools.register_openai_tool(
            {"name": "lookup_demo", "description": "Look up a synthetic item locally",
             "parameters": {"type": "object", "properties": {"sku": {"type": "string"}}}},
            handler=lookup, executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
        )

    def plan(item):
        return ExecutionPlan(plan_summary="Local lookup", tasks=[
            PlanTask(task_id="label", title="Label", goal="Read the label",
                     tool_name="lookup_demo", params={"sku": item.sku_id}),
        ])

    def title_plan(item):
        return ExecutionPlan(plan_summary="Generate title", tasks=[
            PlanTask(task_id="title", title="Title", goal="Create title",
                     tool_name="generate_text_artifact", params={"task_type": "title"}),
        ])

    def run(*, allowed=True, budget=None, text_client=None):
        meta = {
            "name": "example", "category_match": ["home"],
            "extended": {"tool_policy": {"mode": "restrict", "enforcement": "enforce",
                                         "allowed_tools": ["lookup_demo"] if allowed else []}},
        }
        if text_client is not None:
            meta["extended"]["tool_policy"].update(allowed_tools=["generate_text_artifact"], max_auto_corrections=0)
            meta["extended"]["evaluation_policy"] = {"text_tasks": {"title": {"banned_terms": ["DEMO_ONLY"]}}}
        skill.write_text("---\n" + yaml.safe_dump(meta) + "---\nSynthetic SOP.\n", encoding="utf-8")
        engine = DAGReActOrchestrator(
            client=text_client if text_client is not None else object(),
            skill_registry=SkillRegistry(skills),
            memory_store=LongTermMemoryStore(tmp_path / "memory.db"),
            kb_registry=KnowledgeBaseRegistry(tmp_path / "kb"),
            tool_registrar=register,
        )
        runner = AsyncBatchRunner(orchestrator=engine, output_root=outputs, max_budget_usd=budget)
        return asyncio.run(runner.run_batch(
            [sku], user_prompt="Prepare the item label", enable_progressive_routing=False,
            plan_builder=title_plan if text_client is not None else plan,
        ))

    return run, outputs, calls


def test_local_skill_and_tool_produce_a_resumable_result(consumer):
    run, outputs, calls = consumer
    summary = run()
    assert summary["passed"] == 1 and summary["total_cost_usd"] == 0
    assert summary["records"][0]["status"] == "passed"
    assert json.loads((outputs / "batch_manifest.json").read_bytes()) == summary
    result = json.loads((outputs / "sample" / "orchestrator_result.json").read_bytes())
    assert result["status"] == "completed" and not result["blocked_tasks"]
    assert result["needs_human_review"] is False
    assert result["product_key"] == "coupang:demo:blue"
    assert "example" in result["active_skills"]
    assert result["task_outputs"]["label"]["label"] == "local-sample"
    assert run()["skipped_passed"] == 1
    assert calls == ["sample"]


def test_revoked_tool_permission_invalidates_previous_success(consumer):
    run, _, calls = consumer
    assert run()["passed"] == 1
    denied = run(allowed=False)
    assert denied["failed"] == 1 and denied["skipped_passed"] == 0
    assert "ToolPolicyViolation" in denied["records"][0]["error"]
    assert calls == ["sample"]


def test_zero_budget_never_dispatches_a_new_item(consumer):
    run, _, calls = consumer
    summary = run(budget=0.0)
    assert summary["budget_halted"] and summary["skipped_budget_cap"] == 1
    assert summary["records"][0]["status"] == "skipped_budget_cap"
    assert summary["total_cost_usd"] == 0 and not calls


def test_consumer_sop_can_reject_generated_copy_before_semantic_judging(consumer):
    class StubClient:
        calls = 0

        async def chat_json(self, **kwargs):
            self.calls += 1
            return {"model": "offline", "usage": {}, "data": {"content": "DEMO_ONLY bowl"}}

    run, outputs, _ = consumer
    client = StubClient()
    summary = run(text_client=client)
    assert client.calls == 1  # Only generation. No model judge or automatic repair.
    assert summary["dlq_needs_review"] == 1 and summary["passed"] == 0
    result = json.loads((outputs / "sample" / "orchestrator_result.json").read_bytes())
    assert result["needs_human_review"] is True
    verdict = result["task_verdicts"]["title"][-1]
    assert not verdict["passed"]
    assert "SOP_BANNED_TERM" in {i["code"] for i in verdict["issues"]}
