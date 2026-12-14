"""Offline regressions for SKU admission, partial costs and resume checkpoints."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from public_agent.batch_runner import AsyncBatchRunner, BatchSKUItem
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.sop.skill_engine import SkillRegistry


ROOT = Path(__file__).resolve().parents[1]
PRODUCT = ROOT / "tests/fixtures/coupang_pid_6561756988_product.json"
IMAGE = ROOT / "tests/fixtures/coupang_6561756988_main.jpg"


def items(*names):
    return [BatchSKUItem(name, PRODUCT, IMAGE) for name in names]


def test_invalid_paid_plan_trips_budget_before_next_sku(tmp_path: Path):
    class Gateway:
        calls = 0

        async def chat_json(self, **kwargs):
            self.calls += 1
            return {"model": "offline", "usage": {"prompt_tokens": 2000}, "data": {"tasks": []}}

    gateway = Gateway()
    orch = DAGReActOrchestrator(gateway, SkillRegistry(ROOT / "skills"), LongTermMemoryStore(tmp_path / "db"))
    runner = AsyncBatchRunner(orchestrator=orch, output_root=tmp_path, max_concurrency=1, max_budget_usd=0.001)
    result = asyncio.run(runner.run_batch(items("a", "b"), enable_progressive_routing=False))

    assert "ValidationError" in result["records"][0]["error"]
    assert result["records"][0]["cost_usd"] == result["total_cost_usd"] == 0.001
    assert gateway.calls == 1
    assert result["failed"] == result["skipped_budget_cap"] == 1
    assert result["budget_halted"] is True


def test_failed_forced_run_does_not_reuse_old_pass(tmp_path: Path):
    class Memory(LongTermMemoryStore):
        calls = 0

        async def record_episodic_case(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise OSError("late failure after writing result")

    def plan(item):
        return ExecutionPlan(plan_summary="Read", tasks=[
            PlanTask(task_id="read", title="Read", tool_name="read_skill_file", goal="Read guide")
        ])

    memory = Memory(tmp_path / "db")
    orch = DAGReActOrchestrator(object(), SkillRegistry(ROOT / "skills"), memory)
    runner = AsyncBatchRunner(orchestrator=orch, output_root=tmp_path)

    def run(force=False):
        result = asyncio.run(runner.run_batch(
            items("a"), force=force, plan_builder=plan, enable_progressive_routing=False
        ))
        return result["records"][0]

    assert run()["status"] == "passed"
    assert "late failure" in run(force=True)["error"]
    assert run()["status"] == "passed"
    assert run()["status"] == "skipped_passed"
    assert memory.calls == 3


def test_other_engine_checkpoint_and_human_pause_are_not_passes(tmp_path: Path):
    class Paused:
        async def execute_complex_prompt(self, **kwargs):
            return {"status": "awaiting_human", "needs_human_review": False}

    (tmp_path / "a").mkdir()
    (tmp_path / "a/ai_fields.json").write_text(json.dumps({"needs_human_review": False}))
    runner = AsyncBatchRunner(orchestrator=Paused(), output_root=tmp_path)
    result = asyncio.run(runner.run_batch(items("a", "b")))
    assert result["dlq_needs_review"] == 2
    assert result["passed"] == result["skipped_passed"] == 0


def test_admission_includes_cost_already_recorded_by_running_sku(tmp_path: Path):
    class Overlapping:
        async def execute_complex_prompt(self, output_dir, **kwargs):
            amount = 0.075 if output_dir.name == "a" else 0.025
            ledger = kwargs.get("cost_accumulator")
            if ledger is not None:
                ledger.total_cost_usd = amount
            if output_dir.name == "a":
                await asyncio.sleep(0)
            return {"status": "completed", "needs_human_review": False, "cost_summary": {"total_cost_usd": amount}}

    runner = AsyncBatchRunner(orchestrator=Overlapping(), output_root=tmp_path, max_concurrency=2, max_budget_usd=0.1)
    result = asyncio.run(runner.run_batch(items("a", "b", "c")))
    assert [r["status"] for r in result["records"]] == ["passed", "passed", "skipped_budget_cap"]
    assert result["total_cost_usd"] == 0.1


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.5])
def test_invalid_budget_is_rejected(tmp_path: Path, value):
    with pytest.raises(ValueError, match="max_budget_usd"):
        AsyncBatchRunner(orchestrator=object(), output_root=tmp_path, max_budget_usd=value)


def test_duplicate_sku_rejected_before_dispatch(tmp_path: Path):
    class Counting:
        calls = 0

        async def execute_complex_prompt(self, **kwargs):
            self.calls += 1
            return {"status": "completed", "needs_human_review": False}

    counter = Counting()
    runner = AsyncBatchRunner(orchestrator=counter, output_root=tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        asyncio.run(runner.run_batch(items("a", "a")))
    assert counter.calls == 0


def test_legacy_runtime_cannot_silently_ignore_positive_budget(tmp_path: Path):
    with pytest.raises(ValueError, match="orchestrator"):
        AsyncBatchRunner(runtime=object(), output_root=tmp_path, max_budget_usd=1.0)
    zero = AsyncBatchRunner(runtime=object(), output_root=tmp_path, max_budget_usd=0)
    assert asyncio.run(zero.run_batch(items("a")))["skipped_budget_cap"] == 1


def test_parallel_failure_accounts_for_slow_sibling_before_return(tmp_path: Path):
    class Gateway:
        done = False

        async def chat_json(self, **kwargs):
            # The other task fails before this response arrives.
            await asyncio.sleep(0.02)
            self.done = True
            return {"model": "offline", "usage": {"prompt_tokens": 2000}, "data": {"item_count": 1}}

    def plan(item):
        return ExecutionPlan(plan_summary="Parallel work", tasks=[
            PlanTask(task_id="bad", title="Bad", tool_name="missing_tool", goal="Fail"),
            PlanTask(task_id="read", title="Read", tool_name="curate_references", goal="Check image"),
        ])

    gateway = Gateway()
    orch = DAGReActOrchestrator(gateway, SkillRegistry(ROOT / "skills"), LongTermMemoryStore(tmp_path / "db"))
    runner = AsyncBatchRunner(orchestrator=orch, output_root=tmp_path, max_concurrency=1, max_budget_usd=0.001)
    result = asyncio.run(runner.run_batch(items("a", "b"), plan_builder=plan, enable_progressive_routing=False))
    assert gateway.done
    assert result["failed"] == result["skipped_budget_cap"] == 1
    assert result["total_cost_usd"] == 0.001


def test_completed_dlq_can_resume_after_manual_approval(tmp_path: Path):
    class Review:
        async def execute_complex_prompt(self, output_dir, **kwargs):
            result = {"status": "completed", "needs_human_review": True}
            (output_dir / "orchestrator_result.json").write_text(json.dumps(result))
            return result

    runner = AsyncBatchRunner(orchestrator=Review(), output_root=tmp_path)
    first = asyncio.run(runner.run_batch(items("a")))
    assert first["dlq_needs_review"] == 1

    path = tmp_path / "a/orchestrator_result.json"
    payload = json.loads(path.read_text())
    payload.update(needs_human_review=False, human_reviewed=True)
    path.write_text(json.dumps(payload))
    assert asyncio.run(runner.run_batch(items("a")))["skipped_passed"] == 1


@pytest.mark.parametrize("fail", [False, True])
def test_sub_microdollar_costs_survive_sku_settlement(tmp_path, fail):
    class Tiny:
        async def execute_complex_prompt(self, cost_accumulator, **kwargs):
            cost_accumulator.total_cost_usd = 0.0000005
            if fail:
                raise RuntimeError("after usage")
            return {"status": "completed", "needs_human_review": False}

    runner = AsyncBatchRunner(orchestrator=Tiny(), output_root=tmp_path, max_concurrency=1, max_budget_usd=0.000001)
    result = asyncio.run(runner.run_batch(items("a", "b", "c")))
    assert result["skipped_budget_cap"] == 1
    assert result["failed" if fail else "passed"] == 2
    assert result["total_cost_usd"] == 0.000001
    assert [record["cost_usd"] for record in result["records"]] == [0.0000005, 0.0000005, 0]


def test_active_costs_not_rounded_up_before_admission(tmp_path):
    class Tiny:
        async def execute_complex_prompt(self, cost_accumulator, **kwargs):
            cost_accumulator.total_cost_usd = 0.0000006
            await asyncio.sleep(0)
            return {"status": "completed", "needs_human_review": False}

    runner = AsyncBatchRunner(orchestrator=Tiny(), output_root=tmp_path, max_concurrency=2, max_budget_usd=0.000001)
    result = asyncio.run(runner.run_batch(items("a", "b", "c")))
    assert result["passed"] == 2 and result["skipped_budget_cap"] == 1
    assert result["total_cost_usd"] == 0.0000012
