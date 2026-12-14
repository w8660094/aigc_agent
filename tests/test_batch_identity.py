"""No network. The fake engines persist the same approval flags as the real ones."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from aigc_agent.batch_runner import AsyncBatchRunner, BatchSKUItem
from aigc_agent.planner import ExecutionPlan, PlanTask
from aigc_agent.schemas import TypographyMode


class Engine:
    def __init__(self):
        self.calls = 0

    async def execute_complex_prompt(self, output_dir, user_prompt, **kwargs):
        self.calls += 1
        result = {"status": "completed", "needs_human_review": False, "user_prompt": user_prompt}
        (output_dir / "orchestrator_result.json").write_text(json.dumps(result))
        return result

    async def run_product_enrichment(self, output_dir, **kwargs):
        self.calls += 1
        (output_dir / "ai_fields.json").write_text('{"needs_human_review": false}')
        return SimpleNamespace(product_key="test", generated_images=[], generated_videos=[], critic_verdicts=[])


def pack(root):
    path = root / "product.json"
    path.write_text(json.dumps({"title": "a", "images": [{"local_path": "cover.png"}]}))
    (root / "cover.png").write_bytes(b"image-a")
    return BatchSKUItem("sku", path)


def run(runner, item, **kwargs):
    return asyncio.run(runner.run_batch([item], **kwargs))["records"][0]["status"]


@pytest.mark.parametrize("change", ["product", "implicit_image", "explicit_image", "prompt", "context", "segment",
                                    "routing", "plan", "model"])
def test_resume_tracks_effective_inputs(tmp_path, change):
    item = pack(tmp_path)
    engine = Engine()
    engine.text_model = "first"
    runner = AsyncBatchRunner(orchestrator=engine, output_root=tmp_path / "out")
    item.user_prompt = "first"
    item.user_context = {"key": "private-value", "data": 1}
    if change == "explicit_image":
        item.main_image_path = tmp_path / "other.png"
        item.main_image_path.write_bytes(b"image-a")
    goal = "first"

    def plan(_):
        return ExecutionPlan(plan_summary="read", tasks=[
            PlanTask(task_id="read", tool_name="read_skill_file", title="read", goal=goal)
        ])

    options = {"plan_builder": plan}
    assert run(runner, item, **options) == "passed"
    item.user_context = {"data": 1, "key": "private-value"}
    assert run(runner, item, user_prompt="overridden", **options) == "skipped_passed"
    if change == "product":
        item.product_json_path.write_text(item.product_json_path.read_text().replace('"a"', '"b"'))
    elif change == "implicit_image":
        (tmp_path / "cover.png").write_bytes(b"image-b")
    elif change == "explicit_image":
        item.main_image_path.write_bytes(b"image-b")
    elif change == "prompt":
        item.user_prompt = "second"
    elif change == "context":
        item.user_context["data"] = 2
    elif change == "segment":
        item.target_segment_id = "second"
    elif change == "routing":
        options["enable_progressive_routing"] = False
    elif change == "plan":
        goal = "second"
    elif change == "model":
        engine.text_model = "second"
    assert run(runner, item, **options) == "passed"
    assert run(runner, item, **options) == "skipped_passed"
    assert engine.calls == 2
    for path in runner.output_root.rglob("*"):
        if path.is_file():
            assert b"private-value" not in path.read_bytes()


@pytest.mark.parametrize("option", [{"generate_video": True}, {"generate_images": False},
                                    {"typography_mode": TypographyMode.TRACK_B_NATIVE}])
def test_runtime_resume_tracks_generation_options(tmp_path, option):
    item = pack(tmp_path)
    runner = AsyncBatchRunner(runtime=Engine(), output_root=tmp_path / "out")
    assert run(runner, item) == "passed"
    assert run(runner, item, user_prompt="ignored by runtime") == "skipped_passed"
    assert run(runner, item, **option) == "passed"
    assert run(runner, item, **option) == "skipped_passed"


def test_changed_input_respects_budget_and_keeps_previous_checkpoint(tmp_path):
    item = pack(tmp_path)
    engine = Engine()
    runner = AsyncBatchRunner(orchestrator=engine, output_root=tmp_path / "out")
    assert run(runner, item, user_prompt="first") == "passed"
    capped = AsyncBatchRunner(orchestrator=engine, output_root=runner.output_root, max_budget_usd=0)
    assert run(capped, item, user_prompt="new") == "skipped_budget_cap"
    assert run(capped, item, user_prompt="first") == "skipped_passed"
    assert engine.calls == 1


def test_overlapping_batches_cannot_share_pending_marker_or_manifest(tmp_path):
    item = pack(tmp_path)

    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()

        class Slow(Engine):
            async def execute_complex_prompt(self, **kwargs):
                entered.set()
                await release.wait()
                return await super().execute_complex_prompt(**kwargs)

        root = tmp_path / "out"
        first = AsyncBatchRunner(orchestrator=Slow(), output_root=root)
        second = AsyncBatchRunner(orchestrator=Engine(), output_root=root)
        task = asyncio.create_task(first.run_batch([item]))
        await asyncio.wait_for(entered.wait(), 5)
        try:
            with pytest.raises(RuntimeError, match="batch"):
                await second.run_batch([item], force=True)
            assert second.orchestrator.calls == 0
            assert not (root / "batch_manifest.json").exists()
        finally:
            release.set()
            result = await task
        assert result["passed"] == 1
        assert (await second.run_batch([item]))["skipped_passed"] == 1
    asyncio.run(scenario())


def test_manifest_name_cannot_be_used_as_sku(tmp_path):
    item = pack(tmp_path)
    item.sku_id = "batch_manifest.json"
    runner = AsyncBatchRunner(orchestrator=Engine(), output_root=tmp_path / "out")
    with pytest.raises(ValueError, match="sku_id"):
        run(runner, item)
    assert runner.orchestrator.calls == 0


def test_old_checkpoint_for_another_product_does_not_match(tmp_path):
    item = pack(tmp_path)
    item.product_json_path.write_text('{"product_id":"new","item_id":"1"}')
    runner = AsyncBatchRunner(runtime=Engine(), output_root=tmp_path / "out")
    sku = runner.output_root / item.sku_id
    sku.mkdir()
    (sku / "ai_fields.json").write_text('{"product_key":"coupang:old:1","needs_human_review":false}')
    assert run(runner, item) == "passed"


def test_return_without_replacing_old_checkpoint_cannot_relabel_it(tmp_path):
    class NoWrite(Engine):
        async def execute_complex_prompt(self, **kwargs):
            return {"status": "completed", "needs_human_review": False}

    item = pack(tmp_path)
    runner = AsyncBatchRunner(orchestrator=Engine(), output_root=tmp_path / "out")
    assert run(runner, item) == "passed"
    item.user_context = {"new": True}
    other = AsyncBatchRunner(orchestrator=NoWrite(), output_root=runner.output_root)
    assert run(other, item) == "failed"
    assert run(runner, item) == "passed"
    assert run(runner, item) == "skipped_passed"
