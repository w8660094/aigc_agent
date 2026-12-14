"""No network. The fake engines persist the same approval flags as the real ones."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from public_agent.batch_runner import AsyncBatchRunner, BatchSKUItem
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.schemas import TypographyMode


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


@pytest.mark.parametrize("change", ["text_l1", "image_l1", "tier", "harness", "skills"])
def test_resume_invalidates_changed_policy(tmp_path, change):
    from public_agent.harness.genome import HarnessGenome
    from public_agent.judge.image_judge import AutoJudgeEngine
    from public_agent.judge.l1_operators import register_default_l1_text_operators, register_default_l1_visual_operators
    from public_agent.judge.text_judge import TextAutoJudgeEngine
    from public_agent.sop.skill_engine import SkillRegistry

    item = pack(tmp_path)
    engine = Engine()
    engine.quality_tier = "fast"
    engine.auto_judge = AutoJudgeEngine(client=None)
    engine.text_auto_judge = TextAutoJudgeEngine(client=None)
    engine.skills = SkillRegistry(tmp_path / "skills")
    active = HarnessGenome()
    engine.harness_archive = SimpleNamespace(get_active_genome=lambda key: active)
    runner = AsyncBatchRunner(orchestrator=engine, output_root=tmp_path / "out")
    assert run(runner, item) == "passed"
    assert run(runner, item) == "skipped_passed"
    if change == "text_l1":
        register_default_l1_text_operators(engine.text_auto_judge)
    elif change == "image_l1":
        register_default_l1_visual_operators(engine.auto_judge)
    elif change == "tier":
        engine.quality_tier = "quality"
    elif change == "harness":
        active.control_knobs.max_auto_corrections = 0
    else:
        skill = tmp_path / "skills" / "example"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: example\n---\nExample")
        engine.skills.reload()
    assert run(runner, item) == "passed"
    assert run(runner, item) == "skipped_passed"


@pytest.mark.parametrize("change", ["product", "run", "approval", "blocked", "copy_conflict", "missing_copy"])
def test_resume_binds_result_but_allows_human_copy_edit(tmp_path, change):
    item = pack(tmp_path)
    item.product_json_path.write_text('{"product_id":"A","item_id":"1"}')

    class Copy(Engine):
        async def execute_complex_prompt(self, output_dir, user_prompt, **kwargs):
            artifact = output_dir / "copy_fields.json"
            artifact.write_text(json.dumps({"ai_title_ko": "original"}))
            output = {"ai_title_ko": "original", "artifact_path": str(artifact)}
            result = dict(status="completed", needs_human_review=False, product_key="coupang:A:1",
                          user_prompt=user_prompt, completed_at="first", task_outputs={"copy_fields": output})
            (output_dir / "orchestrator_result.json").write_text(json.dumps(result))
            return result

    runner = AsyncBatchRunner(orchestrator=Copy(), output_root=tmp_path / "out")
    assert run(runner, item) == "passed"
    checkpoint = runner.output_root / "sku/orchestrator_result.json"
    data = json.loads(checkpoint.read_text())
    artifact = checkpoint.with_name("copy_fields.json")
    if change == "product":
        data["product_key"] = "coupang:B:1"
    elif change == "run":
        data["completed_at"] = "second"
    elif change == "blocked":
        data["blocked_tasks"] = ["missing"]
    elif change == "copy_conflict":
        artifact.write_text(json.dumps({"ai_title_ko": "other"}))
    elif change == "missing_copy":
        artifact.unlink()
    else:
        artifact.write_text(json.dumps({"ai_title_ko": "reviewed"}))
        data.update(human_reviewed=True, review_note="edited")
        data["task_outputs"]["copy_fields"]["ai_title_ko"] = "reviewed"
    checkpoint.write_text(json.dumps(data))
    if change == "copy_conflict":
        assert run(runner, item) == "failed"
        assert json.loads(artifact.read_text())["ai_title_ko"] == "other"
        assert not (checkpoint.parent / runner._pending_name).exists()
        return
    assert run(runner, item) == ("skipped_passed" if change == "approval" else "passed")


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_blocked_result_not_passed_even_if_approved(tmp_path, status):
    class Blocked(Engine):
        async def execute_complex_prompt(self, output_dir, **kwargs):
            result = dict(status=status, blocked_tasks={"missing": ["upstream"]}, needs_human_review=False)
            (output_dir / "orchestrator_result.json").write_text(json.dumps(result))
            return result

    runner = AsyncBatchRunner(orchestrator=Blocked(), output_root=tmp_path / "out")
    item = pack(tmp_path)
    assert run(runner, item) == "dlq_needs_review"
    sku = runner.output_root / item.sku_id
    assert not (sku / runner._pending_name).exists()
    assert not runner._is_already_passed(sku)
    assert run(runner, item) == "dlq_needs_review"


@pytest.mark.parametrize("alias", ["abc", "cafe\u0301"])
def test_output_aliases_rejected_before_execution_on_insensitive_volumes(tmp_path, alias):
    original = "ABC" if alias == "abc" else "café"
    (tmp_path / original).mkdir()
    if not (tmp_path / alias).exists():
        pytest.skip("Volume treats these names as distinct")
    runner = AsyncBatchRunner(orchestrator=Engine(), output_root=tmp_path / "out")
    items = [BatchSKUItem(name, tmp_path / "product.json") for name in (original, alias)]
    with pytest.raises(ValueError, match="Duplicate"):
        asyncio.run(runner.run_batch(items))
    assert runner.orchestrator.calls == 0


def test_individual_cancellation_does_not_release_batch_lease_early(tmp_path):
    async def scenario():
        entered, cleaning, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Cancels(Engine):
            async def execute_complex_prompt(self, output_dir, **kwargs):
                if output_dir.name == "a":
                    await entered.wait()
                    raise asyncio.CancelledError
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleaning.set()
                    await asyncio.sleep(0)
                    done.set()

        items = [BatchSKUItem(name, tmp_path / "product.json") for name in ("a", "b")]
        runner = AsyncBatchRunner(orchestrator=Cancels(), output_root=tmp_path / "out")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(runner.run_batch(items), timeout=2)
        assert cleaning.is_set() and done.is_set()
        assert (await runner.run_batch([]))["total"] == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("tool,field", [
    ("generate_image", "path"),
    ("generate_video", "path"),
    ("generate_text_artifact", "artifact_path"),
])
@pytest.mark.parametrize("damage", ["delete", "truncate"])
def test_resume_requires_nonempty_final_files(tmp_path, tool, field, damage):
    class Generates(Engine):
        async def execute_complex_prompt(self, output_dir, **kwargs):
            self.calls += 1
            target = output_dir / "deliverable"
            target.write_bytes(b"offline")
            result = {
                "status": "completed", "needs_human_review": False,
                "plan": {"tasks": [{"task_id": "out", "tool_name": tool},
                                   {"task_id": "ref", "tool_name": "curate_references"}]},
                "task_outputs": {"out": {field: str(target), "raw_path": "optional"},
                                 "ref": {"path": "", "curated_count": 0}},
            }
            (output_dir / "orchestrator_result.json").write_text(json.dumps(result))
            return result

    item = pack(tmp_path)
    runner = AsyncBatchRunner(orchestrator=Generates(), output_root=tmp_path / "out")
    assert run(runner, item) == "passed"
    assert run(runner, item) == "skipped_passed"
    target = runner.output_root / item.sku_id / "deliverable"
    if damage == "delete":
        target.unlink()
    else:
        target.write_bytes(b"")
    assert run(runner, item) == "passed"
    assert runner.orchestrator.calls == 2
    assert run(runner, item) == "skipped_passed"


def test_declared_image_task_requires_output_entry(tmp_path):
    checkpoint = tmp_path / "orchestrator_result.json"
    checkpoint.write_text(json.dumps({
        "status": "completed", "needs_human_review": False,
        "plan": {"tasks": [{"task_id": "hero", "tool_name": "generate_image"}]},
        "task_outputs": {},
    }))
    runner = AsyncBatchRunner(orchestrator=Engine(), output_root=tmp_path)
    assert not runner._is_already_passed(tmp_path)
