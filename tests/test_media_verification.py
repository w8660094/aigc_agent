import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from public_agent.judge.image_judge import AutoJudgeResult, DeterministicImageChecks, RubricScores
from public_agent.judge.video_judge import VideoAutoJudgeResult
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.sop.skill_engine import SkillRegistry


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "tests/fixtures/coupang_pid_6561756988_product.json"
SOURCE = ROOT / "tests/fixtures/coupang_6561756988_main.jpg"


class OfflineMedia:
    def __init__(self):
        self.registries = []
        self.calls = 0
        self.content = None

    async def generate_image(self, output_path, model, **kwargs):
        self.calls += 1
        if self.content is not None:
            Path(output_path).write_bytes(self.content)
        return {"model": model, "output_path": str(output_path)}

    edit_image = generate_image

    async def generate_video_with_fallback(self, output_path, primary_model, **kwargs):
        return await self.generate_image(output_path, primary_model)


@pytest.fixture
def media(tmp_path):
    client = OfflineMedia()
    orch = DAGReActOrchestrator(
        client=client, skill_registry=SkillRegistry(ROOT / "skills"),
        memory_store=LongTermMemoryStore(tmp_path / "memory.db"),
        tool_registrar=client.registries.append,
    )
    orch.react_decider.decide_repair = AsyncMock(side_effect=AssertionError("Unexpected paid repair"))
    return orch, client


def run_task(orch, tmp_path, tool, params=None, anchor=False, source=True):
    task = PlanTask(task_id="asset", title="Asset", goal="Create asset", tool_name=tool,
                    params=params or {}, is_anchor=anchor)
    return asyncio.run(orch.execute_complex_prompt(
        user_prompt="Create asset", product_json_path=PACK if source else None,
        main_image_path=SOURCE if source else None, output_dir=tmp_path / "run",
        prebuilt_plan=ExecutionPlan(plan_summary="Media verification", tasks=[task]),
        enable_progressive_routing=False,
    ))


@pytest.mark.parametrize("tool, content, anchor", [
    ("generate_image", None, False),
    ("generate_image", b"", True),
    ("generate_image", b"invalid image", True),
    ("generate_video", None, False),
])
def test_unavailable_media_cannot_pass_without_a_verdict(media, tmp_path, tool, content, anchor):
    orch, client = media
    client.content = content
    result = run_task(orch, tmp_path, tool, {"silent": False}, anchor=anchor, source=not anchor)
    assert result["needs_human_review"] is True
    assert result["task_outputs"]["asset"]["qc_passed"] is False
    verdict, = result["task_verdicts"]["asset"]
    assert not verdict["passed"] and verdict["score"] == 0
    assert verdict["issues"][0]["severity"] == "blocker"
    assert client.calls == 1
    orch.react_decider.decide_repair.assert_not_awaited()


def test_anchor_is_judged_against_source_not_itself(media, tmp_path):
    orch, client = media
    client.content = SOURCE.read_bytes()
    orch.auto_judge.evaluate_image = AsyncMock(return_value=AutoJudgeResult(
        archetype="hero", passed=True, score=1.0, deterministic=DeterministicImageChecks(),
        rubric=RubricScores(subject_fidelity=5, archetype_execution=5, layout_and_composition=5,
                            cleanliness_and_zero_contamination=5, commercial_polish=5),
    ))
    run_task(orch, tmp_path, "generate_image", anchor=True)
    args = orch.auto_judge.evaluate_image.await_args.kwargs
    assert Path(args["reference_image_path"]) == SOURCE
    assert Path(args["generated_image_path"]) != SOURCE


def test_video_judge_uses_actual_start_frame_including_image_path_alias(media, tmp_path):
    orch, client = media
    frame = tmp_path / "frame.png"
    Image.new("RGB", (512, 512)).save(frame)
    client.content = b"offline video"
    orch.video_auto_judge.evaluate_video = AsyncMock(return_value=VideoAutoJudgeResult(
        archetype="product_loop", passed=True, score=1.0,
    ))
    result = run_task(orch, tmp_path, "generate_video", {"silent": False, "image_path": str(frame)})
    assert orch.video_auto_judge.evaluate_video.await_args.kwargs["reference_image_path"] == frame
    assert result["cost_summary"]["video_calls"] == 1


def test_video_cost_survives_audio_strip_failure(media, tmp_path, monkeypatch):
    orch, client = media
    client.content = b"offline video"

    def fail_strip(*args):
        raise OSError("audio strip failed")

    monkeypatch.setattr("public_agent.tools.registry.strip_audio_track", fail_strip)
    with pytest.raises(OSError, match="audio strip failed"):
        run_task(orch, tmp_path, "generate_video")
    registry, = client.registries
    assert registry.costs.video_calls == client.calls == 1
    assert registry.costs.total_cost_usd > 0
    assert not any(node.kind == "video" for node in registry.lineage)


def test_lost_video_start_frame_does_not_fall_back_to_unrelated_source(media, tmp_path):
    orch, client = media
    frame = tmp_path / "temporary.png"
    Image.new("RGB", (512, 512)).save(frame)
    client.content = b"offline video"
    generate = client.generate_video_with_fallback

    async def lose_frame(**kwargs):
        result = await generate(**kwargs)
        frame.unlink()
        return result

    client.generate_video_with_fallback = lose_frame
    orch.video_auto_judge.evaluate_video = AsyncMock(side_effect=AssertionError("Wrong reference"))
    result = run_task(orch, tmp_path, "generate_video", {"silent": False, "start_frame_path": str(frame)})
    assert result["needs_human_review"]
    assert result["task_verdicts"]["asset"][0]["issues"][0]["field"] == "start_frame_path"
    assert result["cost_summary"]["video_calls"] == 1


@pytest.mark.parametrize("size, varied, aspect_ratio, issue", [
    ((1, 1), False, "1:1", "CORRUPT_OR_BLANK_IMAGE"),
    ((128, 128), True, "1:1", "CORRUPT_OR_BLANK_IMAGE"),
    ((512, 512), False, "1:1", "LOW_PIXEL_VARIANCE"),
    ((512, 512), True, "2:1", "ASPECT_RATIO_MISMATCH"),
    ((512, 256), True, "2:1", None),
])
def test_sourceless_anchor_must_pass_local_checks(media, tmp_path, size, varied, aspect_ratio, issue):
    orch, client = media
    anchor = Image.new("RGB", size)
    if varied:
        anchor.paste("white", (0, 0, size[0] // 2, size[1]))
    anchor.save(tmp_path / "anchor.png")
    client.content = (tmp_path / "anchor.png").read_bytes()
    orch.auto_judge.evaluate_image = AsyncMock(side_effect=AssertionError("No source for comparison"))
    result = run_task(orch, tmp_path, "generate_image", {"aspect_ratio": aspect_ratio}, anchor=True, source=False)
    verdict, = result["task_verdicts"]["asset"]
    assert result["needs_human_review"] is (issue is not None)
    assert result["task_outputs"]["asset"]["qc_passed"] is (issue is None)
    if issue:
        assert verdict["issues"][0]["code"] == issue
        assert verdict["issues"][0]["severity"] == "blocker"
        assert verdict["score"] == 0
    assert client.calls == 1
    orch.auto_judge.evaluate_image.assert_not_awaited()
    orch.react_decider.decide_repair.assert_not_awaited()
