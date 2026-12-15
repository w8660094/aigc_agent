import asyncio
from pathlib import Path

import pytest

from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask, ensure_mandatory_prereads_in_plan, topological_layers
from public_agent.sop.skill_engine import SkillPolicyGuard, SkillRegistry, ToolPolicyViolation, compose_skills
from public_agent.sop.spec import TextTaskEvalSpec


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = "references/image/prompt-rewrite.md"
OVERLAY = "references/style.md"


def combined_skill(include_duplicate=False):
    skills = SkillRegistry(ROOT / "skills")
    primary = skills.get("kr-coupang-beauty")
    overlay = skills.get("kr-minimal-editorial-lookbook")
    overlay.tool_policy.mandatory_prereads["generate_image"] = OVERLAY
    overlays = [overlay]
    if include_duplicate:
        overlays.append(skills.get("kr-promo-campaign-poster"))
    return compose_skills(primary, overlays)


@pytest.mark.parametrize("read, missing", [(PRIMARY, OVERLAY), (OVERLAY, PRIMARY)])
def test_every_composed_preread_is_required(read, missing):
    guard = SkillPolicyGuard(combined_skill())
    guard.record_file_read(read)
    with pytest.raises(ToolPolicyViolation, match=missing):
        guard.check_tool_call("generate_image")
    guard.record_file_read(missing)
    guard.check_tool_call("generate_image")


def test_planner_reuses_existing_guide_and_shares_other_guide_across_tasks():
    policy = combined_skill(include_duplicate=True).merged_policy
    assert policy.mandatory_prereads["edit_image"] == PRIMARY
    plan = ExecutionPlan(plan_summary="two images", tasks=[
        PlanTask(task_id="read", title="Read", goal="Read", tool_name="read_skill_file",
                 params={"relative_path": PRIMARY}),
        PlanTask(task_id="a", title="A", goal="A", tool_name="generate_image", depends_on=["read"]),
        PlanTask(task_id="b", title="B", goal="B", tool_name="generate_image"),
    ])
    fixed = ensure_mandatory_prereads_in_plan(plan, policy.mandatory_prereads)
    guides, images = topological_layers(fixed.tasks)
    assert sorted(t.params["relative_path"] for t in guides) == sorted([PRIMARY, OVERLAY])
    for image in images:
        assert sorted(image.depends_on) == sorted(t.task_id for t in guides)
    assert ensure_mandatory_prereads_in_plan(fixed, policy.mandatory_prereads) == fixed
    assert plan.tasks[-1].depends_on == []


def test_missing_required_operator_cannot_be_fixed_by_regenerating(tmp_path):
    class OfflineClient:
        calls = 0

        async def chat_json(self, messages, **kwargs):
            self.calls += 1
            if "Micro-ReAct Repair Controller" in messages[0]["content"]:
                data = {"action": "refine_prompt", "thought": "Retry"}
            else:
                data = {"content": "Offline title"}
            return {"model": "offline", "data": data, "usage": {}}

    client = OfflineClient()
    skills = SkillRegistry(ROOT / "skills")
    skill = skills.get("core-general-visual-design")
    skill.evaluation_policy.text_tasks["title"] = TextTaskEvalSpec(required_operators=["missing_check"])
    orch = DAGReActOrchestrator(client, skills, LongTermMemoryStore(tmp_path / "test.db"))
    plan = ExecutionPlan(plan_summary="title", tasks=[
        PlanTask(task_id="title", title="Title", goal="Title", tool_name="generate_text_artifact",
                 params={"task_type": "title"}),
    ])
    result = asyncio.run(orch.execute_complex_prompt(
        user_prompt="Create title", product_json_path=None, main_image_path=None,
        output_dir=tmp_path / "run", prebuilt_plan=plan, enable_progressive_routing=False,
    ))
    assert result["needs_human_review"] is True
    verdicts = result["task_verdicts"]["title"]
    assert verdicts[0]["issues"][0]["code"] == "MISSING_REQUIRED_JUDGE_OPERATOR"
    assert client.calls == 1
    assert len(verdicts) == 1


@pytest.mark.parametrize("tool", ["generate_image", "generate_video", "generate_korean_copy"])
def test_legacy_runtime_checks_composed_guides_before_model_calls(tmp_path, tool):
    from unittest.mock import AsyncMock
    from public_agent.runtime import DesignAgentRuntime

    skills = SkillRegistry(ROOT / "skills")
    primary = skills.get("kr-coupang-hair-accessories")
    overlay = skills.get("kr-minimal-editorial-lookbook")
    overlay.tool_policy.mandatory_prereads[tool] = "references/missing.md"
    client = AsyncMock()
    client.chat_json.side_effect = AssertionError("Should fail before any generation or image analysis")
    runtime = DesignAgentRuntime(client, skills, LongTermMemoryStore(tmp_path / "memory.db"))
    runtime.skill_router.route_and_compose = AsyncMock(return_value=compose_skills(primary, [overlay]))
    with pytest.raises(FileNotFoundError, match="missing.md"):
        asyncio.run(runtime.run_product_enrichment(
            ROOT / "tests/fixtures/coupang_pid_6561756988_product.json",
            ROOT / "tests/fixtures/coupang_6561756988_main.jpg", tmp_path / "run",
            user_prompt="create", generate_images=tool == "generate_image", generate_video=tool == "generate_video",
        ))
    client.chat_json.assert_not_awaited()


def test_legacy_runtime_reads_each_selected_guide_once(tmp_path):
    from unittest.mock import AsyncMock, Mock
    from public_agent.runtime import DesignAgentRuntime

    skills = SkillRegistry(ROOT / "skills")
    primary = skills.get("kr-coupang-hair-accessories")
    overlay = skills.get("kr-minimal-editorial-lookbook")
    overlay.tool_policy.mandatory_prereads.update(generate_image=OVERLAY, generate_video="video-only.md")
    skills.read_reference_file = Mock(return_value="guide")
    runtime = DesignAgentRuntime(AsyncMock(), skills, LongTermMemoryStore(tmp_path / "memory.db"))
    runtime.skill_router.route_and_compose = AsyncMock(return_value=compose_skills(primary, [overlay]))
    runtime._curate_reference_image = AsyncMock(side_effect=RuntimeError("end of preflight"))
    with pytest.raises(RuntimeError, match="end of preflight"):
        asyncio.run(runtime.run_product_enrichment(
            ROOT / "tests/fixtures/coupang_pid_6561756988_product.json",
            ROOT / "tests/fixtures/coupang_6561756988_main.jpg", tmp_path / "run",
            user_prompt="create", generate_images=True, generate_video=False,
        ))
    assert [call.args[0] for call in skills.read_reference_file.call_args_list] == [PRIMARY, OVERLAY]
