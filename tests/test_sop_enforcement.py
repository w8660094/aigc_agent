import asyncio
from pathlib import Path

import pytest

from aigc_agent.memory.store import LongTermMemoryStore
from aigc_agent.orchestrator import DAGReActOrchestrator
from aigc_agent.planner import ExecutionPlan, PlanTask, ensure_mandatory_prereads_in_plan, topological_layers
from aigc_agent.sop.skill_engine import SkillPolicyGuard, SkillRegistry, ToolPolicyViolation, compose_skills
from aigc_agent.sop.spec import TextTaskEvalSpec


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
