from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image

from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.schemas import EvidenceFactSheet, ForbiddenClaims
from public_agent.sop.skill_engine import (
    CompiledSkill,
    ProgressiveSkillRouter,
    SkillPolicyGuard,
    SkillRegistry,
    ToolPolicy,
    ToolPolicyViolation,
    compose_skills,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def test_compose_skills_least_privilege_and_compliance_union() -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")
    beauty = reg.get("kr-coupang-beauty")
    promo = reg.get("kr-promo-campaign-poster")
    lookbook = reg.get("kr-minimal-editorial-lookbook")

    bundle = compose_skills(beauty, [promo, lookbook])

    # 1. Active skill ordering & names
    assert bundle.active_skill_names == [
        "kr-coupang-beauty",
        "kr-promo-campaign-poster",
        "kr-minimal-editorial-lookbook",
    ]
    # 2. Permissive overlays inherit primary restrict allowlist without escalating privileges
    assert bundle.merged_policy.mode == "restrict"
    assert bundle.merged_policy.allowed_tools == beauty.tool_policy.allowed_tools
    # 3. Compliance blacklists UNION: both MFDS beauty terms AND promo banned terms are active!
    assert "주름 완전 제거" in bundle.merged_banned_ko_terms
    assert "아토피 개선" in bundle.merged_banned_ko_terms
    assert "최저가 보장" in bundle.merged_banned_ko_terms
    assert "역대급 1위" in bundle.merged_banned_ko_terms
    # 4. Composed markdown includes explicit conflict resolution + all 3 skill bodies
    assert "Conflict Resolution" in bundle.composed_markdown
    assert "[PRIMARY SKILL · category]" in bundle.composed_markdown
    assert "[OVERLAY SKILL · campaign]" in bundle.composed_markdown
    assert "[OVERLAY SKILL · style]" in bundle.composed_markdown

    # 5. Restrict + Restrict intersection test: overlay CANNOT add tools, can only narrow them
    strict_overlay = CompiledSkill(
        name="strict-audit-overlay",
        title="Strict Audit",
        description="Restricts toolset to text + read only",
        kind="workflow",
        category_banned_ko_terms=["금지테스트"],
        tool_policy=ToolPolicy(
            allowed_tools=["read_skill_file", "generate_korean_copy", "evil_unescalated_tool"],
            mandatory_prereads={"generate_korean_copy": "references/image/prompt-rewrite.md"},
            enforcement="enforce",
            mode="restrict",
            max_parallel_media=2,
            max_auto_corrections=1,
        ),
        markdown_body="Audit body",
        source_path="/tmp/strict/SKILL.md",
        manifest_hash="abc123",
    )
    strict_bundle = compose_skills(beauty, [strict_overlay])
    assert set(strict_bundle.merged_policy.allowed_tools) == {"read_skill_file", "generate_korean_copy"}
    assert "evil_unescalated_tool" not in strict_bundle.merged_policy.allowed_tools
    assert "generate_image" not in strict_bundle.merged_policy.allowed_tools
    assert strict_bundle.merged_policy.max_parallel_media == 2
    assert strict_bundle.merged_policy.max_auto_corrections == 1
    assert "금지테스트" in strict_bundle.merged_banned_ko_terms

    guard = SkillPolicyGuard(strict_bundle)
    with pytest.raises(ToolPolicyViolation):
        guard.check_tool_call("generate_image")
    with pytest.raises(ToolPolicyViolation):
        guard.check_tool_call("generate_korean_copy")
    guard.record_file_read("references/image/prompt-rewrite.md")
    guard.check_tool_call("generate_korean_copy")


def test_progressive_router_stage1_index_zero_body_and_category_pin() -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")
    captured_messages: List[Dict[str, Any]] = []

    class _SpyRouterClient:
        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            captured_messages.extend(messages)
            # Deliberately try to pick the WRONG primary category & inject a category skill into secondaries!
            return {
                "model": "mock-router",
                "data": {
                    "primary_skill": "kr-coupang-fashion",
                    "secondary_skills": [
                        "kr-coupang-hair-accessories",  # category skill -> MUST be rejected!
                        "kr-promo-campaign-poster",     # campaign overlay -> MUST be kept!
                        "kr-minimal-editorial-lookbook",  # style overlay -> MUST be kept!
                    ],
                    "reasoning": "Promo campaign + Korean minimalist aesthetic requested.",
                    "skipped_skills": [],
                },
                "usage": {},
            }

    router = ProgressiveSkillRouter(reg, _SpyRouterClient())
    beauty_fs = EvidenceFactSheet(
        product_key="coupang:beauty-999",
        platform="coupang",
        product_id="beauty-999",
        title_raw="히알루론산 수분 크림 50ml",
        category_path=["뷰티", "스킨케어", "크림"],
        category_leaf="크림",
        forbidden_claims=ForbiddenClaims(),
    )

    bundle = asyncio.run(
        router.route_and_compose(
            user_prompt="帮我做一套大促促销高转化主图 + 韩系极简杂志感场景图",
            fact_sheet=beauty_fs,
            max_secondary_skills=3,
        )
    )

    # 1. Stage-1 LLM call must NEVER leak full SKILL.md markdown bodies (progressive disclosure!)
    prompt_dump = json.dumps(captured_messages, ensure_ascii=False)
    assert "kr-coupang-beauty" in prompt_dump
    assert "kr-promo-campaign-poster" in prompt_dump
    assert "叠加规则" not in prompt_dump  # body-only content excluded from Stage-1 index!
    assert "单侧柔化晨光" not in prompt_dump
    assert "markdown_body" not in prompt_dump

    # 2. Deterministic primary category pin overrides LLM's wrong primary!
    assert bundle.primary_skill.name == "kr-coupang-beauty"
    # 3. Category skill rejected from secondaries; both valid overlays attached!
    assert [s.name for s in bundle.secondary_skills] == [
        "kr-promo-campaign-poster",
        "kr-minimal-editorial-lookbook",
    ]
    assert "kr-coupang-hair-accessories" in bundle.routing_decision.skipped_skills
    assert "kr-coupang-fashion" in bundle.routing_decision.skipped_skills


def test_progressive_router_graceful_fallback_on_llm_error() -> None:
    reg = SkillRegistry(REPO_ROOT / "skills")

    class _FailingClient:
        async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
            raise RuntimeError("Simulated network failure")

    router = ProgressiveSkillRouter(reg, _FailingClient())
    fs = EvidenceFactSheet(
        product_key="coupang:hair-1",
        platform="coupang",
        product_id="hair-1",
        title_raw="무광 블랙 집게핀",
        category_path=["패션잡화", "헤어액세서리", "집게핀"],
        category_leaf="집게핀",
        forbidden_claims=ForbiddenClaims(),
    )
    bundle = asyncio.run(router.route_and_compose("做主图", fact_sheet=fs))
    assert bundle.primary_skill.name == "kr-coupang-hair-accessories"
    assert bundle.secondary_skills == []


def test_orchestrator_end_to_end_multi_skill_promo_banned_term_enforcement(tmp_path: Path) -> None:
    """End-to-end test proving ProgressiveSkillRouter composes 3 skills in DAGReActOrchestrator
    and enforces an overlay skill's banned term ('최저가 보장') via Critic + Micro-ReAct repair!"""

    class _MultiSkillMockClient:
        def __init__(self) -> None:
            self.copy_calls = 0

        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            joined = json.dumps(messages, ensure_ascii=False)

            if "Progressive-Disclosure Skill Router" in joined:
                return {
                    "model": "mock-router",
                    "data": {
                        "primary_skill": "kr-coupang-hair-accessories",
                        "secondary_skills": [
                            "kr-promo-campaign-poster",
                            "kr-minimal-editorial-lookbook",
                        ],
                        "reasoning": "Hair accessories + promo campaign poster + Korean minimalist lookbook",
                        "skipped_skills": [],
                    },
                    "usage": {},
                }

            if "ExecutionPlan" in joined:
                # Verify composed overlay instructions actually reached DynamicTaskPlanner!
                assert "kr-promo-campaign-poster" in joined
                assert "kr-minimal-editorial-lookbook" in joined
                return {
                    "model": "mock-planner",
                    "data": {
                        "plan_summary": "3-skill composed promo + editorial lookbook DAG",
                        "uses_shared_anchor": True,
                        "tasks": [
                            {
                                "task_id": "curate_ref",
                                "title": "Curate ref",
                                "tool_name": "curate_references",
                                "depends_on": [],
                                "goal": "Lock 4 clips",
                                "params": {},
                            },
                            {
                                "task_id": "copy_fields",
                                "title": "Generate copy",
                                "tool_name": "generate_korean_copy",
                                "depends_on": ["curate_ref"],
                                "goal": "Generate compliant Korean promo copy",
                                "params": {},
                            },
                        ],
                    },
                    "usage": {},
                }

            if "Analyze this Korean e-commerce product photo" in joined:
                return {
                    "model": "mock-vlm",
                    "data": {
                        "item_count": 4,
                        "detected_shapes": ["cloud", "rectangle", "crescent", "ribbon"],
                        "surface_finish": "matte black",
                        "dominant_colors": ["black"],
                        "has_visible_logo": False,
                        "objective_summary": "Four matte black claw clips.",
                        "ref_what": "4 matte black clips",
                        "ref_usage": "Preserve all 4 shapes",
                    },
                    "usage": {},
                }

            if "KoreanAIFieldsOutput" in joined or "ai_selling_points_ko" in joined:
                self.copy_calls += 1
                if self.copy_calls == 1:
                    # Violates OVERLAY skill's banned term '최저가 보장' (NOT in primary hair skill!)
                    return {
                        "model": "mock-llm",
                        "data": {
                            "platform": "coupang",
                            "product_id": "6561756988",
                            "ai_title_ko": "엑스비지 무광 집게핀 4종 세트",
                            "ai_title_zh": "엑스비지 哑光抓夹4件套",
                            "ai_summary_ko": "최저가 보장 혜택으로 만나는 무광 블랙 집게핀 4종이에요.",
                            "ai_selling_points_ko": ["포인트 1", "포인트 2", "포인트 3"],
                            "ai_video_script_15s_ko": {"duration_sec": 15, "aspect": "1:1", "scenes": [], "note": ""},
                            "ai_hero_headline_ko": "무광 블랙 집게핀 4종",
                            "ai_hero_subheadline_ko": "데일리 4가지 디자인",
                            "missing_data_guard_notes_ko": ["누락 정보 제외했어요."],
                        },
                        "usage": {},
                    }
                return {
                    "model": "mock-llm",
                    "data": {
                        "platform": "coupang",
                        "product_id": "6561756988",
                        "ai_title_ko": "엑스비지 무광 집게핀 4종 세트 블랙",
                        "ai_title_zh": "엑스비지 哑光抓夹4件套 黑色",
                        "ai_summary_ko": "차분한 무광 블랙 컬러의 플라스틱 집게핀 4종 구성이에요.",
                        "ai_selling_points_ko": [
                            "무광 블랙 마감으로 단정한 연출을 도와요.",
                            "4가지 쉐입 구성으로 다양하게 활용해요.",
                            "플라스틱 소재의 데일리 헤어핀 세트예요.",
                        ],
                        "ai_video_script_15s_ko": {"duration_sec": 15, "aspect": "1:1", "scenes": [], "note": ""},
                        "ai_hero_headline_ko": "무광 블랙 집게핀 4종",
                        "ai_hero_subheadline_ko": "데일리 4가지 디자인",
                        "missing_data_guard_notes_ko": ["누락 정보 제외했어요."],
                    },
                    "usage": {},
                }

            if "Micro-ReAct Repair Controller" in joined:
                return {
                    "model": "mock-react",
                    "data": {
                        "thought": "Promo overlay banned term caught; refine copy.",
                        "action": "refine_prompt",
                        "refined_params": {},
                        "reason": "Remove '최저가 보장'",
                    },
                    "usage": {},
                }

            return {"model": "mock", "data": {}, "usage": {}}

        async def edit_image(self, prompt: str, reference_image_path: Any, output_path: Any, **kwargs: Any) -> Dict[str, Any]:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (512, 512), color=(248, 244, 236)).save(out)
            return {"model": "mock-img", "output_path": str(out)}

    async def _run() -> Dict[str, Any]:
        store = LongTermMemoryStore(tmp_path / "mem.db")
        await store.init_schema()
        orch = DAGReActOrchestrator(
            client=_MultiSkillMockClient(),  # type: ignore[arg-type]
            skill_registry=SkillRegistry(REPO_ROOT / "skills"),
            memory_store=store,
        )
        return await orch.execute_complex_prompt(
            user_prompt="帮我做大促促销主图文案，韩系极简杂志感风格（不要视频）",
            product_json_path=SAMPLE_JSON,
            main_image_path=SAMPLE_IMG,
            output_dir=tmp_path / "multi_skill_out",
        )

    summary = asyncio.run(_run())
    assert summary["needs_human_review"] is False
    assert summary["skill_used"] == "kr-coupang-hair-accessories"
    assert summary["active_skills"] == [
        "kr-coupang-hair-accessories",
        "kr-promo-campaign-poster",
        "kr-minimal-editorial-lookbook",
    ]
    assert summary["composed_manifest_hash"]
    # Attempt 1 MUST fail because overlay skill's '최저가 보장' was merged into banned_ko_terms!
    assert len(summary["task_verdicts"]["copy_fields"]) == 2
    assert summary["task_verdicts"]["copy_fields"][0]["passed"] is False
    assert any(
        "최저가 보장" in i["message"]
        for i in summary["task_verdicts"]["copy_fields"][0]["issues"]
    )
    assert summary["task_verdicts"]["copy_fields"][1]["passed"] is True

    # Verify trace.json & orchestrator_result.json persisted active_skills & skill_routing
    out_dir = Path(summary["output_dir"])
    res_disk = json.loads((out_dir / "orchestrator_result.json").read_text(encoding="utf-8"))
    assert res_disk["active_skills"] == summary["active_skills"]
    assert res_disk["skill_routing"]["secondary_skills"] == [
        "kr-promo-campaign-poster",
        "kr-minimal-editorial-lookbook",
    ]
    trace_disk = json.loads((out_dir / "trace.json").read_text(encoding="utf-8"))
    macro2 = next(e for e in trace_disk if e["phase"] == "macro_2_skill_memory")
    assert macro2["detail"]["active_skills"] == summary["active_skills"]
