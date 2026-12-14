from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from public_agent.agents import (
    CandidateAudienceSegment,
    ItemUnderstandingAgent,
    ItemUnderstandingResult,
    PersonalizationBrief,
    UserBehaviorContext,
    UserProfileAgent,
    UserProfileResult,
)
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.schemas import EvidenceFactSheet, ForbiddenClaims
from public_agent.sop.skill_engine import SkillRegistry


def _make_sample_image(path: Path) -> Path:
    img = Image.new("RGB", (512, 512), color=(238, 232, 224))
    for x in range(100, 380):
        for y in range(100, 380):
            img.putpixel((x, y), (40 + (x % 45), 40 + (y % 45), 50))
    img.save(path)
    return path


def _make_coupang_pack(dir_path: Path) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    _make_sample_image(dir_path / "main.jpg")
    payload = {
        "platform": "coupang",
        "product_id": "pid_pers_001",
        "item_id": "9001",
        "title": "매트 블랙 헤어집게핀 6종 세트",
        "category_path": ["뷰티", "헤어액세서리", "집게핀"],
        "attributes": {"소재": "플라스틱", "색상": "매트 블랙", "구성": "6개입"},
        "selected_options": {"색상": "매트 블랙"},
        "coverage": {"status": "partial", "detail_images_found": False, "missing_fields": ["brand"]},
        "images": [{"local_path": "main.jpg"}],
        "reviews": [
            {"rating": 5, "content": "출근할 때 무광 블랙 컬러라 단정하고 깔끔해서 자주 써요."},
            {"rating": 5, "content": "6종 세트라 대학생 자취방에서 매일 돌려 쓰기 좋아요."},
            {"rating": 3, "content": "디자인은 예쁜데 배송이 이틀 늦었어요."},
        ],
    }
    pj = dir_path / "product.json"
    pj.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return pj


class _FakePersonalizationGateway:
    def __init__(self, chat_responses: List[Dict[str, Any]], sample_out_img: Path | None = None) -> None:
        self._chat = list(chat_responses)
        self.chat_calls: List[Dict[str, Any]] = []
        self.image_prompts: List[str] = []
        self.sample_out_img = sample_out_img

    async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
        self.chat_calls.append(kwargs)
        data = self._chat.pop(0) if self._chat else {}
        return {"data": data, "model": "fake-llm", "usage": {"prompt_tokens": 500, "completion_tokens": 200}}

    async def edit_image(self, **kwargs: Any) -> Dict[str, Any]:
        self.image_prompts.append(str(kwargs.get("prompt") or ""))
        out_path = Path(kwargs["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _make_sample_image(out_path)
        return {"model": "gpt-image-2.5-sunburst", "output_path": str(out_path)}


def _sample_item_understanding_dict() -> Dict[str, Any]:
    return {
        "product_key": "coupang:pid_pers_001:9001",
        "core_positioning": "매트 블랙 컬러의 6종 플라스틱 헤어집게핀 데일리 세트",
        "verified_selling_angles": ["매트 블랙 무광 마감", "6종 다형태 세트 구성", "플라스틱 소재"],
        "usage_scenarios": ["출근 오피스 룩", "캠퍼스 데일리 스타일링"],
        "visual_style_dna": ["매트 블랙", "미니멀 무광", "6개 세트"],
        "review_insights_positive": ["단정하고 깔끔한 무광 블랙", "6종 활용도 높음"],
        "review_insights_negative": ["일부 배송 지연"],
        "risk_and_compliance_gaps": ["brand 미기재", "상세 사이즈/무게 미기재"],
        "candidate_audiences": [
            {
                "segment_id": "office_minimalist_women",
                "label": "25-34세 출근 미니멀 직장인 여성",
                "demographics_hint": "단정한 오피스 룩과 무채색 미니멀 소품을 선호하는 직장인",
                "core_scenarios": ["출근길 빠른 업스타일", "오피스 데일리 연출"],
                "key_decision_drivers": ["빛 반사 적은 매트 블랙 무광 마감", "정장·셔츠에 어울리는 단정한 쉐입"],
                "preferred_copy_tone": "차분하고 세련된 톤, 과장 없이 단정함과 활용성 강조",
                "preferred_visual_style": "웜 아이보리 대리석 화장대, 부드러운 아침 자연광, 미니멀 여백",
                "pain_points_to_address": ["번들거리는 싸구려 광택 기피"],
                "priority_rank": 1,
                "grounding_evidence": ["색상=매트 블랙", "리뷰: 출근할 때 단정하고 깔끔함"],
            },
            {
                "segment_id": "campus_value_students",
                "label": "대학생·자취생 실속 데일리층",
                "demographics_hint": "합리적 다구성 세트로 매일 다양하게 연출하려는 20대 초반",
                "core_scenarios": ["캠퍼스 등교", "집·독서실 데일리 묶음"],
                "key_decision_drivers": ["6종 다양한 쉐입 세트 구성", "매일 바꿔 쓰기 좋은 실용성"],
                "preferred_copy_tone": "친근하고 실용적인 톤, 6종 구성의 다용도 강조",
                "preferred_visual_style": "밝고 깔끔한 우드 데스크 플랫레이, 6종 전체 구성 한눈에 전시",
                "pain_points_to_address": ["단품 분실 걱정"],
                "priority_rank": 2,
                "grounding_evidence": ["구성=6개입", "리뷰: 6종 세트라 매일 돌려 쓰기 좋음"],
            },
        ],
    }


def _sample_user_profile_dict() -> Dict[str, Any]:
    return {
        "user_id": "u_minji_01",
        "profile_summary": "미니멀 무채색 오피스 패션과 차분한 웜톤 인테리어를 선호하는 30대 초반 직장인",
        "life_stage_and_persona": "30대 초반 미니멀 오피스 워킹우먼",
        "interest_tags": ["미니멀 패션", "오피스 룩", "무채색 소품", "헤어 스타일링"],
        "style_preferences": ["차분한 매트 질감", "과장 없는 담백한 카피", "웜 아이보리 자연광 스튜디오"],
        "price_sensitivity": "quality_first",
        "decision_triggers": ["단정한 마감", "오피스 코디 매칭", "솔직한 리뷰 요약"],
        "taboo_angles": ["과장된 초특가 문구", "화려한 네온 컬러"],
        "confidence": 0.88,
    }


def test_item_understanding_and_user_profile_cold_start_and_cohort_alignment(tmp_path: Path) -> None:
    async def _run() -> None:
        fs = EvidenceFactSheet(
            product_key="coupang:pid_pers_001:9001",
            platform="coupang",
            product_id="pid_pers_001",
            title_raw="매트 블랙 헤어집게핀 6종 세트",
            category_path=["뷰티", "헤어액세서리", "집게핀"],
            category_leaf="집게핀",
            attributes={"소재": "플라스틱", "색상": "매트 블랙", "구성": "6개입"},
            forbidden_claims=ForbiddenClaims(),
        )
        gw = _FakePersonalizationGateway([_sample_item_understanding_dict()])
        item_agent = ItemUnderstandingAgent(client=gw)  # type: ignore[arg-type]
        profile_agent = UserProfileAgent(client=gw)  # type: ignore[arg-type]

        item_res = await item_agent.analyze(fs)
        assert len(item_res.candidate_audiences) == 2
        assert item_res.candidate_audiences[0].segment_id == "office_minimalist_women"
        assert item_res.get_segment("campus_value_students") is not None

        # Cold-start empty user context -> ZERO LLM calls!
        calls_before = len(gw.chat_calls)
        cold_profile = await profile_agent.build_profile(UserBehaviorContext(user_id="cold_u1"))
        assert cold_profile.confidence <= 0.2
        assert len(gw.chat_calls) == calls_before

        # Cohort-only alignment (no user profile, targeting cohort #2 directly -> ZERO LLM calls!)
        cohort_brief = await profile_agent.align_profile_with_item(
            item_understanding=item_res,
            user_profile=None,
            target_segment_id="campus_value_students",
        )
        assert cohort_brief.mode == "cohort_targeted"
        assert cohort_brief.matched_segment_id == "campus_value_students"
        assert "6종" in cohort_brief.copy_conditioning
        assert len(gw.chat_calls) == calls_before

    asyncio.run(_run())


def test_orchestrator_end_to_end_user_personalized_text_and_image_linkage(tmp_path: Path) -> None:
    async def _run() -> None:
        pj = _make_coupang_pack(tmp_path / "pack")
        skills_dir = tmp_path / "skills"
        sdir = skills_dir / "sop-pers-test"
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text(
            """---
name: sop-pers-test
title: Personalized Coupang SOP
description: Coupang personalized copy & hero visual SOP
version: "1.0.0"
kind: category
category_match: ["집게핀"]
extended:
  tool_policy:
    allowed_tools: ["generate_text_artifact", "generate_image"]
    mode: restrict
    enforcement: enforce
  evaluation_policy:
    text_tasks:
      usp:
        min_items: 3
        max_items: 4
        required_language: ko
        max_item_overlap_ratio: 0.45
---
# Personalized SOP
Follow verified Coupang facts while tailoring tone and visual framing to matched audience.
""",
            encoding="utf-8",
        )

        aligned_brief_dict = {
            "mode": "user_personalized",
            "user_id": "u_minji_01",
            "matched_segment_id": "office_minimalist_women",
            "matched_segment_label": "25-34세 출근 미니멀 직장인 여성",
            "match_score": 0.94,
            "match_reasoning": "User prefers minimalist office fashion & matte neutral tones, matching segment #1.",
            "highlighted_angles": ["빛 반사 적은 매트 블랙 무광 마감", "단정한 오피스 데일리 연출"],
            "copy_conditioning": "차분하고 담백한 톤으로 출근 오피스 룩에 어울리는 매트 블랙 무광 마감과 6종 활용성을 강조하세요.",
            "visual_conditioning": "Warm ivory minimalist marble vanity with soft morning window light and calm editorial negative space.",
            "avoid_angles": ["과장된 초특가 문구"],
        }

        gw = _FakePersonalizationGateway(
            [
                # 1. ItemUnderstandingAgent.analyze (runs in Macro Gate 2.5)
                _sample_item_understanding_dict(),
                # 2. UserProfileAgent.build_profile (runs in parallel in Macro Gate 2.5)
                _sample_user_profile_dict(),
                # 3. UserProfileAgent.align_profile_with_item
                aligned_brief_dict,
                # 4. generate_text_artifact (USP)
                {
                    "content": [
                        "오피스 룩에 단정하게 어우러지는 매트 블랙 무광 마감",
                        "출근 스타일에 맞춰 골라 쓰는 6종 다형태 세트 구성",
                        "부담 없이 매일 활용하기 좋은 실용적인 플라스틱 소재",
                    ]
                },
                # 5. TextAutoJudgeEngine L2 rubric
                {
                    "rubric": {
                        "fact_grounding": 5,
                        "sop_adherence": 5,
                        "distinctiveness_and_info_density": 5,
                        "tone_and_fluency": 5,
                        "conciseness_and_clarity": 5,
                    },
                    "issues": [],
                    "suggested_fix": "",
                },
                # 6. AutoJudgeEngine (Image) L2 rubric
                {
                    "rubric": {
                        "subject_fidelity": 5,
                        "archetype_execution": 5,
                        "layout_and_composition": 5,
                        "cleanliness_and_zero_contamination": 5,
                        "commercial_polish": 5,
                    },
                    "visual_passed": True,
                    "issues": [],
                    "suggested_fix": "",
                },
            ]
        )

        mem = LongTermMemoryStore(tmp_path / "mem.db")
        await mem.init_schema()
        orch = DAGReActOrchestrator(client=gw, skill_registry=SkillRegistry(skills_dir), memory_store=mem)  # type: ignore[arg-type]

        plan = ExecutionPlan(
            plan_summary="Generate personalized USP & hero image",
            tasks=[
                PlanTask(
                    task_id="usp_pers",
                    title="Personalized USP",
                    tool_name="generate_text_artifact",
                    goal="Generate 3 personalized Korean USPs",
                    params={"task_type": "usp", "output_format": "list"},
                ),
                PlanTask(
                    task_id="hero_pers",
                    title="Personalized Hero",
                    tool_name="generate_image",
                    depends_on=["usp_pers"],
                    goal="Generate personalized minimalist office hero image",
                    params={"prompt": "Studio hero shot of 6 matte black hair clips."},
                ),
            ],
        )

        out_dir = tmp_path / "out_pers"
        res = await orch.execute_complex_prompt(
            user_prompt="이 사용자 취향에 맞춘 USP와 메인 이미지를 생성해줘",
            product_json_path=pj,
            main_image_path=None,
            output_dir=out_dir,
            prebuilt_plan=plan,
            enable_progressive_routing=False,
            user_context={
                "user_id": "u_minji_01",
                "recent_clicks": ["미니멀 블랙 토트백", "오피스 린넨 자켓"],
                "search_queries": ["무광 헤어집게핀 출근"],
                "explicit_preferences": ["차분한 무채색", "과장 없는 설명"],
            },
        )

        assert res["status"] == "completed"
        assert res["needs_human_review"] is False
        assert res["item_understanding"]["product_key"] == "coupang:pid_pers_001:9001"
        assert len(res["item_understanding"]["candidate_audiences"]) == 2
        assert res["user_profile"]["user_id"] == "u_minji_01"
        assert res["personalization_brief"]["matched_segment_id"] == "office_minimalist_women"
        assert (out_dir / "item_understanding.json").exists()
        assert (out_dir / "user_profile.json").exists()
        assert (out_dir / "personalization_brief.json").exists()

        # Verify downstream TEXT prompt received AUDIENCE & PERSONALIZATION CONDITIONING!
        usp_prompt_msg = gw.chat_calls[3]["messages"][1]["content"]
        assert "AUDIENCE & PERSONALIZATION CONDITIONING" in usp_prompt_msg
        assert "office_minimalist_women" in usp_prompt_msg

        # Verify downstream IMAGE prompt received AUDIENCE & STYLE CONDITIONING!
        assert len(gw.image_prompts) == 1
        assert "AUDIENCE & STYLE CONDITIONING" in gw.image_prompts[0]
        assert "Warm ivory minimalist marble vanity" in gw.image_prompts[0]

    asyncio.run(_run())


def test_explicit_dag_tools_understand_item_and_cohort_brief_linkage(tmp_path: Path) -> None:
    async def _run() -> None:
        pj = _make_coupang_pack(tmp_path / "pack_dag")
        skills_dir = tmp_path / "skills"
        sdir = skills_dir / "sop-cohort-dag"
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text(
            """---
name: sop-cohort-dag
title: Cohort DAG SOP
description: Explicit DAG tools for review prep, item understanding, cohort brief & copy
version: "1.0.0"
kind: category
category_match: ["집게핀"]
extended:
  tool_policy:
    allowed_tools: ["preprocess_reviews", "understand_item", "align_personalization_brief", "generate_text_artifact"]
    mode: restrict
    enforcement: enforce
  evaluation_policy:
    text_tasks:
      title:
        min_chars: 10
        max_chars: 45
        required_language: ko
---
# Cohort SOP
Generate accurate Korean titles tailored to the matched cohort.
""",
            encoding="utf-8",
        )

        gw = _FakePersonalizationGateway(
            [
                # 1. understand_item tool
                _sample_item_understanding_dict(),
                # 2. generate_text_artifact (cohort-conditioned title)
                {"content": "매일 바꿔 쓰는 매트 블랙 헤어집게핀 6종 세트"},
                # 3. TextAutoJudgeEngine L2 rubric
                {
                    "rubric": {
                        "fact_grounding": 5,
                        "sop_adherence": 5,
                        "distinctiveness_and_info_density": 5,
                        "tone_and_fluency": 5,
                        "conciseness_and_clarity": 5,
                    },
                    "issues": [],
                    "suggested_fix": "",
                },
            ]
        )
        mem = LongTermMemoryStore(tmp_path / "mem2.db")
        await mem.init_schema()
        orch = DAGReActOrchestrator(client=gw, skill_registry=SkillRegistry(skills_dir), memory_store=mem)  # type: ignore[arg-type]

        plan = ExecutionPlan(
            plan_summary="Preprocess reviews -> understand item -> align campus cohort -> generate title",
            tasks=[
                PlanTask(task_id="prep", title="Prep Reviews", tool_name="preprocess_reviews", goal="Clean reviews"),
                PlanTask(
                    task_id="item_u",
                    title="Item Understanding",
                    tool_name="understand_item",
                    depends_on=["prep"],
                    goal="Extract candidate audiences",
                    params={"use_reference_image": False},
                ),
                PlanTask(
                    task_id="brief",
                    title="Align Cohort Brief",
                    tool_name="align_personalization_brief",
                    depends_on=["item_u"],
                    goal="Target campus student cohort",
                    params={"target_segment_id": "campus_value_students"},
                ),
                PlanTask(
                    task_id="title_cohort",
                    title="Cohort Title",
                    tool_name="generate_text_artifact",
                    depends_on=["brief"],
                    goal="Generate cohort-tailored title",
                    params={"task_type": "title"},
                ),
            ],
        )

        res = await orch.execute_complex_prompt(
            user_prompt="대학생 타깃 타이틀 생성",
            product_json_path=pj,
            main_image_path=None,
            output_dir=tmp_path / "out_dag",
            prebuilt_plan=plan,
            enable_progressive_routing=False,
        )
        assert res["status"] == "completed"
        assert res["needs_human_review"] is False
        assert res["personalization_brief"]["mode"] == "cohort_targeted"
        assert res["personalization_brief"]["matched_segment_id"] == "campus_value_students"
        assert res["task_outputs"]["title_cohort"]["qc_passed"] is True
        # Verify cohort conditioning reached the title generation prompt!
        title_prompt = gw.chat_calls[1]["messages"][1]["content"]
        assert "campus_value_students" in title_prompt

    asyncio.run(_run())
