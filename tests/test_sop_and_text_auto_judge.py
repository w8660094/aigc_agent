from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from public_agent.judge.image_judge import AutoJudgeEngine
from public_agent.judge.operators import JudgeOperatorOutput
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.schemas import CriticIssue, EvidenceFactSheet, ForbiddenClaims
from public_agent.sop.skill_engine import SkillRegistry, compose_skills
from public_agent.sop.compiler import CompiledSOPDraft, SOPCompiler
from public_agent.sop.spec import SOPEvaluationPolicy, TextTaskEvalSpec, VisualEvalSpec
from public_agent.judge.text_judge import TextAutoJudgeEngine, TextJudgeContext


def _make_fact_sheet() -> EvidenceFactSheet:
    return EvidenceFactSheet(
        product_key="coupang:sop_test_001",
        platform="coupang",
        product_id="sop_test_001",
        title_raw="매트 블랙 헤어집게핀 6종 세트",
        category_path=["뷰티", "헤어액세서리", "집게핀"],
        category_leaf="집게핀",
        attributes_verified={"material": "플라스틱", "color": "매트 블랙", "count": "6개입"},
        detail_images_found=False,
        forbidden_claims=ForbiddenClaims(banned_ko_terms=["최고", "1위"]),
    )


def _make_dummy_image(path: Path, size: tuple[int, int] = (512, 512)) -> Path:
    img = Image.new("RGB", size, color=(230, 225, 220))
    for x in range(100, min(size[0] - 50, 350)):
        for y in range(100, min(size[1] - 50, 350)):
            img.putpixel((x, y), (40 + (x % 50), 40 + (y % 50), 50))
    img.save(path)
    return path


class _CountingFakeLLM:
    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        data = self._responses.pop(0) if self._responses else {}
        return {"data": data, "model": "fake-llm", "usage": {"prompt_tokens": 10, "completion_tokens": 10}}


def test_sop_skill_yaml_parsing_and_multi_skill_strictest_merge(tmp_path: Path) -> None:
    cat_dir = tmp_path / "sop-hair"
    cat_dir.mkdir()
    (cat_dir / "SKILL.md").write_text(
        """---
name: sop-hair
title: Hair Accessories SOP
description: Category SOP for hair clips
version: "1.0.0"
kind: category
category_match: ["집게핀", "hair"]
extended:
  category_banned_ko_terms: ["고정력", "의료용"]
  tool_policy:
    allowed_tools: ["generate_text_artifact", "generate_image"]
    mode: restrict
    enforcement: enforce
  evaluation_policy:
    text_tasks:
      "*":
        required_language: ko
        banned_terms: ["100% 보장"]
        forbid_unverified_numbers: true
      title:
        min_chars: 10
        max_chars: 60
      usp:
        min_items: 3
        max_items: 5
        max_item_overlap_ratio: 0.45
      review_summary:
        forbid_pii: true
        semantic_hard_vetoes: ["Must mention recurring negative review complaints"]
    visual_archetypes:
      hero_multi_item:
        required_aspect_ratio: "1:1"
        visual_hard_vetoes: ["No price badges on hero image"]
        pass_score_threshold: 0.80
---
# Hair SOP Generation Guide
Write accurate Korean copy.
""",
        encoding="utf-8",
    )

    camp_dir = tmp_path / "sop-promo-overlay"
    camp_dir.mkdir()
    (camp_dir / "SKILL.md").write_text(
        """---
name: sop-promo-overlay
title: Promo Overlay SOP
description: Stricter campaign overlay
version: "1.0.0"
kind: campaign
extended:
  category_banned_ko_terms: ["무료배송"]
  tool_policy:
    allowed_tools: ["generate_text_artifact", "generate_image"]
    mode: restrict
    enforcement: enforce
  evaluation_policy:
    text_tasks:
      title:
        max_chars: 40
        required_keywords: ["세트"]
        pass_score_threshold: 0.85
    visual_archetypes:
      hero_multi_item:
        visual_hard_vetoes: ["No watermark or third-party logo"]
        pass_score_threshold: 0.85
---
# Campaign Overlay
Keep titles crisp.
""",
        encoding="utf-8",
    )

    reg = SkillRegistry(tmp_path)
    primary = reg.get("sop-hair")
    overlay = reg.get("sop-promo-overlay")
    bundle = compose_skills(primary, [overlay])

    title_spec = bundle.merged_evaluation_policy.resolve_text_spec("title")
    assert title_spec.required_language == "ko"
    assert title_spec.min_chars == 10
    assert title_spec.max_chars == 40  # tightest max wins!
    assert "세트" in title_spec.required_keywords
    assert "100% 보장" in title_spec.banned_terms
    assert "고정력" in title_spec.banned_terms  # inherited from category_banned_ko_terms!
    assert "무료배송" in title_spec.banned_terms  # unioned from overlay!
    assert title_spec.pass_score_threshold == 0.85

    review_spec = bundle.merged_evaluation_policy.resolve_text_spec("review_summary")
    assert review_spec.forbid_pii is True
    assert "Must mention recurring negative review complaints" in review_spec.semantic_hard_vetoes

    vis_spec = bundle.merged_evaluation_policy.resolve_visual_spec("hero_multi_item")
    assert vis_spec.required_aspect_ratio == "1:1"
    assert len(vis_spec.visual_hard_vetoes) == 2
    assert vis_spec.pass_score_threshold == 0.85


def test_text_auto_judge_l0_short_circuit_for_title_usp_and_review_summary() -> None:
    async def _run() -> None:
        fake_llm = _CountingFakeLLM(
            [
                {
                    "rubric": {
                        "fact_grounding": 5,
                        "sop_adherence": 5,
                        "distinctiveness_and_info_density": 4,
                        "tone_and_fluency": 5,
                        "conciseness_and_clarity": 5,
                    },
                    "issues": [],
                    "suggested_fix": "",
                }
            ]
        )
        judge = TextAutoJudgeEngine(client=fake_llm)  # type: ignore[arg-type]

        # 1. Title too long + banned term -> L0 short-circuits with ZERO LLM calls!
        title_spec = TextTaskEvalSpec(max_chars=25, required_language="ko", banned_terms=["최고"])
        r_title = await judge.evaluate_text(
            task_type="title",
            generated_output="최고의 프리미엄 매트 블랙 헤어집게핀 6종 세트 특가 상품입니다",
            source_facts={"title": "매트 블랙 헤어집게핀 6종 세트"},
            sop_spec=title_spec,
        )
        assert r_title.passed is False
        assert r_title.short_circuited_by == "op_text_deterministic_sop"
        assert len(fake_llm.calls) == 0
        codes = {i.code for i in r_title.issues}
        assert "TEXT_TOO_LONG" in codes
        assert "SOP_BANNED_TERM" in codes

        # 2. USP with too few items + high Jaccard overlap -> L0 short-circuits with ZERO LLM calls!
        usp_spec = TextTaskEvalSpec(min_items=3, max_items=5, max_item_overlap_ratio=0.40)
        r_usp = await judge.evaluate_text(
            task_type="usp",
            generated_output=[
                "매트 블랙 컬러 6종 헤어집게핀 세트 구성",
                "매트 블랙 컬러 6종 헤어집게핀 세트 제품",
            ],
            source_facts={"title": "매트 블랙 헤어집게핀 6종 세트"},
            sop_spec=usp_spec,
        )
        assert r_usp.passed is False
        assert r_usp.short_circuited_by == "op_text_deterministic_sop"
        assert len(fake_llm.calls) == 0
        usp_codes = {i.code for i in r_usp.issues}
        assert "ITEM_COUNT_TOO_FEW" in usp_codes
        assert "DUPLICATE_TEXT_ITEMS" in usp_codes

        # 3. Review summary leaking PII + unverified percentage -> L0 hard veto!
        rev_spec = TextTaskEvalSpec(forbid_pii=True, forbid_unverified_numbers=True)
        r_rev_bad = await judge.evaluate_text(
            task_type="review_summary",
            generated_output="98%의 구매자가 만족했으며 문의는 010-1234-5678로 주세요.",
            source_facts={"title": "매트 블랙 헤어집게핀 6종 세트"},
            raw_reviews=["디자인이 깔끔해서 좋아요.", "배송이 조금 느렸어요."],
            sop_spec=rev_spec,
        )
        assert r_rev_bad.passed is False
        assert r_rev_bad.short_circuited_by == "op_text_deterministic_sop"
        assert len(fake_llm.calls) == 0
        rev_codes = {i.code for i in r_rev_bad.issues}
        assert "PII_LEAK_DETECTED" in rev_codes
        assert "FABRICATED_PERCENTAGE" in rev_codes

        # 4. Review summary with GROUNDED percentage present in raw_reviews -> passes L0 & reaches L2 LLM!
        r_rev_good = await judge.evaluate_text(
            task_type="review_summary",
            generated_output="리뷰의 85%가 깔끔한 디자인을 칭찬했으나 일부 배송 지연 의견이 있습니다.",
            source_facts={"title": "매트 블랙 헤어집게핀 6종 세트"},
            raw_reviews=["설문 기준 85% 만족, 디자인이 깔끔해요.", "배송이 조금 느렸어요."],
            sop_spec=rev_spec,
        )
        assert r_rev_good.passed is True
        assert r_rev_good.short_circuited_by is None
        assert len(fake_llm.calls) == 1
        assert r_rev_good.score >= 0.90

    asyncio.run(_run())


def test_text_auto_judge_custom_scoped_hard_veto_operator() -> None:
    async def _run() -> None:
        fake_llm = _CountingFakeLLM(
            [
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
                }
            ]
        )
        judge = TextAutoJudgeEngine(client=fake_llm)  # type: ignore[arg-type]

        def op_review_negative_coverage(ctx: TextJudgeContext) -> JudgeOperatorOutput:
            has_neg_in_reviews = any("느렸" in r or "불량" in r for r in ctx.raw_reviews)
            mentions_neg = any(k in ctx.flattened_text() for k in ("지연", "느림", "불량", "아쉬움"))
            ok = (not has_neg_in_reviews) or mentions_neg
            return JudgeOperatorOutput(
                operator_id="op_review_negative_coverage",
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=ok,
                veto_triggered=not ok,
                fail_score_cap=0.30 if not ok else None,
                short_circuit_triggered=not ok,
                issues=[]
                if ok
                else [
                    CriticIssue(
                        code="OMITTED_NEGATIVE_REVIEW",
                        severity="blocker",
                        field="review_summary",
                        message="Recurring negative review issue was omitted from review_summary.",
                    )
                ],
            )

        judge.register_hard_veto(
            "op_review_negative_coverage",
            op_review_negative_coverage,
            cost_tier="L1_small_model",
            applies_to_task_types=["review_summary"],
            short_circuit=True,
        )

        # Triggers on review_summary when negative feedback is omitted (0 LLM calls!)
        res_rev = await judge.evaluate_text(
            task_type="review_summary",
            generated_output="디자인이 깔끔하고 만족스럽다는 호평이 많습니다.",
            source_facts={"title": "집게핀"},
            raw_reviews=["디자인 좋아요", "배송이 너무 느렸어요"],
        )
        assert res_rev.passed is False
        assert res_rev.vetoed_by == ["op_review_negative_coverage"]
        assert res_rev.short_circuited_by == "op_review_negative_coverage"
        assert len(fake_llm.calls) == 0

        # Does NOT trigger on `title` (strictly scoped to review_summary)
        res_title = await judge.evaluate_text(
            task_type="title",
            generated_output="매트 블랙 헤어집게핀 6종 세트",
            source_facts={"title": "집게핀"},
            raw_reviews=["배송이 너무 느렸어요"],
        )
        assert res_title.passed is True
        assert len(fake_llm.calls) == 1

    asyncio.run(_run())


def test_image_auto_judge_honors_sop_visual_spec(tmp_path: Path) -> None:
    async def _run() -> None:
        ref_img = _make_dummy_image(tmp_path / "ref.png", (512, 512))
        gen_img = _make_dummy_image(tmp_path / "gen.png", (512, 512))
        fs = _make_fact_sheet()

        fake_vlm = _CountingFakeLLM(
            [
                {
                    "rubric": {
                        "subject_fidelity": 5,
                        "archetype_execution": 4,
                        "layout_and_composition": 4,
                        "cleanliness_and_zero_contamination": 5,
                        "commercial_polish": 4,
                    },
                    "visual_passed": True,
                    "issues": [],
                    "suggested_fix": "",
                }
            ]
        )
        engine = AutoJudgeEngine(client=fake_vlm)  # type: ignore[arg-type]

        # SOP requires 16:9 banner, but generated image is 1:1 -> hard veto ASPECT_RATIO_MISMATCH!
        sop_vis = VisualEvalSpec(
            required_aspect_ratio="16:9",
            visual_hard_vetoes=["No promotional price stickers"],
            rubric_criteria=["Warm Korean minimalist lighting"],
            pass_score_threshold=0.82,
        )
        res = await engine.evaluate_image(
            reference_image_path=ref_img,
            generated_image_path=gen_img,
            fact_sheet=fs,
            archetype="hero_multi_item",
            run_ocr_gate=False,
            sop_visual_spec=sop_vis,
        )
        assert res.passed is False
        assert "op_integrity_and_ar" in res.vetoed_by
        assert any(i.code == "ASPECT_RATIO_MISMATCH" for i in res.issues)
        # Also verify visual_hard_vetoes & rubric_criteria were injected into VLM prompt!
        assert len(fake_vlm.calls) == 1
        sys_msg = fake_vlm.calls[0]["messages"][0]["content"]
        user_msg = fake_vlm.calls[0]["messages"][1]["content"][0]["text"]
        assert "No promotional price stickers" in sys_msg
        assert "Warm Korean minimalist lighting" in user_msg

    asyncio.run(_run())


def test_sop_compiler_round_trip_to_skill_registry(tmp_path: Path) -> None:
    async def _run() -> None:
        draft_payload = CompiledSOPDraft(
            name="sop-demo-electronics",
            title="Demo Electronics Listing SOP",
            description="Unified SOP for electronics titles, USPs, review summaries, and hero images.",
            kind="category",
            category_match=["이어폰", "electronics"],
            triggers=["review_summary", "usp", "title"],
            category_banned_terms=["최고", "무조건"],
            evaluation_policy=SOPEvaluationPolicy(
                text_tasks={
                    "title": TextTaskEvalSpec(max_chars=50, required_language="ko"),
                    "usp": TextTaskEvalSpec(min_items=3, max_items=5, max_item_overlap_ratio=0.45),
                    "product_summary": TextTaskEvalSpec(min_chars=30, max_chars=200),
                    "review_summary": TextTaskEvalSpec(
                        forbid_pii=True,
                        semantic_hard_vetoes=["Must summarize recurring complaints truthfully"],
                    ),
                },
                visual_archetypes={
                    "hero_multi_item": VisualEvalSpec(
                        required_aspect_ratio="1:1",
                        visual_hard_vetoes=["No unverified battery hour badges"],
                    )
                },
            ),
            generation_markdown_body="# Electronics SOP\nFollow verified specs strictly.",
            unmappable_rules=["Verify KC certification number against internal compliance DB"],
        ).model_dump()

        fake_llm = _CountingFakeLLM([draft_payload])
        compiler = SOPCompiler(client=fake_llm)  # type: ignore[arg-type]
        out = await compiler.compile_and_write_skill(
            raw_sop_text="Sample business SOP text",
            skills_root=tmp_path,
            skill_name="sop-demo-electronics",
        )
        assert out["skill_name"] == "sop-demo-electronics"
        assert sorted(out["text_task_keys"]) == ["product_summary", "review_summary", "title", "usp"]
        assert out["visual_archetype_keys"] == ["hero_multi_item"]
        assert len(out["unmappable_rules"]) == 1

        # Reload independently and confirm full schema integrity
        reg = SkillRegistry(tmp_path)
        loaded = reg.get("sop-demo-electronics")
        assert loaded.evaluation_policy.resolve_text_spec("usp").min_items == 3
        assert loaded.evaluation_policy.resolve_text_spec("review_summary").forbid_pii is True
        assert loaded.evaluation_policy.resolve_visual_spec("hero_multi_item").required_aspect_ratio == "1:1"

    asyncio.run(_run())


def test_orchestrator_end_to_end_sop_text_generation_and_self_repair(tmp_path: Path) -> None:
    async def _run() -> None:
        skills_dir = tmp_path / "skills"
        sop_dir = skills_dir / "sop-usp-test"
        sop_dir.mkdir(parents=True)
        (sop_dir / "SKILL.md").write_text(
            """---
name: sop-usp-test
title: USP SOP Skill
description: Test SOP for USP text generation
version: "1.0.0"
kind: category
category_match: ["ecommerce", "creative"]
extended:
  category_banned_ko_terms: ["최고"]
  tool_policy:
    allowed_tools: ["generate_text_artifact"]
    mode: restrict
    enforcement: enforce
    max_auto_corrections: 2
  evaluation_policy:
    text_tasks:
      usp:
        min_items: 3
        max_items: 4
        required_language: ko
        max_item_overlap_ratio: 0.45
---
# USP SOP
Write 3 distinct Korean selling points without banned words.
""",
            encoding="utf-8",
        )

        fake_llm = _CountingFakeLLM(
            [
                # Attempt 1: generate_text_artifact outputs bad USP (banned term + only 2 items) -> L0 fails (0 judge LLM calls!)
                {"content": ["최고의 매트 블랙 헤어집게핀 세트", "매트 블랙 헤어집게핀 세트 추천"]},
                # ReAct decision agent chooses refine_prompt
                {"action": "refine_prompt", "thought": "Fix banned term and add 3rd distinct USP.", "refined_params": {}},
                # Attempt 2: generate_text_artifact outputs 3 clean distinct USPs
                {
                    "content": [
                        "데일리 스타일링에 활용하기 좋은 6종 세트 구성",
                        "빛 반사가 적은 차분한 매트 블랙 컬러 마감",
                        "상황별 연출이 가능한 다양한 쉐입 조합",
                    ]
                },
                # Attempt 2 L2 TextAutoJudgeEngine rubric approves!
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

        reg = SkillRegistry(skills_dir)
        mem = LongTermMemoryStore(tmp_path / "mem.db")
        await mem.init_schema()
        orch = DAGReActOrchestrator(client=fake_llm, skill_registry=reg, memory_store=mem)  # type: ignore[arg-type]

        plan = ExecutionPlan(
            plan_summary="Generate 3 SOP-compliant USPs",
            tasks=[
                PlanTask(
                    task_id="usp_task",
                    title="Generate USPs",
                    tool_name="generate_text_artifact",
                    goal="Generate 3 distinct Korean USPs",
                    params={"task_type": "usp", "output_format": "list"},
                )
            ],
        )

        res = await orch.execute_complex_prompt(
            user_prompt="이 상품의 핵심 셀링포인트(USP) 3가지를 작성해줘",
            product_json_path=None,
            main_image_path=None,
            output_dir=tmp_path / "out",
            prebuilt_plan=plan,
            enable_progressive_routing=False,
        )
        assert res["status"] == "completed"
        assert res["needs_human_review"] is False
        verdicts = res["task_verdicts"]["usp_task"]
        assert len(verdicts) == 2
        assert verdicts[0]["passed"] is False
        assert verdicts[1]["passed"] is True
        assert len(res["task_outputs"]["usp_task"]["content"]) == 3
        assert Path(res["task_outputs"]["usp_task"]["artifact_path"]).exists()

    asyncio.run(_run())
