from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from public_agent.judge.image_judge import AutoJudgeEngine
from public_agent.batch_runner import AsyncBatchRunner, BatchSKUItem
from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.judge.l1_operators import (
    AhoCorasickMatcher,
    register_default_l1_text_operators,
    register_default_l1_visual_operators,
)
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.schemas import EvidenceFactSheet, ForbiddenClaims
from public_agent.sop.skill_engine import SkillRegistry
from public_agent.sop.spec import VideoEvalSpec
from public_agent.judge.text_judge import TextAutoJudgeEngine
from public_agent.judge.video_judge import VideoAutoJudgeEngine, probe_video_metadata
from public_agent.judge.video_critic import get_ffmpeg_binary


def _make_sample_image(path: Path, size: tuple[int, int] = (512, 512), solid_color: tuple[int, int, int] | None = None) -> Path:
    if solid_color is not None:
        img = Image.new("RGB", size, color=solid_color)
    else:
        img = Image.new("RGB", size, color=(235, 228, 220))
        for x in range(80, 380):
            for y in range(80, 380):
                img.putpixel((x, y), (35 + (x % 60), 40 + (y % 55), 55))
    img.save(path)
    return path


def _make_synthetic_mp4(path: Path, *, duration_sec: int = 3, with_audio: bool = False, static: bool = False) -> Path:
    ffmpeg = get_ffmpeg_binary()
    vsrc = "color=c=blue:s=320x320:r=10" if static else "testsrc2=s=320x320:r=10"
    cmd = [ffmpeg, "-y", "-f", "lavfi", "-i", vsrc]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_sec}"]
    cmd += ["-t", str(duration_sec), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if with_audio:
        cmd += ["-c:a", "aac"]
    else:
        cmd += ["-an"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path


def _make_coupang_pack(dir_path: Path, sku_id: str, reviews: List[Any] | None = None) -> tuple[Path, Path]:
    dir_path.mkdir(parents=True, exist_ok=True)
    img_path = _make_sample_image(dir_path / "main.jpg")
    payload = {
        "platform": "coupang",
        "product_id": sku_id,
        "item_id": "1001",
        "title": "매트 블랙 헤어집게핀 6종 세트",
        "category_path": ["뷰티", "헤어액세서리", "집게핀"],
        "attributes": {"소재": "플라스틱", "색상": "매트 블랙", "구성": "6개입"},
        "selected_options": {"색상": "매트 블랙"},
        "coverage": {"status": "partial", "detail_images_found": False, "missing_fields": ["brand"]},
        "images": [{"local_path": "main.jpg"}],
        "reviews": reviews or [],
    }
    json_path = dir_path / "product.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return json_path, img_path


class _FakeGateway:
    def __init__(self, chat_responses: List[Dict[str, Any]], video_source_mp4: Path | None = None) -> None:
        self._chat = list(chat_responses)
        self.chat_calls: List[Dict[str, Any]] = []
        self.video_calls: List[Dict[str, Any]] = []
        self.video_source_mp4 = video_source_mp4

    async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
        self.chat_calls.append(kwargs)
        data = self._chat.pop(0) if self._chat else {}
        return {"data": data, "model": "fake-llm", "usage": {"prompt_tokens": 2000, "completion_tokens": 500}}

    async def generate_video_with_fallback(self, **kwargs: Any) -> Dict[str, Any]:
        self.video_calls.append(kwargs)
        out_path = Path(kwargs["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        assert self.video_source_mp4 is not None
        shutil.copy2(self.video_source_mp4, out_path)
        return {"model": kwargs.get("primary_model") or "doubao-seedance-2-5-flash-261115", "output_path": str(out_path)}


class _FakeSmallModel:
    def __init__(self, responses: Dict[str, Dict[str, Any]]) -> None:
        self.responses = responses

    async def invoke(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.responses.get(endpoint, {})


def test_coupang_review_ingestion_and_preprocess_reviews_tool_dag(tmp_path: Path) -> None:
    async def _run() -> None:
        reviews = [
            {"rating": 5, "content": "매트 블랙 색상이 고급스럽고 6종이라 좋아요!"},
            {"rating": 5, "content": "매트 블랙 색상이 고급스럽고 6종이라 좋아요!"},  # exact duplicate
            {"rating": 2, "content": "디자인은 예쁜데 배송이 너무 느렸어요. 문의 010-1234-5678"},
            {"rating": 3, "content": "배송 지연이 조금 아쉬웠지만 구성은 괜찮습니다."},
            {"rating": 4, "content": "데일리로 쓰기 좋은 깔끔한 디자인이에요."},
            "ok",  # noise (<4 chars)
        ]
        pj, _ = _make_coupang_pack(tmp_path / "pack_1", "sku_rev_1", reviews=reviews)
        fs, _ = load_coupang_product_pack(pj)
        assert len(fs.raw_reviews) == 6

        skills_dir = tmp_path / "skills"
        sdir = skills_dir / "sop-coupang-rev"
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text(
            """---
name: sop-coupang-rev
title: Coupang Review SOP
description: Coupang review summary SOP
version: "1.0.0"
kind: category
category_match: ["집게핀"]
extended:
  tool_policy:
    allowed_tools: ["preprocess_reviews", "generate_text_artifact"]
    mode: restrict
    enforcement: enforce
  evaluation_policy:
    text_tasks:
      review_summary:
        required_language: ko
        forbid_pii: true
---
# Review SOP
Summarize Coupang reviews honestly.
""",
            encoding="utf-8",
        )

        fake = _FakeGateway(
            [
                # generate_text_artifact response
                {
                    "content": "구매자들은 매트 블랙 색상과 6종 구성을 호평했으나 일부 배송 지연에 대한 아쉬움이 언급되었습니다."
                },
                # TextAutoJudgeEngine L2 rubric response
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
                },
            ]
        )
        mem = LongTermMemoryStore(tmp_path / "mem.db")
        await mem.init_schema()
        orch = DAGReActOrchestrator(
            client=fake,  # type: ignore[arg-type]
            skill_registry=SkillRegistry(skills_dir),
            memory_store=mem,
            text_judge_registrar=register_default_l1_text_operators,
        )
        plan = ExecutionPlan(
            plan_summary="Preprocess Coupang reviews then write review_summary",
            tasks=[
                PlanTask(
                    task_id="prep",
                    title="Preprocess Reviews",
                    tool_name="preprocess_reviews",
                    goal="Clean, deduplicate, PII-scrub, and cluster reviews",
                    params={"max_representative": 10},
                ),
                PlanTask(
                    task_id="rev_sum",
                    title="Review Summary",
                    tool_name="generate_text_artifact",
                    goal="Summarize Coupang customer reviews",
                    depends_on=["prep"],
                    params={"task_type": "review_summary"},
                ),
            ],
        )
        res = await orch.execute_complex_prompt(
            user_prompt="쿠팡 리뷰를 요약해줘",
            product_json_path=pj,
            main_image_path=None,
            output_dir=tmp_path / "out",
            prebuilt_plan=plan,
            enable_progressive_routing=False,
        )
        assert res["status"] == "completed"
        assert res["needs_human_review"] is False
        prep_out = res["task_outputs"]["prep"]
        assert prep_out["total_raw"] == 6
        assert prep_out["deduped_count"] == 4  # dropped 1 duplicate + 1 short noise
        assert prep_out["pii_redacted_count"] == 1
        assert prep_out["negative_theme_counts"]["shipping_delivery"] == 2
        assert all("010-1234-5678" not in r for r in prep_out["representative_reviews"])
        assert res["task_outputs"]["rev_sum"]["qc_passed"] is True

    asyncio.run(_run())


def test_l1_text_and_visual_operators_and_pairwise_text_judge(tmp_path: Path) -> None:
    async def _run() -> None:
        # 1. Aho-Corasick O(N) matcher
        ac = AhoCorasickMatcher(["탈모 치료", "100% 보장", "의약품"])
        assert sorted(ac.find_matches("이 제품은 탈모 치료와 100% 보장 효과를 제공합니다")) == ["100% 보장", "탈모 치료"]

        # 2. L1 Text Operators (AC lexicon, semantic dedup, review negative coverage) short-circuit with 0 LLM calls!
        fake_llm = _FakeGateway(
            [
                # Pairwise pass AB (LEFT=A wins)
                {"left_defects": [], "right_defects": ["hallucination"], "winner": "LEFT", "confidence": 0.9, "reasoning": "A grounded"},
                # Pairwise pass BA (RIGHT=A wins)
                {"left_defects": ["hallucination"], "right_defects": [], "winner": "RIGHT", "confidence": 0.9, "reasoning": "A grounded"},
            ]
        )
        t_engine = TextAutoJudgeEngine(client=fake_llm)  # type: ignore[arg-type]
        register_default_l1_text_operators(t_engine)

        r_ac = await t_engine.evaluate_text(
            task_type="product_summary",
            generated_output="이 헤어집게핀은 탈모 치료 효과가 있는 프리미엄 제품입니다.",
            source_facts={"title": "헤어집게핀"},
        )
        assert r_ac.passed is False
        assert r_ac.short_circuited_by == "op_text_ac_compliance_lexicon"
        assert len(fake_llm.chat_calls) == 0

        r_dedup = await t_engine.evaluate_text(
            task_type="usp",
            generated_output=[
                "차분한 매트 블랙 컬러 헤어집게핀 6종 세트 구성",
                "차분한 매트 블랙 컬러 헤어집게핀 6종 세트 제품입니다",
                "데일리로 활용하기 좋은 플라스틱 소재",
            ],
            source_facts={"title": "헤어집게핀"},
        )
        assert r_dedup.passed is False
        assert r_dedup.short_circuited_by == "op_text_semantic_dedup"
        assert len(fake_llm.chat_calls) == 0

        r_neg = await t_engine.evaluate_text(
            task_type="review_summary",
            generated_output="디자인과 색상이 깔끔하고 빠른 익일 배송으로 만족스럽다는 호평이 많습니다.",
            source_facts={"title": "헤어집게핀"},
            raw_reviews=["배송이 늦었어요", "배송 지연이 너무 아쉬웠어요", "색상은 예뻐요"],
        )
        assert r_neg.passed is False
        assert r_neg.short_circuited_by == "op_text_review_negative_coverage"
        assert len(fake_llm.chat_calls) == 0

        # 3. Pairwise AB/BA debiased text judge
        pw = await t_engine.pairwise_compare_texts(
            task_type="title",
            candidate_a="매트 블랙 헤어집게핀 6종 세트",
            candidate_b="초경량 18g 티타늄 헤어집게핀 6종",
            source_facts={"title": "매트 블랙 헤어집게핀 6종 세트", "material": "플라스틱"},
        )
        assert pw.winner == "A"
        assert pw.position_consistent is True
        assert pw.confidence == 0.9

        # 4. L1 Visual Exposure & NSFW/Watermark operators short-circuit before VLM!
        ref_img = _make_sample_image(tmp_path / "ref.png")
        white_img = _make_sample_image(tmp_path / "white.png", solid_color=(255, 255, 255))
        good_img = _make_sample_image(tmp_path / "good.png")
        fs = EvidenceFactSheet(
            product_key="coupang:vis_l1",
            platform="coupang",
            product_id="vis_l1",
            title_raw="집게핀",
            forbidden_claims=ForbiddenClaims(),
        )

        fake_vlm = _FakeGateway([])
        small = _FakeSmallModel({"safety/nsfw": {"nsfw_score": 0.05}, "watermark/detect": {"watermark_score": 0.92, "detected": True}})
        v_engine = AutoJudgeEngine(client=fake_vlm)  # type: ignore[arg-type]
        register_default_l1_visual_operators(v_engine, small_model_executor=small)  # type: ignore[arg-type]

        r_white = await v_engine.evaluate_image(ref_img, white_img, fs, run_ocr_gate=False)
        assert r_white.passed is False
        assert r_white.short_circuited_by == "op_visual_l1_exposure_guard"
        assert len(fake_vlm.chat_calls) == 0

        r_wm = await v_engine.evaluate_image(ref_img, good_img, fs, run_ocr_gate=False)
        assert r_wm.passed is False
        assert r_wm.short_circuited_by == "op_visual_l1_safety_and_watermark"
        assert any(i.code == "WATERMARK_DETECTED_VETO" for i in r_wm.issues)
        assert len(fake_vlm.chat_calls) == 0

    asyncio.run(_run())


def test_video_auto_judge_and_orchestrator_generate_video_end_to_end(tmp_path: Path) -> None:
    async def _run() -> None:
        ref_img = _make_sample_image(tmp_path / "ref.png")
        mp4_silent_moving = _make_synthetic_mp4(tmp_path / "moving_silent.mp4", duration_sec=3, with_audio=False, static=False)
        mp4_with_audio = _make_synthetic_mp4(tmp_path / "with_audio.mp4", duration_sec=3, with_audio=True, static=False)
        mp4_frozen = _make_synthetic_mp4(tmp_path / "frozen.mp4", duration_sec=3, with_audio=False, static=True)

        fs = EvidenceFactSheet(
            product_key="coupang:vid_01",
            platform="coupang",
            product_id="vid_01",
            title_raw="매트 블랙 헤어집게핀 6종 세트",
            forbidden_claims=ForbiddenClaims(),
        )

        # 1. L0 short-circuits on audio track when require_silent=True (0 VLM calls!)
        fake_vlm = _FakeGateway(
            [
                {
                    "rubric": {
                        "subject_fidelity": 5,
                        "temporal_consistency": 5,
                        "motion_naturalness": 4,
                        "sop_adherence": 5,
                        "commercial_polish": 4,
                    },
                    "issues": [],
                    "suggested_fix": "",
                }
            ]
        )
        v_judge = VideoAutoJudgeEngine(client=fake_vlm)  # type: ignore[arg-type]
        r_aud = await v_judge.evaluate_video(
            ref_img, mp4_with_audio, fs, sop_video_spec=VideoEvalSpec(require_silent=True, min_duration_sec=2.0)
        )
        assert r_aud.passed is False
        assert r_aud.short_circuited_by == "op_video_probe_and_silent_guard"
        assert any(i.code == "AUDIO_TRACK_NOT_SILENT" for i in r_aud.issues)
        assert len(fake_vlm.chat_calls) == 0

        # 2. L1 short-circuits on frozen static video when min_motion_delta > 0 (0 VLM calls!)
        r_frz = await v_judge.evaluate_video(
            ref_img, mp4_frozen, fs, sop_video_spec=VideoEvalSpec(require_silent=True, min_motion_delta=0.01)
        )
        assert r_frz.passed is False
        assert r_frz.short_circuited_by == "op_video_frames_and_drift_guard"
        assert any(i.code == "VIDEO_FROZEN_STATIC" for i in r_frz.issues)
        assert len(fake_vlm.chat_calls) == 0

        # 3. Clean silent moving video passes L0 + L1 + L2!
        r_ok = await v_judge.evaluate_video(
            ref_img,
            mp4_silent_moving,
            fs,
            sop_video_spec=VideoEvalSpec(require_silent=True, required_aspect_ratio="1:1", min_motion_delta=0.005, drift_threshold=0.10),
        )
        assert r_ok.passed is True
        assert r_ok.score >= 0.90
        assert Path(r_ok.contact_sheet_path).exists()
        assert len(fake_vlm.chat_calls) == 1

        # 4. End-to-end DAGReActOrchestrator: generate_video strips audio from raw mp4 -> passes VideoAutoJudgeEngine!
        skills_dir = tmp_path / "skills"
        sdir = skills_dir / "sop-video-test"
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text(
            """---
name: sop-video-test
title: Video SOP
description: Coupang silent autoplay video SOP
version: "1.0.0"
kind: category
category_match: ["집게핀"]
extended:
  tool_policy:
    allowed_tools: ["generate_video"]
    mode: restrict
    enforcement: enforce
  evaluation_policy:
    video_archetypes:
      product_loop:
        min_duration_sec: 2.0
        max_duration_sec: 10.0
        require_silent: true
        required_aspect_ratio: "1:1"
        drift_threshold: 0.10
---
# Video SOP
Generate silent 1:1 autoplay product loops.
""",
            encoding="utf-8",
        )
        pj, _ = _make_coupang_pack(tmp_path / "vid_pack", "sku_vid_e2e")
        gw = _FakeGateway(
            [
                {
                    "rubric": {
                        "subject_fidelity": 5,
                        "temporal_consistency": 5,
                        "motion_naturalness": 5,
                        "sop_adherence": 5,
                        "commercial_polish": 5,
                    },
                    "issues": [],
                    "suggested_fix": "",
                }
            ],
            video_source_mp4=mp4_with_audio,  # raw video HAS audio; generate_video must strip it!
        )
        mem = LongTermMemoryStore(tmp_path / "vmem.db")
        await mem.init_schema()
        orch = DAGReActOrchestrator(client=gw, skill_registry=SkillRegistry(skills_dir), memory_store=mem)  # type: ignore[arg-type]
        plan = ExecutionPlan(
            plan_summary="Generate silent autoplay product video",
            tasks=[
                PlanTask(
                    task_id="vid_loop",
                    title="Silent Product Loop",
                    tool_name="generate_video",
                    goal="Create 3s silent autoplay product loop",
                    params={"prompt": "Smooth slow studio orbit around matte black hair clips", "duration_sec": 3, "silent": True, "tool_hint": "product_loop"},
                )
            ],
        )
        res = await orch.execute_complex_prompt(
            user_prompt="무음 자동재생 상품 영상을 만들어줘",
            product_json_path=pj,
            main_image_path=None,
            output_dir=tmp_path / "vid_out",
            prebuilt_plan=plan,
            enable_progressive_routing=False,
        )
        assert res["status"] == "completed"
        assert res["needs_human_review"] is False
        vid_out = res["task_outputs"]["vid_loop"]
        assert vid_out["qc_passed"] is True
        assert probe_video_metadata(vid_out["path"]).has_audio is False
        assert res["cost_summary"]["video_calls"] == 1

    asyncio.run(_run())


def test_async_batch_runner_orchestrator_mode_budget_cap_and_resume(tmp_path: Path) -> None:
    async def _run() -> None:
        skills_dir = tmp_path / "skills"
        sdir = skills_dir / "sop-batch"
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text(
            """---
name: sop-batch
title: Batch SOP
description: Batch text generation SOP
version: "1.0.0"
kind: category
category_match: ["집게핀"]
extended:
  tool_policy:
    allowed_tools: ["generate_text_artifact"]
    mode: restrict
    enforcement: enforce
  evaluation_policy:
    text_tasks:
      title:
        min_chars: 8
        max_chars: 45
        required_language: ko
---
# Batch SOP
Write accurate Korean titles.
""",
            encoding="utf-8",
        )

        items: List[BatchSKUItem] = []
        for idx in range(1, 4):
            pj, _ = _make_coupang_pack(tmp_path / "packs" / f"sku_{idx}", f"sku_{idx}")
            items.append(BatchSKUItem(sku_id=f"sku_{idx}", product_json_path=pj))

        # Each SKU consumes 1 LLM generate + 1 LLM judge; fake usage gives ~0.00175 USD/SKU.
        # Set max_budget_usd=0.001 so SKU 1 finishes and halts SKU 2 & 3!
        responses: List[Dict[str, Any]] = []
        for _ in range(6):
            responses.append({"content": "매트 블랙 헤어집게핀 6종 세트"})
            responses.append(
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
            )
        gw = _FakeGateway(responses)
        mem = LongTermMemoryStore(tmp_path / "bmem.db")
        await mem.init_schema()
        orch = DAGReActOrchestrator(client=gw, skill_registry=SkillRegistry(skills_dir), memory_store=mem)  # type: ignore[arg-type]

        def _plan_builder(_item: BatchSKUItem) -> ExecutionPlan:
            return ExecutionPlan(
                plan_summary="Generate Coupang Title",
                tasks=[
                    PlanTask(
                        task_id="title_task",
                        title="Title",
                        tool_name="generate_text_artifact",
                        goal="Generate title",
                        params={"task_type": "title"},
                    )
                ],
            )

        runner_capped = AsyncBatchRunner(
            orchestrator=orch,
            output_root=tmp_path / "batch_out",
            max_concurrency=1,
            max_budget_usd=0.001,
        )
        sum1 = await runner_capped.run_batch(items=items, plan_builder=_plan_builder, enable_progressive_routing=False)
        assert sum1["engine"] == "DAGReActOrchestrator"
        assert sum1["passed"] == 1
        assert sum1["skipped_budget_cap"] == 2
        assert sum1["budget_halted"] is True

        # Resume with higher budget -> SKU 1 skipped_passed, SKU 2 & 3 executed & passed!
        runner_resume = AsyncBatchRunner(
            orchestrator=orch,
            output_root=tmp_path / "batch_out",
            max_concurrency=1,
            max_budget_usd=1.0,
        )
        sum2 = await runner_resume.run_batch(items=items, plan_builder=_plan_builder, enable_progressive_routing=False)
        assert sum2["skipped_passed"] == 1
        assert sum2["passed"] == 2
        assert sum2["budget_halted"] is False

    asyncio.run(_run())
