from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from public_agent.batch_runner import AsyncBatchRunner, BatchSKUItem
from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.judge.critics import (
    build_semantic_text_edit_prompt,
    verify_korean_text_fields,
    verify_track_b_ocr_regions,
)
from public_agent.memory.store import EpisodicCase, LongTermMemoryStore, SemanticMemoryItem, WorkingMemory
from public_agent.schemas import KoreanAIFieldsOutput, TypographyMode, VideoScene, VideoScript15s
from public_agent.sop.skill_engine import SkillPolicyGuard, SkillRegistry, ToolPolicyViolation
from public_agent.tools.vector_layout import render_korean_vector_overlay
from public_agent.judge.video_critic import (
    compute_frame_drift_metrics,
    extract_5frame_contact_sheet,
    get_ffmpeg_binary,
    strip_audio_track,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def _sample_ai_text(**overrides) -> KoreanAIFieldsOutput:
    base = dict(
        platform="coupang",
        product_id="6561756988",
        ai_title_ko="엑스비지 무광 집게핀 4종 세트 블랙 데일리 머리핀",
        ai_title_zh="엑스비지 哑光抓夹4件套 黑色日常发夹",
        ai_summary_ko="무광 마감의 블랙 플라스틱 집게핀 4종 세트예요. 서로 다른 4가지 디자인이 한 세트로 구성되어 있어요.",
        ai_selling_points_ko=[
            "무광 블랙 마감으로 단정한 인상을 줘요.",
            "서로 다른 4가지 디자인이 한 세트로 구성되어 있어요.",
            "플라스틱 소재로 일상 스타일링에 활용하기 좋아요.",
        ],
        ai_video_script_15s_ko=VideoScript15s(
            duration_sec=15,
            aspect="1:1",
            scenes=[
                VideoScene(
                    time="0-5s",
                    visual="화장대 위 4종 클로즈업",
                    on_screen_text_ko="무광 블랙 4종 세트",
                    voiceover_ko="무광 블랙 집게핀 4종 세트예요.",
                )
            ],
            note="수집 데이터에 없는 수치 정보는 제외했어요.",
        ),
        ai_hero_headline_ko="무광 블랙 집게핀 4종",
        ai_hero_subheadline_ko="데일리 4가지 디자인",
        missing_data_guard_notes_ko=["브랜드 및 상세 이미지가 없어 치수 정보를 제외했어요."],
    )
    base.update(overrides)
    return KoreanAIFieldsOutput(**base)


def test_skill_policy_sandbox_and_mandatory_preread() -> None:
    registry = SkillRegistry(REPO_ROOT / "skills")
    skill = registry.match_for_category(["패션잡화", "헤어액세서리"], "집게핀")
    assert skill.name == "kr-coupang-hair-accessories"

    guard = SkillPolicyGuard(skill)
    with pytest.raises(ToolPolicyViolation):
        guard.check_tool_call("delete_database")
    with pytest.raises(ToolPolicyViolation):
        guard.check_tool_call("generate_image")

    content = registry.read_reference_file("references/image/prompt-rewrite.md", skill.name)
    assert "Product Identity Lock" in content
    guard.record_file_read("references/image/prompt-rewrite.md")
    guard.check_tool_call("generate_image")


def test_korean_purity_fact_grounding_and_brand_transliteration() -> None:
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)

    clean = _sample_ai_text()
    v_clean = verify_korean_text_fields(clean, fact_sheet)
    assert v_clean.passed is True
    assert v_clean.score == 1.0

    # Catches Hanzi leak, unverified claims, fabricated cm, volatile price, AND invented brand transliteration 'X-BG'
    dirty = _sample_ai_text(
        ai_title_zh="X-BG 哑光抓夹4件套 黑色发夹",
        ai_summary_ko="가벼운 플라스틱 소재로 강력한 고정력을 제공하며 11cm 크기예요.",
        ai_hero_headline_ko="5,800원 초특가 무광 집게핀",
        missing_data_guard_notes_ko=["原标题의 표기를 유지했어요."],
    )
    v_dirty = verify_korean_text_fields(dirty, fact_sheet)
    assert v_dirty.passed is False
    codes = {i.code for i in v_dirty.issues}
    assert "KO_HANZI_CONTAMINATION" in codes
    assert "UNVERIFIED_CLAIM_LEAK" in codes
    assert "FABRICATED_NUMERIC_SPEC" in codes
    assert "VOLATILE_METRIC_IN_MEDIA_TEXT" in codes
    assert "BRAND_TRANSLITERATION_LEAK" in codes


def test_track_b_semantic_ocr_diff_detection() -> None:
    regions = [
        {"text": "무광 블랙 집게핀 4종 셋트", "position_description": "top-left, line 1"},
        {"text": "데일리 4가지 디자인", "position_description": "top-left, line 2"},
    ]
    ok, diffs = verify_track_b_ocr_regions(regions, ["무광 블랙 집게핀 4종 세트", "데일리 4가지 디자인"])
    assert ok is False
    assert len(diffs) == 1
    prompt = build_semantic_text_edit_prompt(
        diffs[0]["old_text"], diffs[0]["new_text"], diffs[0]["position_description"]
    )
    assert "change text 무광 블랙 집게핀 4종 셋트 to 무광 블랙 집게핀 4종 세트" in prompt
    assert "Position: top-left, line 1" in prompt


def test_mask_aware_vector_overlay_avoids_foreground(tmp_path: Path) -> None:
    base = tmp_path / "base_occupied_tl.png"
    out = tmp_path / "composed.png"
    img = Image.new("RGB", (1024, 1024), color=(248, 244, 236))
    draw = ImageDraw.Draw(img)
    # Paint dark foreground object blocking the entire top-left quadrant
    draw.rectangle([20, 20, 480, 480], fill=(20, 20, 20))
    img.save(base)

    res = render_korean_vector_overlay(
        base_image_path=base,
        output_path=out,
        headline_ko="무광 블랙 집게핀 4종",
        subheadline_ko="데일리 4가지 디자인",
        position="auto",
    )
    assert out.exists()
    # Must automatically dodge top-left and pick a clean corner with ~0 overlap
    assert res["chosen_corner"] != "top-left"
    assert res["foreground_overlap_ratio"] < 0.02


def test_video_silent_strip_and_5frame_contact_sheet(tmp_path: Path) -> None:
    ffmpeg = get_ffmpeg_binary()
    raw_mp4 = tmp_path / "test_raw.mp4"
    muted_mp4 = tmp_path / "test_muted.mp4"
    # Generate a synthetic 5-second test MP4 with sine audio via FFmpeg
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=ivory:s=256x256:d=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=5",
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(raw_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    strip_audio_track(raw_mp4, muted_mp4)
    assert muted_mp4.exists()

    sheet_info = extract_5frame_contact_sheet(
        muted_mp4, tmp_path / "frames", tmp_path / "sheet.jpg", duration_sec=5.0, thumb_size=128
    )
    assert len(sheet_info["frame_paths"]) == 5
    sheet_img = Image.open(sheet_info["contact_sheet_path"])
    assert sheet_img.width == 128 * 5

    metrics = asyncio.run(compute_frame_drift_metrics(sheet_info["frame_paths"]))
    assert metrics["min_sim"] > 0.99
    assert metrics["drift_flagged"] is False


def test_four_tier_memory_and_batch_resume(tmp_path: Path) -> None:
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    wm = WorkingMemory(fact_sheet=fact_sheet, max_recent_messages=3)
    for i in range(6):
        wm.add_message("tool", f"step {i} result payload")
    assert len(wm.messages) == 4
    assert "PINNED FORBIDDEN CLAIMS" in wm.messages[0]["content"]

    async def _run_ltm_and_batch() -> None:
        store = LongTermMemoryStore(tmp_path / "memory.db")
        await store.init_schema()
        await store.upsert_semantic_memory(
            SemanticMemoryItem(
                scope_level="global",
                scope_key="default",
                dimension="domain_context",
                content="한국어 카피는 자연스러운 해요체 사용",
            )
        )
        recalled = await store.recall_semantic_hierarchy("coupang", fact_sheet.category_leaf, fact_sheet.seller_id)
        assert len(recalled) == 1

        # Test batch runner resume (skips already-passed SKU)
        out_root = tmp_path / "batch_out"
        done_sku = out_root / "sku_done"
        done_sku.mkdir(parents=True)
        (done_sku / "ai_fields.json").write_text(json.dumps({"needs_human_review": False}), encoding="utf-8")

        class _MustNotExecuteRuntime:
            def __init__(self) -> None:
                self.invocations = 0

            async def run_product_enrichment(self, *args, **kwargs):
                self.invocations += 1
                raise AssertionError("Already-passed SKU should have been skipped without calling runtime")

        guard_runtime = _MustNotExecuteRuntime()
        runner = AsyncBatchRunner(runtime=guard_runtime, output_root=out_root, max_concurrency=2)
        summary = await runner.run_batch(
            [BatchSKUItem(sku_id="sku_done", product_json_path=SAMPLE_JSON, main_image_path=SAMPLE_IMG)],
            typography_mode=TypographyMode.TRACK_A_VECTOR,
            force=False,
        )
        assert summary["skipped_passed"] == 1
        assert guard_runtime.invocations == 0

    asyncio.run(_run_ltm_and_batch())
