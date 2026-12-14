from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

from public_agent.judge.image_judge import (
    AutoJudgeEngine,
    RubricScores,
    check_ocr_visual_compliance,
    compute_calibration_metrics,
    compute_weighted_rubric_score,
)
from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.harness.genome import HarnessArchive
from public_agent.harness.model_upgrade_adapter import ModelUpgradeAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def _make_textured_img(path: Path, size: tuple[int, int] = (1024, 1024)) -> Path:
    img = Image.new("RGB", size, color=(244, 240, 234))
    draw = ImageDraw.Draw(img)
    draw.rectangle([180, 180, 460, 460], fill=(25, 25, 25))
    draw.ellipse([540, 520, 860, 840], fill=(35, 35, 35))
    img.save(path)
    return path


def test_deterministic_ocr_compliance_firewall_catches_all_violations() -> None:
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    bad_regions = [
        {"text": "무광 블랙 텍스처", "position_description": "top-left"},
        {"text": "하루 종일 가벼운 강력한 고정력", "position_description": "mid-left"},
        {"text": "가격 : 19,800원", "position_description": "mid-left"},
        {"text": "크기 : 대형(약 10cm)", "position_description": "mid-left"},
        {"text": "哑光发夹", "position_description": "bottom"},
    ]
    issues = check_ocr_visual_compliance(
        bad_regions,
        fact_sheet,
        expected_lines=["무광 블랙 텍스처"],
        forbid_text=False,
    )
    codes = {i.code for i in issues}
    assert "VOLATILE_METRIC_IN_MEDIA_TEXT" in codes
    assert "FABRICATED_NUMERIC_SPEC" in codes
    assert "UNVERIFIED_CLAIM_LEAK" in codes
    assert "KO_HANZI_CONTAMINATION" in codes

    # Unrequested text when forbid_text=True
    stray = check_ocr_visual_compliance(
        [{"text": "SALE 50%", "position_description": "top"}],
        fact_sheet,
        forbid_text=True,
    )
    assert len(stray) == 1 and stray[0].code == "UNREQUESTED_TEXT_IN_IMAGE"


def test_auto_judge_filters_hallucinated_text_blocker_and_computes_weighted_rubric(tmp_path: Path) -> None:
    fact_sheet, ref_path = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    gen_img = _make_textured_img(tmp_path / "good_callout.png")

    class _MockHallucinatingJudgeClient:
        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            joined = str(messages)
            if "Extract every visible text block" in joined:
                return {
                    "model": "gpt-5.4",
                    "data": {
                        "regions": [
                            {"text": "무광 매트 텍스처", "position_description": "top-left"},
                            {"text": "4가지 데일리 쉐입", "position_description": "mid"},
                        ]
                    },
                    "usage": {},
                }
            # VLM hallucinates a bogus TEXT_MISMATCH blocker even though OCR matched 100%!
            return {
                "model": "gpt-5.4",
                "data": {
                    "rubric": {
                        "subject_fidelity": 5,
                        "archetype_execution": 5,
                        "layout_and_composition": 4,
                        "cleanliness_and_zero_contamination": 5,
                        "commercial_polish": 5,
                    },
                    "visual_passed": True,
                    "issues": [
                        {
                            "code": "TEXT_MISMATCH",
                            "severity": "blocker",
                            "field": "text",
                            "message": "Expected '4가지 데일리 쉐입' got '4가지 데일리 쉐입'",
                        }
                    ],
                    "suggested_fix": "",
                },
                "usage": {},
            }

    judge = AutoJudgeEngine(_MockHallucinatingJudgeClient())  # type: ignore[arg-type]
    res = asyncio.run(
        judge.evaluate_image(
            reference_image_path=ref_path,
            generated_image_path=gen_img,
            fact_sheet=fact_sheet,
            archetype="callout_tag",
            expected_aspect_ratio="1:1",
            expected_lines=["무광 매트 텍스처", "4가지 데일리 쉐입"],
        )
    )
    assert res.deterministic.ocr_ok is True
    assert len(res.filtered_hallucinated_issues) == 1
    assert res.passed is True
    assert res.score == compute_weighted_rubric_score(res.rubric, "callout_tag")
    assert res.score >= 0.95


def test_pairwise_position_swap_consistency_and_ablation_veto(tmp_path: Path) -> None:
    img_a = _make_textured_img(tmp_path / "a.png")
    img_b = _make_textured_img(tmp_path / "b.png")

    # Case 1: Position-biased VLM always says LEFT regardless of swap -> must resolve to TIE!
    class _BiasedClient:
        async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
            return {"model": "gpt-5.4", "data": {"winner": "LEFT", "confidence": 0.9, "reasoning": "left bias"}, "usage": {}}

    pw_biased = asyncio.run(
        AutoJudgeEngine(_BiasedClient()).pairwise_compare_images(  # type: ignore[arg-type]
            SAMPLE_IMG, img_a, img_b, archetype="callout_tag", task_goal="callout"
        )
    )
    assert pw_biased.position_consistent is False
    assert pw_biased.winner == "tie"

    # Case 2: Consistent judge prefers A on [A,B] (LEFT) and A on [B,A] (RIGHT) -> consistent winner A!
    call_idx = 0

    class _ConsistentClient:
        async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
            nonlocal call_idx
            call_idx += 1
            win = "LEFT" if call_idx == 1 else "RIGHT"
            return {"model": "gpt-5.4", "data": {"winner": win, "confidence": 0.92, "reasoning": "A has crisp white dots"}, "usage": {}}

    pw_ok = asyncio.run(
        AutoJudgeEngine(_ConsistentClient()).pairwise_compare_images(  # type: ignore[arg-type]
            SAMPLE_IMG, img_a, img_b, archetype="callout_tag", task_goal="callout"
        )
    )
    assert pw_ok.position_consistent is True
    assert pw_ok.winner == "A"
    assert pw_ok.confidence == 0.92


def test_calibration_metrics_computation() -> None:
    recs = [
        {"id": "g1", "gt_pass": True, "gt_tier": 4, "pred_pass": True, "pred_score": 0.96},
        {"id": "g2", "gt_pass": True, "gt_tier": 4, "pred_pass": True, "pred_score": 0.92},
        {"id": "b1", "gt_pass": False, "gt_tier": 2, "pred_pass": False, "pred_score": 0.65},
        {"id": "b2", "gt_pass": False, "gt_tier": 1, "pred_pass": False, "pred_score": 0.35},
    ]
    m = compute_calibration_metrics("test_judge", recs)
    assert m.pass_fail_accuracy == 1.0
    assert m.f1 == 1.0
    assert m.false_positive_rate == 0.0
    assert m.false_negative_rate == 0.0
    assert m.spearman_rank_corr > 0.90
    assert m.score_separation == round(0.94 - 0.50, 4)


def test_cove_callout_spatial_check_distinguishes_floating_vs_soft_contrast(tmp_path: Path) -> None:
    """CoVe hard-blocks floating/reversed dots while applying a soft deduction for slight contrast softness."""
    fact_sheet, ref_path = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    gen_img = _make_textured_img(tmp_path / "callout.png")

    class _CoVeClient:
        def __init__(self, callout_checks: List[Dict[str, Any]]) -> None:
            self.callout_checks = callout_checks

        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            if "Extract every visible text block" in str(messages):
                return {"model": "gpt-5.4", "data": {"regions": [{"text": "무광 매트 텍스처", "position_description": "top"}]}, "usage": {}}
            return {
                "model": "gpt-5.4",
                "data": {
                    "rubric": {
                        "subject_fidelity": 5,
                        "archetype_execution": 5,
                        "layout_and_composition": 5,
                        "cleanliness_and_zero_contamination": 5,
                        "commercial_polish": 5,
                    },
                    "visual_passed": True,
                    "callout_checks": self.callout_checks,
                    "issues": [],
                    "suggested_fix": "",
                },
                "usage": {},
            }

    # Case A: Floating / reversed dot -> MUST FAIL even if rubric claimed 5!
    res_float = asyncio.run(
        AutoJudgeEngine(
            _CoVeClient([{"label": "4가지 데일리 쉐입", "dot_at_text_end_instead_of_product": True, "dot_touches_product_surface": False, "dot_high_contrast": True, "distinct_target": True}])  # type: ignore[arg-type]
        ).evaluate_image(ref_path, gen_img, fact_sheet, archetype="callout_tag", expected_lines=["무광 매트 텍스처"])
    )
    assert res_float.passed is False
    assert res_float.score <= 0.72
    assert any(i.code == "COVE_ANCHOR_MISPLACED" for i in res_float.issues)

    # Case B: Touching surface, slightly softer contrast -> PASS with small score deduction (0.93)
    res_soft = asyncio.run(
        AutoJudgeEngine(
            _CoVeClient([{"label": "촘촘한 이빨 구조", "dot_at_text_end_instead_of_product": False, "dot_touches_product_surface": True, "dot_high_contrast": False, "distinct_target": True}])  # type: ignore[arg-type]
        ).evaluate_image(ref_path, gen_img, fact_sheet, archetype="callout_tag", expected_lines=["무광 매트 텍스처"])
    )
    assert res_soft.passed is True
    assert 0.88 <= res_soft.score <= 0.96
    assert any(i.code == "COVE_DOT_CONTRAST_SOFT" for i in res_soft.issues)
