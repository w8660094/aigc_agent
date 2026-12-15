from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict

from PIL import Image, ImageDraw

from public_agent.judge.image_judge import AutoJudgeEngine
from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.judge.operators import (
    JudgeExecutionContext,
    JudgeOperatorOutput,
    JudgeOperatorSpec,
)
from public_agent.schemas import CriticIssue

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def _make_img(path: Path, size: tuple[int, int] = (1024, 1024)) -> Path:
    img = Image.new("RGB", size, color=(244, 240, 234))
    d = ImageDraw.Draw(img)
    d.rectangle([160, 160, 440, 440], fill=(22, 22, 22))
    d.ellipse([540, 520, 860, 840], fill=(35, 35, 35))
    img.save(path)
    return path


def test_pluggable_hard_veto_short_circuits_expensive_vlm_operators(tmp_path: Path) -> None:
    """Registering a fast L1 hard_veto (e.g. NSFW / trademark logo) vetoes and SKIPS downstream L2 VLM calls!"""
    fact_sheet, ref_path = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    gen_img = _make_img(tmp_path / "nsfw_or_logo.png")
    vlm_calls = 0

    class _CountingVLMClient:
        async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
            nonlocal vlm_calls
            vlm_calls += 1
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
                    "issues": [],
                    "suggested_fix": "",
                },
                "usage": {},
            }

    engine = AutoJudgeEngine(_CountingVLMClient())  # type: ignore[arg-type]

    def _nsfw_veto_handler(ctx: JudgeExecutionContext) -> JudgeOperatorOutput:
        return JudgeOperatorOutput(
            operator_id="op_nsfw_safety_veto",
            role="hard_veto",
            cost_tier="L1_small_model",
            passed=False,
            veto_triggered=True,
            fail_score_cap=0.0,
            issues=[
                CriticIssue(
                    code="NSFW_OR_LOGO_VIOLATION",
                    severity="blocker",
                    field="safety",
                    message="Unauthorized third-party brand logo detected.",
                )
            ],
        )

    engine.register_hard_veto(
        "op_nsfw_safety_veto",
        _nsfw_veto_handler,
        description="Fast L1 NSFW / trademark logo hard veto",
        cost_tier="L1_small_model",
        fail_score_cap=0.0,
        short_circuit=True,
        immutable=True,
    )

    res = asyncio.run(
        engine.evaluate_image(
            reference_image_path=ref_path,
            generated_image_path=gen_img,
            fact_sheet=fact_sheet,
            archetype="hero_multi_item",
            expected_lines=["무광 블랙 텍스처"],
        )
    )
    assert res.passed is False
    assert res.score == 0.0
    assert res.short_circuited_by == "op_nsfw_safety_veto"
    assert "op_nsfw_safety_veto" in res.vetoed_by
    assert vlm_calls == 0  # Expensive L2 OCR & VLM Rubric operators were NEVER called!


def test_pluggable_weighted_scorer_and_archetype_scoping(tmp_path: Path) -> None:
    """Custom weighted_scorer (e.g. CLIP/FaceID) blends into final score and respects archetype scope."""
    fact_sheet, ref_path = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    gen_img = _make_img(tmp_path / "tryon.png")

    class _GoodVLMClient:
        async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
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
                    "issues": [],
                    "suggested_fix": "",
                },
                "usage": {},
            }

    engine = AutoJudgeEngine(_GoodVLMClient())  # type: ignore[arg-type]
    engine.register_operator(
        JudgeOperatorSpec(
            operator_id="op_face_id_similarity",
            description="Try-On face identity cosine similarity scorer",
            role="weighted_scorer",
            cost_tier="L1_small_model",
            applies_to_archetypes=["tryon"],
            weight=1.0,
        ),
        lambda ctx: JudgeOperatorOutput(
            operator_id="op_face_id_similarity",
            role="weighted_scorer",
            cost_tier="L1_small_model",
            passed=True,
            score=0.80,
        ),
    )

    # On tryon: blends VLM (1.0, w=1.0) + FaceID (0.80, w=1.0) -> 0.90!
    res_tryon = asyncio.run(
        engine.evaluate_image(ref_path, gen_img, fact_sheet, archetype="tryon", run_ocr_gate=False)
    )
    assert res_tryon.passed is True
    assert res_tryon.score == 0.90
    assert any(o.operator_id == "op_face_id_similarity" for o in res_tryon.operator_outputs)

    # On infographic: FaceID operator is strictly NOT executed -> pure VLM 1.00!
    res_info = asyncio.run(
        engine.evaluate_image(ref_path, gen_img, fact_sheet, archetype="infographic", run_ocr_gate=False)
    )
    assert res_info.score == 1.0
    assert all(o.operator_id != "op_face_id_similarity" for o in res_info.operator_outputs)


def test_advisory_operator_records_warning_without_blocking(tmp_path: Path) -> None:
    """Advisory operators emit diagnostics without blocking pass or capping the final score."""
    fact_sheet, ref_path = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    gen_img = _make_img(tmp_path / "hero.png")

    class _GoodVLMClient:
        async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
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
                    "issues": [],
                    "suggested_fix": "",
                },
                "usage": {},
            }

    engine = AutoJudgeEngine(_GoodVLMClient())  # type: ignore[arg-type]
    engine.register_operator(
        JudgeOperatorSpec(
            operator_id="op_color_delta_e_advisory",
            description="Advisory background color warmth check",
            role="advisory",
            cost_tier="L0_deterministic",
        ),
        lambda ctx: JudgeOperatorOutput(
            operator_id="op_color_delta_e_advisory",
            role="advisory",
            cost_tier="L0_deterministic",
            passed=False,
            issues=[
                CriticIssue(
                    code="WARMTH_DRIFT_ADVISORY",
                    severity="warning",
                    field="background",
                    message="Background slightly cooler than ivory target.",
                )
            ],
        ),
    )

    res = asyncio.run(
        engine.evaluate_image(ref_path, gen_img, fact_sheet, archetype="hero_multi_item", run_ocr_gate=False)
    )
    assert res.passed is True
    assert res.score == 1.0
    assert any(i.code == "WARMTH_DRIFT_ADVISORY" for i in res.issues)
