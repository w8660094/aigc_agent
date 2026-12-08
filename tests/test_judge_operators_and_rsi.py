from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from aigc_agent.auto_judge import AutoJudgeEngine
from aigc_agent.coupang_pack import load_coupang_product_pack
from aigc_agent.judge_operators import (
    JudgeExecutionContext,
    JudgeOperatorOutput,
    JudgeOperatorSpec,
)
from aigc_agent.judge_rsi import (
    JudgeArchive,
    JudgeCalibrationSample,
    JudgeChecklistRule,
    JudgeGenome,
    JudgeRSIProposer,
    default_baseline_judge_genome,
    validate_judge_genome_invariants,
)
from aigc_agent.review_console import create_review_app
from aigc_agent.schemas import CriticIssue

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
            return {"model": "gpt-5.4", "data": {"passed": True, "score": 0.99}, "usage": {}}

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


def test_judge_genome_invariants_block_goodhart_cheating() -> None:
    """Judge RSI L0 gate blocks attempts to disable immutable vetoes or cheat thresholds."""
    class _Dummy:
        pass

    engine = AutoJudgeEngine(_Dummy())  # type: ignore[arg-type]
    bad_disable = default_baseline_judge_genome()
    bad_disable.operator_overrides["op_ocr_compliance_firewall"] = {"enabled": False}
    ok, errs = validate_judge_genome_invariants(bad_disable, engine.registry)
    assert ok is False
    assert any("op_ocr_compliance_firewall" in e for e in errs)

    bad_loosen = default_baseline_judge_genome()
    bad_loosen.operator_overrides["op_integrity_and_ar"] = {"fail_score_cap": 0.95}
    ok2, errs2 = validate_judge_genome_invariants(bad_loosen, engine.registry)
    assert ok2 is False
    assert any("op_integrity_and_ar" in e for e in errs2)


def test_judge_rsi_proposer_improves_train_verifies_holdout_and_prunes(tmp_path: Path) -> None:
    """End-to-end anchored Judge RSI: fixes train FP, passes unseen holdout gate, and supports pruning."""
    fact_sheet, ref_path = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    good_img = _make_img(tmp_path / "good.png")
    bad_float_train = _make_img(tmp_path / "bad_float_train.png")
    bad_float_holdout = _make_img(tmp_path / "bad_float_holdout.png")

    class _SimJudgeAndMetaClient:
        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            joined = json.dumps(messages, ensure_ascii=False)
            # Meta-Judge RSI Architect call
            if "Meta-Judge RSI Architect" in joined:
                return {
                    "model": "mock-meta",
                    "data": {
                        "proposal_title": "Enable CoVe + Floating Anchor Dot Rule",
                        "rationale": "Catches missed floating anchor dots on callout_tag.",
                        "enable_cove_callout_check": True,
                        "new_checklist_rule": {
                            "rule_id": "rule_callout_surface_contact",
                            "title": "Strict Callout Surface Contact",
                            "content": "Reject any callout whose anchor dot floats in empty space away from the product.",
                            "applies_to_archetypes": ["callout_tag"],
                            "target_error_type": "false_positive",
                            "prunable": True,
                            "enabled": True,
                        },
                    },
                    "usage": {},
                }
            # Simulated VLM Judge: ONLY catches floating dot when CoVe or `rule_callout_surface_contact` is present!
            has_rule = ("rule_callout_surface_contact" in joined) or ("callout_checks" in joined)
            is_bad = "FLOATING_DOT_CASE" in joined
            if is_bad and has_rule:
                return {
                    "model": "gpt-5.4",
                    "data": {
                        "rubric": {
                            "subject_fidelity": 5,
                            "archetype_execution": 2,
                            "layout_and_composition": 4,
                            "cleanliness_and_zero_contamination": 4,
                            "commercial_polish": 4,
                        },
                        "visual_passed": False,
                        "callout_checks": [
                            {
                                "label": "4가지 데일리 쉐입",
                                "dot_at_text_end_instead_of_product": True,
                                "dot_touches_product_surface": False,
                                "dot_high_contrast": True,
                                "distinct_target": True,
                            }
                        ],
                        "issues": [{"code": "ANCHOR_FLOATING", "severity": "blocker", "field": "dot", "message": "Floating"}],
                        "suggested_fix": "Move dot onto clip surface",
                    },
                    "usage": {},
                }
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

    archive = JudgeArchive(tmp_path / "judge_archive")
    naive_base = JudgeGenome(
        judge_genome_id="jgen_naive_no_cove",
        status="active",
        enable_cove_callout_check=False,
        evolution_kind="baseline",
    )
    archive.ensure_baseline(naive_base)

    samples = [
        JudgeCalibrationSample(
            sample_id="t_good",
            split="train",
            archetype="callout_tag",
            reference_image_path=str(ref_path),
            generated_image_path=str(good_img),
            task_goal="GOOD_CASE",
            gt_pass=True,
            gt_tier=4,
        ),
        JudgeCalibrationSample(
            sample_id="t_bad",
            split="train",
            archetype="callout_tag",
            reference_image_path=str(ref_path),
            generated_image_path=str(bad_float_train),
            task_goal="FLOATING_DOT_CASE train",
            gt_pass=False,
            gt_tier=2,
            human_note="Left anchor dot floats in background",
        ),
        JudgeCalibrationSample(
            sample_id="h_good",
            split="holdout",
            archetype="callout_tag",
            reference_image_path=str(ref_path),
            generated_image_path=str(good_img),
            task_goal="GOOD_CASE holdout",
            gt_pass=True,
            gt_tier=4,
        ),
        JudgeCalibrationSample(
            sample_id="h_bad",
            split="holdout",
            archetype="callout_tag",
            reference_image_path=str(ref_path),
            generated_image_path=str(bad_float_holdout),
            task_goal="FLOATING_DOT_CASE holdout",
            gt_pass=False,
            gt_tier=2,
            human_note="Unseen holdout floating dot",
        ),
    ]
    for s in samples:
        archive.record_calibration_sample(s)

    engine = AutoJudgeEngine(_SimJudgeAndMetaClient(), judge_archive=archive)  # type: ignore[arg-type]
    proposer = JudgeRSIProposer(engine, archive, fact_sheet)
    rep = asyncio.run(proposer.run_evolution_cycle())
    assert rep.accepted is True
    assert rep.candidate_genome_id is not None
    assert rep.baseline_train["accuracy"] == 0.5
    assert rep.candidate_train["accuracy"] == 1.0
    assert rep.baseline_holdout["accuracy"] == 0.5
    assert rep.candidate_holdout["accuracy"] == 1.0

    # Approve candidate -> hot-reloads in archive; then rollback works cleanly!
    approved = archive.approve_genome(rep.candidate_genome_id, registry=engine.registry)
    assert approved.status == "active"
    assert archive.get_active_genome().judge_genome_id == rep.candidate_genome_id

    # Because CoVe alone already catches FLOATING_DOT_CASE, Leave-One-Rule-Out can prune redundant text rule!
    pruned = asyncio.run(proposer.prune_obsolete_judge_rules(vlm_label="gpt-5.4"))
    assert pruned is not None
    assert all(not r.enabled for r in pruned.checklist_rules if r.rule_id == "rule_callout_surface_contact")

    rolled = archive.rollback_genome()
    assert rolled.judge_genome_id == "jgen_naive_no_cove"


def test_review_console_captures_human_judge_disagreement_and_governance_apis(tmp_path: Path) -> None:
    out_root = tmp_path / "outputs"
    sku_dir = out_root / "sku_fp_case"
    sku_dir.mkdir(parents=True)
    img_path = _make_img(sku_dir / "hero.png")
    (sku_dir / "orchestrator_result.json").write_text(
        json.dumps(
            {
                "product_key": "coupang:6561756988",
                "skill_used": "kr-coupang-hair-accessories",
                "user_prompt": "Generate hero image",
                "needs_human_review": False,  # Auto-Judge passed it!
                "reference_ledger": [{"local_path": str(SAMPLE_IMG)}],
                "task_outputs": {
                    "hero": {"path": str(img_path), "judge_archetype": "hero_multi_item"},
                    "copy_fields": {"ai_title_ko": "무광 집게핀"},
                },
            }
        ),
        encoding="utf-8",
    )

    judge_archive_root = tmp_path / "judge_archive"
    app = create_review_app(
        outputs_roots=[out_root],
        db_path=tmp_path / "mem.db",
        skills_root=REPO_ROOT / "skills",
        judge_archive_root=judge_archive_root,
    )
    with TestClient(app) as tc:
        # Human REJECTS an image that Auto-Judge passed -> captures False Positive sample automatically!
        r = tc.post(
            "/api/skus/sku_fp_case/review",
            json={"mark_approved": False, "review_note": "Background has stray artifact"},
        ).json()
        assert r["judge_calibration_sample_id"] == "rc_sku_fp_case_review_console_fp"

        samples = tc.get("/api/judge/calibration-samples").json()
        assert samples["total"] == 1
        assert samples["samples"][0]["source"] == "review_console_fp"
        assert samples["samples"][0]["gt_pass"] is False

        jg = tc.get("/api/judge/genomes").json()
        assert jg["total"] == 1
        assert jg["active_judge_genome_id"] == "jgen_baseline_v1"
