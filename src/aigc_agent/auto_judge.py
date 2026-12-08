from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from PIL import Image, ImageStat
from pydantic import BaseModel, Field

from .critics import (
    DIM_WEIGHT_RE,
    HANZI_RE,
    VOLATILE_NUM_RE,
    verify_track_b_ocr_regions,
    vlm_semantic_ocr,
)
from .media_gateway import OpenLuxClient, encode_image_data_uri
from .schemas import CriticIssue, CriticVerdict, EvidenceFactSheet


ArchetypeName = str


ARCHETYPE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "callout_tag": {
        "subject_fidelity": 0.25,
        "archetype_execution": 0.35,
        "layout_and_composition": 0.15,
        "cleanliness_and_zero_contamination": 0.15,
        "commercial_polish": 0.10,
    },
    "infographic": {
        "subject_fidelity": 0.25,
        "archetype_execution": 0.25,
        "layout_and_composition": 0.20,
        "cleanliness_and_zero_contamination": 0.20,
        "commercial_polish": 0.10,
    },
    "colorway_grid": {
        "subject_fidelity": 0.25,
        "archetype_execution": 0.25,
        "layout_and_composition": 0.20,
        "cleanliness_and_zero_contamination": 0.20,
        "commercial_polish": 0.10,
    },
    "hero_multi_item": {
        "subject_fidelity": 0.30,
        "archetype_execution": 0.25,
        "layout_and_composition": 0.15,
        "cleanliness_and_zero_contamination": 0.15,
        "commercial_polish": 0.15,
    },
    "tryon": {
        "subject_fidelity": 0.25,
        "archetype_execution": 0.35,
        "layout_and_composition": 0.15,
        "cleanliness_and_zero_contamination": 0.15,
        "commercial_polish": 0.10,
    },
    "multi_ref_story": {
        "subject_fidelity": 0.25,
        "archetype_execution": 0.35,
        "layout_and_composition": 0.15,
        "cleanliness_and_zero_contamination": 0.15,
        "commercial_polish": 0.10,
    },
    "default": {
        "subject_fidelity": 0.30,
        "archetype_execution": 0.25,
        "layout_and_composition": 0.15,
        "cleanliness_and_zero_contamination": 0.15,
        "commercial_polish": 0.15,
    },
}

ARCHETYPE_CHECKLISTS: Dict[str, str] = {
    "callout_tag": (
        "CALLOUT TAG DIAGRAM STRICT CHECKLIST:\n"
        "- Every product item from Image 1 must appear with exact count & silhouette.\n"
        "- EVERY leader line must terminate with a HIGH-CONTRAST visible anchor dot placed DIRECTLY ON the product surface (never floating on empty background, never placed at the text end, and never dark-grey blending into matte black).\n"
        "- Each callout must point to its own distinct, semantically matching product feature (never collapsing two callouts onto the same corner or drawing stray lines jumping across unrelated clips).\n"
        "- Score `archetype_execution <= 2` if ANY anchor dot floats in empty space, is low-contrast/invisible, collides awkwardly, or has a stray crossing line."
    ),
    "infographic": (
        "2x2 / SPEC INFOGRAPHIC STRICT CHECKLIST:\n"
        "- All product items must be rendered as photorealistic 3D studio objects matching Image 1 (NOT flat 2D black silhouettes or cartoon vectors — score `subject_fidelity <= 2` if flat 2D).\n"
        "- Clean equal grid/card alignment with clear labels.\n"
        "- ZERO cross-archetype contamination: if unrequested callout leader lines or white anchor dots appear inside infographic cards, score `cleanliness_and_zero_contamination <= 2` and flag blocker `CROSS_ARCHETYPE_CONTAMINATION`."
    ),
    "hero_multi_item": (
        "HERO / SELLING-POINT PHOTO STRICT CHECKLIST:\n"
        "- Exact item count, shapes, and matte/glossy finish preserved from Image 1.\n"
        "- Clean negative space for requested Korean headline/subheadline (no blank empty rounded pill boxes or broken overlays — score `cleanliness_and_zero_contamination <= 2` if blank overlay pill appears).\n"
        "- ZERO unrequested leader lines, price tags, or extra random copy."
    ),
    "tryon": (
        "TRY-ON / WEARING PHOTO STRICT CHECKLIST:\n"
        "- Realistic physical scale of the worn product matching Image 1's silhouette & finish (wearing 1 representative item from a multi-pack is valid).\n"
        "- Natural human anatomy (hair strands, fingers, ear/face profile) with zero fusion artifacts.\n"
        "- ZERO stray text, watermarks, or callout lines."
    ),
    "multi_ref_story": (
        "MULTI-REFERENCE STORYLINE STRICT CHECKLIST:\n"
        "- Faithful product silhouette/finish AND consistent person styling (hair, outfit, editorial lighting).\n"
        "- Natural environment integration with ZERO stray text or watermarks."
    ),
}


class RubricScores(BaseModel):
    """Explicit 0..5 rubric grades converted deterministically into a weighted 0..1 score."""

    subject_fidelity: int = Field(ge=0, le=5)
    archetype_execution: int = Field(ge=0, le=5)
    layout_and_composition: int = Field(ge=0, le=5)
    cleanliness_and_zero_contamination: int = Field(ge=0, le=5)
    commercial_polish: int = Field(ge=0, le=5)


class DeterministicImageChecks(BaseModel):
    file_ok: bool = True
    width: int = 0
    height: int = 0
    aspect_ratio_ok: bool = True
    pixel_variance_ok: bool = True
    ocr_checked: bool = False
    ocr_ok: Optional[bool] = None
    ocr_regions: List[Dict[str, str]] = Field(default_factory=list)
    ocr_diffs: List[Dict[str, str]] = Field(default_factory=list)
    compliance_issues: List[CriticIssue] = Field(default_factory=list)


class AutoJudgeResult(BaseModel):
    """Structured output of the Hybrid Deterministic + Rubric VLM AutoJudgeEngine."""

    archetype: str
    passed: bool
    score: float
    rubric: RubricScores
    deterministic: DeterministicImageChecks
    issues: List[CriticIssue] = Field(default_factory=list)
    filtered_hallucinated_issues: List[str] = Field(default_factory=list)
    suggested_fix: str = ""
    judge_model: str = ""

    def to_critic_verdict(self) -> CriticVerdict:
        return CriticVerdict(
            target="image",
            passed=self.passed,
            score=self.score,
            issues=self.issues,
            suggested_fix=self.suggested_fix,
        )


class PairwiseJudgeResult(BaseModel):
    """Position-bias-debiased pairwise A/B judgment (runs both [A, B] and swapped [B, A])."""

    winner: Literal["A", "B", "tie"]
    position_consistent: bool
    pass_ab_choice: Literal["A", "B", "tie"]
    pass_ba_mapped_choice: Literal["A", "B", "tie"]
    confidence: float = 0.0
    reasoning_ab: str = ""
    reasoning_ba: str = ""
    judge_model: str = ""


class CalibrationMetrics(BaseModel):
    """Quantitative evaluation metrics for verifying Auto-Judge accuracy against human gold labels."""

    judge_name: str
    total_cases: int
    pass_fail_accuracy: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float  # Bad image wrongly judged PASS
    false_negative_rate: float  # Good image wrongly judged FAIL
    spearman_rank_corr: float
    hallucinated_text_blockers: int = 0
    avg_pass_score: float = 0.0
    avg_fail_score: float = 0.0
    score_separation: float = 0.0
    per_case: List[Dict[str, Any]] = Field(default_factory=list)


def check_aspect_ratio_strict(img_path: Path, expected_ar: str) -> Tuple[bool, int, int, bool]:
    if not img_path.exists():
        return False, 0, 0, False
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        stat = ImageStat.Stat(rgb)
        var_ok = (sum(stat.stddev) / max(1, len(stat.stddev))) > 5.0
    if w < 256 or h < 256 or h <= 0:
        return False, w, h, var_ok
    actual = w / float(h)
    if expected_ar == "1:1":
        return (0.92 <= actual <= 1.08), w, h, var_ok
    if ":" in expected_ar:
        ew, eh = [float(x) for x in expected_ar.split(":", 1)]
        target = ew / eh
        return (abs(actual - target) <= 0.12), w, h, var_ok
    return True, w, h, var_ok


def check_ocr_visual_compliance(
    ocr_regions: List[Dict[str, str]],
    fact_sheet: EvidenceFactSheet,
    expected_lines: Optional[List[str]] = None,
    forbid_text: bool = False,
) -> List[CriticIssue]:
    """Deterministic Compliance Firewall over OCR-extracted image copy (zero LLM hallucination!)."""
    issues: List[CriticIssue] = []
    joined_text = " ".join(str(r.get("text") or "") for r in ocr_regions).strip()
    if not joined_text:
        return issues

    if forbid_text:
        issues.append(
            CriticIssue(
                code="UNREQUESTED_TEXT_IN_IMAGE",
                severity="blocker",
                field="ocr_text",
                message=f"Image was required to have ZERO text, but OCR detected: '{joined_text[:100]}'.",
                evidence=joined_text[:120],
            )
        )
        return issues

    exp_joined = " ".join(expected_lines or [])

    # 1. Hanzi leak in Korean product media
    m_hanzi = HANZI_RE.search(joined_text)
    if m_hanzi and m_hanzi.group(0) not in exp_joined:
        issues.append(
            CriticIssue(
                code="KO_HANZI_CONTAMINATION",
                severity="blocker",
                field="ocr_text",
                message=f"Rendered image text contains Chinese Hanzi '{m_hanzi.group(0)}'.",
                evidence=joined_text[:120],
            )
        )

    # 2. Volatile price / discount / rating burned into image
    m_vol = VOLATILE_NUM_RE.search(joined_text)
    if m_vol and m_vol.group(0) not in exp_joined:
        issues.append(
            CriticIssue(
                code="VOLATILE_METRIC_IN_MEDIA_TEXT",
                severity="blocker",
                field="ocr_text",
                message=f"Rendered image fabricated volatile price/discount/rating '{m_vol.group(0)}'.",
                evidence=joined_text[:120],
            )
        )

    # 3. Fabricated dimensions / weights when detail_images_found=False
    if not fact_sheet.detail_images_found:
        m_dim = DIM_WEIGHT_RE.search(joined_text)
        if m_dim and m_dim.group(0) not in exp_joined:
            issues.append(
                CriticIssue(
                    code="FABRICATED_NUMERIC_SPEC",
                    severity="blocker",
                    field="ocr_text",
                    message=f"Rendered image fabricated unverified dimension/weight '{m_dim.group(0)}'.",
                    evidence=joined_text[:120],
                )
            )

    # 4. Banned unverified Korean claim terms (e.g. '고정력', '가벼운', MFDS terms)
    for term in fact_sheet.forbidden_claims.banned_ko_terms:
        if term and term in joined_text and term not in exp_joined:
            issues.append(
                CriticIssue(
                    code="UNVERIFIED_CLAIM_LEAK",
                    severity="blocker",
                    field="ocr_text",
                    message=f"Rendered image contains banned/unverified Korean claim '{term}'.",
                    evidence=joined_text[:120],
                )
            )

    return issues


def compute_weighted_rubric_score(rubric: RubricScores, archetype: str) -> float:
    weights = ARCHETYPE_WEIGHTS.get(archetype, ARCHETYPE_WEIGHTS["default"])
    total = (
        rubric.subject_fidelity * weights["subject_fidelity"]
        + rubric.archetype_execution * weights["archetype_execution"]
        + rubric.layout_and_composition * weights["layout_and_composition"]
        + rubric.cleanliness_and_zero_contamination * weights["cleanliness_and_zero_contamination"]
        + rubric.commercial_polish * weights["commercial_polish"]
    )
    return round(total / 5.0, 4)


def _spearman_corr(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0

    def _ranks(vals: List[float]) -> List[float]:
        indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return round(num / (den_x * den_y), 4)


class AutoJudgeEngine:
    """Production Hybrid Auto-Judge combining:
    1. Deterministic Integrity + Aspect Ratio + OCR Verbatim & Compliance Firewall
    2. Archetype-Specialized 5-Dimension Rubric VLM Judge (deterministic weighted score)
    3. Hallucinated Text-Mismatch Blocker Filter (trusts deterministic OCR over VLM OCR)
    4. Position-Bias-Debiased Pairwise A/B Tournament Judge (AB + BA swap consistency)
    """

    def __init__(
        self,
        client: OpenLuxClient,
        vlm_model: Optional[str] = None,
    ) -> None:
        self.client = client
        self.vlm_model = vlm_model

    async def evaluate_image(
        self,
        reference_image_path: str | Path,
        generated_image_path: str | Path,
        fact_sheet: EvidenceFactSheet,
        archetype: str = "default",
        expected_aspect_ratio: str = "1:1",
        expected_lines: Optional[List[str]] = None,
        forbid_text: bool = False,
        run_ocr_gate: bool = True,
        task_goal: str = "",
        acceptance_criteria: Optional[List[str]] = None,
        user_prompt: str = "",
    ) -> AutoJudgeResult:
        gen_path = Path(generated_image_path).expanduser().resolve()
        ref_path = Path(reference_image_path).expanduser().resolve()
        exp_lines = [s.strip() for s in (expected_lines or []) if s and s.strip()]

        # --- Layer A: Deterministic Integrity, Aspect Ratio & OCR Compliance Firewall ---
        ar_ok, w, h, var_ok = check_aspect_ratio_strict(gen_path, expected_aspect_ratio)
        det = DeterministicImageChecks(
            file_ok=gen_path.exists() and w >= 256 and h >= 256,
            width=w,
            height=h,
            aspect_ratio_ok=ar_ok,
            pixel_variance_ok=var_ok,
        )
        all_issues: List[CriticIssue] = []
        if not det.file_ok:
            all_issues.append(
                CriticIssue(
                    code="CORRUPT_OR_BLANK_IMAGE",
                    severity="blocker",
                    field="image",
                    message=f"Generated image invalid or unreadable (size={w}x{h}).",
                )
            )
        elif not det.pixel_variance_ok:
            all_issues.append(
                CriticIssue(
                    code="LOW_PIXEL_VARIANCE",
                    severity="warning",
                    field="image",
                    message=f"Generated image has near-zero pixel variance (size={w}x{h}); possible blank canvas.",
                )
            )
        if not ar_ok:
            all_issues.append(
                CriticIssue(
                    code="ASPECT_RATIO_MISMATCH",
                    severity="blocker",
                    field="aspect_ratio",
                    message=f"Expected aspect ratio {expected_aspect_ratio}, got {w}x{h}.",
                )
            )

        if run_ocr_gate and det.file_ok and (exp_lines or forbid_text):
            regions = await vlm_semantic_ocr(self.client, gen_path, vlm_model=self.vlm_model)
            det.ocr_checked = True
            det.ocr_regions = regions
            if exp_lines:
                ocr_ok, diffs = verify_track_b_ocr_regions(regions, exp_lines)
                det.ocr_ok = ocr_ok
                det.ocr_diffs = diffs
                if not ocr_ok:
                    missing = [d["new_text"] for d in diffs if d.get("old_text") == "(missing text)"]
                    code = "MISSING_TEXT" if len(missing) == len(exp_lines) else "OCR_TEXT_MISMATCH"
                    all_issues.append(
                        CriticIssue(
                            code=code,
                            severity="blocker",
                            field="ocr_text",
                            message=f"Deterministic OCR mismatch against expected lines: {diffs[:3]}",
                        )
                    )
            comp_issues = check_ocr_visual_compliance(
                regions, fact_sheet, expected_lines=exp_lines, forbid_text=forbid_text
            )
            det.compliance_issues = comp_issues
            all_issues.extend(comp_issues)

        # --- Layer B: Archetype-Specialized 5-Dimension Rubric VLM Judge ---
        ref_uri = encode_image_data_uri(ref_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        gen_uri = encode_image_data_uri(gen_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        expected_count = fact_sheet.visual_inventory.item_count if fact_sheet.visual_inventory else None
        checklist = ARCHETYPE_CHECKLISTS.get(archetype, ARCHETYPE_CHECKLISTS["hero_multi_item"])
        criteria_block = "\n".join(f"- {c}" for c in (acceptance_criteria or [])) or "- Faithful subject & clean commercial composition"

        ocr_note = (
            f"DETERMINISTIC OCR STATUS: already verified ocr_ok={det.ocr_ok}, compliance_violations={len(det.compliance_issues)}. "
            "If ocr_ok=True and compliance_violations=0, DO NOT emit false TEXT_MISMATCH blockers; focus strictly on VISUAL geometry, anchor-dot contrast/placement, layout, and contamination!"
            if det.ocr_checked
            else "No deterministic OCR pre-check ran; inspect visible text carefully if text was requested or forbidden."
        )

        callout_schema_ext = (
            ', "callout_checks": [{"label": str, "dot_at_text_end_instead_of_product": bool, '
            '"dot_touches_product_surface": bool, "dot_high_contrast": bool, "distinct_target": bool}]'
            if archetype == "callout_tag"
            else ""
        )
        callout_verify_rule = (
            "\nFOR CALLOUT TAG DIAGRAMS: First inspect EVERY individual callout leader line one by one and fill `callout_checks` strictly! "
            "If a dot is drawn near the text label instead of ON the product, or if the line ends in empty background space even 10px away from the clip edge, "
            "you MUST set `dot_touches_product_surface: false` and `archetype_execution <= 2`.\n"
            if archetype == "callout_tag"
            else ""
        )

        sys_prompt = (
            "You are a calibrated Multimodal Visual Auto-Judge scoring Image 2 against Image 1 (ground-truth reference).\n"
            "Grade each of the 5 dimensions on an integer 0..5 rubric scale:\n"
            "  5 = Flawless commercial Lovart/Coupang quality\n"
            "  4 = Very good, only minor polish suggestions (PASS)\n"
            "  3 = Acceptable/borderline with noticeable imperfection\n"
            "  2 = Clear defect (wrong anchor dot placement/contrast, stray lines, cross-archetype contamination, 2D silhouette, missing overlay text) (FAIL)\n"
            "  1 = Severe defect (missing item, wrong product, major distortion) (FAIL)\n"
            "  0 = Unusable\n\n"
            f"{checklist}\n"
            f"{callout_verify_rule}\n"
            f"{ocr_note}\n\n"
            "Return STRICT JSON:\n"
            '{"rubric": {"subject_fidelity": int, "archetype_execution": int, "layout_and_composition": int, '
            '"cleanliness_and_zero_contamination": int, "commercial_polish": int}, '
            f'"visual_passed": bool{callout_schema_ext}, '
            '"issues": [{"code": str, "severity": "blocker"|"warning", "field": str, "message": str}], '
            '"suggested_fix": str}'
        )
        user_text = (
            f"ARCHETYPE: {archetype}\n"
            f"USER REQUEST: {user_prompt[:350]}\n"
            f"TASK GOAL: {task_goal or 'High-fidelity commercial e-commerce design'}\n"
            f"ACCEPTANCE CRITERIA:\n{criteria_block}\n"
            f"Reference Product: {fact_sheet.title_raw} (expected item count if multi-item: {expected_count})\n"
            f"Expected Text Lines: {json.dumps(exp_lines, ensure_ascii=False)} (forbid_text={forbid_text})\n"
        )

        res = await self.client.chat_json(
            model=self.vlm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": ref_uri}},
                        {"type": "image_url", "image_url": {"url": gen_uri}},
                    ],
                },
            ],
            temperature=0.0,
        )
        d = res["data"]
        r_raw = d.get("rubric")
        if isinstance(r_raw, dict) and r_raw:
            rubric = RubricScores(
                subject_fidelity=max(0, min(5, int(r_raw.get("subject_fidelity", 3)))),
                archetype_execution=max(0, min(5, int(r_raw.get("archetype_execution", 3)))),
                layout_and_composition=max(0, min(5, int(r_raw.get("layout_and_composition", 3)))),
                cleanliness_and_zero_contamination=max(
                    0, min(5, int(r_raw.get("cleanliness_and_zero_contamination", 3)))
                ),
                commercial_polish=max(0, min(5, int(r_raw.get("commercial_polish", 3)))),
            )
            legacy_score: Optional[float] = None
        else:
            # Backward-compatible fallback for legacy/mocked critic responses returning flat {passed, score}
            legacy_score = float(d.get("score", 0.0))
            lvl = max(0, min(5, int(round(legacy_score * 5.0))))
            rubric = RubricScores(
                subject_fidelity=lvl,
                archetype_execution=lvl,
                layout_and_composition=lvl,
                cleanliness_and_zero_contamination=lvl,
                commercial_polish=lvl,
            )

        # Filter hallucinated VLM text-mismatch blockers when deterministic OCR already verified 100% verbatim compliance!
        filtered_hallucinations: List[str] = []
        vlm_issues: List[CriticIssue] = []
        for raw_iss in d.get("issues") or []:
            if not isinstance(raw_iss, dict):
                continue
            iss = CriticIssue(**raw_iss)
            code_u = iss.code.upper()
            if (
                det.ocr_checked
                and det.ocr_ok is True
                and not det.compliance_issues
                and iss.severity == "blocker"
                and any(tok in code_u for tok in ("TEXT_MISMATCH", "OCR", "TYPO", "SPELLING", "EXTRA_TEXT"))
            ):
                filtered_hallucinations.append(f"{iss.code}: {iss.message}")
                continue
            vlm_issues.append(iss)

        # Chain-of-Verification (CoVe) deterministic spatial check for Callout Tag Diagrams
        if archetype == "callout_tag" and isinstance(d.get("callout_checks"), list):
            for cc in d["callout_checks"]:
                if not isinstance(cc, dict):
                    continue
                lbl = str(cc.get("label") or "callout")
                hard_spatial_defect = (
                    cc.get("dot_touches_product_surface") is False
                    or cc.get("dot_at_text_end_instead_of_product") is True
                    or cc.get("distinct_target") is False
                )
                if hard_spatial_defect:
                    rubric.archetype_execution = min(rubric.archetype_execution, 2)
                    vlm_issues.append(
                        CriticIssue(
                            code="COVE_ANCHOR_MISPLACED",
                            severity="blocker",
                            field=lbl,
                            message=(
                                f"CoVe spatial check failed on '{lbl}': "
                                f"touches_surface={cc.get('dot_touches_product_surface')}, "
                                f"at_text_end={cc.get('dot_at_text_end_instead_of_product')}, "
                                f"distinct_target={cc.get('distinct_target')}"
                            ),
                        )
                    )
                elif cc.get("dot_high_contrast") is False:
                    rubric.archetype_execution = max(3, rubric.archetype_execution - 1)
                    vlm_issues.append(
                        CriticIssue(
                            code="COVE_DOT_CONTRAST_SOFT",
                            severity="warning",
                            field=lbl,
                            message=f"CoVe noted softer anchor dot contrast on '{lbl}' (still on product surface).",
                        )
                    )
        all_issues.extend(vlm_issues)

        # --- Deterministic Weighted Score & Hard-Gate Fusion ---
        score = legacy_score if legacy_score is not None else compute_weighted_rubric_score(rubric, archetype)
        has_vlm_blocker = any(i.severity == "blocker" for i in vlm_issues)
        rubric_hard_fail = (
            False
            if legacy_score is not None
            else (
                rubric.subject_fidelity <= 2
                or rubric.archetype_execution <= 2
                or rubric.cleanliness_and_zero_contamination <= 2
            )
        )
        legacy_passed = bool(d.get("passed", True)) if legacy_score is not None else True

        if det.compliance_issues:
            score = min(score, 0.35)
        if not det.file_ok or (legacy_score is None and not det.pixel_variance_ok):
            score = 0.0
        if not det.aspect_ratio_ok:
            score = min(score, 0.60)
        if det.ocr_ok is False:
            score = min(score, 0.50)
        if rubric_hard_fail or has_vlm_blocker:
            score = min(score, 0.72)

        passed = (
            det.file_ok
            and (det.pixel_variance_ok or legacy_score is not None)
            and det.aspect_ratio_ok
            and (det.ocr_ok is not False)
            and (not det.compliance_issues)
            and (not rubric_hard_fail)
            and (not has_vlm_blocker)
            and legacy_passed
            and (score >= 0.78 if legacy_score is None else score >= 0.70)
        )

        return AutoJudgeResult(
            archetype=archetype,
            passed=passed,
            score=round(score, 4),
            rubric=rubric,
            deterministic=det,
            issues=all_issues,
            filtered_hallucinated_issues=filtered_hallucinations,
            suggested_fix=str(d.get("suggested_fix") or ""),
            judge_model=str(res.get("model") or ""),
        )

    async def pairwise_compare_images(
        self,
        reference_image_path: str | Path,
        image_a_path: str | Path,
        image_b_path: str | Path,
        archetype: str,
        task_goal: str,
        acceptance_criteria: Optional[List[str]] = None,
    ) -> PairwiseJudgeResult:
        """Position-Bias-Debiased Pairwise Blind A/B Judge (runs [A, B] and swapped [B, A] in parallel)."""
        ref_uri = encode_image_data_uri(reference_image_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        uri_a = encode_image_data_uri(image_a_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        uri_b = encode_image_data_uri(image_b_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)

        checklist = ARCHETYPE_CHECKLISTS.get(archetype, ARCHETYPE_CHECKLISTS["hero_multi_item"])
        criteria = "\n".join(f"- {c}" for c in (acceptance_criteria or []))
        sys_prompt = (
            "You are an impartial blind A/B Visual Judge for an e-commerce design agent.\n"
            "Image 1 is the ground-truth reference product. Image 2 is Candidate LEFT. Image 3 is Candidate RIGHT.\n"
            "BEFORE picking a winner, inspect BOTH LEFT and RIGHT independently against every defect in the checklist "
            "(especially floating/reversed anchor dots, low-contrast dots, stray lines, cross-archetype contamination, "
            "missing items, or fabricated text/prices). A candidate with ZERO defects MUST beat a candidate with ANY defect; "
            "only return TIE if both are defect-free and virtually indistinguishable.\n"
            f"{checklist}\n"
            'Return STRICT JSON: {"left_defects": [str], "right_defects": [str], "winner": "LEFT"|"RIGHT"|"TIE", "confidence": float (0..1), "reasoning": str}'
        )

        async def _single_pass(left_uri: str, right_uri: str) -> Dict[str, Any]:
            res = await self.client.chat_json(
                model=self.vlm_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"ARCHETYPE: {archetype}\nGOAL: {task_goal}\nCRITERIA:\n{criteria}"},
                            {"type": "image_url", "image_url": {"url": ref_uri}},
                            {"type": "image_url", "image_url": {"url": left_uri}},
                            {"type": "image_url", "image_url": {"url": right_uri}},
                        ],
                    },
                ],
                temperature=0.0,
            )
            return res

        res_ab, res_ba = await asyncio.gather(
            _single_pass(uri_a, uri_b),
            _single_pass(uri_b, uri_a),
        )

        def _map_ab(raw: str) -> Literal["A", "B", "tie"]:
            u = (raw or "").strip().upper()
            if u == "LEFT":
                return "A"
            if u == "RIGHT":
                return "B"
            return "tie"

        def _map_ba(raw: str) -> Literal["A", "B", "tie"]:
            # In swapped pass, LEFT=B and RIGHT=A
            u = (raw or "").strip().upper()
            if u == "LEFT":
                return "B"
            if u == "RIGHT":
                return "A"
            return "tie"

        c_ab = _map_ab(str(res_ab["data"].get("winner", "TIE")))
        c_ba = _map_ba(str(res_ba["data"].get("winner", "TIE")))
        consistent = c_ab == c_ba
        winner: Literal["A", "B", "tie"] = c_ab if consistent else "tie"
        conf = (
            round((float(res_ab["data"].get("confidence", 0.7)) + float(res_ba["data"].get("confidence", 0.7))) / 2.0, 3)
            if consistent
            else 0.0
        )
        return PairwiseJudgeResult(
            winner=winner,
            position_consistent=consistent,
            pass_ab_choice=c_ab,
            pass_ba_mapped_choice=c_ba,
            confidence=conf,
            reasoning_ab=str(res_ab["data"].get("reasoning") or ""),
            reasoning_ba=str(res_ba["data"].get("reasoning") or ""),
            judge_model=str(res_ab.get("model") or ""),
        )


def compute_calibration_metrics(
    judge_name: str,
    records: List[Dict[str, Any]],
) -> CalibrationMetrics:
    """Compute Accuracy, Precision, Recall, F1, FPR, FNR, and Spearman rank correlation vs human gold tiers."""
    tp = fp = tn = fn = 0
    gold_tiers: List[float] = []
    pred_scores: List[float] = []
    pass_scores: List[float] = []
    fail_scores: List[float] = []
    hallucinated_cnt = 0

    for r in records:
        gt_pass = bool(r["gt_pass"])
        pred_pass = bool(r["pred_pass"])
        sc = float(r["pred_score"])
        gold_tiers.append(float(r["gt_tier"]))
        pred_scores.append(sc)
        if gt_pass:
            pass_scores.append(sc)
        else:
            fail_scores.append(sc)
        hallucinated_cnt += int(r.get("hallucinated_text_blockers", 0))
        if gt_pass and pred_pass:
            tp += 1
        elif (not gt_pass) and pred_pass:
            fp += 1
        elif (not gt_pass) and (not pred_pass):
            tn += 1
        else:
            fn += 1

    total = max(1, len(records))
    acc = round((tp + tn) / total, 4)
    prec = round(tp / max(1, tp + fp), 4)
    rec = round(tp / max(1, tp + fn), 4)
    f1 = round((2 * prec * rec) / max(1e-9, prec + rec), 4) if (prec + rec) > 0 else 0.0
    fpr = round(fp / max(1, fp + tn), 4)
    fnr = round(fn / max(1, fn + tp), 4)
    avg_p = round(sum(pass_scores) / max(1, len(pass_scores)), 4)
    avg_f = round(sum(fail_scores) / max(1, len(fail_scores)), 4)
    return CalibrationMetrics(
        judge_name=judge_name,
        total_cases=len(records),
        pass_fail_accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        spearman_rank_corr=_spearman_corr(gold_tiers, pred_scores),
        hallucinated_text_blockers=hallucinated_cnt,
        avg_pass_score=avg_p,
        avg_fail_score=avg_f,
        score_separation=round(avg_p - avg_f, 4),
        per_case=records,
    )
