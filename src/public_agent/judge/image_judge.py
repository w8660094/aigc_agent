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
from .operators import (
    JudgeCostTier,
    JudgeExecutionContext,
    JudgeOperatorHandler,
    JudgeOperatorOutput,
    JudgeOperatorRegistry,
    JudgeOperatorSpec,
)
from ..tools.media_gateway import OpenLuxClient, encode_image_data_uri, metered_chat_json
from ..schemas import CriticIssue, CriticVerdict, EvidenceFactSheet
from ..sop.spec import VisualEvalSpec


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
        "- Each callout must point to its own distinct, semantically matching product feature (never collapsing two callouts onto the same corner or drawing stray lines jumping across unrelated items).\n"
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
    """Structured output of the Pluggable Hybrid AutoJudgeEngine."""

    archetype: str
    passed: bool
    score: float
    rubric: RubricScores
    deterministic: DeterministicImageChecks
    issues: List[CriticIssue] = Field(default_factory=list)
    filtered_hallucinated_issues: List[str] = Field(default_factory=list)
    suggested_fix: str = ""
    judge_model: str = ""
    vetoed_by: List[str] = Field(default_factory=list)
    short_circuited_by: Optional[str] = None
    operator_outputs: List[JudgeOperatorOutput] = Field(default_factory=list)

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


def _parse_critic_issue_safe(raw: Dict[str, Any], default_field: str = "visual") -> CriticIssue:
    sev_raw = str(raw.get("severity") or "blocker").strip().lower()
    severity = "warning" if sev_raw == "warning" else "blocker"
    code = str(raw.get("code") or "JUDGE_ISSUE").strip() or "JUDGE_ISSUE"
    field = str(raw.get("field") or default_field).strip() or default_field
    message = str(raw.get("message") or code).strip()
    evidence = str(raw["evidence"]) if raw.get("evidence") is not None else None
    return CriticIssue(code=code, severity=severity, field=field, message=message, evidence=evidence)  # type: ignore[arg-type]


def check_aspect_ratio_strict(img_path: Path, expected_ar: str) -> Tuple[bool, int, int, bool]:
    if not img_path.exists() or not img_path.is_file():
        return False, 0, 0, False
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            stat = ImageStat.Stat(rgb)
            var_ok = (sum(stat.stddev) / max(1, len(stat.stddev))) > 5.0
    except Exception:
        return False, 0, 0, False
    if w < 256 or h < 256 or h <= 0:
        return False, w, h, var_ok
    actual = w / float(h)
    if expected_ar == "1:1":
        return (0.92 <= actual <= 1.08), w, h, var_ok
    if ":" in expected_ar:
        try:
            ew, eh = [float(x) for x in expected_ar.split(":", 1)]
            if ew <= 0.0 or eh <= 0.0:
                return True, w, h, var_ok
            target = ew / eh
            return (abs(actual - target) <= 0.12), w, h, var_ok
        except ValueError:
            return True, w, h, var_ok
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


def compute_weighted_rubric_score(
    rubric: RubricScores,
    archetype: str,
    custom_weights: Optional[Dict[str, Dict[str, float]]] = None,
) -> float:
    dims = (
        "subject_fidelity",
        "archetype_execution",
        "layout_and_composition",
        "cleanliness_and_zero_contamination",
        "commercial_polish",
    )
    cand = (custom_weights or {}).get(archetype)
    use_custom = (
        isinstance(cand, dict)
        and bool(cand)
        and all(float(v) >= 0.0 for v in cand.values())
        and any(k in cand for k in dims)
        and abs(sum(float(cand.get(k, 0.0)) for k in dims) - 1.0) <= 0.05
    )
    weights = cand if use_custom else ARCHETYPE_WEIGHTS.get(archetype, ARCHETYPE_WEIGHTS["default"])
    assert weights is not None
    w_sf = float(weights.get("subject_fidelity", 0.0 if use_custom else 0.25))
    w_ae = float(weights.get("archetype_execution", 0.0 if use_custom else 0.25))
    w_lc = float(weights.get("layout_and_composition", 0.0 if use_custom else 0.20))
    w_cz = float(weights.get("cleanliness_and_zero_contamination", 0.0 if use_custom else 0.20))
    w_cp = float(weights.get("commercial_polish", 0.0 if use_custom else 0.10))
    w_sum = max(1e-6, w_sf + w_ae + w_lc + w_cz + w_cp)
    total = (
        rubric.subject_fidelity * w_sf
        + rubric.archetype_execution * w_ae
        + rubric.layout_and_composition * w_lc
        + rubric.cleanliness_and_zero_contamination * w_cz
        + rubric.commercial_polish * w_cp
    )
    return round(max(0.0, min(1.0, total / (5.0 * w_sum))), 4)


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
    """Production Pluggable Hybrid Auto-Judge built on JudgeOperatorRegistry.

    Built-in cost-tiered operators (L0 -> L1 -> L2):
    1. `op_integrity_and_ar` (L0 hard_veto, immutable, short-circuits on corrupt image)
    2. `op_ocr_compliance_firewall` (L2 hard_veto, immutable, authoritative OCR + compliance regex)
    3. `op_vlm_rubric_and_cove` (L2 weighted_scorer, archetype-weighted 5-dim rubric + CoVe callout check)

    Supports runtime hot-plugging of arbitrary custom operators (`register_operator`, `register_hard_veto`)
    such as NSFW veto, CLIP/DINOv2 product similarity, FaceID lock, or custom business rules, plus
    position-bias-debiased Pairwise A/B Tournament Judging (`pairwise_compare_images`).
    """

    def __init__(
        self,
        client: OpenLuxClient,
        vlm_model: Optional[str] = None,
        registry: Optional[JudgeOperatorRegistry] = None,
        *,
        strict_evidence: bool = False,
    ) -> None:
        self.strict_evidence = strict_evidence
        self.client = client
        self.vlm_model = vlm_model
        self.registry = registry or JudgeOperatorRegistry()
        self._ocr_cache: Dict[str, List[Dict[str, str]]] = {}
        if not self.registry.list_operators(include_disabled=True):
            self._register_builtin_operators()

    def register_operator(self, spec: JudgeOperatorSpec, handler: JudgeOperatorHandler) -> None:
        """Register any custom Judge operator (hard_veto, weighted_scorer, advisory, or tiebreaker)."""
        self.registry.register_operator(spec, handler)

    def register_hard_veto(
        self,
        operator_id: str,
        handler: JudgeOperatorHandler,
        *,
        description: str = "",
        cost_tier: JudgeCostTier = "L0_deterministic",
        applies_to_archetypes: Optional[List[str]] = None,
        fail_score_cap: float = 0.0,
        short_circuit: bool = True,
        immutable: bool = False,
        est_cost_usd: float = 0.0,
    ) -> None:
        """Register a one-vote-veto operator (e.g., NSFW, copyright logo, face ID, SKU count lock)."""
        self.registry.register_hard_veto(
            operator_id,
            handler,
            description=description,
            cost_tier=cost_tier,
            applies_to_archetypes=applies_to_archetypes,
            fail_score_cap=fail_score_cap,
            short_circuit=short_circuit,
            immutable=immutable,
            est_cost_usd=est_cost_usd,
        )

    def _register_builtin_operators(self) -> None:
        self.registry.register_operator(
            JudgeOperatorSpec(
                operator_id="op_integrity_and_ar",
                description="Deterministic file integrity, resolution, pixel variance & strict aspect-ratio hard veto.",
                role="hard_veto",
                cost_tier="L0_deterministic",
                fail_score_cap=0.60,
                short_circuit=False,  # Short-circuits dynamically only when file is corrupt/unreadable
                immutable=True,
                est_cost_usd=0.0,
            ),
            self._op_integrity_and_ar,
        )
        self.registry.register_operator(
            JudgeOperatorSpec(
                operator_id="op_ocr_compliance_firewall",
                description="Authoritative OCR verbatim check + deterministic visual copy compliance firewall (price/cm/Hanzi/banned terms).",
                role="hard_veto",
                cost_tier="L2_vlm",
                fail_score_cap=0.50,
                short_circuit=False,
                immutable=True,
                est_cost_usd=0.002,
            ),
            self._op_ocr_compliance_firewall,
        )
        self.registry.register_operator(
            JudgeOperatorSpec(
                operator_id="op_vlm_rubric_and_cove",
                description="Archetype-specialized 5-dim Rubric VLM scorer + Callout CoVe spatial verifier.",
                role="weighted_scorer",
                cost_tier="L2_vlm",
                weight=1.0,
                fail_score_cap=0.72,
                immutable=False,
                est_cost_usd=0.004,
            ),
            self._op_vlm_rubric_and_cove,
        )

    async def _op_integrity_and_ar(self, ctx: JudgeExecutionContext) -> JudgeOperatorOutput:
        ar_ok, w, h, var_ok = check_aspect_ratio_strict(ctx.generated_image_path, ctx.expected_aspect_ratio)
        det = DeterministicImageChecks(
            file_ok=ctx.generated_image_path.exists() and w >= 256 and h >= 256,
            width=w,
            height=h,
            aspect_ratio_ok=ar_ok,
            pixel_variance_ok=var_ok,
        )
        ctx.shared["deterministic"] = det
        issues: List[CriticIssue] = []
        if not det.file_ok:
            issues.append(
                CriticIssue(
                    code="CORRUPT_OR_BLANK_IMAGE",
                    severity="blocker",
                    field="image",
                    message=f"Generated image invalid or unreadable (size={w}x{h}).",
                )
            )
            return JudgeOperatorOutput(
                operator_id="op_integrity_and_ar",
                role="hard_veto",
                cost_tier="L0_deterministic",
                passed=False,
                veto_triggered=True,
                fail_score_cap=0.0,
                short_circuit_triggered=True,
                issues=issues,
            )
        if not det.pixel_variance_ok:
            issues.append(
                CriticIssue(
                    code="LOW_PIXEL_VARIANCE",
                    severity="warning",
                    field="image",
                    message=f"Generated image has near-zero pixel variance (size={w}x{h}); possible blank canvas.",
                )
            )
        if not ar_ok:
            issues.append(
                CriticIssue(
                    code="ASPECT_RATIO_MISMATCH",
                    severity="blocker",
                    field="aspect_ratio",
                    message=f"Expected aspect ratio {ctx.expected_aspect_ratio}, got {w}x{h}.",
                )
            )
            return JudgeOperatorOutput(
                operator_id="op_integrity_and_ar",
                role="hard_veto",
                cost_tier="L0_deterministic",
                passed=False,
                veto_triggered=True,
                fail_score_cap=0.60,
                issues=issues,
            )
        return JudgeOperatorOutput(
            operator_id="op_integrity_and_ar",
            role="hard_veto",
            cost_tier="L0_deterministic",
            passed=True,
            issues=issues,
        )

    async def _op_ocr_compliance_firewall(self, ctx: JudgeExecutionContext) -> JudgeOperatorOutput:
        det: DeterministicImageChecks = ctx.shared.setdefault("deterministic", DeterministicImageChecks())
        if not (
            ctx.run_ocr_gate
            and det.file_ok
            and ctx.generated_image_path.is_file()
            and (ctx.expected_lines or ctx.forbid_text)
        ):
            return JudgeOperatorOutput(
                operator_id="op_ocr_compliance_firewall",
                role="hard_veto",
                cost_tier="L2_vlm",
                passed=True,
            )

        st = ctx.generated_image_path.stat()
        cache_key = f"{ctx.generated_image_path}:{st.st_mtime_ns}:{st.st_size}"
        if cache_key in self._ocr_cache:
            regions = list(self._ocr_cache[cache_key])
        else:
            regions = await vlm_semantic_ocr(
                ctx.client,
                ctx.generated_image_path,
                vlm_model=ctx.vlm_model,
                cost_accumulator=ctx.cost_accumulator,
                model_router=ctx.model_router,
                strict_response=self.strict_evidence,
            )
            if len(self._ocr_cache) >= 256:
                self._ocr_cache.pop(next(iter(self._ocr_cache)))
            self._ocr_cache[cache_key] = list(regions)
        det.ocr_checked = True
        det.ocr_regions = regions
        issues: List[CriticIssue] = []

        if ctx.expected_lines:
            ocr_ok, diffs = verify_track_b_ocr_regions(regions, ctx.expected_lines)
            det.ocr_ok = ocr_ok
            det.ocr_diffs = diffs
            if not ocr_ok:
                missing = [d["new_text"] for d in diffs if d.get("old_text") == "(missing text)"]
                code = "MISSING_TEXT" if len(missing) == len(ctx.expected_lines) else "OCR_TEXT_MISMATCH"
                issues.append(
                    CriticIssue(
                        code=code,
                        severity="blocker",
                        field="ocr_text",
                        message=f"Deterministic OCR mismatch against expected lines: {diffs[:3]}",
                    )
                )

        comp_issues = check_ocr_visual_compliance(
            regions, ctx.fact_sheet, expected_lines=ctx.expected_lines, forbid_text=ctx.forbid_text
        )
        det.compliance_issues = comp_issues
        issues.extend(comp_issues)

        veto = bool(comp_issues) or (det.ocr_ok is False)
        cap: Optional[float] = None
        if comp_issues:
            cap = 0.35
        elif det.ocr_ok is False:
            cap = 0.50

        return JudgeOperatorOutput(
            operator_id="op_ocr_compliance_firewall",
            role="hard_veto",
            cost_tier="L2_vlm",
            passed=not veto,
            veto_triggered=veto,
            fail_score_cap=cap,
            issues=issues,
        )

    async def _op_vlm_rubric_and_cove(self, ctx: JudgeExecutionContext) -> JudgeOperatorOutput:
        det: DeterministicImageChecks = ctx.shared.setdefault("deterministic", DeterministicImageChecks())
        ref_uri = encode_image_data_uri(ctx.reference_image_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        gen_uri = encode_image_data_uri(ctx.generated_image_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        expected_count = ctx.fact_sheet.visual_inventory.item_count if ctx.fact_sheet.visual_inventory else None
        checklist = ARCHETYPE_CHECKLISTS.get(ctx.archetype, ARCHETYPE_CHECKLISTS["hero_multi_item"])
        criteria_list = list(ctx.acceptance_criteria)
        sop_veto_block = ""
        if ctx.sop_visual_spec is not None:
            for c in ctx.sop_visual_spec.rubric_criteria:
                if c and c not in criteria_list:
                    criteria_list.append(c)
            if ctx.sop_visual_spec.visual_hard_vetoes:
                sop_veto_block = (
                    "\nBUSINESS SOP VISUAL HARD VETOES (if ANY is violated, emit a blocker issue and score `archetype_execution` or `cleanliness_and_zero_contamination` <= 2):\n"
                    + "\n".join(f"- {v}" for v in ctx.sop_visual_spec.visual_hard_vetoes)
                    + "\n"
                )
        criteria_block = (
            "\n".join(f"- {c}" for c in criteria_list)
            or "- Faithful subject & clean commercial composition"
        )

        ocr_note = (
            f"DETERMINISTIC OCR STATUS: already verified ocr_ok={det.ocr_ok}, compliance_violations={len(det.compliance_issues)}. "
            "If ocr_ok=True and compliance_violations=0, DO NOT emit false TEXT_MISMATCH blockers; focus strictly on VISUAL geometry, anchor-dot contrast/placement, layout, and contamination!"
            if det.ocr_checked
            else "No deterministic OCR pre-check ran; inspect visible text carefully if text was requested or forbidden."
        )

        use_cove = ctx.archetype == "callout_tag"
        callout_schema_ext = (
            ', "callout_checks": [{"label": str, "dot_at_text_end_instead_of_product": bool, '
            '"dot_touches_product_surface": bool, "dot_high_contrast": bool, "distinct_target": bool}]'
            if use_cove
            else ""
        )
        callout_verify_rule = (
            "\nFOR CALLOUT TAG DIAGRAMS: First inspect EVERY individual callout leader line one by one and fill `callout_checks` strictly! "
            "If a dot is drawn near the text label instead of ON the product, or if the line ends in empty background space even 10px away from the product edge, "
            "you MUST set `dot_touches_product_surface: false` and `archetype_execution <= 2`.\n"
            if use_cove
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
            f"{sop_veto_block}"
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
            f"ARCHETYPE: {ctx.archetype}\n"
            f"USER REQUEST: {ctx.user_prompt[:350]}\n"
            f"TASK GOAL: {ctx.task_goal or 'High-fidelity commercial e-commerce design'}\n"
            f"ACCEPTANCE CRITERIA:\n{criteria_block}\n"
            f"Reference Product: {ctx.fact_sheet.title_raw} (expected item count if multi-item: {expected_count})\n"
            f"Expected Text Lines: {json.dumps(ctx.expected_lines, ensure_ascii=False)} (forbid_text={ctx.forbid_text})\n"
        )

        res, _ = await metered_chat_json(
            ctx.client, f"image_judge_{ctx.archetype}", ctx.cost_accumulator, ctx.model_router,
            model=ctx.vlm_model,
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
        d = res["data"] if isinstance(res.get("data"), dict) else {}
        ctx.shared["judge_model"] = str(res.get("model") or "")
        img_dims = (
            "subject_fidelity",
            "archetype_execution",
            "layout_and_composition",
            "cleanliness_and_zero_contamination",
            "commercial_polish",
        )
        r_raw = d.get("rubric")
        if self.strict_evidence:
            # Validate after metering. Filling in missing scores would bias a paired experiment.
            RubricScores.model_validate(r_raw, strict=True)
            if type(d.get("visual_passed")) is not bool or not isinstance(d.get("issues"), list):
                raise ValueError("Invalid visual judge response")
        if not isinstance(r_raw, dict) or not any(k in r_raw for k in img_dims):
            if any(k in d for k in img_dims):
                r_raw = d
            else:
                invalid_rubric = RubricScores(
                    subject_fidelity=0,
                    archetype_execution=0,
                    layout_and_composition=0,
                    cleanliness_and_zero_contamination=0,
                    commercial_polish=0,
                )
                ctx.shared["rubric"] = invalid_rubric
                ctx.shared["filtered_hallucinations"] = []
                return JudgeOperatorOutput(
                    operator_id="op_vlm_rubric_and_cove",
                    role="weighted_scorer",
                    cost_tier="L2_vlm",
                    passed=False,
                    score=0.0,
                    fail_score_cap=0.0,
                    issues=[
                        CriticIssue(
                            code="INVALID_JUDGE_RUBRIC_JSON",
                            severity="blocker",
                            field="rubric",
                            message="VLM judge response omitted required 5-dim 'rubric' object.",
                        )
                    ],
                    suggested_fix="Retry visual judge evaluation with strict 5-dim rubric JSON schema.",
                )

        rubric = RubricScores(
            subject_fidelity=max(0, min(5, int(r_raw.get("subject_fidelity", 3)))),
            archetype_execution=max(0, min(5, int(r_raw.get("archetype_execution", 3)))),
            layout_and_composition=max(0, min(5, int(r_raw.get("layout_and_composition", 3)))),
            cleanliness_and_zero_contamination=max(
                0, min(5, int(r_raw.get("cleanliness_and_zero_contamination", 3)))
            ),
            commercial_polish=max(0, min(5, int(r_raw.get("commercial_polish", 3)))),
        )

        filtered_hallucinations: List[str] = []
        vlm_issues: List[CriticIssue] = []
        for raw_iss in d.get("issues") or []:
            if not isinstance(raw_iss, dict):
                continue
            iss = _parse_critic_issue_safe(raw_iss, default_field="visual")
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
        if use_cove and isinstance(d.get("callout_checks"), list):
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
                    rubric.archetype_execution = min(
                        rubric.archetype_execution, max(3, rubric.archetype_execution - 1)
                    )
                    vlm_issues.append(
                        CriticIssue(
                            code="COVE_DOT_CONTRAST_SOFT",
                            severity="warning",
                            field=lbl,
                            message=f"CoVe noted softer anchor dot contrast on '{lbl}' (still on product surface).",
                        )
                    )

        ctx.shared["rubric"] = rubric
        ctx.shared["filtered_hallucinations"] = filtered_hallucinations

        sop_custom_weights: Optional[Dict[str, Dict[str, float]]] = None
        if (
            ctx.sop_visual_spec is not None
            and ctx.sop_visual_spec.rubric_weights
            and abs(sum(ctx.sop_visual_spec.rubric_weights.values()) - 1.0) <= 0.05
        ):
            sop_custom_weights = {ctx.archetype: ctx.sop_visual_spec.rubric_weights}

        score = compute_weighted_rubric_score(rubric, ctx.archetype, custom_weights=sop_custom_weights)
        has_vlm_blocker = any(i.severity == "blocker" for i in vlm_issues)
        rubric_hard_fail = (
            rubric.subject_fidelity <= 2
            or rubric.archetype_execution <= 2
            or rubric.cleanliness_and_zero_contamination <= 2
        )
        blank_fail = not det.pixel_variance_ok

        passed = (not has_vlm_blocker) and (not rubric_hard_fail) and (not blank_fail)
        if self.strict_evidence and not d["visual_passed"]:
            passed = False
        fail_cap: Optional[float] = None
        if blank_fail:
            score = 0.0
            fail_cap = 0.0
        elif not passed:
            score = min(score, 0.72)
            fail_cap = 0.72

        return JudgeOperatorOutput(
            operator_id="op_vlm_rubric_and_cove",
            role="weighted_scorer",
            cost_tier="L2_vlm",
            passed=passed,
            score=round(score, 4),
            fail_score_cap=fail_cap,
            issues=vlm_issues,
            suggested_fix=str(d.get("suggested_fix") or ""),
            metadata={"rubric": rubric.model_dump(), "use_cove": use_cove},
        )

    async def evaluate_image(
        self,
        reference_image_path: str | Path,
        generated_image_path: str | Path,
        fact_sheet: EvidenceFactSheet,
        archetype: str = "default",
        expected_aspect_ratio: Optional[str] = None,
        expected_lines: Optional[List[str]] = None,
        forbid_text: bool = False,
        run_ocr_gate: bool = True,
        task_goal: str = "",
        acceptance_criteria: Optional[List[str]] = None,
        user_prompt: str = "",
        sop_visual_spec: Optional[VisualEvalSpec] = None,
        cost_accumulator: Optional[Any] = None,
        model_router: Optional[Any] = None,
    ) -> AutoJudgeResult:
        eff_ar = (
            expected_aspect_ratio
            or (sop_visual_spec.required_aspect_ratio if sop_visual_spec and sop_visual_spec.required_aspect_ratio else None)
            or "1:1"
        )
        pass_threshold = sop_visual_spec.pass_score_threshold if sop_visual_spec else 0.78
        ctx = JudgeExecutionContext(
            reference_image_path=Path(reference_image_path),
            generated_image_path=Path(generated_image_path),
            fact_sheet=fact_sheet,
            archetype=archetype,
            expected_aspect_ratio=eff_ar,
            expected_lines=expected_lines,
            forbid_text=forbid_text,
            run_ocr_gate=run_ocr_gate,
            task_goal=task_goal,
            acceptance_criteria=acceptance_criteria,
            user_prompt=user_prompt,
            client=self.client,
            vlm_model=self.vlm_model,
            sop_visual_spec=sop_visual_spec,
            cost_accumulator=cost_accumulator,
            model_router=model_router,
        )
        pipe = await self.registry.run_pipeline(ctx, pass_score_threshold=pass_threshold)
        det: DeterministicImageChecks = ctx.shared.get("deterministic") or DeterministicImageChecks()
        rubric: RubricScores = ctx.shared.get("rubric") or RubricScores(
            subject_fidelity=0,
            archetype_execution=0,
            layout_and_composition=0,
            cleanliness_and_zero_contamination=0,
            commercial_polish=0,
        )
        return AutoJudgeResult(
            archetype=archetype,
            passed=pipe.passed,
            score=pipe.score,
            rubric=rubric,
            deterministic=det,
            issues=pipe.issues,
            filtered_hallucinated_issues=list(ctx.shared.get("filtered_hallucinations") or []),
            suggested_fix=pipe.suggested_fix,
            judge_model=str(ctx.shared.get("judge_model") or ""),
            vetoed_by=pipe.vetoed_by,
            short_circuited_by=pipe.short_circuited_by,
            operator_outputs=pipe.operator_outputs,
        )

    async def pairwise_compare_images(
        self,
        reference_image_path: str | Path,
        image_a_path: str | Path,
        image_b_path: str | Path,
        archetype: str,
        task_goal: str,
        acceptance_criteria: Optional[List[str]] = None,
        cost_accumulator: Optional[Any] = None,
        model_router: Optional[Any] = None,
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

        async def _request(left_uri: str, right_uri: str) -> Dict[str, Any]:
            return await self.client.chat_json(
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

        async def _single_pass(left_uri: str, right_uri: str) -> Dict[str, Any]:
            try:
                res = await _request(left_uri, right_uri)
            except Exception as exc:
                # A decoding failure can still carry a billable completion.
                usage = getattr(exc, "usage", None)
                if isinstance(usage, dict) and usage and cost_accumulator is not None and model_router is not None:
                    cost_accumulator.record_llm(
                        f"image_pairwise_{archetype}", getattr(exc, "model", None) or self.vlm_model or "",
                        usage, model_router,
                    )
                raise
            if cost_accumulator is not None and model_router is not None:
                cost_accumulator.record_llm(
                    f"image_pairwise_{archetype}", res.get("model") or self.vlm_model or "",
                    res.get("usage") or {}, model_router,
                )
            return res

        # Settle both calls so a failed comparison cannot hide its sibling's cost.
        results = await asyncio.gather(
            _single_pass(uri_a, uri_b),
            _single_pass(uri_b, uri_a),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        res_ab, res_ba = results

        def _winner(data: Dict[str, Any], left: str, right: str) -> str:
            choice = str(data.get("winner", "")).strip().upper()
            if choice not in ("LEFT", "RIGHT", "TIE"):
                raise ValueError("Missing or invalid pairwise image winner")
            return {"LEFT": left, "RIGHT": right, "TIE": "tie"}[choice]

        d_ab = res_ab["data"] if isinstance(res_ab.get("data"), dict) else {}
        d_ba = res_ba["data"] if isinstance(res_ba.get("data"), dict) else {}
        c_ab = _winner(d_ab, "A", "B")
        c_ba = _winner(d_ba, "B", "A")
        consistent = c_ab == c_ba
        winner: Literal["A", "B", "tie"] = c_ab if consistent else "tie"

        def _safe_conf(raw_val: Any) -> float:
            try:
                v = float(raw_val)
            except (TypeError, ValueError):
                return 0.7
            if 1.0 < v <= 100.0:
                v /= 100.0
            return max(0.0, min(1.0, v))

        conf = (
            round((_safe_conf(d_ab.get("confidence", 0.7)) + _safe_conf(d_ba.get("confidence", 0.7))) / 2.0, 3)
            if consistent
            else 0.0
        )
        return PairwiseJudgeResult(
            winner=winner,
            position_consistent=consistent,
            pass_ab_choice=c_ab,
            pass_ba_mapped_choice=c_ba,
            confidence=conf,
            reasoning_ab=str(d_ab.get("reasoning") or ""),
            reasoning_ba=str(d_ba.get("reasoning") or ""),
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
