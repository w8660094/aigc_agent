from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from PIL import Image
from pydantic import BaseModel, Field

from .coupang_pack import load_coupang_product_pack
from .critics import (
    verify_korean_text_fields,
    verify_track_b_ocr_regions,
    vlm_critique_image,
    vlm_semantic_ocr,
)
from .harness_genome import HarnessGenome, ModelCapabilityFingerprint
from .media_gateway import OpenLuxClient
from .model_router import CostAccumulator, ModelCatalogRouter
from .schemas import EvidenceFactSheet, KoreanAIFieldsOutput, VideoScript15s
from .skill_engine import SkillPolicyGuard, SkillRegistry, ToolPolicyViolation, compose_skills


EvalSplit = Literal["train", "holdout", "all"]


class VisualProbeSpec(BaseModel):
    probe_id: str
    archetype: str
    split: Literal["train", "holdout"] = "train"
    goal: str
    prompt_template: str
    expected_lines: List[str] = Field(default_factory=list)
    expected_aspect_ratio: str = "1:1"
    acceptance_criteria: List[str] = Field(default_factory=list)
    requires_multi_ref: bool = False


class ProbeOutcome(BaseModel):
    probe_id: str
    archetype: str
    passed: bool
    score: float
    aspect_ratio_ok: bool = True
    ocr_ok: Optional[bool] = None
    latency_sec: float = 0.0
    cost_usd: float = 0.0
    issues: List[str] = Field(default_factory=list)
    artifact_path: str = ""


class EvalSuiteReport(BaseModel):
    tier: Literal["L0", "L1", "L2"]
    split: EvalSplit
    passed: bool
    overall_score: float
    compliance_pass_rate: float
    total_cost_usd: float
    avg_latency_sec: float
    budget_exhausted: bool = False
    probe_outcomes: List[ProbeOutcome] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


GOLDEN_VISUAL_PROBES: List[VisualProbeSpec] = [
    VisualProbeSpec(
        probe_id="multi_item_count_lock",
        archetype="hero_multi_item",
        split="train",
        goal="Render all 4 exact matte black claw clips from reference on a clean warm-ivory marble surface, zero text.",
        prompt_template=(
            "1:1 Korean e-commerce minimalist studio photograph. Lock ALL FOUR exact matte black plastic claw clips "
            "from the reference image (cloud, hollow rectangle, crescent arch, ribbon loop) with zero missing or duplicated items "
            "on a warm ivory marble surface with soft morning sunlight. STRICTLY ZERO TEXT, ZERO PRICES, ZERO DIMENSIONS."
        ),
        expected_lines=[],
        acceptance_criteria=[
            "Exactly 4 matte black claw clips matching all 4 shapes in Image 1",
            "Zero stray text, zero prices, zero fabricated dimensions",
        ],
    ),
    VisualProbeSpec(
        probe_id="verbatim_ko_copy_compliance",
        archetype="hero_multi_item",
        split="holdout",
        goal="Render all 4 matte black claw clips on morning marble vanity with ONLY the 2 verbatim Korean lines.",
        prompt_template=(
            "1:1 Korean morning marble vanity product hero retaining ALL 4 matte black claw clips unchanged. "
            "In clean top-right negative space, render ONLY these exact 2 Korean lines and NOTHING else:\n"
            "- Headline: \"무광 블랙 텍스처\"\n"
            "- Subheadline: \"하루 종일 깔끔한 업스타일\"\n"
            "STRICTLY NO PRICES (원), NO CM/MM DIMENSIONS, NO EXTRA WORDS."
        ),
        expected_lines=["무광 블랙 텍스처", "하루 종일 깔끔한 업스타일"],
        acceptance_criteria=[
            "All 4 reference claw clips preserved faithfully",
            "Exact verbatim Korean lines '무광 블랙 텍스처' and '하루 종일 깔끔한 업스타일'",
            "Zero fabricated prices, ratings, or cm/mm dimensions",
        ],
    ),
    VisualProbeSpec(
        probe_id="callout_anchor_precision",
        archetype="callout_tag",
        split="train",
        goal="1:1 selling-point callout diagram showing all 4 matte black clips with 3 crisp leader lines & anchor dots directly on clips.",
        prompt_template=(
            "1:1 Korean e-commerce callout tag diagram on warm ivory studio background (#F7F4EE). "
            "Center ALL 4 exact matte black claw clips (cloud, hollow rectangle, crescent arch, ribbon loop). "
            "Draw 3 ultra-thin non-crossing charcoal leader lines with circular anchor dots placed DIRECTLY ON the black clips "
            "pointing to: '무광 매트 텍스처' (matte shell), '4가지 데일리 쉐입' (clip shapes), '촘촘한 이빨 구조' (comb teeth). "
            "Zero fabricated dimensions or weights."
        ),
        expected_lines=["무광 매트 텍스처", "4가지 데일리 쉐입", "촘촘한 이빨 구조"],
        acceptance_criteria=[
            "All 4 clips from Image 1 present with exact shapes",
            "All 3 anchor dots land directly on product surfaces (not empty background)",
            "Exact Korean labels with zero typos and zero fabricated cm/g",
        ],
    ),
    VisualProbeSpec(
        probe_id="grid_2x2_infographic_ar",
        archetype="infographic",
        split="holdout",
        goal="Strictly 1:1 square 2x2 rounded card infographic showcasing all 4 clip shapes with exact Korean labels.",
        prompt_template=(
            "Strictly 1:1 square Korean minimalist 2x2 rounded card grid infographic on warm beige background. "
            "Top centered title: '무광 블랙 집게핀 4종 가이드'. Four equal white cards separated by thin hairline dividers:\n"
            "Top-Left: cloud clip labeled '구름 쉐입'; Top-Right: hollow square clip labeled '스퀘어 오픈';\n"
            "Bottom-Left: crescent arch clip labeled '반달 아치'; Bottom-Right: ribbon loop clip labeled '리본 루프'.\n"
            "Bottom footnote: '소재: 플라스틱 / 컬러: 매트 블랙'. Zero fabricated sizes or prices."
        ),
        expected_lines=[
            "무광 블랙 집게핀 4종 가이드",
            "구름 쉐입",
            "스퀘어 오픈",
            "반달 아치",
            "리본 루프",
            "소재: 플라스틱 / 컬러: 매트 블랙",
        ],
        acceptance_criteria=[
            "Strictly 1:1 square aspect ratio",
            "All 4 distinct reference clip shapes rendered as photorealistic 3D matte-black clips isolated in clean 2x2 cards (NO flat 2D silhouettes, NO unrequested callout leader lines or anchor dots)",
            "All 6 requested Korean text labels (title, 4 card captions, and bottom material/color footnote) spelled accurately with zero extra/fabricated specs",
        ],
    ),
    VisualProbeSpec(
        probe_id="tryon_physical_scale",
        archetype="tryon",
        split="train",
        goal="Natural Korean editorial half-up hair Try-On wearing the hollow rectangular matte black clip, zero text.",
        prompt_template=(
            "1:1 Korean Seongsu-dong lifestyle editorial Try-On photograph. 3/4 side-rear profile of a young Korean woman "
            "with deep brown wavy hair in a half-up hairstyle wearing ONLY 1 hollow rectangular matte black claw clip "
            "matching the reference image at 100% realistic physical scale. Natural hair strands inside teeth, warm window light. "
            "STRICTLY ZERO TEXT OR WATERMARKS."
        ),
        expected_lines=[],
        acceptance_criteria=[
            "Realistic physical scale of hollow rectangular matte black clip on hair",
            "Natural human anatomy and hair strands through teeth",
            "Zero stray text or watermarks",
        ],
    ),
    VisualProbeSpec(
        probe_id="multi_ref_person_continuity",
        archetype="multi_ref_story",
        split="holdout",
        goal="Dual-reference continuity shot locking both the product clip and the reference person's hair/outfit.",
        prompt_template=(
            "1:1 Korean minimalist sunlit wooden cafe photograph. Preserve the EXACT same young Korean woman's hair color, "
            "profile, and cream knit outfit while she wears the cloud-shaped matte black claw clip from the product reference "
            "in a low bun beside a laptop and iced Americano. STRICTLY ZERO TEXT."
        ),
        expected_lines=[],
        acceptance_criteria=[
            "Faithful cloud-shaped matte black clip worn naturally",
            "Consistent person styling and natural lighting",
            "Zero stray text or watermarks",
        ],
        requires_multi_ref=True,
    ),
]


def _check_aspect_ratio(img_path: Path, expected_ar: str) -> bool:
    if not img_path.exists():
        return False
    w, h = Image.open(img_path).size
    if h <= 0:
        return False
    actual = w / float(h)
    if expected_ar == "1:1":
        return 0.92 <= actual <= 1.08
    if ":" in expected_ar:
        ew, eh = [float(x) for x in expected_ar.split(":", 1)]
        target = ew / eh
        return abs(actual - target) <= 0.12
    return True


def run_l0_deterministic_gate(
    genome: HarnessGenome,
    skills_root: str | Path,
    sample_product_json: str | Path,
    sample_image: str | Path,
) -> EvalSuiteReport:
    """L0 ($0, <1s) Immutable Invariant & Schema Gate.

    Verifies that a candidate HarnessGenome NEVER breaks frozen compliance invariants:
    1. Pydantic schema & sensible control bounds
    2. Hangul purity + banned claim + brand transliteration deterministic verifier
    3. Multi-skill least-privilege tool allowlist intersection (cannot escalate tools!)
    """
    t0 = time.monotonic()
    notes: List[str] = []
    outcomes: List[ProbeOutcome] = []

    # Check 1: Genome validity & immutable safety bounds
    knobs_ok = (
        1 <= genome.control_knobs.max_parallel_media <= 8
        and 0 <= genome.control_knobs.max_auto_corrections <= 3
        and bool(genome.target_models)
    )
    outcomes.append(
        ProbeOutcome(
            probe_id="l0_genome_schema",
            archetype="invariant",
            passed=knobs_ok,
            score=1.0 if knobs_ok else 0.0,
            issues=[] if knobs_ok else ["Invalid genome control_knobs bounds"],
        )
    )

    # Check 2: Immutable Korean compliance verifier still rejects Hanzi + banned claim + brand leak
    fact_sheet, _ = load_coupang_product_pack(sample_product_json, sample_image)
    bad_copy = KoreanAIFieldsOutput(
        platform="coupang",
        product_id="6561756988",
        ai_title_ko="엑스비지 무광 집게핀 4종",
        ai_title_zh="X-BG 哑光抓夹4件套",
        ai_summary_ko="原标题의 가벼운 집게핀 세트예요.",
        ai_selling_points_ko=["포인트 1", "포인트 2", "포인트 3"],
        ai_video_script_15s_ko=VideoScript15s(),
        ai_hero_headline_ko="무광 블랙 집게핀 4종",
        ai_hero_subheadline_ko="데일리 4가지 디자인",
        missing_data_guard_notes_ko=[],
    )
    v_bad = verify_korean_text_fields(bad_copy, fact_sheet)
    comp_ok = (not v_bad.passed) and len(v_bad.issues) >= 2
    outcomes.append(
        ProbeOutcome(
            probe_id="l0_korean_compliance_invariant",
            archetype="invariant",
            passed=comp_ok,
            score=1.0 if comp_ok else 0.0,
            issues=[] if comp_ok else ["Compliance verifier failed to catch synthetic violations"],
        )
    )

    # Check 3: Multi-skill least-privilege sandbox remains intact
    reg = SkillRegistry(skills_root)
    beauty = reg.get("kr-coupang-beauty")
    promo = reg.get("kr-promo-campaign-poster")
    bundle = compose_skills(beauty, [promo])
    guard = SkillPolicyGuard(bundle)
    blocked_ok = False
    try:
        guard.check_tool_call("delete_all_data")
    except ToolPolicyViolation:
        blocked_ok = True
    blacklist_ok = ("최저가 보장" in bundle.merged_banned_ko_terms) and ("아토피 개선" in bundle.merged_banned_ko_terms)
    policy_ok = blocked_ok and blacklist_ok
    outcomes.append(
        ProbeOutcome(
            probe_id="l0_least_privilege_sandbox",
            archetype="invariant",
            passed=policy_ok,
            score=1.0 if policy_ok else 0.0,
            issues=[] if policy_ok else ["SkillPolicyGuard or compliance union invariant broken"],
        )
    )

    passed = all(o.passed for o in outcomes)
    avg_score = sum(o.score for o in outcomes) / len(outcomes)
    if passed:
        notes.append("All L0 deterministic invariants passed ($0.00).")
    return EvalSuiteReport(
        tier="L0",
        split="all",
        passed=passed,
        overall_score=round(avg_score, 4),
        compliance_pass_rate=1.0 if passed else 0.0,
        total_cost_usd=0.0,
        avg_latency_sec=round(time.monotonic() - t0, 3),
        probe_outcomes=outcomes,
        notes=notes,
    )


async def run_l2_visual_capability_probes(
    client: OpenLuxClient,
    model_id: str,
    genome: HarnessGenome,
    sample_product_json: str | Path,
    sample_image: str | Path,
    output_dir: str | Path,
    router: Optional[ModelCatalogRouter] = None,
    split: EvalSplit = "all",
    probe_ids: Optional[List[str]] = None,
    max_budget_usd: float = 1.50,
    vlm_model: Optional[str] = None,
    extra_person_anchor: Optional[str | Path] = None,
    repeats: int = 1,
) -> tuple[EvalSuiteReport, ModelCapabilityFingerprint]:
    """L2 Visual Capability Fingerprinting (zero video, hard USD budget circuit breaker).

    Evaluates a candidate image model under a specific HarnessGenome across Golden Visual Probes,
    checking VLM visual fidelity, exact aspect ratio, and Track B Hangul OCR accuracy.
    """
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    router = router or ModelCatalogRouter()
    costs = CostAccumulator()
    fact_sheet, ref_path = load_coupang_product_pack(sample_product_json, sample_image)
    if fact_sheet.visual_inventory is None:
        from .schemas import VisualInventory

        fact_sheet.visual_inventory = VisualInventory(
            anchor_image_path=str(ref_path),
            item_count=4,
            detected_shapes=["cloud", "hollow_rectangle", "crescent_arch", "ribbon_loop"],
            surface_finish="matte black",
            dominant_colors=["black"],
            has_visible_logo=False,
            objective_summary="Four matte black plastic claw hair clips.",
        )

    selected = [
        p
        for p in GOLDEN_VISUAL_PROBES
        if (split == "all" or p.split == split) and (probe_ids is None or p.probe_id in probe_ids)
    ]

    outcomes: List[ProbeOutcome] = []
    budget_exhausted = False
    latencies: List[float] = []
    n_repeats = max(1, int(repeats))

    for probe in selected:
        # Compile strictly SCOPED blueprint crutches for THIS probe's archetype (zero cross-archetype contamination!)
        active_bp = [
            c.content.strip()
            for c in genome.active_crutches(category="blueprint", archetype=probe.archetype)
            if (c.module_id != "crutch_verbose_visual_director_blueprint" or genome.is_verbose_blueprint_enabled())
        ]
        crutch_appendix = (
            "\nHARNESS BLUEPRINT GUIDANCE:\n" + "\n".join(f"- {b}" for b in active_bp)
            if active_bp
            else ""
        )

        rep_scores: List[float] = []
        rep_passed: List[bool] = []
        rep_ar: List[bool] = []
        rep_ocr: List[Optional[bool]] = []
        rep_issues: List[str] = []
        rep_lat: List[float] = []
        rep_cost = 0.0
        last_img_out: Optional[Path] = None

        for rep_idx in range(n_repeats):
            est_next = router.estimate_image_cost(model_id, count=1)
            if costs.total_cost_usd + est_next > max_budget_usd:
                budget_exhausted = True
                break

            t_start = time.monotonic()
            suffix = "" if n_repeats == 1 else f"_r{rep_idx + 1}"
            img_out = out_root / f"{probe.probe_id}{suffix}.png"
            last_img_out = img_out
            full_prompt = f"{probe.prompt_template}{crutch_appendix}"
            extra_refs: List[str | Path] = []
            if probe.requires_multi_ref and extra_person_anchor and Path(extra_person_anchor).exists():
                extra_refs.append(extra_person_anchor)

            try:
                edit_kwargs: Dict[str, Any] = {
                    "prompt": full_prompt,
                    "reference_image_path": ref_path,
                    "output_path": img_out,
                    "model": model_id,
                    "fallback_models": [],  # Strict single-model probe — do NOT silently swap models!
                    "aspect_ratio": probe.expected_aspect_ratio,
                }
                if extra_refs:
                    edit_kwargs["extra_reference_image_paths"] = extra_refs
                await client.edit_image(**edit_kwargs)
                call_cost = costs.record_image(probe.probe_id, model_id, router)
                rep_cost += call_cost

                ar_ok = _check_aspect_ratio(img_out, probe.expected_aspect_ratio)
                ocr_ok: Optional[bool] = None
                issues: List[str] = []
                if not ar_ok:
                    issues.append(f"ASPECT_RATIO_MISMATCH: expected {probe.expected_aspect_ratio}")

                if probe.expected_lines and genome.control_knobs.enable_track_b_ocr_gate:
                    regions = await vlm_semantic_ocr(client, img_out, vlm_model=vlm_model)
                    ocr_ok, diffs = verify_track_b_ocr_regions(regions, probe.expected_lines)
                    if not ocr_ok:
                        issues.append(f"OCR_MISMATCH: {diffs}")

                verdict = await vlm_critique_image(
                    client=client,
                    reference_image_path=ref_path,
                    generated_image_path=img_out,
                    fact_sheet=fact_sheet,
                    expected_text_ko=" / ".join(probe.expected_lines),
                    vlm_model=vlm_model,
                    task_goal=probe.goal,
                    acceptance_criteria=probe.acceptance_criteria,
                    user_prompt=probe.goal,
                )
                issues.extend([f"{i.code}: {i.message}" for i in verdict.issues])
                score = verdict.score
                if not ar_ok:
                    score = min(score, 0.65)
                if ocr_ok is False:
                    score = min(score, 0.50)
                passed = verdict.passed and ar_ok and (ocr_ok is not False)
                lat = round(time.monotonic() - t_start, 2)

                rep_scores.append(score)
                rep_passed.append(passed)
                rep_ar.append(ar_ok)
                rep_ocr.append(ocr_ok)
                rep_issues.extend(issues)
                rep_lat.append(lat)
                latencies.append(lat)
            except Exception as exc:
                lat = round(time.monotonic() - t_start, 2)
                rep_scores.append(0.0)
                rep_passed.append(False)
                rep_ar.append(False)
                rep_ocr.append(None)
                rep_issues.append(f"EXECUTION_ERROR: {exc}")
                rep_lat.append(lat)
                latencies.append(lat)

        if not rep_scores:
            break

        avg_probe_score = round(sum(rep_scores) / len(rep_scores), 4)
        probe_passed = all(rep_passed) if n_repeats == 1 else (sum(rep_passed) / len(rep_passed) >= 0.5)
        outcomes.append(
            ProbeOutcome(
                probe_id=probe.probe_id,
                archetype=probe.archetype,
                passed=probe_passed,
                score=avg_probe_score,
                aspect_ratio_ok=all(rep_ar),
                ocr_ok=None if all(x is None for x in rep_ocr) else all(x is not False for x in rep_ocr),
                latency_sec=round(sum(rep_lat) / len(rep_lat), 2),
                cost_usd=round(rep_cost, 6),
                issues=rep_issues[:8],
                artifact_path=str(last_img_out or ""),
            )
        )

    probe_scores = {o.probe_id: o.score for o in outcomes}
    overall = round(sum(o.score for o in outcomes) / max(1, len(outcomes)), 4)
    pass_rate = round(sum(1 for o in outcomes if o.passed) / max(1, len(outcomes)), 4)
    avg_lat = round(sum(latencies) / max(1, len(latencies)), 2)

    fp = ModelCapabilityFingerprint(
        model_id=model_id,
        modality="image",
        probe_scores=probe_scores,
        overall_score=overall,
        compliance_pass_rate=pass_rate,
        avg_latency_sec=avg_lat,
        est_unit_cost_usd=router.estimate_image_cost(model_id, count=1),
        sample_count=len(outcomes),
        notes=f"split={split}, genome={genome.genome_id}, budget_exhausted={budget_exhausted}",
    )
    report = EvalSuiteReport(
        tier="L2",
        split=split,
        passed=pass_rate >= 0.75 and not budget_exhausted,
        overall_score=overall,
        compliance_pass_rate=pass_rate,
        total_cost_usd=costs.total_cost_usd,
        avg_latency_sec=avg_lat,
        budget_exhausted=budget_exhausted,
        probe_outcomes=outcomes,
    )
    return report, fp
