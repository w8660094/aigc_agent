from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from ..judge.image_judge import AutoJudgeEngine
from ..coupang_pack import load_coupang_product_pack
from ..judge.critics import verify_korean_text_fields
from .genome import HarnessGenome, ModelCapabilityFingerprint
from ..tools.media_gateway import ImageDeliveryCancelled, ImageDeliveryError, OpenLuxClient
from ..tools.model_router import CostAccumulator, ModelCatalogRouter
from ..schemas import KoreanAIFieldsOutput, VideoScript15s, VisualInventory
from ..sop.skill_engine import SkillPolicyGuard, SkillRegistry, ToolPolicyViolation, compose_skills


EvalSplit = Literal["dev", "regression", "holdout", "train", "all"]


class VisualProbeSpec(BaseModel):
    probe_id: str = Field(pattern=r"^[\w-][\w.-]{0,95}$")
    archetype: str
    split: Literal["dev", "regression", "holdout", "train"] = "dev"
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
    execution_errors: int = 0
    probe_outcomes: List[ProbeOutcome] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


# The six historical probes all use one product family. They are development
# examples only, never independent evidence about unseen products.
_LEGACY = json.loads(Path(__file__).with_name("legacy_hair.json").read_bytes())
GOLDEN_VISUAL_PROBES = [VisualProbeSpec.model_validate(p) for p in _LEGACY["probes"]]


def legacy_sample_paths(root: Path) -> tuple[Path, Path]:
    return root / _LEGACY["product_json"], root / _LEGACY["image"]


def legacy_inventory(image: Path) -> VisualInventory:
    return VisualInventory(anchor_image_path=str(image), **_LEGACY["visual_inventory"])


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
        platform=fact_sheet.platform,
        product_id=fact_sheet.product_id,
        ai_title_ko="테스트 상품",
        ai_title_zh="X-BG 测试商品",
        ai_summary_ko="原标题의 가벼운 상품이에요.",
        ai_selling_points_ko=["포인트 1", "포인트 2", "포인트 3"],
        ai_video_script_15s_ko=VideoScript15s(),
        ai_hero_headline_ko="특가 9,900원",
        ai_hero_subheadline_ko="데일리 상품",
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


def probe_prompt(genome: HarnessGenome, probe: VisualProbeSpec) -> str:
    """The exact scoped prompt used for both the baseline and ablation probes."""
    active = [
        # Older saved genomes contain a four-piece example in this otherwise
        # generic module. Do not copy its sample count into other product prompts.
        (c.content.replace(" (e.g. all 4 shapes)", "") if c.module_id == "crutch_multi_item_strict_count_warning"
         else c.content).strip()
        for c in genome.active_crutches(category="blueprint", archetype=probe.archetype)
        if c.content.strip() and (
            c.module_id != "crutch_verbose_visual_director_blueprint" or genome.is_verbose_blueprint_enabled()
        )
    ]
    if not active:
        return probe.prompt_template
    return probe.prompt_template + "\nHARNESS BLUEPRINT GUIDANCE:\n" + "\n".join(f"- {b}" for b in active)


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
    *,
    probes: Optional[List[VisualProbeSpec]] = None,
    visual_inventory: Optional[VisualInventory] = None,
    fixed_ocr_gate: Optional[bool] = None,
    allow_holdout: bool = False,
) -> tuple[EvalSuiteReport, ModelCapabilityFingerprint]:
    """L2 Visual Capability Fingerprinting (zero video, estimated image admission budget).

    Evaluates a candidate image model under a specific HarnessGenome across Golden Visual Probes,
    checking VLM visual fidelity, exact aspect ratio, and Track B Hangul OCR accuracy.
    """
    if split == "holdout" and allow_holdout is not True:
        raise ValueError("holdout requires an explicit final evaluation")
    if type(repeats) is not int or repeats < 1 or not math.isfinite(max_budget_usd) or max_budget_usd < 0:
        raise ValueError("Invalid repeats or probe budget")
    custom = probes is not None
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    router = router or ModelCatalogRouter()
    costs = CostAccumulator()
    fact_sheet, ref_path = load_coupang_product_pack(sample_product_json, sample_image)
    if probes is None:
        if fact_sheet.product_id != _LEGACY["product_id"]:
            raise ValueError("Custom products require explicit visual probes from a dataset")
        probes = GOLDEN_VISUAL_PROBES
        visual_inventory = visual_inventory or legacy_inventory(ref_path)
    if visual_inventory is not None:
        fact_sheet.visual_inventory = visual_inventory.model_copy(update={"anchor_image_path": str(ref_path)})
    # Keep the old names for development callers only. Never select a mixture
    # of splits, even if the low-level API is called without the dataset CLI.
    effective_split = "dev" if split in ("all", "train") else split
    selected = [
        p for p in probes
        if ("dev" if p.split == "train" else p.split) == effective_split
        and (probe_ids is None or p.probe_id in probe_ids)
    ]
    if not selected or (probe_ids is not None and {p.probe_id for p in selected} != set(probe_ids)):
        raise ValueError("Unknown or empty probe selection for this split")

    if len({p.probe_id for p in selected}) != len(selected):
        raise ValueError("Duplicate probe IDs")
    if custom and any(p.requires_multi_ref for p in selected):
        if not extra_person_anchor or not Path(extra_person_anchor).is_file() or Path(extra_person_anchor).resolve() == ref_path:
            raise ValueError("Multi-reference probes require a distinct extra reference")

    outcomes: List[ProbeOutcome] = []
    budget_exhausted = False
    execution_errors = 0
    latencies: List[float] = []
    n_repeats = repeats
    judge = AutoJudgeEngine(client, vlm_model=vlm_model, strict_evidence=custom)

    for probe in selected:
        full_prompt = probe_prompt(genome, probe)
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
            if round(costs.total_cost_usd + est_next, 12) > max_budget_usd:
                budget_exhausted = True
                break

            t_start = time.monotonic()
            suffix = "" if n_repeats == 1 else f"_r{rep_idx + 1}"
            img_out = out_root / f"{probe.probe_id}{suffix}.png"
            last_img_out = img_out
            extra_refs: List[str | Path] = []
            if probe.requires_multi_ref and extra_person_anchor and Path(extra_person_anchor).exists():
                extra_refs.append(extra_person_anchor)

            try:
                cost_before = costs.total_cost_usd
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
                try:
                    generated = await client.edit_image(**edit_kwargs)
                except (ImageDeliveryError, ImageDeliveryCancelled) as exc:
                    costs.record_image(probe.probe_id, exc.model, router)
                    raise
                metadata = generated if isinstance(generated, dict) else {}
                actual_model = metadata.get("model") or model_id
                costs.record_image(probe.probe_id, actual_model, router)
                if actual_model != model_id:
                    raise ValueError("Unexpected generation model")
                if custom and probe.requires_multi_ref and metadata.get("ref_count") != 2:
                    raise ValueError("Multi-reference generation lost an input")
                if custom and not img_out.is_file():
                    raise ValueError("Missing generation output")

                judge_res = await judge.evaluate_image(
                    reference_image_path=ref_path,
                    generated_image_path=img_out,
                    fact_sheet=fact_sheet,
                    archetype=probe.archetype,
                    expected_aspect_ratio=probe.expected_aspect_ratio,
                    expected_lines=probe.expected_lines,
                    forbid_text=(len(probe.expected_lines) == 0),
                    run_ocr_gate=genome.control_knobs.enable_track_b_ocr_gate if fixed_ocr_gate is None else fixed_ocr_gate,
                    task_goal=probe.goal,
                    acceptance_criteria=probe.acceptance_criteria,
                    user_prompt=probe.goal,
                    cost_accumulator=costs,
                    model_router=router,
                )
                if fixed_ocr_gate is not None and getattr(judge_res, "judge_model", "") not in ("", vlm_model):
                    raise ValueError("Visual judge changed during comparison")
                ar_ok = judge_res.deterministic.aspect_ratio_ok
                ocr_ok = judge_res.deterministic.ocr_ok
                issues = [f"{i.code}: {i.message}" for i in judge_res.issues]
                score = judge_res.score
                passed = judge_res.passed
                lat = round(time.monotonic() - t_start, 2)

                rep_scores.append(score)
                rep_passed.append(passed)
                rep_ar.append(ar_ok)
                rep_ocr.append(ocr_ok)
                rep_issues.extend(issues)
                rep_lat.append(lat)
                latencies.append(lat)
            except Exception as exc:
                execution_errors += 1
                lat = round(time.monotonic() - t_start, 2)
                rep_scores.append(0.0)
                rep_passed.append(False)
                rep_ar.append(False)
                rep_ocr.append(None)
                rep_issues.append(f"EXECUTION_ERROR: {type(exc).__name__}")
                rep_lat.append(lat)
                latencies.append(lat)
            finally:
                rep_cost += max(0.0, costs.total_cost_usd - cost_before)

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
                cost_usd=round(rep_cost, 12),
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
        passed=pass_rate >= 0.75 and not budget_exhausted and not execution_errors,
        execution_errors=execution_errors,
        overall_score=overall,
        compliance_pass_rate=pass_rate,
        total_cost_usd=costs.total_cost_usd,
        avg_latency_sec=avg_lat,
        budget_exhausted=budget_exhausted,
        probe_outcomes=outcomes,
    )
    return report, fp
