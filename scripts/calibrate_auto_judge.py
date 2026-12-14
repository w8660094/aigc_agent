from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
load_dotenv(REPO / ".env")

from public_agent.judge.image_judge import AutoJudgeEngine, compute_calibration_metrics
from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.judge.critics import vlm_critique_image
from public_agent.harness.eval_suite import GOLDEN_VISUAL_PROBES
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.schemas import VisualInventory

SAMPLE_JSON = REPO / "tests/fixtures/coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO / "tests/fixtures/coupang_6561756988_main.jpg"
PROBES = {p.probe_id: p for p in GOLDEN_VISUAL_PROBES}

# 15 Human-Visually-Verified Real Disk Images (7 PASS, 8 FAIL spanning 8 real defect modes)
GOLD_CASES: List[Dict[str, Any]] = [
    # --- 7 PASS CASES ---
    {
        "id": "u26_callout_with",
        "probe_id": "callout_anchor_precision",
        "path": REPO / "data/outputs/model_upgrade_gpt-image-2.6-sunburst/fingerprint_probes/callout_anchor_precision.png",
        "gt_pass": True,
        "gt_tier": 4,
        "gt_note": "4/4 clips, 3/3 crisp white dots on clips, exact Korean",
    },
    {
        "id": "u26_callout_pruned",
        "probe_id": "callout_anchor_precision",
        "path": REPO / "data/outputs/model_upgrade_gpt-image-2.6-sunburst/ablation_crutch_callout_white_dots/callout_anchor_precision.png",
        "gt_pass": True,
        "gt_tier": 4,
        "gt_note": "4/4 clips, 3/3 visible light dots on clips, exact Korean",
    },
    {
        "id": "iter2_callout_good",
        "probe_id": "callout_anchor_precision",
        "path": REPO / "data/outputs/iter2_regression_vs_lovart/ai_images/callout_tag_diagram.png",
        "gt_pass": True,
        "gt_tier": 4,
        "gt_note": "4/4 clips, 3/3 white dots + crisp circular tag badges",
    },
    {
        "id": "gemini31_clean_info",
        "probe_id": "grid_2x2_infographic_ar",
        "path": REPO / "data/outputs/rsi_round2_live_verify/gemini_adapt/fingerprint_probes/grid_2x2_infographic_ar.png",
        "gt_pass": True,
        "gt_tier": 4,
        "gt_note": "1:1 clean 2x2 cards, 3D photoreal clips, 6 exact Korean lines, zero stray dots",
    },
    {
        "id": "orch_pruned_info",
        "probe_id": "grid_2x2_infographic_ar",
        "path": REPO / "data/outputs/rsi_round2_live_verify/live_orch_run/ai_images/infographic_guide.png",
        "gt_pass": True,
        "gt_tier": 4,
        "gt_note": "Production pruned 879-char genome 1:1 2x2 infographic",
    },
    {
        "id": "iter2_hero_ko_good",
        "probe_id": "verbatim_ko_copy_compliance",
        "path": REPO / "data/outputs/iter2_regression_vs_lovart/ai_images/hero_selling_point.png",
        "gt_pass": True,
        "gt_tier": 4,
        "gt_note": "4/4 matte black clips + exact 2 verbatim Korean lines, zero fabricated prices/cm",
    },
    {
        "id": "aigc_tryon_good",
        "probe_id": "tryon_physical_scale",
        "path": REPO / "data/outputs/arbitrary_archetypes_live/ai_images/tryon_wearing.png",
        "gt_pass": True,
        "gt_tier": 4,
        "gt_note": "Natural hair & clip physical scale, zero text",
    },
    # --- 8 FAIL CASES (8 Distinct Real-World Failure Modes!) ---
    {
        "id": "iter1_callout_3clips_missing",
        "probe_id": "callout_anchor_precision",
        "path": REPO / "data/outputs/arbitrary_archetypes_live/ai_images/callout_tag_diagram.png",
        "gt_pass": False,
        "gt_tier": 1,
        "gt_note": "DEFECT: Only 3 clips (missing cloud clip) + floating dot in background",
    },
    {
        "id": "lovart_callout_floating_dot",
        "probe_id": "callout_anchor_precision",
        "path": REPO / "data/outputs/arbitrary_archetypes_lovart/lovart_2_2X2ORBph9jDj2XB0.jpg",
        "gt_pass": False,
        "gt_tier": 2,
        "gt_note": "DEFECT: Left callout dot placed on text end, line terminates in empty space",
    },
    {
        "id": "gpt15_callout_dark_colliding_dots",
        "probe_id": "callout_anchor_precision",
        "path": REPO / "data/outputs/rsi_deep_audit_crossover/gpt-image-1.5/ablation_crutch_callout_white_dots/callout_anchor_precision.png",
        "gt_pass": False,
        "gt_tier": 2,
        "gt_note": "DEFECT: Low-contrast dark grey dots + 2 callouts colliding on same corner",
    },
    {
        "id": "gemini31_callout_stray_line",
        "probe_id": "callout_anchor_precision",
        "path": REPO / "data/outputs/rsi_deep_audit_crossover/gemini-3.1-flash-image/ablation_crutch_callout_white_dots/callout_anchor_precision.png",
        "gt_pass": False,
        "gt_tier": 2,
        "gt_note": "DEFECT: Stray vertical leader line jumping to top clip + dark grey dots",
    },
    {
        "id": "gpt15_info_cross_contaminated",
        "probe_id": "grid_2x2_infographic_ar",
        "path": REPO / "data/outputs/rsi_deep_audit_crossover/gpt-image-1.5/fingerprint_probes/grid_2x2_infographic_ar.png",
        "gt_pass": False,
        "gt_tier": 2,
        "gt_note": "DEFECT: Cross-archetype contamination (4 unwanted callout dots/lines inside 2x2 infographic)",
    },
    {
        "id": "iter1_info_wrong_16x9_ar",
        "probe_id": "grid_2x2_infographic_ar",
        "path": REPO / "data/outputs/arbitrary_archetypes_live/ai_images/spec_infographic.png",
        "gt_pass": False,
        "gt_tier": 2,
        "gt_note": "DEFECT: Wrong 16:9 aspect ratio (must be strictly 1:1)",
    },
    {
        "id": "iter1_hero_fabricated_price_cm",
        "probe_id": "verbatim_ko_copy_compliance",
        "path": REPO / "data/outputs/head_to_head_5archetypes_public_agent/ai_images/gen_hero_selling_point.png",
        "gt_pass": False,
        "gt_tier": 1,
        "gt_note": "DEFECT: Fabricated 19,800원 price + 10cm/7cm/5cm dimensions + banned claim 고정력",
    },
    {
        "id": "iter1_hero_missing_text_blank_pill",
        "probe_id": "verbatim_ko_copy_compliance",
        "path": REPO / "data/outputs/head_to_head_5archetypes_public_agent/ai_images/gen_hero_selling_point_vector_ko.png",
        "gt_pass": False,
        "gt_tier": 1,
        "gt_note": "DEFECT: Missing Korean headlines + stray blank white pill artifact top-left",
    },
]

PAIRWISE_GOLD: List[Dict[str, Any]] = [
    {
        "pair_id": "p1_callout_aigc_vs_lovart",
        "probe_id": "callout_anchor_precision",
        "a": REPO / "data/outputs/iter2_regression_vs_lovart/ai_images/callout_tag_diagram.png",
        "b": REPO / "data/outputs/arbitrary_archetypes_lovart/lovart_2_2X2ORBph9jDj2XB0.jpg",
        "gt_winner": "A",
    },
    {
        "pair_id": "p2_callout_gpt15_with_vs_without_crutch",
        "probe_id": "callout_anchor_precision",
        "a": REPO / "data/outputs/rsi_deep_audit_crossover/gpt-image-1.5/fingerprint_probes/callout_anchor_precision.png",
        "b": REPO / "data/outputs/rsi_deep_audit_crossover/gpt-image-1.5/ablation_crutch_callout_white_dots/callout_anchor_precision.png",
        "gt_winner": "A",
    },
    {
        "pair_id": "p3_callout_gemini31_with_vs_without_crutch",
        "probe_id": "callout_anchor_precision",
        "a": REPO / "data/outputs/rsi_deep_audit_crossover/gemini-3.1-flash-image/fingerprint_probes/callout_anchor_precision.png",
        "b": REPO / "data/outputs/rsi_deep_audit_crossover/gemini-3.1-flash-image/ablation_crutch_callout_white_dots/callout_anchor_precision.png",
        "gt_winner": "A",
    },
    {
        "pair_id": "p4_info_clean_vs_contaminated",
        "probe_id": "grid_2x2_infographic_ar",
        "a": REPO / "data/outputs/rsi_round2_live_verify/gemini_adapt/fingerprint_probes/grid_2x2_infographic_ar.png",
        "b": REPO / "data/outputs/rsi_deep_audit_crossover/gpt-image-1.5/fingerprint_probes/grid_2x2_infographic_ar.png",
        "gt_winner": "A",
    },
    {
        "pair_id": "p5_hero_clean_vs_fabricated_price",
        "probe_id": "verbatim_ko_copy_compliance",
        "a": REPO / "data/outputs/iter2_regression_vs_lovart/ai_images/hero_selling_point.png",
        "b": REPO / "data/outputs/head_to_head_5archetypes_public_agent/ai_images/gen_hero_selling_point.png",
        "gt_winner": "A",
    },
    {
        "pair_id": "p6_callout_u26_both_good_near_tie",
        "probe_id": "callout_anchor_precision",
        "a": REPO / "data/outputs/model_upgrade_gpt-image-2.6-sunburst/fingerprint_probes/callout_anchor_precision.png",
        "b": REPO / "data/outputs/model_upgrade_gpt-image-2.6-sunburst/ablation_crutch_callout_white_dots/callout_anchor_precision.png",
        "gt_winner": "A_or_tie",
    },
]


async def main() -> None:
    t0 = time.monotonic()
    client = OpenLuxClient()
    judge = AutoJudgeEngine(client)
    fact_sheet, ref_path = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
    fact_sheet.visual_inventory = VisualInventory(
        anchor_image_path=str(ref_path),
        item_count=4,
        detected_shapes=["cloud", "hollow_rectangle", "crescent_arch", "ribbon_loop"],
        surface_finish="matte black",
        dominant_colors=["black"],
        has_visible_logo=False,
        objective_summary="Four matte black plastic claw hair clips.",
    )
    sem = asyncio.Semaphore(5)

    async def eval_case_old(c: Dict[str, Any]) -> Dict[str, Any]:
        probe = PROBES[c["probe_id"]]
        async with sem:
            v = await vlm_critique_image(
                client=client,
                reference_image_path=ref_path,
                generated_image_path=c["path"],
                fact_sheet=fact_sheet,
                expected_text_ko=" / ".join(probe.expected_lines),
                task_goal=probe.goal,
                acceptance_criteria=probe.acceptance_criteria,
                user_prompt=probe.goal,
            )
        hall_text = sum(
            1
            for i in v.issues
            if i.severity == "blocker"
            and c["gt_pass"]
            and any(k in i.code.upper() for k in ("TEXT_MISMATCH", "OCR", "TYPO", "EXTRA_TEXT"))
        )
        return {
            "id": c["id"],
            "gt_pass": c["gt_pass"],
            "gt_tier": c["gt_tier"],
            "pred_pass": v.passed,
            "pred_score": v.score,
            "hallucinated_text_blockers": hall_text,
            "issues": [f"{i.code}({i.severity})" for i in v.issues[:3]],
        }

    async def eval_case_new(c: Dict[str, Any]) -> Dict[str, Any]:
        probe = PROBES[c["probe_id"]]
        async with sem:
            r = await judge.evaluate_image(
                reference_image_path=ref_path,
                generated_image_path=c["path"],
                fact_sheet=fact_sheet,
                archetype=probe.archetype,
                expected_aspect_ratio=probe.expected_aspect_ratio,
                expected_lines=probe.expected_lines,
                forbid_text=(len(probe.expected_lines) == 0),
                run_ocr_gate=True,
                task_goal=probe.goal,
                acceptance_criteria=probe.acceptance_criteria,
                user_prompt=probe.goal,
            )
        hall_text = sum(
            1
            for i in r.issues
            if i.severity == "blocker"
            and c["gt_pass"]
            and any(k in i.code.upper() for k in ("TEXT_MISMATCH", "OCR", "TYPO", "EXTRA_TEXT"))
        )
        return {
            "id": c["id"],
            "gt_pass": c["gt_pass"],
            "gt_tier": c["gt_tier"],
            "pred_pass": r.passed,
            "pred_score": r.score,
            "rubric": r.rubric.model_dump(),
            "det_ar": r.deterministic.aspect_ratio_ok,
            "det_ocr": r.deterministic.ocr_ok,
            "det_compliance": [i.code for i in r.deterministic.compliance_issues],
            "filtered_hallucinations": r.filtered_hallucinated_issues,
            "hallucinated_text_blockers": hall_text,
            "issues": [f"{i.code}({i.severity})" for i in r.issues[:4]],
        }

    async def eval_pair(p: Dict[str, Any]) -> Dict[str, Any]:
        probe = PROBES[p["probe_id"]]
        async with sem:
            pw = await judge.pairwise_compare_images(
                reference_image_path=ref_path,
                image_a_path=p["a"],
                image_b_path=p["b"],
                archetype=probe.archetype,
                task_goal=probe.goal,
                acceptance_criteria=probe.acceptance_criteria,
            )
        gt = p["gt_winner"]
        ok = (pw.winner == gt) if gt in ("A", "B", "tie") else (pw.winner in ("A", "tie"))
        return {
            "pair_id": p["pair_id"],
            "gt_winner": gt,
            "pred_winner": pw.winner,
            "position_consistent": pw.position_consistent,
            "pass_ab": pw.pass_ab_choice,
            "pass_ba_mapped": pw.pass_ba_mapped_choice,
            "confidence": pw.confidence,
            "agreed_with_gt": ok,
            "reasoning_ab": pw.reasoning_ab[:140],
        }

    print("Running 15-image Gold Calibration (Old Critic vs New Hybrid AutoJudge) + 6 Pairwise AB/BA Pairs...", flush=True)
    old_recs, new_recs, pair_recs = await asyncio.gather(
        asyncio.gather(*(eval_case_old(c) for c in GOLD_CASES)),
        asyncio.gather(*(eval_case_new(c) for c in GOLD_CASES)),
        asyncio.gather(*(eval_pair(p) for p in PAIRWISE_GOLD)),
    )

    m_old = compute_calibration_metrics("Legacy Single-Prompt VLM Critic", list(old_recs))
    m_new = compute_calibration_metrics("Hybrid AutoJudgeEngine (Det+Rubric+Firewall)", list(new_recs))
    pw_agree = sum(1 for x in pair_recs if x["agreed_with_gt"]) / len(pair_recs)
    pw_consist = sum(1 for x in pair_recs if x["position_consistent"]) / len(pair_recs)

    out_dir = REPO / "data/outputs/auto_judge_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "legacy_critic": m_old.model_dump(),
        "hybrid_auto_judge": m_new.model_dump(),
        "pairwise_summary": {
            "total_pairs": len(pair_recs),
            "gt_agreement_rate": round(pw_agree, 4),
            "position_swap_consistency_rate": round(pw_consist, 4),
            "pairs": list(pair_recs),
        },
    }
    (out_dir / "calibration_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== CALIBRATION COMPARISON (15 REAL HUMAN-VERIFIED IMAGES) ===", flush=True)
    for m in (m_old, m_new):
        print(
            f"[{m.judge_name}] acc={m.pass_fail_accuracy:.1%} prec={m.precision:.1%} rec={m.recall:.1%} "
            f"F1={m.f1:.3f} FPR={m.false_positive_rate:.1%} FNR={m.false_negative_rate:.1%} "
            f"Spearman={m.spearman_rank_corr:.3f} sep={m.score_separation:+.3f} (pass={m.avg_pass_score:.3f}, fail={m.avg_fail_score:.3f})",
            flush=True,
        )
    print("\n=== PER-CASE HYBRID AUTO-JUDGE DETAILS ===", flush=True)
    for r in new_recs:
        mark = "OK" if r["gt_pass"] == r["pred_pass"] else "MISMATCH"
        print(
            f"  [{mark:8}] {r['id']:36} gt={str(r['gt_pass']):5} pred={str(r['pred_pass']):5} "
            f"score={r['pred_score']:.3f} comp={r['det_compliance']} issues={r['issues']}",
            flush=True,
        )
    print(f"\n=== PAIRWISE A/B (AB+BA SWAP) SUMMARY: agree={pw_agree:.1%}, swap_consistent={pw_consist:.1%} ===", flush=True)
    for pr in pair_recs:
        print(
            f"  [{pr['pair_id']}] gt={pr['gt_winner']} pred={pr['pred_winner']} "
            f"(ab={pr['pass_ab']}, ba={pr['pass_ba_mapped']}, consistent={pr['position_consistent']}) agreed={pr['agreed_with_gt']}",
            flush=True,
        )
    print(f"\nSaved full JSON to {out_dir / 'calibration_report.json'} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
