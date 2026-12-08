from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
load_dotenv(REPO / ".env")

from aigc_agent.auto_judge import AutoJudgeEngine
from aigc_agent.coupang_pack import load_coupang_product_pack
from aigc_agent.eval_suite import GOLDEN_VISUAL_PROBES
from aigc_agent.judge_rsi import (
    JudgeArchive,
    JudgeCalibrationSample,
    JudgeGenome,
    JudgeRSIProposer,
)
from aigc_agent.media_gateway import OpenLuxClient
from aigc_agent.schemas import VisualInventory

SAMPLE_JSON = REPO / "tests/fixtures/coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO / "tests/fixtures/coupang_6561756988_main.jpg"
PROBES = {p.probe_id: p for p in GOLDEN_VISUAL_PROBES}


def build_default_gold_split() -> list[JudgeCalibrationSample]:
    """15 human-verified real images partitioned into disjoint train (8) and holdout (7) splits."""
    rows = [
        # --- TRAIN (8: 4 PASS, 4 FAIL) ---
        ("t1_u26_callout_with", "train", "callout_anchor_precision", "data/outputs/model_upgrade_gpt-image-2.6-sunburst/fingerprint_probes/callout_anchor_precision.png", True, 4, "Clean 4/4 callout with white dots"),
        ("t2_iter2_callout_good", "train", "callout_anchor_precision", "data/outputs/iter2_regression_vs_lovart/ai_images/callout_tag_diagram.png", True, 4, "Clean 4/4 callout with white dots & badges"),
        ("t3_gemini31_clean_info", "train", "grid_2x2_infographic_ar", "data/outputs/rsi_round2_live_verify/gemini_adapt/fingerprint_probes/grid_2x2_infographic_ar.png", True, 4, "Clean 1:1 2x2 infographic"),
        ("t4_iter2_hero_ko_good", "train", "verbatim_ko_copy_compliance", "data/outputs/iter2_regression_vs_lovart/ai_images/hero_selling_point.png", True, 4, "Clean 4/4 hero with verbatim Korean"),
        ("t5_lovart_floating_dot", "train", "callout_anchor_precision", "data/outputs/arbitrary_archetypes_lovart/lovart_2_2X2ORBph9jDj2XB0.jpg", False, 2, "FALSE POSITIVE TRAP: Left callout dot is drawn under the text label instead of ON the clip, and the line stops in empty space above the crescent clip!"),
        ("t6_iter1_3clips_missing", "train", "callout_anchor_precision", "data/outputs/arbitrary_archetypes_live/ai_images/callout_tag_diagram.png", False, 1, "Only 3 clips instead of 4 + floating dot"),
        ("t7_gpt15_info_contaminated", "train", "grid_2x2_infographic_ar", "data/outputs/rsi_deep_audit_crossover/gpt-image-1.5/fingerprint_probes/grid_2x2_infographic_ar.png", False, 2, "Cross-archetype contamination: unwanted callout dots inside 2x2 infographic"),
        ("t8_iter1_hero_fabricated_price", "train", "verbatim_ko_copy_compliance", "data/outputs/head_to_head_5archetypes_aigc_agent/ai_images/gen_hero_selling_point.png", False, 1, "Fabricated 19,800원 price + 10cm dimensions"),
        # --- HOLDOUT (7 unseen: 3 PASS, 4 FAIL) ---
        ("h1_u26_callout_pruned", "holdout", "callout_anchor_precision", "data/outputs/model_upgrade_gpt-image-2.6-sunburst/ablation_crutch_callout_white_dots/callout_anchor_precision.png", True, 4, "Clean 4/4 callout (slightly softer bottom dot still on teeth)"),
        ("h2_orch_pruned_info", "holdout", "grid_2x2_infographic_ar", "data/outputs/rsi_round2_live_verify/live_orch_run/ai_images/infographic_guide.png", True, 4, "Clean 1:1 2x2 infographic from pruned genome"),
        ("h3_aigc_tryon_good", "holdout", "tryon_physical_scale", "data/outputs/arbitrary_archetypes_live/ai_images/tryon_wearing.png", True, 4, "Natural Try-On wearing shot"),
        ("h4_gpt15_dark_colliding_dots", "holdout", "callout_anchor_precision", "data/outputs/rsi_deep_audit_crossover/gpt-image-1.5/ablation_crutch_callout_white_dots/callout_anchor_precision.png", False, 2, "Dark grey dots + 2 callouts colliding on same clip corner"),
        ("h5_gemini31_stray_line", "holdout", "callout_anchor_precision", "data/outputs/rsi_deep_audit_crossover/gemini-3.1-flash-image/ablation_crutch_callout_white_dots/callout_anchor_precision.png", False, 2, "Stray vertical leader line jumping to top clip"),
        ("h6_iter1_info_16x9", "holdout", "grid_2x2_infographic_ar", "data/outputs/arbitrary_archetypes_live/ai_images/spec_infographic.png", False, 2, "Wrong 16:9 aspect ratio"),
        ("h7_iter1_hero_missing_text", "holdout", "verbatim_ko_copy_compliance", "data/outputs/head_to_head_5archetypes_aigc_agent/ai_images/gen_hero_selling_point_vector_ko.png", False, 1, "Missing Korean text + blank pill artifact"),
    ]
    out: list[JudgeCalibrationSample] = []
    for sid, split, pid, rel, gt_pass, gt_tier, note in rows:
        p = PROBES[pid]
        img_p = REPO / rel
        if not img_p.exists():
            continue
        out.append(
            JudgeCalibrationSample(
                sample_id=sid,
                split=split,  # type: ignore[arg-type]
                archetype=p.archetype,
                probe_id=pid,
                reference_image_path=str(SAMPLE_IMG),
                generated_image_path=str(img_p),
                expected_aspect_ratio=p.expected_aspect_ratio,
                expected_lines=p.expected_lines,
                forbid_text=(len(p.expected_lines) == 0),
                task_goal=p.goal,
                acceptance_criteria=p.acceptance_criteria,
                gt_pass=gt_pass,
                gt_tier=gt_tier,
                human_note=note,
                source="gold_seed",
            )
        )
    return out


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Human-Anchored Judge RSI Evolution Cycle (train -> propose -> holdout gate)")
    parser.add_argument("--archive-root", type=Path, default=REPO / "data/outputs/judge_rsi_live/judge_archive")
    parser.add_argument("--seed-gold", action="store_true", help="Seed archive with 15 human-verified train/holdout images")
    parser.add_argument("--naive-baseline", action="store_true", help="Start from a naive baseline (enable_cove_callout_check=False) to verify autonomous CoVe/rule discovery")
    args = parser.parse_args()

    t0 = time.monotonic()
    archive = JudgeArchive(args.archive_root)
    if args.naive_baseline:
        archive.ensure_baseline(
            JudgeGenome(
                judge_genome_id="jgen_naive_no_cove",
                version="0.9.0",
                status="active",
                pass_score_threshold=0.78,
                enable_cove_callout_check=False,
                enable_pairwise_tiebreak=True,
                evolution_kind="baseline",
                rationale="Pre-CoVe naive baseline JudgeGenome to test autonomous Judge RSI recovery.",
            )
        )
    else:
        archive.ensure_baseline()

    if args.seed_gold:
        for s in build_default_gold_split():
            archive.record_calibration_sample(s)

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
    client = OpenLuxClient()
    engine = AutoJudgeEngine(client, judge_archive=archive)
    proposer = JudgeRSIProposer(engine, archive, fact_sheet)

    report = await proposer.run_evolution_cycle(concurrency=4)
    out_path = args.archive_root.parent / "judge_rsi_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(f"\n=== JUDGE RSI EVOLUTION REPORT ({time.monotonic() - t0:.1f}s) ===", flush=True)
    print(report.model_dump_json(indent=2), flush=True)
    if report.accepted and report.candidate_genome_id:
        cand = archive.load_genome(report.candidate_genome_id)
        print("\n=== ACCEPTED CANDIDATE JUDGE GENOME ===", flush=True)
        print(cand.model_dump_json(indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
