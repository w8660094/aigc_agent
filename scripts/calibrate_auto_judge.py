"""Calibrate the two visual judges against human gold labels for a single non-holdout split."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, Literal

from dotenv import load_dotenv
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.harness.dataset import load_dataset
from public_agent.judge.critics import vlm_critique_image
from public_agent.judge.image_judge import AutoJudgeEngine, compute_calibration_metrics
from public_agent.tools.media_gateway import OpenLuxClient

REPO = Path(__file__).resolve().parents[1]


class _Label(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1)
    sku_id: str
    probe_id: str


class _Case(_Label):
    id: str
    path: str
    gt_pass: bool
    gt_tier: int = Field(ge=1, le=4)
    gt_note: str = ""


class _Pair(_Label):
    pair_id: str
    a: str
    b: str
    gt_winner: Literal["A", "B", "tie", "A_or_tie"]


class _Labels(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cases: list[_Case] = Field(min_length=1)
    pairs: list[_Pair] = Field(default_factory=list)


def _gold_image(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if Path(value).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Gold image must be relative to the labels directory: {value}")
    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Missing or invalid gold image: {value}") from exc
    return path


def _prepare(args: argparse.Namespace) -> tuple[dict, list[dict], list[dict]]:
    """Validate every label and image before either paid judge starts."""
    targets = {}
    if args.dataset is not None:
        dataset = load_dataset(args.dataset)
        for product in dataset.select(args.split):
            sheet, ref = load_coupang_product_pack(product.product_json, product.image)
            sheet.visual_inventory = product.visual_inventory
            for probe in product.probes:
                targets[product.sku_id, probe.probe_id] = (sheet, ref, probe, product.category)
        meta = {"split": args.split, "dataset_version": dataset.version, "dataset_digest": dataset.digest}
        labels_file = args.labels.resolve()
        root = labels_file.parent
    else:
        # Historical local outputs use paths relative to the repository.
        from public_agent.harness.eval_suite import GOLDEN_VISUAL_PROBES, legacy_inventory, legacy_sample_paths

        sheet, ref = load_coupang_product_pack(*legacy_sample_paths(REPO))
        sheet.visual_inventory = legacy_inventory(ref)
        for probe in GOLDEN_VISUAL_PROBES:
            targets["legacy", probe.probe_id] = (sheet, ref, probe, sheet.category_leaf)
        meta = {"split": "legacy"}
        root = REPO
        labels_file = REPO / "scripts/fixtures/legacy_calibration.json"

    labels = _Labels.model_validate_json(labels_file.read_bytes())
    cases, pairs = [], []
    seen = set()
    for label in [*labels.cases, *labels.pairs]:
        key = (label.sku_id, label.probe_id)
        if key not in targets:
            raise ValueError(f"Unknown SKU/probe for {meta['split']}: {key}")
        record = label.model_dump()
        identity = label.id if isinstance(label, _Case) else label.pair_id
        if identity in seen:
            raise ValueError(f"Duplicate gold label ID: {identity}")
        seen.add(identity)
        record["target"] = targets[key]
        if isinstance(label, _Case):
            record["path"] = _gold_image(root, label.path)
            cases.append(record)
        else:
            record["a"] = _gold_image(root, label.a)
            record["b"] = _gold_image(root, label.b)
            pairs.append(record)
    return meta, cases, pairs


async def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Product evaluation manifest")
    parser.add_argument("--labels", type=Path, help="JSON gold cases and optional pairs")
    parser.add_argument("--split", choices=("dev", "regression"), default="dev")
    parser.add_argument("--output", type=Path, help="JSON calibration report")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs offline without calling any model")
    args = parser.parse_args(argv)
    if bool(args.dataset) != bool(args.labels) or (not args.dataset and args.split != "dev"):
        parser.error("Supply --dataset and --labels together for a selected split")
    try:
        meta, cases, pairs = _prepare(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Validated {len(cases)} cases and {len(pairs)} pairs ({meta['split']}).", flush=True)
    if args.check_only:
        return

    report_name = f"calibration_{args.split}.json" if args.dataset else "calibration_report.json"
    output = args.output or REPO / "data/outputs/auto_judge_calibration" / report_name
    if args.dataset and output.resolve() in (args.dataset.resolve(), args.labels.resolve()):
        parser.error("Choose a report path distinct from the dataset and labels")
    output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    load_dotenv(REPO / ".env")
    client = OpenLuxClient()
    judge = AutoJudgeEngine(client)
    sem = asyncio.Semaphore(5)

    async def eval_case_old(c: Dict[str, Any]) -> Dict[str, Any]:
        fact_sheet, ref_path, probe, category = c["target"]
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
            "sku_id": c["sku_id"],
            "probe_id": probe.probe_id,
            "category": category,
            "gt_pass": c["gt_pass"],
            "gt_tier": c["gt_tier"],
            "pred_pass": v.passed,
            "pred_score": v.score,
            "hallucinated_text_blockers": hall_text,
            "issues": [f"{i.code}({i.severity})" for i in v.issues[:3]],
        }

    async def eval_case_new(c: Dict[str, Any]) -> Dict[str, Any]:
        fact_sheet, ref_path, probe, category = c["target"]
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
            "sku_id": c["sku_id"],
            "probe_id": probe.probe_id,
            "category": category,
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
        _, ref_path, probe, category = p["target"]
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
            "sku_id": p["sku_id"],
            "probe_id": probe.probe_id,
            "category": category,
            "gt_winner": gt,
            "pred_winner": pw.winner,
            "position_consistent": pw.position_consistent,
            "pass_ab": pw.pass_ab_choice,
            "pass_ba_mapped": pw.pass_ba_mapped_choice,
            "confidence": pw.confidence,
            "agreed_with_gt": ok,
            "reasoning_ab": pw.reasoning_ab[:140],
        }

    old_recs, new_recs, pair_recs = await asyncio.gather(
        asyncio.gather(*(eval_case_old(c) for c in cases)),
        asyncio.gather(*(eval_case_new(c) for c in cases)),
        asyncio.gather(*(eval_pair(p) for p in pairs)),
    )

    m_old = compute_calibration_metrics("Legacy Single-Prompt VLM Critic", list(old_recs))
    m_new = compute_calibration_metrics("Hybrid AutoJudgeEngine (Det+Rubric+Firewall)", list(new_recs))
    pw_agree = pw_consist = None
    if pair_recs:
        pw_agree = round(sum(x["agreed_with_gt"] for x in pair_recs) / len(pair_recs), 4)
        pw_consist = round(sum(x["position_consistent"] for x in pair_recs) / len(pair_recs), 4)

    payload = {
        **meta,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "legacy_critic": m_old.model_dump(),
        "hybrid_auto_judge": m_new.model_dump(),
        "pairwise_summary": {
            "total_pairs": len(pair_recs),
            "gt_agreement_rate": pw_agree,
            "position_swap_consistency_rate": pw_consist,
            "pairs": list(pair_recs),
        },
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n=== CALIBRATION COMPARISON ({len(cases)} IMAGES) ===", flush=True)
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
    if pair_recs:
        print(f"\n=== PAIRWISE A/B (AB+BA SWAP) SUMMARY: agree={pw_agree:.1%}, swap_consistent={pw_consist:.1%} ===", flush=True)
    for pr in pair_recs:
        print(
            f"  [{pr['pair_id']}] gt={pr['gt_winner']} pred={pr['pred_winner']} "
            f"(ab={pr['pass_ab']}, ba={pr['pass_ba_mapped']}, consistent={pr['position_consistent']}) agreed={pr['agreed_with_gt']}",
            flush=True,
        )
    print(f"\nSaved full JSON to {output} in {payload['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
