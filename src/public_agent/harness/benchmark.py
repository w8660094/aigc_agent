"""Paired visual benchmarks. No routing, training, activation or archive writes."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from ..judge.image_judge import check_aspect_ratio_strict
from ..tools.media_gateway import OpenLuxClient
from ..tools.model_router import ModelCatalogRouter
from .dataset import BenchmarkDataset, BenchmarkProduct, Split
from .eval_suite import VisualProbeSpec, run_l2_visual_capability_probes
from .genome import HarnessGenome, default_baseline_genome


@dataclass(frozen=True)
class Variant:
    model: str
    genome: HarnessGenome = field(default_factory=default_baseline_genome)

    def describe(self) -> dict:
        return {"model": self.model, "genome": self.genome.genome_id,
                "fingerprint": self.genome.fingerprint_hash()}


@dataclass(frozen=True)
class Observation:
    passed: Optional[bool] = None
    score: Optional[float] = None
    cost_usd: Optional[float] = None
    latency_sec: Optional[float] = None
    error: Optional[str] = None
    sha256: Optional[str] = None
    issue_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Pair:
    sku_id: str
    category: str
    probe_id: str
    repeat: int
    baseline: Observation
    candidate: Observation

    @property
    def transition(self) -> str:
        a, b = self.baseline.passed, self.candidate.passed
        if a is None or b is None:
            return "incomplete"
        if a == b:
            return "both_passed" if a else "both_failed"
        return "regressed" if a else "improved"


def _mean(values):
    return sum(values) / len(values) if values else None


def _summary(pairs: list[Pair], live: bool) -> dict:
    # Exclude both halves of an unmatched pair from quality comparisons,
    # but include ALL incurred costs, including invalid and unpaired attempts.
    matched = [p for p in pairs if p.transition != "incomplete"]
    by_sku = defaultdict(list)
    for pair in pairs:
        by_sku[pair.sku_id].append(pair)
    complete_skus = [group for group in by_sku.values() if all(p.transition != "incomplete" for p in group)]
    transitions = Counter(p.transition for p in pairs)
    result = {
        "pairs": len(pairs), "matched": len(matched), "improved": transitions["improved"],
        "regressed": transitions["regressed"], "skus": len(by_sku), "complete_skus": len(complete_skus),
    }
    for side in ("baseline", "candidate"):
        results = [getattr(p, side) for p in matched]
        all_results = [getattr(p, side) for p in pairs]
        latencies = sorted(x.latency_sec for x in all_results if x.latency_sec is not None)
        result[side] = {
            "pass_rate": _mean([x.passed for x in results]),
            "mean_score": _mean([x.score for x in results]),
            "sku_pass_rate": _mean([all(getattr(p, side).passed for p in group) for group in complete_skus]),
            "estimated_cost_usd": round(sum(x.cost_usd or 0.0 for x in all_results), 8) if live else None,
            "p95_seconds": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
            "errors": dict(Counter(x.error for x in all_results if x.error)),
        }
    result["delta"] = {
        key: round(result["candidate"][key] - value, 6)
        if value is not None and result["candidate"][key] is not None else None
        for key, value in result["baseline"].items() if key != "errors"
    }
    for side in ("baseline", "candidate"):
        for key in ("pass_rate", "mean_score", "sku_pass_rate"):
            if result[side][key] is not None:
                result[side][key] = round(result[side][key], 6)
    return result


def _offline(path: Path, probe: VisualProbeSpec) -> Observation:
    # Local structural checks only. No OCR, visual semantics or estimated generation costs.
    if not path.is_file():
        return Observation(error="missing_image")
    ar_ok, width, height, varied = check_aspect_ratio_strict(path, probe.expected_aspect_ratio)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not width or not height:
        return Observation(error="unreadable_image", sha256=digest)
    issues = []
    if min(width, height) < 256:
        issues.append("LOW_RESOLUTION")
    elif not ar_ok:
        issues.append("ASPECT_RATIO_MISMATCH")
    if not varied:
        issues.append("BLANK_IMAGE")
    return Observation(not issues, float(not issues), sha256=digest, issue_codes=tuple(issues))


class _FixedJudgeClient:
    """Apply the same judge model to OCR and visual scoring on both sides."""

    def __init__(self, client: OpenLuxClient):
        self.edit_image = client.edit_image
        self._client = client

    async def chat_json(self, **kwargs):
        return await self._client.chat_json(**kwargs, fallback_models=[])


async def _run_one(client, arm: Variant, product: BenchmarkProduct, probe: VisualProbeSpec,
                   output: Path, router: ModelCatalogRouter, judge_model: str, remaining: float) -> Observation:
    report, _ = await run_l2_visual_capability_probes(
        client, arm.model, arm.genome, product.product_json, product.image, output,
        router=router, split=product.split, probes=[probe], visual_inventory=product.visual_inventory,
        extra_person_anchor=product.extra_person_anchor, max_budget_usd=remaining,
        vlm_model=judge_model, fixed_ocr_gate=True, allow_holdout=product.split == "holdout",
    )
    if not report.probe_outcomes:
        return Observation(error="budget" if report.budget_exhausted else "no_result")
    outcome = report.probe_outcomes[0]
    measured = {"cost_usd": report.total_cost_usd, "latency_sec": outcome.latency_sec}
    if report.execution_errors:
        return Observation(error="execution_error", **measured)
    if not 0 <= outcome.score <= 1 or any(x.startswith("INVALID_JUDGE_RUBRIC_JSON:") for x in outcome.issues):
        return Observation(error="invalid_judgment", **measured)
    path = Path(outcome.artifact_path)
    if not path.is_file():
        return Observation(error="missing_image", **measured)
    codes = (issue.partition(":")[0] for issue in outcome.issues)
    return Observation(
        outcome.passed, outcome.score, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        issue_codes=tuple(code for code in codes if re.fullmatch(r"[A-Z0-9_]{1,80}", code)), **measured,
    )


async def compare_variants(
    dataset: BenchmarkDataset, baseline: Path | Variant, candidate: Path | Variant, output_dir: Path,
    *, split: Split = "regression", allow_holdout: bool = False, repeats: int = 1,
    client: Optional[OpenLuxClient] = None, judge_model: Optional[str] = None,
    max_budget_usd: Optional[float] = None,
) -> dict:
    """Compare two local image directories OR two model/Harness variants, never a mixture."""
    products = dataset.select(split, allow_holdout=allow_holdout)
    arms = {"baseline": baseline, "candidate": candidate}
    live = isinstance(baseline, Variant)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if live:
        if not all(isinstance(v, Variant) and v.model.strip() for v in arms.values()):
            raise ValueError("Two explicit image models are required")
        if not judge_model or not judge_model.strip() or client is None:
            raise ValueError("A live comparison needs a client and a fixed judge model")
        if max_budget_usd is None or not math.isfinite(max_budget_usd) or max_budget_usd <= 0:
            raise ValueError("Set a finite positive shared budget for the comparison")
        router = ModelCatalogRouter()
        fixed_client = _FixedJudgeClient(client)
        pair_price = sum(router.estimate_image_cost(v.model) for v in arms.values())
    else:
        if not all(isinstance(v, Path) and v.is_dir() for v in arms.values()):
            raise ValueError("Two existing image directories are required")
        if any(v is not None for v in (client, judge_model, max_budget_usd)):
            raise ValueError("Offline comparisons do not take model options")

    output_dir.mkdir(parents=True, exist_ok=False)
    pairs = []
    spent = 0.0
    exhausted = False
    with TemporaryDirectory() as temporary:
        # Holdout reports contain aggregate results only. Keep generated images
        # out of the persistent data used to curate subsequent experiments.
        root = Path(temporary) if split == "holdout" else output_dir
        for product in products:
            for probe in product.probes:
                for repeat in range(1, repeats + 1):
                    subdir = Path(product.sku_id)
                    if repeats > 1:
                        subdir /= f"r{repeat}"
                    relative = subdir / f"{probe.probe_id}.png"
                    # Alternate which version goes first to reduce timing bias.
                    order = list(arms) if len(pairs) % 2 == 0 else list(reversed(arms))
                    if live and round(spent + pair_price, 12) > max_budget_usd:
                        exhausted = True
                    observations = {}
                    for side in order:
                        if not live:
                            observation = _offline(arms[side] / relative, probe)
                        elif exhausted:
                            observation = Observation(error="budget")
                        else:
                            folder = root / side / subdir
                            observation = await _run_one(
                                fixed_client, arms[side], product, probe, folder, router, judge_model,
                                round(max_budget_usd - spent, 12),
                            )
                            spent = round(spent + (observation.cost_usd or 0.0), 12)
                            # Judge usage is known only after the call returns. Keep the
                            # charged half-pair even when it consumes the entire budget.
                            exhausted = observation.error == "budget" or spent >= max_budget_usd
                        observations[side] = observation
                    pairs.append(Pair(product.sku_id, product.category, probe.probe_id, repeat, **observations))

    categories = defaultdict(list)
    for pair in pairs:
        categories[pair.category].append(pair)
    report = {
        "schema_version": 1, "dataset_version": dataset.version, "dataset_sha256": dataset.digest,
        "mode": "live" if live else "offline_geometry", "split": split, "repeats": repeats,
        "complete": all(p.transition != "incomplete" for p in pairs), "budget_exhausted": exhausted,
        "max_budget_usd": max_budget_usd, "judge_model": judge_model,
        "variants": {k: v.describe() for k, v in arms.items()} if live else None,
        "overall": _summary(pairs, live),
        "by_category": {category: _summary(group, live) for category, group in categories.items()},
    }
    if split != "holdout":
        report["details"] = [{**asdict(p), "transition": p.transition} for p in pairs]
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    (output_dir / "report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict) -> str:
    def percent(value):
        return f"{value:.1%}" if value is not None else "—"

    title = "完整" if report["complete"] else "不完整，仅供排查"
    lines = [
        f"# Baseline 与 Candidate 视觉对照 · {title}", "",
        f"数据集 `{report['dataset_version']}` · `{report['split']}` · 每项 {report['repeats']} 次",
        f"\n数据摘要 `{report['dataset_sha256']}`", "",
    ]
    if report["mode"] == "offline_geometry":
        lines.append("仅检查现有图片的尺寸、画幅及像素方差。未评估商品一致性、文字或语义。")
    else:
        for side, arm in report["variants"].items():
            lines.append(f"- {side} 使用 `{arm['model']}`，Harness 为 `{arm['genome']}`。")
        lines.append(f"- 统一评审模型为 `{report['judge_model']}`，已启用 OCR。")
    lines += [
        "", "仅统计双方均有结果的配对。改善和退步按是否通过判定。", "",
        "| 品类 | 有效配对 | Baseline 通过率 | Candidate 通过率 | 变化（百分点） | 改善 | 退步 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, item in [("整体", report["overall"]), *report["by_category"].items()]:
        delta = item["delta"]["pass_rate"]
        change = "—" if delta is None else f"{100 * delta:+.2f}"
        name = label.replace("|", r"\|").replace("\n", " ")
        lines.append(f"| {name} | {item['matched']}/{item['pairs']} | {percent(item['baseline']['pass_rate'])} "
                     f"| {percent(item['candidate']['pass_rate'])} | {change} | {item['improved']} | {item['regressed']} |")
    if report["mode"] == "live":
        lines.append("\n费用为本地估值，含已计费的失败尝试。")
        for side in ("baseline", "candidate"):
            m = report["overall"][side]
            lines.append(f"\n- {side} 估算费用为 {m['estimated_cost_usd']:.6f} 美元，整单通过率为 {percent(m['sku_pass_rate'])}。")
    return "\n".join(lines) + "\n"
