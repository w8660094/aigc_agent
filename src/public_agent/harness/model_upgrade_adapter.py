from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from ..judge.image_judge import AutoJudgeEngine
from .dataset import BenchmarkProduct, load_dataset
from .eval_suite import (
    GOLDEN_VISUAL_PROBES,
    VisualProbeSpec,
    legacy_sample_paths,
    probe_prompt,
    run_l0_deterministic_gate,
    run_l2_visual_capability_probes,
)
from .genome import (
    HarnessArchive,
    HarnessGenome,
    ModelCapabilityFingerprint,
)
from ..tools.media_gateway import OpenLuxClient
from ..tools.model_router import CostAccumulator, ModelCatalogRouter


@dataclass(frozen=True)
class DevelopmentSample:
    """One development SKU; never share its fingerprints with another catalog or SKU."""

    product_json: Path
    image: Path
    product: Optional[BenchmarkProduct] = None
    dataset_digest: str = ""

    def __post_init__(self) -> None:
        if self.product is None:
            return
        if self.product.split != "dev" or not re.fullmatch("[0-9a-f]{64}", self.dataset_digest):
            raise ValueError("Model adaptation requires a dev SKU and dataset digest")
        if (self.product_json, self.image) != (self.product.product_json, self.product.image):
            raise ValueError("Development sample paths do not match the selected SKU")

    @property
    def namespace(self) -> Path:
        return Path("benchmarks") / self.dataset_digest / self.product.sku_id if self.product else Path()

    @classmethod
    def load(cls, repo_root: Path, dataset_path: Optional[Path], sku_id: Optional[str]) -> DevelopmentSample:
        if dataset_path is None and sku_id is None:
            return cls(*legacy_sample_paths(repo_root))
        if dataset_path is None or not sku_id:
            raise ValueError("--dataset and --sku-id must be supplied together")
        dataset = load_dataset(dataset_path)
        for product in dataset.select("dev"):
            if product.sku_id == sku_id:
                return cls(product.product_json, product.image, product, dataset.digest)
        raise ValueError("--sku-id must identify a product in the dev split")

    def validate_request(
        self, model_id: str, budget: float, repeats: int, probe_ids: Optional[List[str]],
    ) -> Dict[str, VisualProbeSpec]:
        if not model_id or ".." in model_id or "\\" in model_id or any(c.isspace() for c in model_id):
            raise ValueError("Invalid candidate model ID")
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("Expected a nonnegative finite budget")
        if type(repeats) is not int or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        available = self.product.probes if self.product else GOLDEN_VISUAL_PROBES
        specs = {p.probe_id: p for p in available if p.split == "dev"}
        if probe_ids is None:
            probe_ids = list(specs)
        if not probe_ids or len(set(probe_ids)) != len(probe_ids) or set(probe_ids) - specs.keys():
            raise ValueError("Expected nonempty, unique probe IDs belonging to the selected development SKU")
        return {pid: specs[pid] for pid in probe_ids}


class CrutchAblationResult(BaseModel):
    module_id: str
    probe_id: str
    score_with_crutch: float
    score_without_crutch: float
    delta_score: float
    tokens_saved: int
    decision: str  # "pruned" | "retained" | "skipped_budget" | "skipped_error" | "skipped_unchanged"
    cost_usd: float = 0.0
    issues_summary: str = ""
    pairwise_verdict: str = "skipped"  # "A(with_crutch)" | "B(without_crutch)" | "tie" | "skipped"


class ModelUpgradeAdaptationReport(BaseModel):
    candidate_model_id: str
    baseline_genome_id: str
    proposed_genome_id: str
    l0_passed: bool
    fingerprint: ModelCapabilityFingerprint
    updated_routing_overrides: Dict[str, List[str]] = Field(default_factory=dict)
    ablation_results: List[CrutchAblationResult] = Field(default_factory=list)
    pruned_crutch_ids: List[str] = Field(default_factory=list)
    retained_crutch_ids: List[str] = Field(default_factory=list)
    total_tokens_saved: int = 0
    total_adaptation_cost_usd: float = 0.0
    budget_limit_usd: float = 1.50
    markdown_report_path: str = ""


class ModelUpgradeAdapter:
    """Fast, low-cost (<$1.50) Base Model Upgrade Adaptation Pipeline.

    Implements the 4-step Model-Upgrade Protocol:
    1. L0 Invariant Gate ($0) + L2 Capability Fingerprinting on Golden Visual Probes
    2. Zero-code Pareto Routing Matrix recomputation across all archived model fingerprints
    3. Leave-One-Crutch-Out Subtractive Scaffolding Pruning (Freehand Bitter Lesson!)
    4. Save proposed `(model -> HarnessGenome)` candidate into DGM HarnessArchive + Markdown report
    """

    def __init__(
        self,
        client: OpenLuxClient,
        archive: HarnessArchive,
        skills_root: str | Path,
        sample_product_json: Optional[str | Path] = None,
        sample_image: Optional[str | Path] = None,
        router: Optional[ModelCatalogRouter] = None,
        vlm_model: Optional[str] = None,
        *,
        sample: Optional[DevelopmentSample] = None,
    ) -> None:
        if sample is None:
            if sample_product_json is None or sample_image is None:
                raise ValueError("Expected a development sample or both legacy sample paths")
            sample = DevelopmentSample(Path(sample_product_json), Path(sample_image))
        elif sample_product_json is not None or sample_image is not None:
            raise ValueError("Do not mix a development sample with legacy sample paths")
        self.sample = sample
        self.client = client
        self.archive = HarnessArchive(archive.root / sample.namespace) if sample.product else archive
        self.skills_root = Path(skills_root).expanduser().resolve()
        self.sample_product_json = sample.product_json.expanduser().resolve()
        self.sample_image = sample.image.expanduser().resolve()
        self.router = router or ModelCatalogRouter()
        self.vlm_model = vlm_model

    async def adapt_image_model(
        self,
        candidate_model_id: str,
        output_dir: str | Path,
        max_budget_usd: float = 1.50,
        probe_ids: Optional[List[str]] = None,
        run_pruning: bool = True,
        pruning_tolerance: float = -0.02,
        extra_person_anchor: Optional[str | Path] = None,
        repeats: int = 1,
        min_promote_score: float = 0.80,
        enable_pairwise_tiebreak: bool = True,
    ) -> ModelUpgradeAdaptationReport:
        specs = self.sample.validate_request(candidate_model_id, max_budget_usd, repeats, probe_ids)
        product = self.sample.product
        if product:
            if extra_person_anchor is not None:
                raise ValueError("Configure extra_person_anchor in the dataset")
            extra_person_anchor = product.extra_person_anchor
        out_root = Path(output_dir).expanduser().resolve() / self.sample.namespace
        out_root.mkdir(parents=True, exist_ok=True)
        baseline = self.archive.ensure_baseline()
        spent_usd = 0.0

        # Step 1A: L0 Immutable Invariant Gate ($0)
        l0 = run_l0_deterministic_gate(
            genome=baseline,
            skills_root=self.skills_root,
            sample_product_json=self.sample_product_json,
            sample_image=self.sample_image,
        )
        if not l0.passed:
            raise RuntimeError(f"Baseline genome failed L0 invariants: {l0.notes}")

        # Step 1B: L2 Capability Fingerprinting on Candidate Model
        fp_report, fp = await run_l2_visual_capability_probes(
            client=self.client,
            model_id=candidate_model_id,
            genome=baseline,
            sample_product_json=self.sample_product_json,
            sample_image=self.sample_image,
            output_dir=out_root / "fingerprint_probes",
            router=self.router,
            split="dev",
            probes=list(specs.values()) if product else None,
            visual_inventory=product.visual_inventory if product else None,
            probe_ids=list(specs),
            max_budget_usd=max_budget_usd,
            vlm_model=self.vlm_model,
            extra_person_anchor=extra_person_anchor,
            repeats=repeats,
        )
        spent_usd = round(spent_usd + fp_report.total_cost_usd, 6)
        if (
            fp.sample_count != len(specs) or fp.probe_scores.keys() != specs.keys()
            or fp_report.budget_exhausted or fp_report.execution_errors
        ):
            raise ValueError(f"Incomplete probe run (estimated spend ${spent_usd:.6f}); fingerprint not saved.")
        self.archive.save_fingerprint(fp)

        # Step 2: Recompute Pareto Routing Matrix across ALL archived fingerprints (zero Python edits!)
        all_fps = self.archive.list_fingerprints()
        probe_map = None
        if product:
            # Dataset probe IDs are local to the SKU. Never infer their archetype
            # from a coincidentally identical ID in the legacy fixture.
            probe_map = {}
            for spec in specs.values():
                probe_map.setdefault(spec.archetype, []).append(spec.probe_id)
            all_fps = [other for other in all_fps if other.probe_scores.keys() == specs.keys()]
        new_routing = ModelCatalogRouter.recompute_pareto_routing_matrix(
            all_fps, min_acceptable_score=min_promote_score, archetype_to_probes=probe_map
        )
        merged_routing = {k: list(v) for k, v in baseline.routing_overrides.items()}
        for arch, ranked in new_routing.items():
            prev = merged_routing.get(arch, [])
            merged_routing[arch] = list(ranked) + [m for m in prev if m not in ranked]

        # Prepare candidate HarnessGenome cloned from baseline
        cand = copy.deepcopy(baseline)
        cand.genome_id = f"gen_upgrade_{uuid4().hex[:8]}"
        cand.parent_genome_id = baseline.genome_id
        cand.status = "proposed"
        cand.model_binding_key = candidate_model_id
        cand.evolution_kind = "model_upgrade"
        cand.routing_overrides = merged_routing
        cand.eval_scores = dict(fp.probe_scores)
        cand.overall_quality_score = fp.overall_score
        cand.compliance_pass_rate = 1.0 if l0.passed else 0.0
        cand.est_cost_per_sku_usd = fp.est_unit_cost_usd
        cand.avg_latency_sec = fp.avg_latency_sec

        # Step 3: Leave-One-Crutch-Out Subtractive Scaffolding Pruning (Freehand Bitter Lesson)
        ablation_results: List[CrutchAblationResult] = []
        pruned_ids: List[str] = []
        retained_ids: List[str] = []
        tokens_saved = 0

        if run_pruning:
            prunable_mods = sorted(
                [c for c in cand.crutch_modules if c.prunable and c.enabled and c.sunset_probe],
                key=lambda x: x.est_tokens,
                reverse=True,
            )
            for mod in prunable_mods:
                probe_id = mod.sunset_probe
                if probe_id not in fp.probe_scores:
                    continue
                # Change only this module relative to the measured baseline. A
                # control rule not exercised by this probe has no ablation evidence.
                probe_spec = specs[probe_id]
                ablated = copy.deepcopy(baseline)
                for cm in ablated.crutch_modules:
                    if cm.module_id == mod.module_id:
                        cm.enabled = False
                if mod.module_id == "crutch_verbose_visual_director_blueprint":
                    ablated.control_knobs.enable_visual_director_blueprint = False
                unchanged = probe_prompt(baseline, probe_spec) == probe_prompt(ablated, probe_spec)
                remaining_budget = round(max_budget_usd - spent_usd, 6)
                est_next = self.router.estimate_image_cost(candidate_model_id, count=1)
                if unchanged or remaining_budget < round(est_next * max(1, int(repeats)), 6):
                    ablation_results.append(
                        CrutchAblationResult(
                            module_id=mod.module_id,
                            probe_id=probe_id,
                            score_with_crutch=fp.probe_scores[probe_id],
                            score_without_crutch=fp.probe_scores[probe_id],
                            delta_score=0.0,
                            tokens_saved=0,
                            decision="skipped_unchanged" if unchanged else "skipped_budget",
                        )
                    )
                    continue

                ab_rep, _ = await run_l2_visual_capability_probes(
                    client=self.client,
                    model_id=candidate_model_id,
                    genome=ablated,
                    sample_product_json=self.sample_product_json,
                    sample_image=self.sample_image,
                    output_dir=out_root / f"ablation_{mod.module_id}",
                    router=self.router,
                    split="dev",
                    probes=[probe_spec] if product else None,
                    visual_inventory=product.visual_inventory if product else None,
                    probe_ids=[probe_id],
                    max_budget_usd=remaining_budget,
                    vlm_model=self.vlm_model,
                    extra_person_anchor=extra_person_anchor,
                    repeats=repeats,
                )
                spent_usd = round(spent_usd + ab_rep.total_cost_usd, 6)
                score_with = fp.probe_scores[probe_id]
                ab_outcome = ab_rep.probe_outcomes[0] if ab_rep.probe_outcomes else None
                score_without = ab_outcome.score if ab_outcome else 0.0
                delta = round(score_without - score_with, 4)
                ab_issues = "; ".join((ab_outcome.issues if ab_outcome else [])[:2])
                pairwise_verdict = "skipped"

                # Blind Position-Swapped Pairwise A/B Tie-Break when pointwise delta is in the close zone!
                base_outcome = next((o for o in fp_report.probe_outcomes if o.probe_id == probe_id), None)
                pairwise_veto = False
                pair_costs = CostAccumulator()
                skip_budget = ab_rep.budget_exhausted
                if (
                    enable_pairwise_tiebreak
                    and not skip_budget
                    and not ab_rep.execution_errors
                    and delta >= pruning_tolerance
                    and abs(delta) <= 0.06
                    and ab_outcome is not None
                    and ab_outcome.passed
                ):
                    if not base_outcome or not all(
                        Path(o.artifact_path).is_file() for o in (base_outcome, ab_outcome)
                    ):
                        pairwise_verdict = "error_skipped"
                    elif spent_usd >= max_budget_usd:
                        skip_budget = True
                        pairwise_verdict = "skipped_budget"
                    else:
                        try:
                            pw = await AutoJudgeEngine(self.client, vlm_model=self.vlm_model).pairwise_compare_images(
                                reference_image_path=self.sample_image,
                                image_a_path=base_outcome.artifact_path,
                                image_b_path=ab_outcome.artifact_path,
                                archetype=probe_spec.archetype,
                                task_goal=probe_spec.goal,
                                acceptance_criteria=probe_spec.acceptance_criteria,
                                cost_accumulator=pair_costs,
                                model_router=self.router,
                            )
                            if pw.winner == "A" and pw.position_consistent:
                                pairwise_verdict = f"A(with_crutch,conf={pw.confidence})"
                                pairwise_veto = True
                                ab_issues = (ab_issues + " | " if ab_issues else "") + f"Pairwise veto: with_crutch preferred ({pw.reasoning_ab[:80]})"
                            elif pw.winner == "B" and pw.position_consistent:
                                pairwise_verdict = f"B(without_crutch,conf={pw.confidence})"
                            else:
                                pairwise_verdict = "tie" if pw.position_consistent else "error_skipped"
                        except Exception:
                            pairwise_verdict = "error_skipped"

                spent_usd = round(spent_usd + pair_costs.total_cost_usd, 6)
                if skip_budget:
                    decision = "skipped_budget"
                elif ab_rep.execution_errors or pairwise_verdict == "error_skipped":
                    decision = "skipped_error"
                elif delta >= pruning_tolerance and (ab_outcome is not None and ab_outcome.passed) and not pairwise_veto:
                    # Crutch is obsolete on the stronger base model -> PRUNE IT!
                    mod.enabled = False
                    if mod.module_id == "crutch_verbose_visual_director_blueprint":
                        cand.control_knobs.enable_visual_director_blueprint = False
                    if candidate_model_id not in mod.pruned_on_models:
                        mod.pruned_on_models.append(candidate_model_id)
                    pruned_ids.append(mod.module_id)
                    tokens_saved += mod.est_tokens
                    decision = "pruned"
                else:
                    if candidate_model_id not in mod.verified_needed_on:
                        mod.verified_needed_on.append(candidate_model_id)
                    retained_ids.append(mod.module_id)
                    decision = "retained"

                ablation_results.append(
                    CrutchAblationResult(
                        module_id=mod.module_id,
                        probe_id=probe_id,
                        score_with_crutch=score_with,
                        score_without_crutch=score_without,
                        delta_score=delta,
                        tokens_saved=mod.est_tokens if decision == "pruned" else 0,
                        decision=decision,
                        cost_usd=round(ab_rep.total_cost_usd + pair_costs.total_cost_usd, 6),
                        issues_summary=ab_issues,
                        pairwise_verdict=pairwise_verdict,
                    )
                )

        # Gate FINAL adapted candidate genome through L0 Immutable Invariants ($0) before saving!
        l0_cand = run_l0_deterministic_gate(
            genome=cand,
            skills_root=self.skills_root,
            sample_product_json=self.sample_product_json,
            sample_image=self.sample_image,
        )
        if not l0_cand.passed:
            raise RuntimeError(f"Adapted candidate genome failed L0 invariants: {l0_cand.notes}")
        cand.compliance_pass_rate = 1.0 if l0_cand.passed else 0.0
        cand.eval_scores["_probe_pass_rate"] = fp.compliance_pass_rate

        # Finalize candidate genome & save to DGM Archive for HITL Approval
        cand.rationale = (
            f"Auto-adapted for candidate model '{candidate_model_id}': overall={fp.overall_score:.3f}, "
            f"pruned {len(pruned_ids)} obsolete crutch(es) saving {tokens_saved} tokens/call, "
            f"retained {len(retained_ids)} verified crutch(es). Adaptation cost=${spent_usd:.4f}."
        )
        cand.diff_summary = (
            f"routing_overrides updated for {list(new_routing.keys())}; "
            f"pruned={pruned_ids}; retained={retained_ids}"
        )
        self.archive.save_genome(cand)

        # Write concise Markdown migration report
        md_lines = [
            f"# Model Upgrade Adaptation Report — `{candidate_model_id}`",
            "",
            f"- **Baseline Genome**: `{baseline.genome_id}` → **Proposed Genome**: `{cand.genome_id}` (`status=proposed`, awaiting HITL approval)",
            f"- **Capability Overall Score**: `{fp.overall_score:.3f}` | **Pass Rate**: `{fp.compliance_pass_rate:.1%}` | **Avg Latency**: `{fp.avg_latency_sec}s` | **Est Unit Cost**: `${fp.est_unit_cost_usd}`",
            f"- **Total Adaptation Spend**: `${spent_usd:.4f}` / `${max_budget_usd:.2f}` budget cap",
            "",
            "## 1. Capability Fingerprint Scores",
            "| Probe | Score |",
            "| --- | ---: |",
        ]
        for pid, sc in fp.probe_scores.items():
            md_lines.append(f"| `{pid}` | `{sc:.3f}` |")
        md_lines += [
            "",
            "## 2. Recomputed Pareto Routing Overrides",
            "| Archetype | Ranked Models (Primary → Fallback) |",
            "| --- | --- |",
        ]
        for arch, chain in merged_routing.items():
            md_lines.append(f"| `{arch}` | `{' -> '.join(chain)}` |")
        md_lines += [
            "",
            "## 3. Leave-One-Crutch-Out Subtractive Pruning Results",
            "| Crutch Module | Sunset Probe | With Crutch | Without Crutch | ΔScore | Pairwise A/B | Decision | Tokens Saved | Diagnostics |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |",
        ]
        for ab in ablation_results:
            diag = ab.issues_summary.replace("|", "/")[:120] if ab.issues_summary else "-"
            md_lines.append(
                f"| `{ab.module_id}` | `{ab.probe_id}` | `{ab.score_with_crutch:.3f}` | "
                f"`{ab.score_without_crutch:.3f}` | `{ab.delta_score:+.3f}` | `{ab.pairwise_verdict}` | **{ab.decision}** | `{ab.tokens_saved}` | {diag} |"
            )
        if not ablation_results:
            md_lines.append("| _(none executed)_ | - | - | - | - | - | - | 0 | - |")

        report_path = out_root / f"model_upgrade_report_{candidate_model_id.replace('/', '_')}.md"
        report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return ModelUpgradeAdaptationReport(
            candidate_model_id=candidate_model_id,
            baseline_genome_id=baseline.genome_id,
            proposed_genome_id=cand.genome_id,
            l0_passed=l0.passed,
            fingerprint=fp,
            updated_routing_overrides=merged_routing,
            ablation_results=ablation_results,
            pruned_crutch_ids=pruned_ids,
            retained_crutch_ids=retained_ids,
            total_tokens_saved=tokens_saved,
            total_adaptation_cost_usd=spent_usd,
            budget_limit_usd=max_budget_usd,
            markdown_report_path=str(report_path),
        )
