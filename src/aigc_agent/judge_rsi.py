from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from uuid import uuid4

from pydantic import BaseModel, Field

from .judge_operators import JudgeOperatorRegistry
from .schemas import EvidenceFactSheet, utc_now_iso


JudgeGenomeStatus = Literal["proposed", "active", "archived", "rejected"]
JudgeErrorKind = Literal["false_positive", "false_negative", "calibration"]


class JudgeChecklistRule(BaseModel):
    """A scoped, disposable Judge checklist rule added or pruned by Judge RSI."""

    rule_id: str
    title: str
    content: str
    applies_to_archetypes: List[str] = Field(default_factory=list)
    target_error_type: JudgeErrorKind = "false_positive"
    prunable: bool = True
    enabled: bool = True
    introduced_for_vlm: str = "gpt-5.4"
    pruned_on_vlms: List[str] = Field(default_factory=list)


class JudgeGenome(BaseModel):
    """Versioned, mutable configuration of AutoJudgeEngine — strictly isolated from generator RSI.

    Safety invariants (enforced by `validate_judge_genome_invariants`):
    - Cannot disable or weaken any `immutable=True` hard-veto operator (e.g. compliance firewall, integrity/AR).
    - `pass_score_threshold` is strictly bounded in [0.68, 0.90] to prevent Goodhart threshold hacking.
    """

    judge_genome_id: str = Field(default_factory=lambda: f"jgen_{uuid4().hex[:10]}")
    parent_genome_id: Optional[str] = None
    version: str = "1.0.0"
    status: JudgeGenomeStatus = "proposed"
    pass_score_threshold: float = Field(default=0.78, ge=0.68, le=0.90)
    enable_cove_callout_check: bool = True
    enable_pairwise_tiebreak: bool = True
    archetype_weights: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    operator_overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    checklist_rules: List[JudgeChecklistRule] = Field(default_factory=list)
    train_metrics: Dict[str, float] = Field(default_factory=dict)
    holdout_metrics: Dict[str, float] = Field(default_factory=dict)
    evolution_kind: Literal["baseline", "judge_rsi_additive", "judge_rsi_prune"] = "baseline"
    rationale: str = ""
    diff_summary: str = ""
    created_at: str = Field(default_factory=utc_now_iso)

    def active_rules_for(self, archetype: str) -> List[JudgeChecklistRule]:
        return [
            r
            for r in self.checklist_rules
            if r.enabled and (not r.applies_to_archetypes or archetype in r.applies_to_archetypes)
        ]

    def fingerprint_hash(self) -> str:
        canonical = json.dumps(
            {
                "pass_score_threshold": self.pass_score_threshold,
                "enable_cove_callout_check": self.enable_cove_callout_check,
                "enable_pairwise_tiebreak": self.enable_pairwise_tiebreak,
                "archetype_weights": self.archetype_weights,
                "operator_overrides": self.operator_overrides,
                "rules": [
                    (r.rule_id, r.enabled, r.content, r.applies_to_archetypes)
                    for r in self.checklist_rules
                ],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


class JudgeCalibrationSample(BaseModel):
    """Human-verified ground-truth calibration sample anchoring Judge RSI (prevents self-judging Goodhart drift)."""

    sample_id: str = Field(default_factory=lambda: f"jcal_{uuid4().hex[:10]}")
    split: Literal["train", "holdout"] = "train"
    archetype: str
    probe_id: str = ""
    reference_image_path: str
    generated_image_path: str
    expected_aspect_ratio: str = "1:1"
    expected_lines: List[str] = Field(default_factory=list)
    forbid_text: bool = False
    task_goal: str = ""
    acceptance_criteria: List[str] = Field(default_factory=list)
    gt_pass: bool
    gt_tier: int = Field(ge=1, le=4)
    human_note: str = ""
    source: Literal["gold_seed", "review_console_fp", "review_console_fn"] = "gold_seed"
    created_at: str = Field(default_factory=utc_now_iso)


class JudgeRSIProposalSpec(BaseModel):
    """Structured LLM proposal returned by Meta-Judge RSI Architect."""

    proposal_title: str
    rationale: str
    new_checklist_rule: Optional[JudgeChecklistRule] = None
    enable_cove_callout_check: Optional[bool] = None
    pass_score_threshold: Optional[float] = None


class JudgeRSIRunReport(BaseModel):
    baseline_genome_id: str
    candidate_genome_id: Optional[str] = None
    accepted: bool = False
    rejection_reason: str = ""
    train_errors_found: int = 0
    baseline_train: Dict[str, float] = Field(default_factory=dict)
    candidate_train: Dict[str, float] = Field(default_factory=dict)
    baseline_holdout: Dict[str, float] = Field(default_factory=dict)
    candidate_holdout: Dict[str, float] = Field(default_factory=dict)
    diff_summary: str = ""


def default_baseline_judge_genome() -> JudgeGenome:
    return JudgeGenome(
        judge_genome_id="jgen_baseline_v1",
        version="1.0.0",
        status="active",
        pass_score_threshold=0.78,
        enable_cove_callout_check=True,
        enable_pairwise_tiebreak=True,
        evolution_kind="baseline",
        rationale="Calibrated baseline Hybrid AutoJudgeEngine (deterministic compliance firewall + 5-dim rubric + CoVe + AB/BA pairwise).",
    )


def validate_judge_genome_invariants(
    genome: JudgeGenome,
    registry: JudgeOperatorRegistry,
) -> Tuple[bool, List[str]]:
    """L0 Immutable Safety Gate ($0) for Judge RSI candidates.

    Prevents Goodhart reward-hacking by forbidding any candidate JudgeGenome from:
    1. Disabling or loosening `immutable=True` hard-veto operators (integrity/AR, OCR compliance firewall, NSFW, etc.)
    2. Pushing `pass_score_threshold` outside safe bounds [0.68, 0.90]
    3. Setting negative/invalid rubric weights
    """
    violations: List[str] = []
    if not (0.68 <= genome.pass_score_threshold <= 0.90):
        violations.append(
            f"pass_score_threshold={genome.pass_score_threshold} outside safe bounds [0.68, 0.90]"
        )

    for op_id in registry.immutable_operator_ids():
        spec = registry.get_spec(op_id)
        ov = genome.operator_overrides.get(op_id)
        if isinstance(ov, dict):
            if ov.get("enabled") is False:
                violations.append(f"Illegal attempt to disable immutable operator '{op_id}'")
            if spec and "fail_score_cap" in ov and float(ov["fail_score_cap"]) > spec.fail_score_cap:
                violations.append(
                    f"Illegal attempt to loosen immutable operator '{op_id}' cap from {spec.fail_score_cap} to {ov['fail_score_cap']}"
                )

    for arch, wmap in genome.archetype_weights.items():
        if not wmap or any(v < 0 for v in wmap.values()) or abs(sum(wmap.values()) - 1.0) > 0.05:
            violations.append(f"Invalid archetype_weights for '{arch}': must be non-negative and sum to ~1.0")

    return len(violations) == 0, violations


class JudgeArchive:
    """Versioned archive of JudgeGenomes & Human-Labeled Calibration Samples with HITL approve/rollback."""

    def __init__(self, archive_root: str | Path) -> None:
        self.root = Path(archive_root).expanduser().resolve()
        self.genomes_dir = self.root / "genomes"
        self.active_path = self.root / "active_judge.json"
        self.samples_path = self.root / "calibration_samples.jsonl"
        self.genomes_dir.mkdir(parents=True, exist_ok=True)

    def ensure_baseline(self, baseline: Optional[JudgeGenome] = None) -> JudgeGenome:
        if not list(self.genomes_dir.glob("*.json")):
            base = baseline or default_baseline_judge_genome()
            base.status = "active"
            self.save_genome(base)
            self._save_stack([base.judge_genome_id])
            return base
        return self.get_active_genome()

    def save_genome(self, genome: JudgeGenome) -> Path:
        p = self.genomes_dir / f"{genome.judge_genome_id}.json"
        p.write_text(genome.model_dump_json(indent=2), encoding="utf-8")
        return p

    def load_genome(self, judge_genome_id: str) -> JudgeGenome:
        p = self.genomes_dir / f"{judge_genome_id}.json"
        if not p.exists():
            raise KeyError(f"JudgeGenome not found: {judge_genome_id}")
        return JudgeGenome.model_validate_json(p.read_text(encoding="utf-8"))

    def list_genomes(self, status: Optional[JudgeGenomeStatus] = None) -> List[JudgeGenome]:
        items: List[JudgeGenome] = []
        for p in sorted(self.genomes_dir.glob("*.json")):
            g = JudgeGenome.model_validate_json(p.read_text(encoding="utf-8"))
            if status is None or g.status == status:
                items.append(g)
        items.sort(key=lambda x: x.created_at, reverse=True)
        return items

    def _load_stack(self) -> List[str]:
        if not self.active_path.exists():
            return []
        return list(json.loads(self.active_path.read_text(encoding="utf-8")).get("history") or [])

    def _save_stack(self, history: List[str]) -> None:
        self.active_path.write_text(
            json.dumps({"active": history[-1] if history else None, "history": history}, indent=2),
            encoding="utf-8",
        )

    def get_active_genome(self) -> JudgeGenome:
        stack = self._load_stack()
        if stack:
            try:
                return self.load_genome(stack[-1])
            except KeyError:
                pass
        genomes = self.list_genomes()
        if genomes:
            return genomes[0]
        return self.ensure_baseline()

    def approve_genome(
        self,
        judge_genome_id: str,
        registry: Optional[JudgeOperatorRegistry] = None,
    ) -> JudgeGenome:
        genome = self.load_genome(judge_genome_id)
        if registry is not None:
            ok, errs = validate_judge_genome_invariants(genome, registry)
            if not ok:
                raise ValueError(f"Refusing to approve JudgeGenome '{judge_genome_id}': {errs}")
        stack = self._load_stack()
        if stack and stack[-1] != judge_genome_id:
            try:
                prev = self.load_genome(stack[-1])
                if prev.status == "active":
                    prev.status = "archived"
                    self.save_genome(prev)
            except KeyError:
                pass
        if not stack or stack[-1] != judge_genome_id:
            stack.append(judge_genome_id)
        self._save_stack(stack)
        genome.status = "active"
        self.save_genome(genome)
        return genome

    def reject_genome(self, judge_genome_id: str, reason: str = "") -> JudgeGenome:
        genome = self.load_genome(judge_genome_id)
        genome.status = "rejected"
        if reason:
            genome.rationale = f"{genome.rationale}\n[REJECTED]: {reason}".strip()
        self.save_genome(genome)
        return genome

    def rollback_genome(self) -> JudgeGenome:
        stack = self._load_stack()
        if len(stack) < 2:
            raise ValueError("No previous JudgeGenome to roll back to.")
        cur_id = stack.pop()
        prev_id = stack[-1]
        self._save_stack(stack)
        try:
            cur = self.load_genome(cur_id)
            cur.status = "archived"
            self.save_genome(cur)
        except KeyError:
            pass
        prev = self.load_genome(prev_id)
        prev.status = "active"
        self.save_genome(prev)
        return prev

    def record_calibration_sample(self, sample: JudgeCalibrationSample) -> JudgeCalibrationSample:
        existing = self.list_calibration_samples()
        if any(s.sample_id == sample.sample_id for s in existing):
            return sample
        with self.samples_path.open("a", encoding="utf-8") as f:
            f.write(sample.model_dump_json() + "\n")
        return sample

    def list_calibration_samples(self, split: Optional[Literal["train", "holdout"]] = None) -> List[JudgeCalibrationSample]:
        if not self.samples_path.exists():
            return []
        out: List[JudgeCalibrationSample] = []
        for line in self.samples_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                s = JudgeCalibrationSample.model_validate_json(line)
                if split is None or s.split == split:
                    out.append(s)
            except Exception:
                continue
        return out


class JudgeRSIProposer:
    """Human-Anchored Recursive Self-Improvement Engine for AutoJudgeEngine.

    Strictly decoupled from generator RSI:
    - Ground-truth anchor = Human-verified `JudgeCalibrationSample`s (train + isolated holdout)
    - Never touches `immutable=True` hard-veto operators
    - Promotes a candidate `JudgeGenome` to `proposed` ONLY if train improves AND holdout does not regress!
    """

    def __init__(
        self,
        judge_engine: Any,
        archive: JudgeArchive,
        fact_sheet: EvidenceFactSheet,
        meta_llm_model: Optional[str] = None,
    ) -> None:
        self.judge = judge_engine
        self.archive = archive
        self.fact_sheet = fact_sheet
        self.meta_llm_model = meta_llm_model

    async def _eval_split(
        self,
        genome: JudgeGenome,
        samples: List[JudgeCalibrationSample],
        concurrency: int = 4,
    ) -> Tuple[Any, List[Dict[str, Any]]]:
        from .auto_judge import compute_calibration_metrics

        sem = asyncio.Semaphore(max(1, concurrency))

        async def _one(s: JudgeCalibrationSample) -> Dict[str, Any]:
            async with sem:
                r = await self.judge.evaluate_image(
                    reference_image_path=s.reference_image_path,
                    generated_image_path=s.generated_image_path,
                    fact_sheet=self.fact_sheet,
                    archetype=s.archetype,
                    expected_aspect_ratio=s.expected_aspect_ratio,
                    expected_lines=s.expected_lines,
                    forbid_text=s.forbid_text,
                    run_ocr_gate=True,
                    task_goal=s.task_goal,
                    acceptance_criteria=s.acceptance_criteria,
                    user_prompt=s.task_goal,
                    judge_genome=genome,
                )
            return {
                "id": s.sample_id,
                "archetype": s.archetype,
                "gt_pass": s.gt_pass,
                "gt_tier": s.gt_tier,
                "human_note": s.human_note,
                "pred_pass": r.passed,
                "pred_score": r.score,
                "issues": [f"{i.code}({i.severity}): {i.message}" for i in r.issues[:4]],
            }

        records = list(await asyncio.gather(*(_one(s) for s in samples)))
        metrics = compute_calibration_metrics(genome.judge_genome_id, records)
        return metrics, records

    async def run_evolution_cycle(
        self,
        train_samples: Optional[List[JudgeCalibrationSample]] = None,
        holdout_samples: Optional[List[JudgeCalibrationSample]] = None,
        concurrency: int = 4,
    ) -> JudgeRSIRunReport:
        baseline = self.archive.get_active_genome()
        train_set = train_samples if train_samples is not None else self.archive.list_calibration_samples("train")
        holdout_set = holdout_samples if holdout_samples is not None else self.archive.list_calibration_samples("holdout")

        if not train_set:
            return JudgeRSIRunReport(
                baseline_genome_id=baseline.judge_genome_id,
                accepted=False,
                rejection_reason="No train calibration samples available.",
            )

        # Step 1: Measure active JudgeGenome on train split
        base_train_m, base_train_recs = await self._eval_split(baseline, train_set, concurrency=concurrency)
        errors = [r for r in base_train_recs if r["gt_pass"] != r["pred_pass"]]
        base_train_dict = {
            "accuracy": base_train_m.pass_fail_accuracy,
            "f1": base_train_m.f1,
            "fpr": base_train_m.false_positive_rate,
            "fnr": base_train_m.false_negative_rate,
            "spearman": base_train_m.spearman_rank_corr,
        }
        if not errors:
            return JudgeRSIRunReport(
                baseline_genome_id=baseline.judge_genome_id,
                accepted=False,
                rejection_reason="Baseline JudgeGenome already achieved 100% pass/fail agreement on train split.",
                train_errors_found=0,
                baseline_train=base_train_dict,
            )

        # Step 2: Reflect on train FP/FN disagreements -> propose ONE scoped JudgeGenome refinement
        schema_json = json.dumps(JudgeRSIProposalSpec.model_json_schema(), ensure_ascii=False)
        sys_prompt = (
            "You are a Meta-Judge RSI Architect optimizing a Multimodal Auto-Judge against human ground-truth labels.\n"
            "Inspect the False Positive (gt_pass=False but pred_pass=True — missed defect!) and False Negative "
            "(gt_pass=True but pred_pass=False — false reject!) errors on the train split.\n"
            "Propose ONE minimal, high-leverage, DISPOSABLE `JudgeChecklistRule` (`prunable=true`) OR toggle `enable_cove_callout_check` "
            "OR slightly adjust `pass_score_threshold` (strictly within [0.72, 0.86]).\n"
            "HARD RULES:\n"
            "- ALWAYS scope `new_checklist_rule.applies_to_archetypes` to the specific affected archetype(s) so you NEVER cause false rejects on other archetypes.\n"
            "- Keep `new_checklist_rule.content` concise (<= 60 words) and actionable for a visual judge.\n"
            "- NEVER weaken compliance or safety checks.\n"
            f"Return STRICT JSON matching schema:\n{schema_json}"
        )
        user_msg = (
            f"CURRENT JUDGE GENOME:\n{baseline.model_dump_json(indent=2)}\n\n"
            f"TRAIN DISAGREEMENTS ({len(errors)}/{len(train_set)}):\n{json.dumps(errors, ensure_ascii=False, indent=2)}\n"
        )
        res = await self.judge.client.chat_json(
            model=self.meta_llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
        )
        spec = JudgeRSIProposalSpec.model_validate(res["data"])

        cand = copy.deepcopy(baseline)
        cand.judge_genome_id = f"jgen_rsi_{uuid4().hex[:8]}"
        cand.parent_genome_id = baseline.judge_genome_id
        cand.status = "proposed"
        cand.evolution_kind = "judge_rsi_additive"
        diffs: List[str] = []

        if spec.new_checklist_rule is not None:
            rule = spec.new_checklist_rule
            rule.prunable = True
            existing_ids = {r.rule_id for r in cand.checklist_rules}
            if rule.rule_id not in existing_ids:
                cand.checklist_rules.append(rule)
                scope = ",".join(rule.applies_to_archetypes) if rule.applies_to_archetypes else "global"
                diffs.append(f"+rule:{rule.rule_id}[{scope}]")

        if spec.enable_cove_callout_check is not None and spec.enable_cove_callout_check != cand.enable_cove_callout_check:
            cand.enable_cove_callout_check = spec.enable_cove_callout_check
            diffs.append(f"~enable_cove_callout_check={cand.enable_cove_callout_check}")

        if spec.pass_score_threshold is not None:
            bounded_t = round(max(0.68, min(0.90, float(spec.pass_score_threshold))), 3)
            if bounded_t != cand.pass_score_threshold:
                cand.pass_score_threshold = bounded_t
                diffs.append(f"~pass_score_threshold={bounded_t}")

        if cand.fingerprint_hash() == baseline.fingerprint_hash():
            return JudgeRSIRunReport(
                baseline_genome_id=baseline.judge_genome_id,
                accepted=False,
                rejection_reason="Proposal produced no structural change to JudgeGenome.",
                train_errors_found=len(errors),
                baseline_train=base_train_dict,
            )

        # Step 3: L0 Immutable Invariants Gate ($0)
        ok_inv, inv_errs = validate_judge_genome_invariants(cand, self.judge.registry)
        if not ok_inv:
            return JudgeRSIRunReport(
                baseline_genome_id=baseline.judge_genome_id,
                accepted=False,
                rejection_reason=f"Blocked by L0 Judge Invariant Gate: {inv_errs}",
                train_errors_found=len(errors),
                baseline_train=base_train_dict,
            )

        # Step 4: Verify candidate on train AND isolated unseen holdout split!
        cand_train_m, _ = await self._eval_split(cand, train_set, concurrency=concurrency)
        cand_train_dict = {
            "accuracy": cand_train_m.pass_fail_accuracy,
            "f1": cand_train_m.f1,
            "fpr": cand_train_m.false_positive_rate,
            "fnr": cand_train_m.false_negative_rate,
            "spearman": cand_train_m.spearman_rank_corr,
        }

        base_holdout_dict: Dict[str, float] = {}
        cand_holdout_dict: Dict[str, float] = {}
        holdout_ok = True
        if holdout_set:
            base_ho_m, _ = await self._eval_split(baseline, holdout_set, concurrency=concurrency)
            cand_ho_m, _ = await self._eval_split(cand, holdout_set, concurrency=concurrency)
            base_holdout_dict = {
                "accuracy": base_ho_m.pass_fail_accuracy,
                "f1": base_ho_m.f1,
                "fpr": base_ho_m.false_positive_rate,
                "fnr": base_ho_m.false_negative_rate,
                "spearman": base_ho_m.spearman_rank_corr,
            }
            cand_holdout_dict = {
                "accuracy": cand_ho_m.pass_fail_accuracy,
                "f1": cand_ho_m.f1,
                "fpr": cand_ho_m.false_positive_rate,
                "fnr": cand_ho_m.false_negative_rate,
                "spearman": cand_ho_m.spearman_rank_corr,
            }
            holdout_ok = (cand_ho_m.f1 >= base_ho_m.f1 - 0.01) and (
                cand_ho_m.pass_fail_accuracy >= base_ho_m.pass_fail_accuracy - 0.01
            )

        train_improved = (cand_train_m.f1 > base_train_m.f1) or (
            cand_train_m.pass_fail_accuracy > base_train_m.pass_fail_accuracy
        )
        diff_summary = "; ".join(diffs)

        if not train_improved or not holdout_ok:
            reason = (
                "Candidate failed to improve train split metrics."
                if not train_improved
                else f"Candidate regressed on unseen holdout split (base_f1={base_holdout_dict.get('f1')}, cand_f1={cand_holdout_dict.get('f1')})."
            )
            return JudgeRSIRunReport(
                baseline_genome_id=baseline.judge_genome_id,
                candidate_genome_id=cand.judge_genome_id,
                accepted=False,
                rejection_reason=reason,
                train_errors_found=len(errors),
                baseline_train=base_train_dict,
                candidate_train=cand_train_dict,
                baseline_holdout=base_holdout_dict,
                candidate_holdout=cand_holdout_dict,
                diff_summary=diff_summary,
            )

        cand.train_metrics = cand_train_dict
        cand.holdout_metrics = cand_holdout_dict
        cand.rationale = f"{spec.proposal_title}: {spec.rationale}"
        cand.diff_summary = diff_summary
        self.archive.save_genome(cand)
        return JudgeRSIRunReport(
            baseline_genome_id=baseline.judge_genome_id,
            candidate_genome_id=cand.judge_genome_id,
            accepted=True,
            train_errors_found=len(errors),
            baseline_train=base_train_dict,
            candidate_train=cand_train_dict,
            baseline_holdout=base_holdout_dict,
            candidate_holdout=cand_holdout_dict,
            diff_summary=diff_summary,
        )

    async def prune_obsolete_judge_rules(
        self,
        samples: Optional[List[JudgeCalibrationSample]] = None,
        vlm_label: str = "upgraded_vlm",
        concurrency: int = 4,
    ) -> Optional[JudgeGenome]:
        """Leave-One-Rule-Out Subtractive Pruning for JudgeGenome when the underlying VLM upgrades!"""
        baseline = self.archive.get_active_genome()
        eval_set = samples if samples is not None else self.archive.list_calibration_samples()
        prunable_rules = [r for r in baseline.checklist_rules if r.enabled and r.prunable]
        if not eval_set or not prunable_rules:
            return None

        base_m, _ = await self._eval_split(baseline, eval_set, concurrency=concurrency)
        cand = copy.deepcopy(baseline)
        cand.judge_genome_id = f"jgen_prune_{uuid4().hex[:8]}"
        cand.parent_genome_id = baseline.judge_genome_id
        cand.status = "proposed"
        cand.evolution_kind = "judge_rsi_prune"
        pruned: List[str] = []

        for rule in cand.checklist_rules:
            if not (rule.enabled and rule.prunable):
                continue
            trial = copy.deepcopy(cand)
            for tr in trial.checklist_rules:
                if tr.rule_id == rule.rule_id:
                    tr.enabled = False
            trial_m, _ = await self._eval_split(trial, eval_set, concurrency=concurrency)
            if trial_m.f1 >= base_m.f1 and trial_m.pass_fail_accuracy >= base_m.pass_fail_accuracy:
                rule.enabled = False
                if vlm_label not in rule.pruned_on_vlms:
                    rule.pruned_on_vlms.append(vlm_label)
                pruned.append(rule.rule_id)

        if not pruned:
            return None

        cand.diff_summary = f"pruned_judge_rules={pruned} on {vlm_label}"
        cand.rationale = f"Leave-One-Rule-Out Judge pruning removed {len(pruned)} obsolete rule(s) with zero calibration loss."
        self.archive.save_genome(cand)
        return cand
