from __future__ import annotations

import copy
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import yaml
from pydantic import BaseModel, Field

from .eval_suite import run_l0_deterministic_gate
from .genome import CrutchModule, HarnessArchive, HarnessGenome
from ..tools.media_gateway import OpenLuxClient


NOISE_PATTERNS = (
    "readtimeout",
    "upstream_unavailable",
    "503",
    "429",
    "connection reset",
    "client_quota",
)


class CuratedFailureCluster(BaseModel):
    pattern_key: str
    count: int
    affected_tasks: List[str] = Field(default_factory=list)
    sample_messages: List[str] = Field(default_factory=list)
    models_involved: List[str] = Field(default_factory=list)


class CuratedPositivePattern(BaseModel):
    skill_combo: List[str]
    sample_count: int
    avg_score: float
    avg_cost_usd: float
    sample_plan_summaries: List[str] = Field(default_factory=list)


class GEPACurationReport(BaseModel):
    runs_scanned: int = 0
    noise_events_filtered: int = 0
    failure_clusters: List[CuratedFailureCluster] = Field(default_factory=list)
    positive_patterns: List[CuratedPositivePattern] = Field(default_factory=list)


class RSIProposalSpec(BaseModel):
    """Structured LLM proposal for an additive HarnessGenome crutch or control knob adjustment."""

    proposal_title: str
    rationale: str
    new_crutch_module: Optional[CrutchModule] = None
    control_knob_updates: Dict[str, Any] = Field(default_factory=dict)


class GEPATraceCurator:
    """GEPA-Curator inspired Trajectory Denoiser.

    Scans historical `orchestrator_result.json` runs:
    - Filters transient infra/network noise (timeouts, 503s, quota errors) so RSI never overfits to noise
    - Clusters genuine recurring Critic failures (for additive RSI)
    - Clusters recurring high-score positive workflows (for Lovart Arti 2.0 style positive Skill distillation)
    """

    def __init__(self, only_product_key: Optional[str] = None) -> None:
        self.only_product_key = only_product_key

    @staticmethod
    def _is_transient_noise(message: str) -> bool:
        low = (message or "").lower()
        return any(tok in low for tok in NOISE_PATTERNS)

    def curate_outputs_root(
        self,
        outputs_root: str | Path,
        min_failure_count: int = 2,
        min_positive_samples: int = 3,
        only_genome_id: Optional[str] = None,
    ) -> GEPACurationReport:
        root = Path(outputs_root).expanduser().resolve()
        if not root.exists():
            return GEPACurationReport()

        fail_buckets: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "tasks": set(), "messages": [], "models": set()}
        )
        pos_buckets: Dict[tuple[str, ...], Dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "scores": [], "costs": [], "plans": []}
        )
        runs_scanned = 0
        noise_filtered = 0

        for res_file in sorted(root.rglob("orchestrator_result.json")):
            try:
                data = json.loads(res_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if self.only_product_key and data.get("product_key") != self.only_product_key:
                continue
            if only_genome_id and data.get("harness_genome_id") != only_genome_id:
                continue
            runs_scanned += 1
            task_outputs = data.get("task_outputs") or {}
            task_verdicts = data.get("task_verdicts") or {}

            final_scores: List[float] = []
            for tid, verdicts in task_verdicts.items():
                model_used = str((task_outputs.get(tid) or {}).get("model") or "unknown")
                if verdicts:
                    final_scores.append(float(verdicts[-1].get("score") or 0.0))
                for v in verdicts:
                    if not v.get("passed", True):
                        issues = v.get("issues") or []
                        if not issues and v.get("suggested_fix"):
                            issues = [{"code": "CRITIC_FAIL", "message": v["suggested_fix"]}]
                        for iss in issues:
                            msg = str(iss.get("message") or "")
                            if self._is_transient_noise(msg):
                                noise_filtered += 1
                                continue
                            code = str(iss.get("code") or "CRITIC_FAIL")
                            b = fail_buckets[code]
                            b["count"] += 1
                            b["tasks"].add(tid)
                            b["models"].add(model_used)
                            if msg and len(b["messages"]) < 5:
                                b["messages"].append(msg[:180])

            # Positive high-score workflow clustering (Arti 2.0 positive distillation!)
            min_s = min(final_scores) if final_scores else 0.0
            if not data.get("needs_human_review", True) and final_scores and min_s >= 0.72:
                skills_key = tuple(data.get("active_skills") or [data.get("skill_used") or "default"])
                pb = pos_buckets[skills_key]
                pb["count"] += 1
                pb["scores"].append(sum(final_scores) / len(final_scores))
                pb["costs"].append(float((data.get("cost_summary") or {}).get("total_cost_usd") or 0.0))
                ps = str((data.get("plan") or {}).get("plan_summary") or "")
                if ps and len(pb["plans"]) < 4:
                    pb["plans"].append(ps[:160])

        failure_clusters = [
            CuratedFailureCluster(
                pattern_key=code,
                count=b["count"],
                affected_tasks=sorted(b["tasks"]),
                sample_messages=b["messages"],
                models_involved=sorted(b["models"]),
            )
            for code, b in sorted(fail_buckets.items(), key=lambda kv: kv[1]["count"], reverse=True)
            if b["count"] >= min_failure_count
        ]
        positive_patterns = [
            CuratedPositivePattern(
                skill_combo=list(skey),
                sample_count=pb["count"],
                avg_score=round(sum(pb["scores"]) / len(pb["scores"]), 4),
                avg_cost_usd=round(sum(pb["costs"]) / len(pb["costs"]), 4),
                sample_plan_summaries=pb["plans"],
            )
            for skey, pb in sorted(pos_buckets.items(), key=lambda kv: kv[1]["count"], reverse=True)
            if pb["count"] >= min_positive_samples
        ]
        return GEPACurationReport(
            runs_scanned=runs_scanned,
            noise_events_filtered=noise_filtered,
            failure_clusters=failure_clusters,
            positive_patterns=positive_patterns,
        )


class MetaHarnessRSIProposer:
    """Outer-Loop Bidirectional Meta-Harness RSI Engine.

    Strictly operates ONLY on the mutable `HarnessGenome` (never modifies frozen compliance
    code or evaluation suites!) and gates every candidate through L0 before archiving as `proposed`.
    """

    def __init__(
        self,
        client: OpenLuxClient,
        archive: HarnessArchive,
        skills_root: str | Path,
        sample_product_json: str | Path,
        sample_image: str | Path,
        llm_model: Optional[str] = None,
    ) -> None:
        self.client = client
        self.archive = archive
        self.skills_root = Path(skills_root).expanduser().resolve()
        self.sample_product_json = Path(sample_product_json).expanduser().resolve()
        self.sample_image = Path(sample_image).expanduser().resolve()
        cfm_default = (os.getenv("CFM_MODEL") or "cfm").strip() if (os.getenv("CFM_BASE_URL") or "").strip() else None
        self.llm_model = (
            llm_model
            or (os.getenv("PLANNER_MODEL") or "").strip()
            or (os.getenv("DEFAULT_LLM_MODEL") or "").strip()
            or cfm_default
        )
        self.curator = GEPATraceCurator()

    async def propose_additive_evolution(
        self,
        outputs_root: str | Path,
        min_failure_count: int = 2,
        only_genome_id: Optional[str] = None,
        deduplicate_archive: bool = True,
    ) -> Optional[HarnessGenome]:
        """Diagnose GEPA-curated failure clusters -> propose a targeted, scoped CrutchModule -> L0 gate -> Archive."""
        curation = self.curator.curate_outputs_root(
            outputs_root,
            min_failure_count=min_failure_count,
            only_genome_id=only_genome_id,
        )
        if not curation.failure_clusters:
            return None

        baseline = self.archive.get_active_genome("default") or self.archive.ensure_baseline()

        # Deduplicate against already-addressed failure codes in active/proposed genomes!
        already_addressed_codes: set[str] = set()
        if deduplicate_archive:
            for g in self.archive.list_genomes():
                if g.status in ("proposed", "approved", "active"):
                    for cm in g.crutch_modules:
                        if cm.enabled and cm.target_failure_code:
                            already_addressed_codes.add(cm.target_failure_code)

        fresh_clusters = [
            fc for fc in curation.failure_clusters if fc.pattern_key not in already_addressed_codes
        ]
        if not fresh_clusters:
            return None
        primary_failure_code = fresh_clusters[0].pattern_key

        schema_json = json.dumps(RSIProposalSpec.model_json_schema(), ensure_ascii=False)
        sys_prompt = (
            "You are a Meta-Harness Recursive Self-Improvement (RSI) Architect.\n"
            "Inspect the GEPA-curated recurring failure clusters and the current HarnessGenome.\n"
            "Propose ONE minimal, high-leverage, DISPOSABLE CrutchModule (`prunable=true`) or ControlKnobs tweak "
            "that fixes the root cause without bloating prompts.\n"
            "HARD SAFETY RULES:\n"
            "- Keep `new_crutch_module.content` concise (<= 60 words) and set `prunable=true` + `sunset_probe` so future stronger base models can automatically prune it!\n"
            "- ALWAYS set `new_crutch_module.applies_to_archetypes` to the specific affected archetype(s) (e.g. ['callout_tag'], ['hero_multi_item'], ['infographic'], ['tryon']) so the crutch NEVER contaminates unrelated archetypes!\n"
            f"- Set `new_crutch_module.target_failure_code` to '{primary_failure_code}'.\n"
            "- NEVER suggest weakening compliance checks or removing safety invariants.\n"
            f"Return STRICT JSON matching schema:\n{schema_json}"
        )
        filtered_curation = curation.model_copy(update={"failure_clusters": fresh_clusters})
        user_msg = (
            f"CURATED FAILURE CLUSTERS:\n{filtered_curation.model_dump_json(indent=2)}\n\n"
            f"CURRENT ACTIVE HARNESS GENOME:\n{baseline.model_dump_json(indent=2)}\n"
        )
        res = await self.client.chat_json(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
        )
        spec = RSIProposalSpec.model_validate(res["data"])

        cand = copy.deepcopy(baseline)
        cand.genome_id = f"gen_rsi_add_{uuid4().hex[:8]}"
        cand.parent_genome_id = baseline.genome_id
        cand.status = "proposed"
        cand.evolution_kind = "additive"
        diffs: List[str] = []

        if spec.new_crutch_module is not None:
            mod = spec.new_crutch_module
            mod.prunable = True  # Enforce disposability for future model upgrades!
            if not mod.target_failure_code:
                mod.target_failure_code = primary_failure_code
            existing_ids = {c.module_id for c in cand.crutch_modules}
            if mod.module_id not in existing_ids:
                cand.crutch_modules.append(mod)
                scope_desc = ",".join(mod.applies_to_archetypes) if mod.applies_to_archetypes else "global"
                diffs.append(f"+crutch:{mod.module_id} [{scope_desc}] ({mod.title})")

        allowed_knobs = set(type(cand.control_knobs).model_fields.keys())
        proposed_knob_patch = {
            k: v for k, v in (spec.control_knob_updates or {}).items() if k in allowed_knobs
        }
        if proposed_knob_patch:
            merged_knobs = {**cand.control_knobs.model_dump(), **proposed_knob_patch}
            try:
                cand.control_knobs = type(cand.control_knobs).model_validate(merged_knobs)
                for k, v in proposed_knob_patch.items():
                    diffs.append(f"~knob:{k}={v}")
            except Exception:
                # Reject invalid out-of-bounds knob proposal cleanly without corrupting archive JSON
                pass

        # Skip no-op proposals that don't actually change the genome fingerprint
        if cand.fingerprint_hash() == baseline.fingerprint_hash():
            return None

        # Gate candidate through L0 Immutable Invariants ($0) before saving!
        l0 = run_l0_deterministic_gate(
            genome=cand,
            skills_root=self.skills_root,
            sample_product_json=self.sample_product_json,
            sample_image=self.sample_image,
        )
        if not l0.passed:
            return None

        cand.compliance_pass_rate = 1.0
        cand.rationale = f"{spec.proposal_title}: {spec.rationale}"
        cand.diff_summary = "; ".join(diffs) or "No structural diff"
        self.archive.save_genome(cand)
        return cand

    def distill_positive_workflow_skill_drafts(
        self,
        outputs_root: str | Path,
        min_positive_samples: int = 3,
    ) -> List[Dict[str, Any]]:
        """Lovart Arti 2.0 Positive Distillation: cluster recurring high-score runs into reusable workflow Skill drafts."""
        curation = self.curator.curate_outputs_root(outputs_root, min_positive_samples=min_positive_samples)
        drafts: List[Dict[str, Any]] = []
        for idx, pat in enumerate(curation.positive_patterns, 1):
            slug = f"auto-distilled-workflow-{idx}"
            frontmatter = {
                "name": slug,
                "title": f"自动蒸馏高分工作流 ({', '.join(pat.skill_combo)})",
                "description": (
                    f"基于 {pat.sample_count} 次高分实测（均分 {pat.avg_score:.2f}、"
                    f"均成本 ${pat.avg_cost_usd:.3f}）自动蒸馏的成功多模态编排模式。"
                ),
                "version": "1.0.0",
                "namespace": "user-generated",
                "kind": "workflow",
                "extended": {
                    "tool_policy": {
                        "mode": "permissive",
                        "enforcement": "enforce",
                        "allowed_tools": [],
                    }
                },
            }
            yaml_str = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
            md = (
                f"---\n{yaml_str}\n---\n\n"
                "## 自动蒸馏成功范式\n"
                + "\n".join(f"- {s}" for s in pat.sample_plan_summaries)
                + "\n"
            )
            drafts.append(
                {
                    "skill_name": slug,
                    "source_skills": pat.skill_combo,
                    "sample_count": pat.sample_count,
                    "avg_score": pat.avg_score,
                    "avg_cost_usd": pat.avg_cost_usd,
                    "markdown_draft": md,
                }
            )
        return drafts
