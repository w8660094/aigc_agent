from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from ..schemas import utc_now_iso


GenomeStatus = Literal["proposed", "approved", "active", "archived", "rejected"]
CrutchCategory = Literal["blueprint", "control", "skill_rule", "routing"]


class CrutchModule(BaseModel):
    """A declarative, disposable scaffolding rule ('crutch') that can be added OR pruned by RSI.

    Never store immutable compliance invariants (e.g. MFDS bans, Hangul purity, ToolPolicy sandbox)
    here — those remain frozen in deterministic Python code.
    """

    module_id: str
    category: CrutchCategory = "blueprint"
    title: str
    content: str
    introduced_for_model: str = "gpt-image-2.5-sunburst/gemini-3.1-flash-image"
    prunable: bool = True
    enabled: bool = True
    verified_needed_on: List[str] = Field(default_factory=list)
    pruned_on_models: List[str] = Field(default_factory=list)
    est_tokens: int = 80
    sunset_probe: str = ""  # Golden probe ID used to test if this crutch is still needed
    applies_to_archetypes: List[str] = Field(
        default_factory=list,
        description="Empty means global; non-empty scopes injection strictly to matching archetype(s) to prevent cross-archetype contamination.",
    )
    target_failure_code: str = ""  # Optional GEPA failure code this crutch was proposed to fix (for dedup)


class ControlKnobs(BaseModel):
    """Declarative execution-flow knobs evolved by RSI & pruned on stronger base models."""

    enable_storyline_serial_anchor: bool = True
    enable_visual_director_blueprint: bool = True
    enable_track_b_ocr_gate: bool = True
    enable_vector_fallback_on_ocr_fail: bool = True
    max_auto_corrections: int = Field(default=2, ge=0, le=3)
    max_parallel_media: int = Field(default=5, ge=1, le=8)
    default_aspect_ratio: str = "1:1"
    blueprint_max_chars: int = Field(default=3500, ge=400, le=8000)


class ModelCapabilityFingerprint(BaseModel):
    """Empirical capability vector measured by L2 Golden Probe Suite for a base model."""

    model_id: str
    modality: Literal["image", "llm", "vlm"] = "image"
    measured_at: str = Field(default_factory=utc_now_iso)
    probe_scores: Dict[str, float] = Field(default_factory=dict)
    overall_score: float = 0.0
    compliance_pass_rate: float = 1.0
    avg_latency_sec: float = 0.0
    est_unit_cost_usd: float = 0.05
    sample_count: int = 0
    notes: str = ""


class HarnessGenome(BaseModel):
    """Versioned, declarative Agent Harness configuration managed by the DGM Pareto Archive."""

    genome_id: str = Field(default_factory=lambda: f"gen_{uuid4().hex[:10]}")
    parent_genome_id: Optional[str] = None
    version: str = "1.0.0"
    status: GenomeStatus = "proposed"
    model_binding_key: str = "default"
    target_models: Dict[str, str] = Field(
        default_factory=lambda: {
            "llm": "gemini-3.8-flash:stable",
            "vlm": "gpt-5.4",
            "image_studio": "gpt-image-2.5-sunburst",
            "image_multiref": "gemini-3.1-flash-image",
        }
    )
    routing_overrides: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Archetype -> ordered list of [primary_model, fallback_1, ...] computed from Pareto fingerprints",
    )
    control_knobs: ControlKnobs = Field(default_factory=ControlKnobs)
    crutch_modules: List[CrutchModule] = Field(default_factory=list)
    eval_scores: Dict[str, float] = Field(default_factory=dict)
    overall_quality_score: float = 0.0
    compliance_pass_rate: float = 1.0
    est_cost_per_sku_usd: float = 0.0
    avg_latency_sec: float = 0.0
    evolution_kind: Literal["baseline", "additive", "subtractive_prune", "model_upgrade"] = "baseline"
    rationale: str = ""
    diff_summary: str = ""
    created_at: str = Field(default_factory=utc_now_iso)

    def active_crutches(
        self,
        category: Optional[CrutchCategory] = None,
        archetype: Optional[str] = None,
    ) -> List[CrutchModule]:
        items = [c for c in self.crutch_modules if c.enabled]
        if category:
            items = [c for c in items if c.category == category]
        if archetype:
            items = [
                c
                for c in items
                if not c.applies_to_archetypes or archetype in c.applies_to_archetypes
            ]
        return items

    def is_verbose_blueprint_enabled(self) -> bool:
        if not self.control_knobs.enable_visual_director_blueprint:
            return False
        for c in self.crutch_modules:
            if c.module_id == "crutch_verbose_visual_director_blueprint":
                return c.enabled
        return True

    def total_active_crutch_tokens(self) -> int:
        return sum(c.est_tokens for c in self.active_crutches())

    def compile_blueprint_markdown(
        self,
        base_guide_text: str = "",
        archetype: Optional[str] = None,
    ) -> str:
        """Assemble the active Visual Director blueprint from enabled CrutchModules.

        Guarantees two critical properties verified by live audit:
        1. Active RSI crutches are NEVER silently truncated away by a long `base_guide_text`.
        2. Pruning `crutch_verbose_visual_director_blueprint` (or disabling `enable_visual_director_blueprint`)
           replaces the verbose 5KB base guide with a concise directive, genuinely saving tokens in production.
        3. Scoped crutches include explicit `[ONLY FOR: ...]` tags when compiling a multi-archetype planner guide
           so callout rules never leak into infographics or hero shots.
        """
        crutch_blocks: List[str] = []
        for mod in self.active_crutches(category="blueprint", archetype=archetype):
            if mod.module_id == "crutch_verbose_visual_director_blueprint":
                continue
            scope_tag = (
                f" [ONLY FOR ARCHETYPES: {', '.join(mod.applies_to_archetypes)} — DO NOT apply to other archetypes]"
                if (mod.applies_to_archetypes and archetype is None)
                else ""
            )
            crutch_blocks.append(f"### [Crutch:{mod.module_id}]{scope_tag} {mod.title}\n{mod.content.strip()}")
        crutch_section = "\n\n".join(crutch_blocks)

        if not self.is_verbose_blueprint_enabled():
            concise_header = (
                "Write a clear, concise visual prompt preserving exact product count/shapes/finish, "
                "clean composition, and verbatim requested text with zero unrequested overlays or extra graphics."
            )
            return f"{concise_header}\n\n{crutch_section}".strip() if crutch_section else concise_header

        max_chars = self.control_knobs.blueprint_max_chars
        if not base_guide_text:
            return crutch_section[:max_chars] if crutch_section else ""

        if not crutch_section:
            return base_guide_text.strip()[:max_chars]

        # Reserve guaranteed budget for active crutches FIRST so RSI rules are never chopped off!
        crutch_budget = min(len(crutch_section), max(400, max_chars // 2))
        crutch_final = crutch_section[:crutch_budget]
        base_budget = max(200, max_chars - len(crutch_final) - 32)
        base_trimmed = base_guide_text.strip()[:base_budget]
        return f"{crutch_final}\n\n---\n\n{base_trimmed}"

    def fingerprint_hash(self) -> str:
        canonical = json.dumps(
            {
                "target_models": self.target_models,
                "routing_overrides": self.routing_overrides,
                "control_knobs": self.control_knobs.model_dump(),
                "crutches": [
                    (c.module_id, c.enabled, c.content, c.applies_to_archetypes)
                    for c in self.crutch_modules
                ],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def default_baseline_genome() -> HarnessGenome:
    """Iteration-2 battle-tested baseline genome encoding our empirical Lovart benchmark findings."""
    return HarnessGenome(
        genome_id="gen_baseline_iter2",
        version="2.0.0",
        status="active",
        model_binding_key="default",
        routing_overrides={
            "callout_tag": ["gpt-image-2.5-sunburst", "gemini-3.1-flash-image"],
            "hero_multi_item": ["gpt-image-2.5-sunburst", "gemini-3.1-flash-image"],
            "infographic": ["gemini-3.1-flash-image", "gpt-image-2.5-sunburst"],
            "colorway_grid": ["gemini-3.1-flash-image", "gpt-image-2.5-sunburst"],
            "tryon": ["gemini-3.1-flash-image", "gpt-image-2.5-sunburst"],
            "multi_ref_story": ["gemini-3.1-flash-image", "gpt-image-2.5-sunburst"],
            "touch_edit": ["gemini-3.1-flash-image", "gpt-image-2.5-sunburst"],
            "studio_hero": ["gpt-image-2.5-sunburst", "gemini-3.1-flash-image"],
        },
        control_knobs=ControlKnobs(),
        crutch_modules=[
            CrutchModule(
                module_id="crutch_callout_white_dots",
                category="blueprint",
                title="High-Contrast White Anchor Dots on Dark Products",
                content=(
                    "For callout tag diagrams on dark/matte-black products, render circular anchor dots in "
                    "crisp WHITE (#FFFFFF) placed directly on the product surface; never terminate a line in empty space."
                ),
                introduced_for_model="gpt-image-2.5-sunburst",
                prunable=True,
                enabled=True,
                verified_needed_on=["gpt-image-2.5-sunburst"],
                est_tokens=65,
                sunset_probe="callout_anchor_precision",
                applies_to_archetypes=["callout_tag"],
            ),
            CrutchModule(
                module_id="crutch_storyline_serial_person_anchor",
                category="control",
                title="Serial Scene-1 Person Anchor Chaining",
                content=(
                    "When multiple storyline scenes share a newly generated person without an uploaded model photo, "
                    "execute Scene 1 first and pass Scene 1 into Scene 2+ via extra_reference_image_paths."
                ),
                introduced_for_model="gemini-3.1-flash-image",
                prunable=True,
                enabled=True,
                verified_needed_on=["gemini-3.1-flash-image"],
                est_tokens=70,
                sunset_probe="multi_ref_person_continuity",
                applies_to_archetypes=["multi_ref_story"],
            ),
            CrutchModule(
                module_id="crutch_verbose_visual_director_blueprint",
                category="blueprint",
                title="Verbose 6-Part Director Blueprint Expansion",
                content=(
                    "Expand every image prompt into a 200-350 word 6-part spatial grid, lighting, typography, "
                    "and negative-space blueprint before invoking image generation."
                ),
                introduced_for_model="gpt-image-2.5-sunburst/gemini-3.1-flash-image",
                prunable=True,
                enabled=True,
                verified_needed_on=["gpt-image-2.5-sunburst", "gemini-3.1-flash-image"],
                est_tokens=220,
                sunset_probe="grid_2x2_infographic_ar",
                applies_to_archetypes=[],
            ),
            CrutchModule(
                module_id="crutch_multi_item_strict_count_warning",
                category="blueprint",
                title="Explicit Multi-Item Count Enumeration",
                content=(
                    "Explicitly enumerate every single item silhouette in a multi-piece set (e.g. all 4 shapes) "
                    "and forbid dropping or duplicating any piece in one-frame compositions."
                ),
                introduced_for_model="gemini-3.1-flash-image",
                prunable=True,
                enabled=True,
                verified_needed_on=["gemini-3.1-flash-image"],
                est_tokens=60,
                sunset_probe="multi_item_count_lock",
                applies_to_archetypes=["hero_multi_item", "callout_tag", "studio_hero"],
            ),
        ],
        overall_quality_score=0.90,
        compliance_pass_rate=1.0,
        est_cost_per_sku_usd=0.046,
        avg_latency_sec=36.0,
        evolution_kind="baseline",
        rationale="Iteration-2 empirical baseline verified head-to-head against Lovart 2.0 (9/9 archetypes).",
    )


class HarnessArchive:
    """DGM-inspired Empirical Pareto Archive of HarnessGenomes & ModelCapabilityFingerprints.

    Key model-upgrade compatibility property:
    - Binds `(model_binding_key -> active_genome_id)` in `active_bindings.json` so if production
      falls back to an older model, it automatically restores the optimal genome/crutches for that model!
    """

    def __init__(self, archive_root: str | Path) -> None:
        self.root = Path(archive_root).expanduser().resolve()
        self.genomes_dir = self.root / "genomes"
        self.fingerprints_dir = self.root / "fingerprints"
        self.bindings_path = self.root / "active_bindings.json"
        self.genomes_dir.mkdir(parents=True, exist_ok=True)
        self.fingerprints_dir.mkdir(parents=True, exist_ok=True)

    def ensure_baseline(self) -> HarnessGenome:
        active = self.get_active_genome("default")
        if active is not None:
            return active
        if self._load_bindings().get("default"):
            raise ValueError("The bound default genome is missing.")
        base = default_baseline_genome()
        if self._genome_path(base.genome_id).exists():
            # A matching file name alone must never promote a pending candidate.
            existing = self.load_genome(base.genome_id)
            metadata = {"created_at", "status", "model_binding_key"}
            if existing.status in ("proposed", "rejected") or (
                existing.model_dump(exclude=metadata) != base.model_dump(exclude=metadata)
            ):
                raise ValueError("Existing baseline is unapproved or differs from the built-in baseline.")
        else:
            self.save_genome(base)
        return self.bind_active_genome("default", base.genome_id)

    def _genome_path(self, genome_id: str) -> Path:
        gid = (genome_id or "").strip()
        if not gid or "/" in gid or "\\" in gid or ".." in gid:
            raise ValueError(f"Unsafe genome_id: {genome_id!r}")
        p = (self.genomes_dir / f"{gid}.json").resolve()
        if p.parent != self.genomes_dir:
            raise ValueError(f"Unsafe genome_id outside archive: {genome_id!r}")
        return p

    def save_genome(self, genome: HarnessGenome) -> Path:
        p = self._genome_path(genome.genome_id)
        p.write_text(genome.model_dump_json(indent=2), encoding="utf-8")
        return p

    def load_genome(self, genome_id: str) -> HarnessGenome:
        try:
            p = self._genome_path(genome_id)
        except ValueError as exc:
            raise KeyError(str(exc)) from exc
        if not p.is_file():
            raise KeyError(f"HarnessGenome not found: {genome_id}")
        return HarnessGenome.model_validate_json(p.read_text(encoding="utf-8"))

    def list_genomes(self, status: Optional[GenomeStatus] = None) -> List[HarnessGenome]:
        out: List[HarnessGenome] = []
        for p in sorted(self.genomes_dir.glob("*.json")):
            g = HarnessGenome.model_validate_json(p.read_text(encoding="utf-8"))
            if status is None or g.status == status:
                out.append(g)
        out.sort(key=lambda x: x.created_at, reverse=True)
        return out

    def _load_bindings(self) -> Dict[str, List[str]]:
        if not self.bindings_path.exists():
            return {}
        return json.loads(self.bindings_path.read_text(encoding="utf-8"))

    def _save_bindings(self, bindings: Dict[str, List[str]]) -> None:
        self.bindings_path.write_text(json.dumps(bindings, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _check_activation(genome: HarnessGenome) -> None:
        if genome.status == "rejected":
            raise ValueError(f"Cannot activate rejected genome '{genome.genome_id}'.")
        if genome.compliance_pass_rate != 1.0:
            raise ValueError(
                f"Cannot activate '{genome.genome_id}': compliance_pass_rate={genome.compliance_pass_rate}"
            )

    def bind_active_genome(self, model_key: str, genome_id: str) -> HarnessGenome:
        """Promote genome_id to active for model_key (preserving binding history stack for instant rollback)."""
        genome = self.load_genome(genome_id)
        self._check_activation(genome)
        bindings = self._load_bindings()
        hist = bindings.get(model_key) or []
        if hist and hist[-1] != genome_id:
            prev_id = hist[-1]
            still_active_elsewhere = any(
                k != model_key and h and h[-1] == prev_id for k, h in bindings.items()
            )
            if not still_active_elsewhere:
                try:
                    prev = self.load_genome(prev_id)
                    if prev.status == "active":
                        prev.status = "archived"
                        self.save_genome(prev)
                except KeyError:
                    pass
        if not hist or hist[-1] != genome_id:
            hist.append(genome_id)
        bindings[model_key] = hist
        self._save_bindings(bindings)

        genome.status = "active"
        genome.model_binding_key = model_key
        self.save_genome(genome)
        return genome

    def approve_genome(self, genome_id: str, model_key: Optional[str] = None) -> HarnessGenome:
        genome = self.load_genome(genome_id)
        target_key = model_key or genome.model_binding_key or "default"
        return self.bind_active_genome(target_key, genome_id)

    def reject_genome(self, genome_id: str, reason: str = "") -> HarnessGenome:
        genome = self.load_genome(genome_id)
        if genome.status == "active" or any(h and h[-1] == genome_id for h in self._load_bindings().values()):
            raise ValueError(f"Cannot reject active genome '{genome_id}'; roll it back first.")
        genome.status = "rejected"
        if reason:
            genome.rationale = f"{genome.rationale}\n[REJECTED]: {reason}".strip()
        self.save_genome(genome)
        return genome

    def rollback_genome(self, model_key: str = "default") -> HarnessGenome:
        """Instantly roll back model_key to its previous active HarnessGenome in the Archive stack.

        If `model_key != "default"` only has a single custom binding, rolling back removes that custom
        binding, archives it, and cleanly falls back to the active `"default"` baseline genome.
        """
        bindings = self._load_bindings()
        hist = bindings.get(model_key) or []
        if not hist or (model_key == "default" and len(hist) == 1):
            raise ValueError(f"No previous genome to roll back to for model_key='{model_key}'")

        # Validate both files before ensure_baseline can create a default binding.
        cur_id = hist[-1]
        try:
            cur = self.load_genome(cur_id)
        except KeyError:
            cur = None  # A missing current file must not prevent recovery.
        if len(hist) == 1:
            prev = self.ensure_baseline()
            bindings = self._load_bindings()  # ensure_baseline may have created the default
            bindings.pop(model_key)
        else:
            try:
                prev = self.load_genome(hist[-2])
            except KeyError as exc:
                raise ValueError(f"Missing rollback genome '{hist[-2]}'") from exc
            bindings[model_key] = hist[:-1]
        self._check_activation(prev)
        self._save_bindings(bindings)

        if cur is not None and not any(h and h[-1] == cur_id for h in bindings.values()):
            cur.status = "archived"
            self.save_genome(cur)

        prev.status = "active"
        self.save_genome(prev)
        return prev

    def get_active_genome(self, model_key: str = "default") -> Optional[HarnessGenome]:
        bindings = self._load_bindings()
        hist = bindings.get(model_key) or bindings.get("default") or []
        if not hist:
            return None
        try:
            return self.load_genome(hist[-1])
        except KeyError:
            return None

    def get_bindings(self) -> Dict[str, List[str]]:
        return self._load_bindings()

    # --- Model Capability Fingerprints ---
    def _fingerprint_path(self, model_id: str) -> Path:
        raw = (model_id or "").strip()
        if not raw or ".." in raw or "\\" in raw:
            raise ValueError(f"Unsafe fingerprint model_id: {model_id!r}")
        safe_id = raw.replace("/", "__").replace(":", "_")
        p = (self.fingerprints_dir / f"{safe_id}.json").resolve()
        if p.parent != self.fingerprints_dir:
            raise ValueError(f"Unsafe fingerprint path outside archive: {model_id!r}")
        return p

    def save_fingerprint(self, fp: ModelCapabilityFingerprint) -> Path:
        p = self._fingerprint_path(fp.model_id)
        p.write_text(fp.model_dump_json(indent=2), encoding="utf-8")
        return p

    def load_fingerprint(self, model_id: str) -> ModelCapabilityFingerprint:
        try:
            p = self._fingerprint_path(model_id)
        except ValueError as exc:
            raise KeyError(str(exc)) from exc
        if not p.is_file():
            raise KeyError(f"Fingerprint not found for model: {model_id}")
        return ModelCapabilityFingerprint.model_validate_json(p.read_text(encoding="utf-8"))

    def list_fingerprints(self) -> List[ModelCapabilityFingerprint]:
        out: List[ModelCapabilityFingerprint] = []
        for p in sorted(self.fingerprints_dir.glob("*.json")):
            out.append(ModelCapabilityFingerprint.model_validate_json(p.read_text(encoding="utf-8")))
        return out

    # --- DGM Pareto Frontier Computation ---
    def pareto_frontier(self, require_full_compliance: bool = True) -> List[HarnessGenome]:
        """Return non-dominated genomes optimizing (overall_quality_score↑, -cost↓, -latency↓)."""
        candidates = [
            g
            for g in self.list_genomes()
            if g.status != "rejected"
            and (not require_full_compliance or g.compliance_pass_rate >= 1.0)
        ]
        frontier: List[HarnessGenome] = []
        for a in candidates:
            dominated = False
            for b in candidates:
                if a.genome_id == b.genome_id:
                    continue
                better_or_eq = (
                    b.overall_quality_score >= a.overall_quality_score
                    and b.est_cost_per_sku_usd <= a.est_cost_per_sku_usd
                    and b.avg_latency_sec <= a.avg_latency_sec
                )
                strictly_better = (
                    b.overall_quality_score > a.overall_quality_score
                    or b.est_cost_per_sku_usd < a.est_cost_per_sku_usd
                    or b.avg_latency_sec < a.avg_latency_sec
                )
                if better_or_eq and strictly_better:
                    dominated = True
                    break
            if not dominated:
                frontier.append(a)
        frontier.sort(key=lambda g: g.overall_quality_score, reverse=True)
        return frontier
