from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


QualityTier = Literal["quality", "balanced", "fast"]
LLMRole = Literal["planner", "text", "router", "judge", "default"]


class ModelCapabilityEntry(BaseModel):
    """Metadata for a single model in the runtime Model Catalog (mirrors Lovart's 67-model catalog)."""

    model_id: str
    family: str
    modalities: List[str] = Field(default_factory=list)  # t2i, i2i, edit, native_text_ko, llm, vlm
    strengths: List[str] = Field(default_factory=list)
    effort: Literal["high", "medium", "fast"] = "high"
    est_unit_cost_usd: float = 0.04  # per image call, or per 1M input/output blend for LLM
    prompt_price_per_1m: float = 0.0
    completion_price_per_1m: float = 0.0
    fallback_models: List[str] = Field(default_factory=list)


class ModelRouteDecision(BaseModel):
    selected_model: str
    fallback_models: List[str] = Field(default_factory=list)
    route_reason: str
    est_unit_cost_usd: float = 0.0


def _token_count(usage: Dict[str, Any], field: str, alias: str) -> int:
    """Ignore invalid counters independently, without discarding valid siblings."""
    if isinstance(usage, dict):
        for key in (field, alias):
            value = usage.get(key)
            if isinstance(value, bool):
                continue
            if isinstance(value, float) and not value.is_integer():
                continue
            try:
                count = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if count > 0:
                return count
    return 0


class CostAccumulator(BaseModel):
    """Tracks real-time per-step token usage and estimated USD cost across a run or thread."""

    total_cost_usd: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    image_calls: int = 0
    video_calls: int = 0
    llm_calls: int = 0
    breakdown: List[Dict[str, Any]] = Field(default_factory=list)

    def record_llm(
        self,
        phase: str,
        model_id: str,
        usage: Dict[str, Any],
        router: "ModelCatalogRouter",
    ) -> float:
        p_tok = _token_count(usage, "prompt_tokens", "input_tokens")
        c_tok = _token_count(usage, "completion_tokens", "output_tokens")
        cost = router.estimate_llm_cost(model_id, p_tok, c_tok)
        self.llm_calls += 1
        self.total_prompt_tokens += p_tok
        self.total_completion_tokens += c_tok
        self.total_cost_usd = round(self.total_cost_usd + cost, 12)
        self.breakdown.append(
            {
                "kind": "llm",
                "phase": phase,
                "model": model_id,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "cost_usd": round(cost, 12),
            }
        )
        return cost

    def record_image(
        self,
        phase: str,
        model_id: str,
        router: "ModelCatalogRouter",
        count: int = 1,
    ) -> float:
        cost = router.estimate_image_cost(model_id, count=count)
        self.image_calls += count
        self.total_cost_usd = round(self.total_cost_usd + cost, 12)
        self.breakdown.append(
            {
                "kind": "image",
                "phase": phase,
                "model": model_id,
                "count": count,
                "cost_usd": round(cost, 12),
            }
        )
        return cost

    def record_video(
        self,
        phase: str,
        model_id: str,
        router: "ModelCatalogRouter",
        count: int = 1,
    ) -> float:
        cost = router.estimate_video_cost(model_id, count=count)
        self.video_calls += count
        self.total_cost_usd = round(self.total_cost_usd + cost, 12)
        self.breakdown.append(
            {
                "kind": "video",
                "phase": phase,
                "model": model_id,
                "count": count,
                "cost_usd": round(cost, 12),
            }
        )
        return cost


DEFAULT_OPENLUX_CATALOG: List[ModelCapabilityEntry] = [
    # --- Flagship Image Generation / Editing Models (verified on OpenLux /v1/models) ---
    ModelCapabilityEntry(
        model_id="gpt-image-2.5-sunburst",
        family="gpt-image",
        modalities=["t2i", "i2i", "edit", "native_text_ko"],
        strengths=["studio_hero", "product_lock", "anchor_t2i", "ecommerce_photoreal", "high_fidelity"],
        effort="high",
        est_unit_cost_usd=0.055,
        fallback_models=["gpt-image-2.6-sunburst", "doubao-seedream-5-5-261028", "gpt-image-1.5"],
    ),
    ModelCapabilityEntry(
        model_id="gpt-image-2.6-sunburst",
        family="gpt-image",
        modalities=["t2i", "i2i", "edit", "native_text_ko"],
        strengths=["studio_hero", "product_lock", "ecommerce_photoreal"],
        effort="high",
        est_unit_cost_usd=0.060,
        fallback_models=["gpt-image-2.5-sunburst", "gpt-image-1.5"],
    ),
    ModelCapabilityEntry(
        model_id="gemini-3.1-flash-image",
        family="gemini-image",
        modalities=["t2i", "i2i", "edit", "native_text_ko", "infographic", "callout_tag", "tryon"],
        strengths=["infographic", "callout_tag", "tryon", "native_typography", "surgical_text_edit", "touch_edit", "multi_ref"],
        effort="high",
        est_unit_cost_usd=0.040,
        fallback_models=["gpt-image-2.5-sunburst", "gpt-image-2.6-sunburst", "gpt-image-1.5"],
    ),
    ModelCapabilityEntry(
        model_id="gemini-nano-banana-2.1",
        family="nano-banana",
        modalities=["t2i", "i2i", "edit", "native_text_ko"],
        strengths=["native_typography", "surgical_text_edit", "touch_edit", "multilingual_cjk_ko"],
        effort="high",
        est_unit_cost_usd=0.045,
        fallback_models=["gemini-3.1-flash-image", "gpt-image-2.5-sunburst", "gpt-image-1.5"],
    ),
    ModelCapabilityEntry(
        model_id="doubao-seedream-5-5-261028",
        family="seedream",
        modalities=["t2i", "i2i", "edit"],
        strengths=["lifestyle_editorial", "korean_aesthetic", "fast_ecommerce"],
        effort="medium",
        est_unit_cost_usd=0.035,
        fallback_models=["gpt-image-2.5-sunburst", "gpt-image-1.5"],
    ),
    ModelCapabilityEntry(
        model_id="qwen-image-3.0-pro",
        family="qwen-image",
        modalities=["t2i", "i2i", "edit", "native_text_ko"],
        strengths=["cjk_typography", "poster_layout", "promo_banner"],
        effort="medium",
        est_unit_cost_usd=0.035,
        fallback_models=["gpt-image-2.5-sunburst", "gpt-image-1.5"],
    ),
    ModelCapabilityEntry(
        model_id="gpt-image-1.5",
        family="gpt-image",
        modalities=["t2i", "i2i", "edit"],
        strengths=["tier_c_fast", "budget_studio"],
        effort="fast",
        est_unit_cost_usd=0.025,
        fallback_models=["gpt-image-2.5-sunburst"],
    ),
    # --- I2V Video Generation Models ---
    ModelCapabilityEntry(
        model_id="doubao-seedance-2-5-flash-261115",
        family="seedance",
        modalities=["i2v"],
        strengths=["product_loop", "fast_i2v", "ecommerce_autoplay"],
        effort="fast",
        est_unit_cost_usd=0.18,
        fallback_models=["doubao-seedance-2-5-260628", "wan2.6-i2v"],
    ),
    ModelCapabilityEntry(
        model_id="doubao-seedance-2-5-260628",
        family="seedance",
        modalities=["i2v"],
        strengths=["product_loop", "hero_motion", "high_fidelity_i2v"],
        effort="high",
        est_unit_cost_usd=0.30,
        fallback_models=["doubao-seedance-2-5-flash-261115", "wan2.6-i2v"],
    ),
    ModelCapabilityEntry(
        model_id="wan2.6-i2v",
        family="wan",
        modalities=["i2v"],
        strengths=["product_loop", "tryon_motion", "smooth_camera"],
        effort="medium",
        est_unit_cost_usd=0.22,
        fallback_models=["doubao-seedance-2-5-flash-261115"],
    ),
    # --- LLM / VLM Models ---
    ModelCapabilityEntry(
        model_id="gemini-3.8-flash:stable",
        family="gemini",
        modalities=["llm", "vlm"],
        strengths=["fast_json", "vlm_critic", "semantic_ocr", "skill_routing"],
        effort="medium",
        prompt_price_per_1m=0.15,
        completion_price_per_1m=0.60,
        fallback_models=["gpt-5.4", "claude-sonnet-5-5"],
    ),
    ModelCapabilityEntry(
        model_id="gpt-5.4",
        family="openai",
        modalities=["llm", "vlm"],
        strengths=["deep_planning", "complex_copy", "vlm_critic"],
        effort="high",
        prompt_price_per_1m=2.50,
        completion_price_per_1m=10.00,
        fallback_models=["gemini-3.8-flash:stable"],
    ),
    ModelCapabilityEntry(
        model_id="claude-sonnet-5-5",
        family="anthropic",
        modalities=["llm", "vlm"],
        strengths=["deep_planning", "complex_copy", "vlm_critic"],
        effort="high",
        prompt_price_per_1m=3.00,
        completion_price_per_1m=15.00,
        fallback_models=["gpt-5.4", "gemini-3.8-flash:stable"],
    ),
    ModelCapabilityEntry(
        model_id="cfm",
        family="qwen3.5",
        modalities=["llm"],
        strengths=[
            "deep_planning",
            "complex_copy",
            "fast_json",
            "tool_calling",
            "skill_routing",
            "text_judge",
            "internal_cfm",
        ],
        effort="high",
        prompt_price_per_1m=0.0,
        completion_price_per_1m=0.0,
        fallback_models=[],
    ),
]


class ModelCatalogRouter:
    """Dynamic capability-based Model Router (Lovart `generate_media_v2` model catalog replica).

    Routes each image/edit/LLM call based on `tool_hint`, `typography_mode`, `is_anchor`,
    `is_t2i`, and `quality_tier`, while computing transparent per-step cost estimates.
    """

    def __init__(
        self,
        entries: Optional[List[ModelCapabilityEntry]] = None,
        routing_overrides: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self._catalog: Dict[str, ModelCapabilityEntry] = {
            e.model_id: e.model_copy(deep=True) for e in (entries or DEFAULT_OPENLUX_CATALOG)
        }
        if (os.getenv("CFM_SUPPORTS_VISION") or "").strip().lower() in ("1", "true", "yes", "on"):
            cfm_key = (os.getenv("CFM_MODEL") or "cfm").strip() or "cfm"
            if cfm_key in self._catalog and "vlm" not in self._catalog[cfm_key].modalities:
                self._catalog[cfm_key].modalities.append("vlm")
        # Archetype -> [primary_model, fallback_1, ...] loaded from HarnessGenome / Pareto fingerprints
        self._routing_overrides: Dict[str, List[str]] = dict(routing_overrides or {})

    def load_routing_overrides(self, routing_overrides: Dict[str, List[str]]) -> None:
        self._routing_overrides = dict(routing_overrides or {})

    @staticmethod
    def recompute_pareto_routing_matrix(
        fingerprints: List[Any],
        min_acceptable_score: float = 0.70,
        quality_tie_margin: float = 0.03,
        archetype_to_probes: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, List[str]]:
        """Data-driven Pareto Routing Matrix recomputation from measured ModelCapabilityFingerprints.

        Maps each archetype to its empirical probe dimension(s), filters models meeting
        `min_acceptable_score`, and ranks by quality (breaking near-ties within `quality_tie_margin`
        by lower `est_unit_cost_usd` and lower `avg_latency_sec`). Zero hardcoded model names!
        """
        legacy_probes = {
            "callout_tag": ["callout_anchor_precision", "multi_item_count_lock"],
            "hero_multi_item": ["verbatim_ko_copy_compliance", "multi_item_count_lock"],
            "infographic": ["grid_2x2_infographic_ar"],
            "colorway_grid": ["grid_2x2_infographic_ar"],
            "tryon": ["tryon_physical_scale"],
            "multi_ref_story": ["multi_ref_person_continuity", "tryon_physical_scale"],
            "studio_hero": ["multi_item_count_lock"],
        }
        matrix: Dict[str, List[str]] = {}
        probe_map = legacy_probes if archetype_to_probes is None else archetype_to_probes
        for arch, probes in probe_map.items():
            scored: List[tuple[float, float, float, str]] = []
            for fp in fingerprints:
                vals = [fp.probe_scores[p] for p in probes if p in fp.probe_scores]
                if not vals:
                    continue
                arch_score = sum(vals) / len(vals)
                if arch_score >= min_acceptable_score:
                    scored.append((arch_score, fp.est_unit_cost_usd, fp.avg_latency_sec, fp.model_id))
            if not scored:
                continue
            best_q = max(s[0] for s in scored)
            # Pareto tie-break: models within `quality_tie_margin` of best_q compete on cost & latency!
            scored.sort(
                key=lambda item: (
                    0 if (best_q - item[0]) <= quality_tie_margin else 1,
                    item[1] if (best_q - item[0]) <= quality_tie_margin else -item[0],
                    item[2],
                )
            )
            matrix[arch] = [item[3] for item in scored]
        return matrix

    def register_model(self, entry: ModelCapabilityEntry) -> None:
        self._catalog[entry.model_id] = entry

    def list_models(self, modality: Optional[str] = None) -> List[ModelCapabilityEntry]:
        items = list(self._catalog.values())
        if modality:
            items = [m for m in items if modality in m.modalities]
        return items

    def describe_for_planner(self) -> List[Dict[str, Any]]:
        """Compact catalog summary fed to DynamicTaskPlanner for `tool_hint` selection."""
        return [
            {
                "model_id": m.model_id,
                "modalities": m.modalities,
                "strengths": m.strengths,
                "effort": m.effort,
                "est_unit_cost_usd": m.est_unit_cost_usd,
            }
            for m in self._catalog.values()
            if any(mod in m.modalities for mod in ("t2i", "i2i", "edit"))
        ]

    def select_image_model(
        self,
        tool_hint: str = "",
        typography_mode: Optional[str] = None,
        is_anchor: bool = False,
        is_t2i: bool = False,
        is_surgical_edit: bool = False,
        quality_tier: QualityTier = "quality",
        explicit_model: Optional[str] = None,
        reference_item_count: Optional[int] = None,
        has_multi_ref: bool = False,
    ) -> ModelRouteDecision:
        # 1. Respect explicit user/ReAct model override first
        if explicit_model:
            entry = self._catalog.get(explicit_model)
            return ModelRouteDecision(
                selected_model=explicit_model,
                fallback_models=list(entry.fallback_models) if entry else ["gpt-image-2.5-sunburst", "gpt-image-1.5"],
                route_reason=f"Explicit model override: {explicit_model}",
                est_unit_cost_usd=entry.est_unit_cost_usd if entry else 0.05,
            )

        hint = (tool_hint or "").lower().strip()

        # 2. Explicit family/editorial hints first
        if "seedream" in hint or "editorial_fast" in hint:
            return self._pick("doubao-seedream-5-5-261028", "Editorial lifestyle routed to Seedream 5.5")
        if "qwen" in hint:
            return self._pick("qwen-image-3.0-pro", "Explicit Qwen CJK poster tool_hint")
        if "nano_banana" in hint:
            return self._pick("gemini-nano-banana-2.1", "Explicit Nano Banana 2.1 tool_hint")

        # 3. Fast / Tier C budget routing
        if quality_tier == "fast" or hint == "fast" or "tier_c" in hint or "budget" in hint:
            return self._pick("gpt-image-1.5", "Tier-C fast/budget routing")

        # 3.5. Data-driven HarnessGenome / Pareto Fingerprint routing overrides (zero code edits on model upgrade!)
        archetype_key: Optional[str] = None
        if "callout" in hint:
            archetype_key = "callout_tag"
        elif has_multi_ref and ("tryon" in hint or "scene" in hint or "story" in hint or not hint):
            archetype_key = "multi_ref_story"
        elif any(k in hint for k in ("tryon", "try_on")):
            archetype_key = "tryon"
        elif any(k in hint for k in ("colorway", "swatch")):
            archetype_key = "colorway_grid"
        elif any(k in hint for k in ("infographic", "comparison")):
            archetype_key = "infographic"
        elif is_surgical_edit or any(k in hint for k in ("touch_edit", "text_edit")):
            archetype_key = "touch_edit"
        elif (reference_item_count or 0) >= 2 and (
            typography_mode == "track_b_native" or "native_text" in hint or "promo_poster" in hint or "hero" in hint
        ):
            archetype_key = "hero_multi_item"
        elif "studio" in hint or is_anchor:
            archetype_key = "studio_hero"

        if archetype_key and archetype_key in self._routing_overrides and self._routing_overrides[archetype_key]:
            chain = [m for m in dict.fromkeys(self._routing_overrides[archetype_key]) if m]
            primary = chain[0]
            entry = self._catalog.get(primary)
            extra_fb = entry.fallback_models if entry else ["gpt-image-2.5-sunburst"]
            fallbacks = [m for m in dict.fromkeys(list(chain[1:]) + list(extra_fb)) if m and m != primary]
            return ModelRouteDecision(
                selected_model=primary,
                fallback_models=fallbacks,
                route_reason=f"Data-driven HarnessGenome Pareto route for '{archetype_key}' -> {primary}",
                est_unit_cost_usd=entry.est_unit_cost_usd if entry else 0.05,
            )

        # 4. Multi-reference continuity (e.g. Scene 2 referencing BOTH product + Scene 1 person anchor)
        #    and Try-On / Infographic / Colorway Grid / Touch Edit -> Gemini 3.1 Flash Image (native multi-ref + 1:1 lock)
        if has_multi_ref and ("tryon" in hint or "scene" in hint or "story" in hint or not hint):
            return self._pick(
                "gemini-3.1-flash-image",
                "Multi-reference identity/scene fusion routed to Gemini 3.1 Flash Image (v1beta native multi-image)",
            )
        if is_surgical_edit or any(k in hint for k in ("touch_edit", "text_edit")):
            return self._pick(
                "gemini-3.1-flash-image",
                f"Surgical edit '{hint or 'surgical_edit'}' routed to Gemini 3.1 Flash Image (v1beta native)",
            )
        if any(k in hint for k in ("tryon", "try_on", "infographic", "colorway", "swatch", "comparison")):
            return self._pick(
                "gemini-3.1-flash-image",
                f"Archetype '{hint}' routed to Gemini 3.1 Flash Image (v1beta native + aspectRatio lock)",
            )

        # 5. Benchmark-proven rule: Multi-item count lock (e.g. 4-pack callout tag diagram or 4-pack hero with verbatim copy)
        #    -> GPT Image 2.5 Sunburst has superior exact item-count & zero-hallucination verbatim text compliance!
        if "callout" in hint or (
            (reference_item_count or 0) >= 2
            and (typography_mode == "track_b_native" or "native_text" in hint or "promo_poster" in hint or "hero" in hint)
        ):
            return self._pick(
                "gpt-image-2.5-sunburst",
                f"Multi-item count lock (items={reference_item_count}) / callout tag routed to GPT Image 2.5 Sunburst (benchmark-proven higher item & verbatim copy fidelity)",
            )

        # 6. Single-item Track B native typography / promo poster -> Gemini 3.1 Flash Image with GPT-Image fallback
        if typography_mode == "track_b_native" or "native_text" in hint or "promo_poster" in hint:
            return self._pick(
                "gemini-3.1-flash-image",
                "Single-item Track B native typography / promo text routed to Gemini 3.1 Flash Image (v1beta native)",
            )

        # 7. Zero-source T2I shared_anchor or photoreal studio product lock -> GPT Image 2.5 Sunburst
        if is_anchor or is_t2i:
            return self._pick(
                "gpt-image-2.5-sunburst",
                "Shared anchor / T2I hero routed to GPT Image 2.5 Sunburst (Lovart Stage-1 parity)",
            )

        return self._pick(
            "gpt-image-2.5-sunburst",
            "Default high-fidelity studio/product lock routed to GPT Image 2.5 Sunburst",
        )

    def _pick(self, model_id: str, reason: str) -> ModelRouteDecision:
        entry = self._catalog.get(model_id)
        if entry is None:
            return ModelRouteDecision(
                selected_model=model_id,
                fallback_models=["gpt-image-2.5-sunburst", "gpt-image-1.5"],
                route_reason=reason,
                est_unit_cost_usd=0.05,
            )
        return ModelRouteDecision(
            selected_model=entry.model_id,
            fallback_models=list(entry.fallback_models),
            route_reason=reason,
            est_unit_cost_usd=entry.est_unit_cost_usd,
        )

    def select_llm_model(
        self,
        role: LLMRole = "default",
        explicit_model: Optional[str] = None,
    ) -> ModelRouteDecision:
        """Select text/planner/router/judge LLM model honoring role env vars (including internal Qwen 3.5 `cfm`).

        Resolution priority:
        1. `explicit_model` passed in code
        2. Role-specific env var:
           - planner / router -> `PLANNER_MODEL`
           - text             -> `TEXT_LLM_MODEL`
           - judge            -> `TEXT_JUDGE_MODEL`
        3. `DEFAULT_LLM_MODEL`
        4. `CFM_MODEL` (or `"cfm"`) when `CFM_BASE_URL` is set
        5. Catalog default (`gemini-3.8-flash:stable`)
        """
        if explicit_model:
            entry = self._catalog.get(explicit_model)
            return ModelRouteDecision(
                selected_model=explicit_model,
                fallback_models=list(entry.fallback_models) if entry else [],
                route_reason=f"Explicit LLM override for role='{role}': {explicit_model}",
                est_unit_cost_usd=0.0,
            )

        role_env_map = {
            "planner": "PLANNER_MODEL",
            "router": "PLANNER_MODEL",
            "text": "TEXT_LLM_MODEL",
            "judge": "TEXT_JUDGE_MODEL",
            "default": "DEFAULT_LLM_MODEL",
        }
        env_key = role_env_map.get(role, "DEFAULT_LLM_MODEL")
        chosen = (os.getenv(env_key) or "").strip()
        if chosen:
            reason = f"Env {env_key} selected for role='{role}': {chosen}"
        else:
            chosen = (os.getenv("DEFAULT_LLM_MODEL") or "").strip()
            if chosen:
                reason = f"Env DEFAULT_LLM_MODEL selected for role='{role}': {chosen}"
            elif (os.getenv("CFM_BASE_URL") or "").strip():
                chosen = (os.getenv("CFM_MODEL") or "cfm").strip() or "cfm"
                reason = f"Internal Qwen 3.5 CFM_BASE_URL configured -> '{chosen}' for role='{role}'"
            else:
                chosen = "gemini-3.8-flash:stable"
                reason = f"Default catalog LLM selected for role='{role}': {chosen}"

        entry = self._catalog.get(chosen)
        return ModelRouteDecision(
            selected_model=chosen,
            fallback_models=list(entry.fallback_models) if entry else [],
            route_reason=reason,
            est_unit_cost_usd=0.0,
        )

    def estimate_llm_cost(self, model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
        p_tok = max(0, int(prompt_tokens or 0))
        c_tok = max(0, int(completion_tokens or 0))
        entry = self._catalog.get(model_id)
        if not entry:
            return (p_tok * 0.5 + c_tok * 1.5) / 1_000_000.0
        return (
            p_tok * entry.prompt_price_per_1m
            + c_tok * entry.completion_price_per_1m
        ) / 1_000_000.0

    def select_video_model(
        self,
        tool_hint: str = "",
        quality_tier: QualityTier = "quality",
        explicit_model: Optional[str] = None,
    ) -> ModelRouteDecision:
        if explicit_model:
            entry = self._catalog.get(explicit_model)
            return ModelRouteDecision(
                selected_model=explicit_model,
                fallback_models=list(entry.fallback_models) if entry else ["doubao-seedance-2-5-flash-261115", "wan2.6-i2v"],
                route_reason=f"Explicit video model override: {explicit_model}",
                est_unit_cost_usd=entry.est_unit_cost_usd if entry else 0.20,
            )
        hint = (tool_hint or "").lower().strip()
        if "wan" in hint:
            return self._pick("wan2.6-i2v", "Explicit Wan I2V hint")
        if quality_tier == "fast" or "fast" in hint or "flash" in hint:
            return self._pick("doubao-seedance-2-5-flash-261115", "Fast/budget I2V routed to Seedance 2.5 Flash")
        if "hero_motion" in hint or "high_fidelity" in hint:
            return self._pick("doubao-seedance-2-5-260628", "High-fidelity I2V routed to Seedance 2.5")
        return self._pick("doubao-seedance-2-5-flash-261115", "Default Coupang autoplay I2V routed to Seedance 2.5 Flash")

    def estimate_image_cost(self, model_id: str, count: int = 1) -> float:
        entry = self._catalog.get(model_id)
        unit = entry.est_unit_cost_usd if entry else 0.05
        return unit * count

    def estimate_video_cost(self, model_id: str, count: int = 1) -> float:
        entry = self._catalog.get(model_id)
        unit = entry.est_unit_cost_usd if entry else 0.20
        return unit * count
