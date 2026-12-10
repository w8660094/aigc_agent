from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Union

from ..kb.store import KnowledgeBaseRegistry
from ..tools.media_gateway import OpenLuxClient
from ..tools.model_router import CostAccumulator, ModelCatalogRouter
from .schemas import (
    CandidateAudienceSegment,
    ItemUnderstandingResult,
    PersonalizationBrief,
    UserBehaviorContext,
    UserProfileResult,
)


class UserProfileAgent:
    """User Profile & Interest Agent + Profile-to-Item Audience Alignment Engine.

    Responsibilities:
    1. `build_profile(user_context)`: distills heterogeneous user behavior signals (clicks, purchases,
       search queries, saved items, explicit preferences) grounded in `dwd_user_behavior_events` KB schema
       into structured `UserProfileResult`.
    2. `align_profile_with_item(profile, item_understanding, target_segment_id)`:
       matches the user profile against `ItemUnderstandingResult.candidate_audiences` (or selects a
       requested cohort in cohort-only mode) and synthesizes a fact-safe `PersonalizationBrief`
       (`copy_conditioning` + `visual_conditioning`) consumed by downstream text/image/video generators!
    """

    def __init__(
        self,
        client: OpenLuxClient,
        llm_model: Optional[str] = None,
        model_router: Optional[ModelCatalogRouter] = None,
        kb_registry: Optional[KnowledgeBaseRegistry] = None,
    ) -> None:
        self.client = client
        self.llm_model = llm_model
        self.model_router = model_router or ModelCatalogRouter()
        self.kb = kb_registry

    async def build_profile(
        self,
        user_context: Union[UserBehaviorContext, Dict[str, Any]],
        cost_accumulator: Optional[CostAccumulator] = None,
        kb_context: str = "",
    ) -> UserProfileResult:
        ctx = (
            user_context
            if isinstance(user_context, UserBehaviorContext)
            else UserBehaviorContext.model_validate(user_context or {})
        )

        has_signals = any(
            [
                ctx.recent_clicks,
                ctx.recent_purchases,
                ctx.search_queries,
                ctx.saved_items,
                ctx.explicit_preferences,
                ctx.demographics,
                ctx.raw_signals,
            ]
        )
        if not has_signals:
            return UserProfileResult(
                user_id=ctx.user_id,
                profile_summary="冷启动通用用户（暂无明确历史兴趣信号，建议采用清晰客观的通用高转化表达）。",
                life_stage_and_persona="通用冷启动买家",
                interest_tags=[],
                style_preferences=["清晰直观", "自然真实"],
                price_sensitivity="unknown",
                decision_triggers=["核心规格清晰", "真实评价透明"],
                taboo_angles=[],
                confidence=0.15,
                model_id="cold_start_default",
                cost_usd=0.0,
            )

        schema_json = json.dumps(UserProfileResult.model_json_schema(), ensure_ascii=False)
        sys_prompt = (
            "You are a Privacy-Safe E-Commerce User Profile & Interest Modeling Agent.\n"
            "Synthesize the user's behavioral signals (clicks, purchases, searches, saved items, preferences) "
            "into a structured `UserProfileResult` to guide personalized commerce copy and visual styling.\n"
            "RULES:\n"
            "1. Stay grounded in the provided signals; do NOT invent private PII or unsupported extreme stereotypes.\n"
            "2. Extract concrete `interest_tags`, `style_preferences` (both visual aesthetic & copy tone), "
            "`price_sensitivity` ('value_driven'|'balanced'|'quality_first'|'unknown'), `decision_triggers`, and `taboo_angles`.\n"
            "3. Calibrate `confidence` (0..1) honestly based on signal richness.\n"
            f"Return STRICT JSON matching schema:\n{schema_json}"
        )
        resolved_kb = kb_context
        if not resolved_kb and self.kb is not None:
            resolved_kb, _ = self.kb.build_role_context(
                "profile_agent",
                query="dwd_user_behavior_events personalization audience cold_start",
                top_k=2,
                max_chars=1600,
            )
        kb_section = f"{resolved_kb}\n\n" if resolved_kb else ""
        user_msg = f"{kb_section}USER BEHAVIOR CONTEXT:\n{ctx.model_dump_json(indent=2)}\nSet `user_id` to '{ctx.user_id}'."

        try:
            res = await self.client.chat_json(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
            )
            cost = 0.0
            if cost_accumulator is not None:
                cost = cost_accumulator.record_llm(
                    "user_profile", res["model"], res.get("usage") or {}, self.model_router
                )
            data = dict(res["data"] or {})
            data["user_id"] = ctx.user_id
            data["model_id"] = str(res.get("model") or "")
            data["cost_usd"] = round(cost, 6)
            return UserProfileResult.model_validate(data)
        except Exception:
            fallback_tags = list(dict.fromkeys(ctx.explicit_preferences + ctx.search_queries))[:6]
            return UserProfileResult(
                user_id=ctx.user_id,
                profile_summary=f"基于用户近期偏好信号（{', '.join(fallback_tags) or '基础行为'}）生成的兜底画像。",
                interest_tags=fallback_tags,
                style_preferences=list(ctx.explicit_preferences[:4]),
                price_sensitivity="balanced",
                decision_triggers=["真实属性匹配"],
                confidence=0.35,
                model_id="deterministic_fallback",
                cost_usd=0.0,
            )

    async def align_profile_with_item(
        self,
        item_understanding: Optional[ItemUnderstandingResult] = None,
        user_profile: Optional[UserProfileResult] = None,
        target_segment_id: Optional[str] = None,
        cost_accumulator: Optional[CostAccumulator] = None,
    ) -> PersonalizationBrief:
        """Align UserProfileResult x ItemUnderstandingResult (or target cohort) into a PersonalizationBrief."""
        # Case 1: Neither profile nor item understanding available -> general brief
        if user_profile is None and item_understanding is None:
            return PersonalizationBrief(mode="general", match_reasoning="No user profile or item understanding supplied.")

        # Case 2: Cohort-targeted mode (no user_profile, or explicit target_segment_id without user_profile)
        if user_profile is None and item_understanding is not None:
            seg = item_understanding.get_segment(target_segment_id)
            if seg is None:
                return PersonalizationBrief(
                    mode="general",
                    highlighted_angles=item_understanding.verified_selling_angles[:3],
                    match_reasoning="Item understanding has no candidate audience segments.",
                )
            return self._brief_from_segment(seg, mode="cohort_targeted", user_id=None, score=0.85)

        # Case 3: User profile only (no item understanding yet)
        if user_profile is not None and item_understanding is None:
            return PersonalizationBrief(
                mode="user_personalized",
                user_id=user_profile.user_id,
                matched_segment_label=user_profile.life_stage_and_persona or user_profile.profile_summary[:40],
                match_score=round(user_profile.confidence, 3),
                match_reasoning="Conditioned directly from user profile (no item candidate cohorts provided).",
                highlighted_angles=user_profile.decision_triggers[:4],
                copy_conditioning=(
                    f"Target user persona: {user_profile.profile_summary}. "
                    f"Emphasize decision triggers: {user_profile.decision_triggers}. "
                    f"Preferred style/tone: {user_profile.style_preferences}. Avoid: {user_profile.taboo_angles}."
                ),
                visual_conditioning=(
                    f"Align scene mood and composition with user aesthetic preferences: {user_profile.style_preferences} "
                    f"(interests: {user_profile.interest_tags[:5]})."
                ),
                avoid_angles=list(user_profile.taboo_angles),
            )

        # Case 4: Full Personalization — UserProfileResult x ItemUnderstandingResult.candidate_audiences!
        assert user_profile is not None and item_understanding is not None
        explicit_seg = item_understanding.get_segment(target_segment_id, strict=True) if target_segment_id else None
        schema_json = json.dumps(PersonalizationBrief.model_json_schema(), ensure_ascii=False)
        sys_prompt = (
            "You are a Personalized Commerce Alignment Strategist.\n"
            "Given a User Profile (interests, style preferences, decision triggers, taboo angles) AND an Item Understanding "
            "(verified selling angles, review insights, and candidate target audiences), do the following:\n"
            "1. Select the best-matching `matched_segment_id` & `matched_segment_label` from `candidate_audiences` "
            "(or honor `EXPLICIT_TARGET_SEGMENT_ID` if specified).\n"
            "2. Produce concrete, actionable `copy_conditioning` (how to frame title, USP, product_summary, review_summary "
            "for THIS user/cohort) and `visual_conditioning` (scene mood, lighting, props, styling for THIS user/cohort).\n"
            "3. STRICT FACTUALITY GUARDRAIL: You may ONLY select/emphasize verified facts & real review points already present "
            "in the Item Understanding — NEVER ask downstream generators to invent specs, prices, materials, or hide negative reviews!\n"
            f"Return STRICT JSON matching schema:\n{schema_json}"
        )
        user_msg = (
            f"EXPLICIT_TARGET_SEGMENT_ID: {explicit_seg.segment_id if explicit_seg else 'none (auto-match best segment)'}\n\n"
            f"USER PROFILE:\n{user_profile.model_dump_json(indent=2)}\n\n"
            f"ITEM UNDERSTANDING:\n{item_understanding.model_dump_json(indent=2)}\n"
        )

        try:
            res = await self.client.chat_json(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
            )
            if cost_accumulator is not None:
                cost_accumulator.record_llm(
                    "personalization_align", res["model"], res.get("usage") or {}, self.model_router
                )
            data = dict(res["data"] or {})
            data["mode"] = "user_personalized"
            data["user_id"] = user_profile.user_id
            if explicit_seg is not None:
                data["matched_segment_id"] = explicit_seg.segment_id
                data["matched_segment_label"] = explicit_seg.label
            return PersonalizationBrief.model_validate(data)
        except Exception:
            seg = explicit_seg or self._heuristic_best_segment(user_profile, item_understanding)
            if seg is not None:
                brief = self._brief_from_segment(
                    seg, mode="user_personalized", user_id=user_profile.user_id, score=0.75
                )
                brief.avoid_angles = list(dict.fromkeys(brief.avoid_angles + user_profile.taboo_angles))
                return brief
            return PersonalizationBrief(
                mode="user_personalized",
                user_id=user_profile.user_id,
                highlighted_angles=item_understanding.verified_selling_angles[:3],
                copy_conditioning=f"User preferences: {user_profile.style_preferences}",
                visual_conditioning=f"Visual mood: {user_profile.style_preferences}",
                avoid_angles=list(user_profile.taboo_angles),
            )

    @staticmethod
    def _heuristic_best_segment(
        profile: UserProfileResult, item: ItemUnderstandingResult
    ) -> Optional[CandidateAudienceSegment]:
        if not item.candidate_audiences:
            return None
        profile_blob = " ".join(
            [profile.profile_summary, profile.life_stage_and_persona]
            + profile.interest_tags
            + profile.style_preferences
            + profile.decision_triggers
        ).lower()
        best = item.candidate_audiences[0]
        best_hits = -1
        for seg in item.candidate_audiences:
            seg_tokens = (
                seg.label.lower().split()
                + [t.lower() for t in seg.core_scenarios]
                + [t.lower() for t in seg.key_decision_drivers]
            )
            hits = sum(1 for tok in seg_tokens if len(tok) >= 2 and tok in profile_blob)
            if hits > best_hits:
                best_hits = hits
                best = seg
        return best

    @staticmethod
    def _brief_from_segment(
        seg: CandidateAudienceSegment,
        *,
        mode: str,
        user_id: Optional[str],
        score: float,
    ) -> PersonalizationBrief:
        return PersonalizationBrief(
            mode=mode,  # type: ignore[arg-type]
            user_id=user_id,
            matched_segment_id=seg.segment_id,
            matched_segment_label=seg.label,
            match_score=score,
            match_reasoning=f"Targeted candidate audience '{seg.label}' (rank={seg.priority_rank}).",
            highlighted_angles=list(seg.key_decision_drivers[:4]),
            copy_conditioning=(
                f"Target Cohort: {seg.label} ({seg.demographics_hint}). "
                f"Focus scenarios: {seg.core_scenarios}. Key drivers: {seg.key_decision_drivers}. "
                f"Copy tone: {seg.preferred_copy_tone}. Address pain points: {seg.pain_points_to_address}."
            ),
            visual_conditioning=(
                f"Target Cohort Visual Style ({seg.label}): {seg.preferred_visual_style}. "
                f"Scenarios: {seg.core_scenarios}."
            ),
        )
