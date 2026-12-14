from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


PriceSensitivity = Literal["value_driven", "balanced", "quality_first", "unknown"]
PersonalizationMode = Literal["user_personalized", "cohort_targeted", "general"]


class CandidateAudienceSegment(BaseModel):
    """A fact-grounded candidate customer cohort inferred by ItemUnderstandingAgent for an item."""

    segment_id: str = Field(description="Stable snake_case cohort identifier, e.g. 'office_minimalist_women'")
    label: str = Field(description="Concise human-readable audience label")
    demographics_hint: str = Field(default="", description="Broad persona/lifestyle cue (never fabricated sensitive PII)")
    core_scenarios: List[str] = Field(default_factory=list, description="Concrete usage scenarios relevant to this cohort")
    key_decision_drivers: List[str] = Field(
        default_factory=list,
        description="Verified product value angles that drive purchase for this cohort",
    )
    preferred_copy_tone: str = Field(default="", description="Recommended copywriting tone & angle for this cohort")
    preferred_visual_style: str = Field(default="", description="Recommended scene/lighting/composition style")
    pain_points_to_address: List[str] = Field(default_factory=list)
    priority_rank: int = Field(default=1, ge=1)
    grounding_evidence: List[str] = Field(
        default_factory=list,
        description="Exact source attributes or review cues supporting this candidate cohort",
    )


class ItemUnderstandingResult(BaseModel):
    """Structured multimodal understanding of a Coupang item, including ranked candidate target audiences."""

    product_key: str
    core_positioning: str = Field(description="Fact-grounded summary of what the item is and its core value")
    verified_selling_angles: List[str] = Field(default_factory=list)
    usage_scenarios: List[str] = Field(default_factory=list)
    visual_style_dna: List[str] = Field(
        default_factory=list,
        description="Objective visual traits (color palette, finish, silhouette, set structure)",
    )
    review_insights_positive: List[str] = Field(default_factory=list)
    review_insights_negative: List[str] = Field(default_factory=list)
    risk_and_compliance_gaps: List[str] = Field(default_factory=list)
    candidate_audiences: List[CandidateAudienceSegment] = Field(
        default_factory=list,
        description="Ranked list (2..5) of candidate target audiences for cohort-level or personalized generation",
    )
    model_id: str = ""
    cost_usd: float = 0.0

    def get_segment(
        self, segment_id: Optional[str] = None, *, strict: bool = False
    ) -> Optional[CandidateAudienceSegment]:
        if not self.candidate_audiences:
            return None
        if segment_id:
            for seg in self.candidate_audiences:
                if seg.segment_id == segment_id:
                    return seg
            if strict:
                return None
        return sorted(self.candidate_audiences, key=lambda s: s.priority_rank)[0]


class UserBehaviorContext(BaseModel):
    """Structured user behavior & preference signals consumed by UserProfileAgent."""

    user_id: str = "anonymous"
    recent_clicks: List[str] = Field(default_factory=list)
    recent_purchases: List[str] = Field(default_factory=list)
    search_queries: List[str] = Field(default_factory=list)
    saved_items: List[str] = Field(default_factory=list)
    explicit_preferences: List[str] = Field(default_factory=list)
    demographics: Dict[str, Any] = Field(default_factory=dict)
    raw_signals: Dict[str, Any] = Field(default_factory=dict)


class UserProfileResult(BaseModel):
    """Synthesized user persona, interest tags & aesthetic/copy preferences produced by UserProfileAgent."""

    user_id: str
    profile_summary: str
    life_stage_and_persona: str = ""
    interest_tags: List[str] = Field(default_factory=list)
    style_preferences: List[str] = Field(default_factory=list)
    price_sensitivity: PriceSensitivity = "unknown"
    decision_triggers: List[str] = Field(default_factory=list)
    taboo_angles: List[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    model_id: str = ""
    cost_usd: float = 0.0


class PersonalizationBrief(BaseModel):
    """Conditioning bridge aligning UserProfileResult x ItemUnderstandingResult for downstream generation.

    Strictly subordinate to EvidenceFactSheet & SOPEvaluationPolicy:
    personalization adjusts framing, angle selection, copy tone, and scene aesthetic ONLY —
    it may NEVER fabricate unverified product specs or bypass compliance rules.
    """

    mode: PersonalizationMode = "general"
    user_id: Optional[str] = None
    matched_segment_id: Optional[str] = None
    matched_segment_label: str = ""
    match_score: float = Field(default=0.0, ge=0.0, le=1.0)
    match_reasoning: str = ""
    highlighted_angles: List[str] = Field(default_factory=list)
    copy_conditioning: str = ""
    visual_conditioning: str = ""
    avoid_angles: List[str] = Field(default_factory=list)
    non_negotiable_guardrail: str = (
        "Personalization may ONLY adjust angle selection, tone, and scene styling — "
        "NEVER fabricate unverified product specs/materials/prices, violate banned terms, or omit recurring negative reviews."
    )
