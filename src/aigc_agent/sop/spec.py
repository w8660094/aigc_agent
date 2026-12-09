from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


TextLanguage = Literal["ko", "zh", "en", "ja", "any"]


class TextTaskEvalSpec(BaseModel):
    """Declarative business SOP evaluation rules for a text deliverable (title, usp, product_summary, review_summary, etc.)."""

    min_chars: Optional[int] = None
    max_chars: Optional[int] = None
    min_items: Optional[int] = None
    max_items: Optional[int] = None
    required_language: TextLanguage = "any"
    banned_terms: List[str] = Field(default_factory=list)
    banned_regex: List[str] = Field(default_factory=list)
    required_keywords: List[str] = Field(default_factory=list)
    forbid_unverified_numbers: bool = True
    forbid_pii: bool = False
    max_item_overlap_ratio: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="For list deliverables like USP, maximum token Jaccard overlap allowed between any 2 items.",
    )
    required_operators: List[str] = Field(default_factory=list)
    semantic_hard_vetoes: List[str] = Field(default_factory=list)
    rubric_criteria: List[str] = Field(default_factory=list)
    rubric_weights: Dict[str, float] = Field(default_factory=dict)
    pass_score_threshold: float = Field(default=0.78, ge=0.50, le=0.95)


class VisualEvalSpec(BaseModel):
    """Declarative business SOP evaluation rules for an image archetype (hero, callout_tag, infographic, tryon, etc.)."""

    required_aspect_ratio: Optional[str] = None
    required_operators: List[str] = Field(default_factory=list)
    visual_hard_vetoes: List[str] = Field(default_factory=list)
    rubric_criteria: List[str] = Field(default_factory=list)
    rubric_weights: Dict[str, float] = Field(default_factory=dict)
    pass_score_threshold: float = Field(default=0.78, ge=0.50, le=0.95)


class VideoEvalSpec(BaseModel):
    """Declarative business SOP evaluation rules for a video deliverable (product_loop, hero_motion, tryon_motion, etc.)."""

    min_duration_sec: Optional[float] = 2.0
    max_duration_sec: Optional[float] = 15.0
    require_silent: bool = True
    required_aspect_ratio: Optional[str] = None
    min_motion_delta: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum normalized inter-frame pixel delta required to catch frozen static videos (0 disables).",
    )
    drift_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    required_operators: List[str] = Field(default_factory=list)
    video_hard_vetoes: List[str] = Field(default_factory=list)
    rubric_criteria: List[str] = Field(default_factory=list)
    rubric_weights: Dict[str, float] = Field(default_factory=dict)
    pass_score_threshold: float = Field(default=0.78, ge=0.50, le=0.95)


def _union_str(a: List[str], b: List[str]) -> List[str]:
    out = list(a)
    for x in b:
        if x and x not in out:
            out.append(x)
    return out


def _tightest_min(a: Optional[int], b: Optional[int]) -> Optional[int]:
    vals = [v for v in (a, b) if v is not None]
    return max(vals) if vals else None


def _tightest_max(a: Optional[int], b: Optional[int]) -> Optional[int]:
    vals = [v for v in (a, b) if v is not None]
    return min(vals) if vals else None


def merge_text_specs(base: TextTaskEvalSpec, overlay: TextTaskEvalSpec) -> TextTaskEvalSpec:
    """Least-privilege / strictest-union merge of two TextTaskEvalSpecs."""
    lang = base.required_language if base.required_language != "any" else overlay.required_language
    if overlay.required_language != "any" and base.required_language == "any":
        lang = overlay.required_language
    overlap_vals = [v for v in (base.max_item_overlap_ratio, overlay.max_item_overlap_ratio) if v is not None]
    weights = dict(base.rubric_weights)
    weights.update(overlay.rubric_weights)
    min_c = _tightest_min(base.min_chars, overlay.min_chars)
    max_c = _tightest_max(base.max_chars, overlay.max_chars)
    if min_c is not None and max_c is not None and min_c > max_c:
        min_c = max_c
    min_i = _tightest_min(base.min_items, overlay.min_items)
    max_i = _tightest_max(base.max_items, overlay.max_items)
    if min_i is not None and max_i is not None and min_i > max_i:
        min_i = max_i
    return TextTaskEvalSpec(
        min_chars=min_c,
        max_chars=max_c,
        min_items=min_i,
        max_items=max_i,
        required_language=lang,
        banned_terms=_union_str(base.banned_terms, overlay.banned_terms),
        banned_regex=_union_str(base.banned_regex, overlay.banned_regex),
        required_keywords=_union_str(base.required_keywords, overlay.required_keywords),
        forbid_unverified_numbers=base.forbid_unverified_numbers or overlay.forbid_unverified_numbers,
        forbid_pii=base.forbid_pii or overlay.forbid_pii,
        max_item_overlap_ratio=min(overlap_vals) if overlap_vals else None,
        required_operators=_union_str(base.required_operators, overlay.required_operators),
        semantic_hard_vetoes=_union_str(base.semantic_hard_vetoes, overlay.semantic_hard_vetoes),
        rubric_criteria=_union_str(base.rubric_criteria, overlay.rubric_criteria),
        rubric_weights=weights,
        pass_score_threshold=max(base.pass_score_threshold, overlay.pass_score_threshold),
    )


def merge_visual_specs(base: VisualEvalSpec, overlay: VisualEvalSpec) -> VisualEvalSpec:
    """Least-privilege / strictest-union merge of two VisualEvalSpecs."""
    weights = dict(base.rubric_weights)
    weights.update(overlay.rubric_weights)
    return VisualEvalSpec(
        required_aspect_ratio=overlay.required_aspect_ratio or base.required_aspect_ratio,
        required_operators=_union_str(base.required_operators, overlay.required_operators),
        visual_hard_vetoes=_union_str(base.visual_hard_vetoes, overlay.visual_hard_vetoes),
        rubric_criteria=_union_str(base.rubric_criteria, overlay.rubric_criteria),
        rubric_weights=weights,
        pass_score_threshold=max(base.pass_score_threshold, overlay.pass_score_threshold),
    )


def merge_video_specs(base: VideoEvalSpec, overlay: VideoEvalSpec) -> VideoEvalSpec:
    """Least-privilege / strictest-union merge of two VideoEvalSpecs."""
    min_durs = [v for v in (base.min_duration_sec, overlay.min_duration_sec) if v is not None]
    max_durs = [v for v in (base.max_duration_sec, overlay.max_duration_sec) if v is not None]
    min_d = max(min_durs) if min_durs else None
    max_d = min(max_durs) if max_durs else None
    if min_d is not None and max_d is not None and min_d > max_d:
        min_d = max_d
    weights = dict(base.rubric_weights)
    weights.update(overlay.rubric_weights)
    return VideoEvalSpec(
        min_duration_sec=min_d,
        max_duration_sec=max_d,
        require_silent=base.require_silent or overlay.require_silent,
        required_aspect_ratio=overlay.required_aspect_ratio or base.required_aspect_ratio,
        min_motion_delta=max(base.min_motion_delta, overlay.min_motion_delta),
        drift_threshold=max(base.drift_threshold, overlay.drift_threshold),
        required_operators=_union_str(base.required_operators, overlay.required_operators),
        video_hard_vetoes=_union_str(base.video_hard_vetoes, overlay.video_hard_vetoes),
        rubric_criteria=_union_str(base.rubric_criteria, overlay.rubric_criteria),
        rubric_weights=weights,
        pass_score_threshold=max(base.pass_score_threshold, overlay.pass_score_threshold),
    )


class SOPEvaluationPolicy(BaseModel):
    """Unified Multimodal SOP Evaluation Contract embedded in SKILL.md (`extended.evaluation_policy`).

    Allows a single business SOP Skill to govern:
    - Text deliverables (`title`, `usp`, `product_summary`, `review_summary`, or `*` global)
    - Visual deliverables (`callout_tag`, `infographic`, `hero_multi_item`, `tryon`, or `*` global)
    - Video deliverables (`product_loop`, `hero_motion`, `tryon_motion`, or `*` global)
    """

    text_tasks: Dict[str, TextTaskEvalSpec] = Field(default_factory=dict)
    visual_archetypes: Dict[str, VisualEvalSpec] = Field(default_factory=dict)
    video_archetypes: Dict[str, VideoEvalSpec] = Field(default_factory=dict)

    def resolve_text_spec(self, task_type: str) -> TextTaskEvalSpec:
        global_spec = self.text_tasks.get("*") or TextTaskEvalSpec()
        specific = self.text_tasks.get(task_type)
        return merge_text_specs(global_spec, specific) if specific else global_spec

    def resolve_visual_spec(self, archetype: str) -> VisualEvalSpec:
        global_spec = self.visual_archetypes.get("*") or VisualEvalSpec()
        specific = self.visual_archetypes.get(archetype)
        return merge_visual_specs(global_spec, specific) if specific else global_spec

    def resolve_video_spec(self, archetype: str) -> VideoEvalSpec:
        global_spec = self.video_archetypes.get("*") or VideoEvalSpec()
        specific = self.video_archetypes.get(archetype)
        return merge_video_specs(global_spec, specific) if specific else global_spec


def merge_evaluation_policies(policies: List[SOPEvaluationPolicy]) -> SOPEvaluationPolicy:
    """Merge multiple Skill SOPEvaluationPolicies (e.g. primary category SOP + campaign overlay SOP)."""
    merged_text: Dict[str, TextTaskEvalSpec] = {}
    merged_visual: Dict[str, VisualEvalSpec] = {}
    merged_video: Dict[str, VideoEvalSpec] = {}
    for pol in policies:
        for tkey, tspec in pol.text_tasks.items():
            merged_text[tkey] = merge_text_specs(merged_text[tkey], tspec) if tkey in merged_text else tspec.model_copy(deep=True)
        for vkey, vspec in pol.visual_archetypes.items():
            merged_visual[vkey] = merge_visual_specs(merged_visual[vkey], vspec) if vkey in merged_visual else vspec.model_copy(deep=True)
        for vid_key, vid_spec in pol.video_archetypes.items():
            merged_video[vid_key] = merge_video_specs(merged_video[vid_key], vid_spec) if vid_key in merged_video else vid_spec.model_copy(deep=True)
    return SOPEvaluationPolicy(text_tasks=merged_text, visual_archetypes=merged_visual, video_archetypes=merged_video)
