from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_one_id(prefix: str = "one") -> str:
    return f"{prefix}_{uuid4().hex}"


class TypographyMode(str, Enum):
    TRACK_A_VECTOR = "track_a_vector"  # Clean base image + deterministic vector text overlay
    TRACK_B_NATIVE = "track_b_native"  # Native model text render + VLM semantic OCR diff edit


class ToolExecutorType(str, Enum):
    CLOUD_API = "cloud_api"
    SMALL_MODEL_SVC = "small_model"
    COMFYUI_WORKFLOW = "comfyui"
    LOCAL_DETERMINISTIC = "local_deterministic"


class VisualInventory(BaseModel):
    anchor_image_path: str
    item_count: Optional[int] = None
    detected_shapes: List[str] = Field(default_factory=list)
    surface_finish: str = ""
    dominant_colors: List[str] = Field(default_factory=list)
    has_visible_logo: bool = False
    objective_summary: str = ""


class ForbiddenClaims(BaseModel):
    missing_fields: List[str] = Field(default_factory=list)
    banned_inferences: List[str] = Field(default_factory=list)
    banned_ko_terms: List[str] = Field(default_factory=list)
    volatile_fields_excluded_from_media: List[str] = Field(
        default_factory=lambda: ["price", "discount_percent", "rating", "review_count"]
    )


class EvidenceFactSheet(BaseModel):
    schema_version: str = "kr-ecom-evidence-v1"
    product_key: str
    platform: str
    product_id: str
    title_raw: str
    category_path: List[str] = Field(default_factory=list)
    category_leaf: str = ""
    seller_id: Optional[str] = None
    attributes: Dict[str, Any] = Field(default_factory=dict)
    selected_options: Dict[str, Any] = Field(default_factory=dict)
    price_snapshot: Dict[str, Any] = Field(default_factory=dict)
    social_proof_snapshot: Dict[str, Any] = Field(default_factory=dict)
    coverage_status: str = "partial"
    detail_images_found: bool = False
    raw_reviews: List[str] = Field(default_factory=list)
    visual_inventory: Optional[VisualInventory] = None
    forbidden_claims: ForbiddenClaims = Field(default_factory=ForbiddenClaims)


ReferenceRole = Literal["product", "style", "logo", "model", "scene"]


class ReferenceLedgerItem(BaseModel):
    item_id: str = Field(default_factory=lambda: str(uuid4()))
    local_path: str
    name: str
    role: ReferenceRole = "product"
    ref_what: str
    ref_usage: str
    created_at: str = Field(default_factory=utc_now_iso)


class VideoScene(BaseModel):
    time: str
    visual: str
    on_screen_text_ko: str
    voiceover_ko: str


class VideoScript15s(BaseModel):
    duration_sec: int = 15
    aspect: str = "1:1"
    scenes: List[VideoScene] = Field(default_factory=list)
    note: str = ""


class KoreanAIFieldsOutput(BaseModel):
    platform: str
    product_id: str
    ai_title_ko: str
    ai_title_zh: str
    ai_summary_ko: str
    ai_selling_points_ko: List[str] = Field(min_length=3, max_length=5)
    ai_video_script_15s_ko: VideoScript15s
    ai_hero_headline_ko: str = Field(
        description="Short 2-line Korean headline for hero image overlay/rendering"
    )
    ai_hero_subheadline_ko: str = Field(
        description="Short Korean subheadline for hero image overlay/rendering"
    )
    missing_data_guard_notes_ko: List[str] = Field(default_factory=list)


class CriticIssue(BaseModel):
    code: str
    severity: Literal["blocker", "warning"] = "blocker"
    field: str
    message: str
    evidence: Optional[str] = None


class CriticVerdict(BaseModel):
    target: Literal["text", "image", "video"]
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    issues: List[CriticIssue] = Field(default_factory=list)
    suggested_fix: str = ""
    checked_at: str = Field(default_factory=utc_now_iso)


class LineageNode(BaseModel):
    one_id: str = Field(default_factory=new_one_id)
    sku_key: str
    kind: Literal["source", "anchor", "image", "image_vector_overlay", "video", "text_json"]
    operation_type: str
    tool_id: str
    model_id: str = ""
    parent_one_ids: List[str] = Field(default_factory=list)
    ancestor_one_ids: List[str] = Field(default_factory=list)
    step: int = 0
    artifact_path: str
    prompt_hash: str = ""
    input_args: Dict[str, Any] = Field(default_factory=dict)
    qc_result: Optional[Dict[str, Any]] = None
    created_at: str = Field(default_factory=utc_now_iso)


class RunTraceEvent(BaseModel):
    step: int
    phase: str
    event_type: Literal[
        "macro_gate",
        "skill_routing",
        "kb_lookup",
        "model_route",
        "react_thought",
        "tool_call",
        "tool_result",
        "critic",
        "ask_human",
        "cost_update",
        "compaction",
        "error",
    ]
    detail: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class EnrichedBundleResult(BaseModel):
    product_key: str
    skill_used: str
    typography_mode: TypographyMode
    evidence_fact_sheet: EvidenceFactSheet
    reference_ledger: List[ReferenceLedgerItem] = Field(default_factory=list)
    ai_text_fields: Optional[KoreanAIFieldsOutput] = None
    generated_images: List[Dict[str, Any]] = Field(default_factory=list)
    generated_videos: List[Dict[str, Any]] = Field(default_factory=list)
    critic_verdicts: List[CriticVerdict] = Field(default_factory=list)
    lineage: List[LineageNode] = Field(default_factory=list)
    trace: List[RunTraceEvent] = Field(default_factory=list)
    output_dir: str
