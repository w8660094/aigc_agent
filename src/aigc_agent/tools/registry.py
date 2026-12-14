from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

from pydantic import BaseModel, Field

from .._async import gather_settled
from ..agents.item_agent import ItemUnderstandingAgent
from ..agents.profile_agent import UserProfileAgent
from ..agents.schemas import ItemUnderstandingResult, UserProfileResult
from ..kb.store import KnowledgeBaseRegistry, render_table_markdown
from ..judge.critics import build_semantic_text_edit_prompt, verify_track_b_ocr_regions, vlm_semantic_ocr
from .media_gateway import ComfyUIWorkflowExecutor, OpenLuxClient, SmallModelExecutor, encode_image_data_uri, metered_chat_json
from ..memory.project_memory import ProjectMemoryStore
from ..memory.store import EpisodicCase, WorkingMemory
from .media_gateway import ImageDeliveryCancelled, ImageDeliveryError
from .model_router import CostAccumulator, ModelCatalogRouter, QualityTier
from ..schemas import (
    EvidenceFactSheet,
    KoreanAIFieldsOutput,
    LineageNode,
    ReferenceLedgerItem,
    ReferenceRole,
    ToolExecutorType,
    VisualInventory,
)
from ..memory.session import AskHumanRequest, ClarificationQuestion
from ..sop.skill_engine import SkillPolicyGuard, SkillRegistry
from ..judge.text_judge import PII_EMAIL_RE, PII_PHONE_RE
from .vector_layout import render_korean_vector_overlay
from ..judge.video_critic import strip_audio_track
from .video_jobs import VideoJob, video_meter


REF_TOKEN_RE = re.compile(r"\{\{([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\}\}")


def resolve_template_refs(
    obj: Any, task_outputs: Dict[str, Dict[str, Any]], *, strict: bool = False
) -> Any:
    """Resolve references. DAG execution rejects missing fields, previews may retain them."""
    if isinstance(obj, str):
        full = REF_TOKEN_RE.fullmatch(obj.strip())
        if full:
            tid, key = full.group(1), full.group(2)
            if tid in task_outputs and key in task_outputs[tid]:
                return task_outputs[tid][key]
            if strict:
                raise ValueError(f"Unresolved task output: {tid}.{key}")
            return obj

        def _repl(match: re.Match[str]) -> str:
            tid, key = match.group(1), match.group(2)
            if tid in task_outputs and key in task_outputs[tid]:
                val = task_outputs[tid][key]
                return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
            if strict:
                raise ValueError(f"Unresolved task output: {tid}.{key}")
            return match.group(0)

        return REF_TOKEN_RE.sub(_repl, obj)
    if isinstance(obj, list):
        return [resolve_template_refs(x, task_outputs, strict=strict) for x in obj]
    if isinstance(obj, dict):
        return {k: resolve_template_refs(v, task_outputs, strict=strict) for k, v in obj.items()}
    return obj


def _hash_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


ToolHandler = Callable[[Dict[str, Any]], Coroutine[Any, Any, Dict[str, Any]]]


def _parse_shorthand_param_spec(spec: Any) -> tuple[Dict[str, Any], bool]:
    """Convert legacy shorthand annotation (e.g. \"optional int (default 3)\") into JSON Schema + is_required."""
    if isinstance(spec, dict) and ("type" in spec or "anyOf" in spec or "enum" in spec):
        prop = dict(spec)
        is_req = not bool(prop.pop("optional", False))
        return prop, is_req

    raw = str(spec or "string").strip()
    low = raw.lower()
    is_required = not low.startswith("optional")
    body = re.sub(r"^optional\s+", "", raw, flags=re.IGNORECASE).strip()
    body_low = body.lower()

    enum_vals = re.findall(r"'([^']+)'", body)
    prop: Dict[str, Any]
    if body_low.startswith("list[") or body_low.startswith("array"):
        if "{" in body:
            item_schema: Dict[str, Any] = {"type": "object"}
        elif enum_vals:
            item_schema = {"type": "string", "enum": enum_vals}
        elif "int" in body_low:
            item_schema = {"type": "integer"}
        elif "float" in body_low or "number" in body_low:
            item_schema = {"type": "number"}
        else:
            item_schema = {"type": "string"}
        prop = {"type": "array", "items": item_schema, "description": raw}
    elif enum_vals and ("|" in body) and not any(t in body_low.split()[0] for t in ("dict", "int", "float", "bool")):
        prop = {"type": "string", "enum": enum_vals, "description": raw}
    elif body_low.startswith("int"):
        prop = {"type": "integer", "description": raw}
    elif body_low.startswith("float") or body_low.startswith("number"):
        prop = {"type": "number", "description": raw}
    elif body_low.startswith("bool"):
        prop = {"type": "boolean", "description": raw}
    elif body_low.startswith("dict") or body_low.startswith("object"):
        prop = {"type": "object", "description": raw}
    else:
        prop = {"type": "string", "description": raw}
    return prop, is_required


def inline_openai_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Dereference Pydantic `$defs`/`$ref` and simplify `anyOf: [T, null]` for strict OpenAI/vLLM/Qwen 3.5 tools."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}, "required": []}
    defs: Dict[str, Any] = {}
    for k in ("$defs", "definitions"):
        if isinstance(schema.get(k), dict):
            defs.update(schema[k])

    def _resolve(node: Any, seen_refs: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [_resolve(item, seen_refs) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node and isinstance(node["$ref"], str):
            ref = node["$ref"]
            ref_name = ref.split("/")[-1]
            if ref_name in defs and ref_name not in seen_refs:
                resolved = _resolve(defs[ref_name], seen_refs | {ref_name})
                if isinstance(resolved, dict):
                    merged = dict(resolved)
                    for extra_k, extra_v in node.items():
                        if extra_k != "$ref" and extra_k not in merged:
                            merged[extra_k] = _resolve(extra_v, seen_refs)
                    return merged
            return {"type": "object"}

        # Simplify Pydantic Optional[T] -> `anyOf: [T, {"type": "null"}]` into clean T schema
        if "anyOf" in node and isinstance(node["anyOf"], list):
            non_null = [
                opt for opt in node["anyOf"]
                if not (isinstance(opt, dict) and opt.get("type") == "null")
            ]
            if len(non_null) == 1:
                base = _resolve(non_null[0], seen_refs)
                if isinstance(base, dict):
                    out_opt = dict(base)
                    for extra_k, extra_v in node.items():
                        if extra_k not in ("anyOf", "title") and extra_k not in out_opt:
                            out_opt[extra_k] = _resolve(extra_v, seen_refs)
                    return out_opt

        out: Dict[str, Any] = {}
        for k, v in node.items():
            if k in ("$defs", "definitions", "title"):
                continue
            out[k] = _resolve(v, seen_refs)
        return out

    result = _resolve(schema, frozenset())
    if not isinstance(result, dict):
        return {"type": "object", "properties": {}, "required": []}
    if "type" not in result and "properties" in result:
        result["type"] = "object"
    if result.get("type") == "object":
        result.setdefault("properties", {})
        result.setdefault("required", [])
    return result


def normalize_openai_parameters_schema(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Ensure any tool parameter dict is a valid OpenAI Chat Completions JSON Schema object."""
    if not schema:
        return {"type": "object", "properties": {}, "required": []}
    if schema.get("type") == "object" and isinstance(schema.get("properties"), dict):
        return inline_openai_json_schema(schema)

    props: Dict[str, Any] = {}
    required: List[str] = []
    for k, v in schema.items():
        if k in ("type", "properties", "required", "additionalProperties"):
            continue
        prop, is_req = _parse_shorthand_param_spec(v)
        props[k] = prop
        if is_req:
            required.append(k)
    return {"type": "object", "properties": props, "required": required}


class ToolDefinition(BaseModel):
    """Dynamic plugin-style Tool descriptor compatible with OpenAI Chat Completions `tools` format."""

    name: str
    description: str
    executor_type: ToolExecutorType = ToolExecutorType.CLOUD_API
    parameters_schema: Dict[str, Any] = Field(default_factory=dict)
    is_media: bool = False
    default_model_hint: str = ""

    def to_openai_tool(self) -> Dict[str, Any]:
        """Export as strict OpenAI `{"type": "function", "function": {"name", "description", "parameters"}}`."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": normalize_openai_parameters_schema(self.parameters_schema),
            },
        }

    @classmethod
    def from_openai_tool(
        cls,
        tool_spec: Dict[str, Any],
        *,
        executor_type: ToolExecutorType = ToolExecutorType.CLOUD_API,
        is_media: bool = False,
        default_model_hint: str = "",
    ) -> "ToolDefinition":
        """Build a ToolDefinition directly from an OpenAI tool/function specification."""
        fn = tool_spec.get("function") if isinstance(tool_spec.get("function"), dict) else tool_spec
        if not isinstance(fn, dict) or not str(fn.get("name") or "").strip():
            raise ValueError("Invalid OpenAI tool spec: missing non-empty 'function.name'.")
        return cls(
            name=str(fn["name"]).strip(),
            description=str(fn.get("description") or fn["name"]).strip(),
            executor_type=executor_type,
            parameters_schema=normalize_openai_parameters_schema(
                fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
            ),
            is_media=is_media,
            default_model_hint=default_model_hint,
        )


class UnifiedToolRegistry:
    """Centralized, Plugin-Extensible, SkillPolicyGuard-enforced Tool Dispatcher.

    P0 + P1 upgrades:
    1. Dynamic plugin registration (`register_tool`, `register_comfy_workflow`, `register_small_model_tool`)
    2. Dynamic `ModelCatalogRouter` selection per tool/task hint + `CostAccumulator` telemetry
    3. Zero-source pure T2I `shared_anchor` (`/v1/images/generations`) + Multi-Reference I2I (`/v1/images/edits`)
    4. Multi-role Reference Ledger curation (`product`, `style`, `logo`, `model`, `scene`)
    5. Headless Plane-B `touch_edit` & P1 `ask_human` clarification suspension tool
    """

    def __init__(
        self,
        client: OpenLuxClient,
        skill_registry: SkillRegistry,
        policy_guard: SkillPolicyGuard,
        working_memory: WorkingMemory,
        output_dir: Path,
        source_image_path: Optional[Path],
        source_one_id: str,
        lineage: List[LineageNode],
        semantic_memories: List[str],
        episodic_cases: Dict[str, List[EpisodicCase]],
        llm_model: Optional[str] = None,
        text_model: Optional[str] = None,
        vlm_model: Optional[str] = None,
        image_model: Optional[str] = None,
        small_model_executor: Optional[SmallModelExecutor] = None,
        comfy_executor: Optional[ComfyUIWorkflowExecutor] = None,
        model_router: Optional[ModelCatalogRouter] = None,
        cost_accumulator: Optional[CostAccumulator] = None,
        quality_tier: QualityTier = "quality",
        extra_reference_images: Optional[List[Dict[str, str]]] = None,
        max_parallel_media_override: Optional[int] = None,
        default_aspect_ratio: str = "1:1",
        user_context: Optional[Dict[str, Any]] = None,
        kb_registry: Optional[KnowledgeBaseRegistry] = None,
        project_memory: Optional[ProjectMemoryStore] = None,
        read_project_ids: Optional[List[str]] = None,
        write_project_ids: Optional[List[str]] = None,
    ) -> None:
        self.client = client
        self.skills = skill_registry
        self.policy = policy_guard
        self.wm = working_memory
        self.output_dir = output_dir
        # A changed plan or a retry suffix must not hide an older, billable job.
        # Snapshot only previous runs so independent peers in this DAG can run concurrently.
        self._pending_videos = VideoJob.pending_names(output_dir / "ai_videos")
        self.img_dir = output_dir / "ai_images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.source_image_path = source_image_path
        self.extra_reference_images = list(extra_reference_images or [])
        self.source_one_id = source_one_id
        self.lineage = lineage
        self.semantic_memories = semantic_memories
        self.episodic_cases = episodic_cases
        self.llm_model = llm_model
        self.text_model = text_model or llm_model
        self.vlm_model = vlm_model
        self.image_model = image_model
        self.small_model = small_model_executor
        self.comfy = comfy_executor
        self.model_router = model_router or ModelCatalogRouter()
        self.costs = cost_accumulator or CostAccumulator()
        self.quality_tier: QualityTier = quality_tier
        self.default_aspect_ratio = default_aspect_ratio or "1:1"
        self.user_context = dict(user_context or {}) if user_context else None
        self.kb = kb_registry
        self.project_memory = project_memory
        self.read_project_ids: List[str] = list(read_project_ids or [])
        # Tool arguments may narrow the bound scope, never grant a new one.
        self.write_project_ids: List[str] = list(write_project_ids or [])
        self.item_agent = ItemUnderstandingAgent(
            client=client, llm_model=self.text_model, vlm_model=vlm_model, model_router=self.model_router, kb_registry=kb_registry
        )
        self.profile_agent = UserProfileAgent(
            client=client, llm_model=self.text_model, model_router=self.model_router, kb_registry=kb_registry
        )
        policy_max_parallel = max(1, policy_guard.skill.tool_policy.max_parallel_media)
        if max_parallel_media_override is not None:
            self._max_parallel_media = max(1, min(policy_max_parallel, int(max_parallel_media_override)))
        else:
            self._max_parallel_media = policy_max_parallel
        self._media_sem: Optional[asyncio.Semaphore] = None
        self._step_counter = 0
        self.review_copy_fields: Dict[str, Any] = {}
        self.approved_copy: Optional[KoreanAIFieldsOutput] = None

        self._handlers: Dict[str, ToolHandler] = {}
        self._definitions: Dict[str, ToolDefinition] = {}
        self._register_builtin_tools()

    @property
    def media_sem(self) -> asyncio.Semaphore:
        if self._media_sem is None:
            self._media_sem = asyncio.Semaphore(self._max_parallel_media)
        return self._media_sem

    def _register_builtin_tools(self) -> None:
        builtins: List[tuple[ToolDefinition, ToolHandler]] = [
            (
                ToolDefinition(
                    name="read_skill_file",
                    description="Read mandatory progressive reference guide (e.g. 'references/image/prompt-rewrite.md').",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={"relative_path": "str"},
                ),
                self._tool_read_skill_file,
            ),
            (
                ToolDefinition(
                    name="kb_search",
                    description="Search the Enterprise Knowledge Base (Data Catalog tables, compliance guides, audience playbooks) on demand ($0).",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={
                        "query": "str",
                        "namespace": "optional 'data_catalog'|'domain_guide'|'compliance'|'playbook'",
                        "top_k": "optional int (default 3)",
                    },
                ),
                self._tool_kb_search,
            ),
            (
                ToolDefinition(
                    name="kb_describe_table",
                    description="Inspect full column-level Data Dictionary schema, trust levels, join keys, and common pitfalls of a data table in the Knowledge Base ($0).",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={"table_name": "str (e.g. 'coupang_product_pack', 'dwd_coupang_item_reviews', 'dwd_user_behavior_events')"},
                ),
                self._tool_kb_describe_table,
            ),
            (
                ToolDefinition(
                    name="project_memory_read",
                    description="Simultaneously read/search persistent project memories across 1..N projects with precedence-based conflict resolution ($0).",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={
                        "project_ids": "optional list[str] (ordered general->specific; defaults to bound session projects)",
                        "query": "optional str (bilingual ZH/KO/EN keywords)",
                        "categories": "optional list['brand_guideline'|'decision'|'preference'|'fact'|'lesson'|'asset_ref']",
                        "top_k": "optional int (default 8)",
                    },
                ),
                self._tool_project_memory_read,
            ),
            (
                ToolDefinition(
                    name="project_memory_write",
                    description="Write or idempotently upsert a structured project memory entry into 1..N authorized target projects simultaneously ($0).",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={
                        "project_ids": "optional list[str] or str (target projects; defaults to authorized writable projects)",
                        "content": "str (concise, reusable memory rule/decision/fact/lesson)",
                        "category": "optional 'brand_guideline'|'decision'|'preference'|'fact'|'lesson'|'asset_ref'",
                        "title": "optional str",
                        "memory_key": "optional str (stable slot key for idempotent overwrite & cross-project override)",
                        "tags": "optional list[str]",
                        "importance": "optional float (0..1, default 0.7)",
                    },
                ),
                self._tool_project_memory_write,
            ),
            (
                ToolDefinition(
                    name="curate_references",
                    description="Analyze 1..N reference images (product/style/logo/model) via VLM and lock into Reference Ledger.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={"image_path": "optional str", "references": "optional list[{path, role}]"},
                ),
                self._tool_curate_references,
            ),
            (
                ToolDefinition(
                    name="preprocess_reviews",
                    description="Clean, deduplicate, PII-redact, cluster themes, and balance positive/negative Coupang customer reviews before generating review_summary or USP.",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={
                        "raw_reviews": "optional list[str] (defaults to EvidenceFactSheet.raw_reviews)",
                        "max_representative": "optional int (default 30)",
                    },
                ),
                self._tool_preprocess_reviews,
            ),
            (
                ToolDefinition(
                    name="understand_item",
                    description="Run ItemUnderstandingAgent on Coupang EvidenceFactSheet (+ reference photo & reviews) to extract verified selling angles, visual DNA, and ranked candidate target audiences.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={
                        "max_audiences": "optional int (default 4)",
                        "use_reference_image": "optional bool (default True)",
                    },
                ),
                self._tool_understand_item,
            ),
            (
                ToolDefinition(
                    name="build_user_profile",
                    description="Run UserProfileAgent on user behavioral/interest signals to synthesize persona, interest_tags, style_preferences, decision_triggers, and taboo_angles.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={
                        "user_context": "optional dict (defaults to orchestrator user_context)",
                    },
                ),
                self._tool_build_user_profile,
            ),
            (
                ToolDefinition(
                    name="align_personalization_brief",
                    description="Align UserProfileResult with ItemUnderstandingResult candidate_audiences (or select target_segment_id for cohort mode) to produce copy_conditioning & visual_conditioning.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={
                        "target_segment_id": "optional str (explicit candidate cohort id)",
                    },
                ),
                self._tool_align_personalization_brief,
            ),
            (
                ToolDefinition(
                    name="generate_korean_copy",
                    description="Generate zero-hallucination structured Korean e-commerce copy JSON (title, summary, bullets, headline).",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={"extra_requirements": "optional str"},
                ),
                self._tool_generate_korean_copy,
            ),
            (
                ToolDefinition(
                    name="generate_text_artifact",
                    description="Generate an SOP-governed text deliverable (title, usp, product_summary, review_summary, or custom) strictly adhering to active Skill evaluation_policy.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={
                        "task_type": "str ('title'|'usp'|'product_summary'|'review_summary'|custom)",
                        "output_format": "optional 'string'|'list' (defaults to 'list' for usp, 'string' otherwise)",
                        "raw_reviews": "optional list[str] (required for review_summary)",
                        "extra_requirements": "optional str",
                    },
                ),
                self._tool_generate_text_artifact,
            ),
            (
                ToolDefinition(
                    name="generate_image",
                    description="Generate an image via pure T2I (for zero-source Stage-1 shared_anchor) or 1..N reference I2I with dynamic ModelCatalogRouter.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={
                        "prompt": "str",
                        "reference_image_path": "optional str (omit for pure T2I anchor; pass '{{anchor.path}}' for Stage-2 I2I)",
                        "extra_reference_image_paths": "optional list[str]",
                        "tool_hint": "optional str ('studio_hero'|'native_text'|'editorial_fast'|'tier_c_fast'|'qwen')",
                        "expected_lines": "optional list[str] (for Track B native typography)",
                    },
                    is_media=True,
                ),
                self._tool_generate_image,
            ),
            (
                ToolDefinition(
                    name="edit_image",
                    description="Edit an existing image (e.g. prior turn asset or generated image) with a new prompt.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={"target_image_path": "str", "prompt": "str", "tool_hint": "optional str"},
                    is_media=True,
                ),
                self._tool_edit_image,
            ),
            (
                ToolDefinition(
                    name="touch_edit",
                    description="Fast localized Plane-B visual edit on an existing image routed to Nano Banana 2.1 (Lovart Touch Edit parity).",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={"target_image_path": "str", "instruction": "str"},
                    is_media=True,
                    default_model_hint="touch_edit",
                ),
                self._tool_touch_edit,
            ),
            (
                ToolDefinition(
                    name="render_vector_overlay",
                    description="Track A deterministic mask-aware collision-free Korean vector typography overlay (zero hallucination, zero overlap).",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={
                        "base_image_path": "str",
                        "headline_ko": "str",
                        "subheadline_ko": "str",
                        "position": "optional 'auto'|'top_left'|'top_right'|'bottom_left'|'bottom_right'",
                    },
                ),
                self._tool_render_vector_overlay,
            ),
            (
                ToolDefinition(
                    name="semantic_ocr_text_edit",
                    description="Track B VLM semantic OCR inspection + surgical diff-prompt text fix via Nano Banana 2.1.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={"target_image_path": "str", "expected_lines": "list[str]"},
                    is_media=True,
                    default_model_hint="text_edit",
                ),
                self._tool_semantic_ocr_text_edit,
            ),
            (
                ToolDefinition(
                    name="generate_video",
                    description="Generate an I2V product motion video from a reference/hero frame via Seedance 2.5 / Wan 2.6 I2V, with automatic silent audio stripping for Coupang autoplay.",
                    executor_type=ToolExecutorType.CLOUD_API,
                    parameters_schema={
                        "prompt": "str",
                        "start_frame_path": "optional str (defaults to source/hero image)",
                        "duration_sec": "optional int (default 5)",
                        "size": "optional str (default '720p')",
                        "silent": "optional bool (default True — strips audio track via ffmpeg)",
                        "tool_hint": "optional str ('product_loop'|'hero_motion'|'tryon_motion'|'wan'|'fast')",
                    },
                    is_media=True,
                ),
                self._tool_generate_video,
            ),
            (
                ToolDefinition(
                    name="comfy_layer_separation",
                    description="Split an image into background, foreground cutouts, and text layers via ComfyUI workflow.",
                    executor_type=ToolExecutorType.COMFYUI_WORKFLOW,
                    parameters_schema={"image_path": "str"},
                    is_media=True,
                ),
                self._tool_comfy_layer_separation,
            ),
            (
                ToolDefinition(
                    name="ask_human",
                    description="Suspend execution and ask the user 1..3 structured clarification questions when critical requirements are ambiguous.",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={
                        "reason": "str",
                        "questions": "list[{question_id, question, options, allow_free_text}]",
                    },
                ),
                self._tool_ask_human,
            ),
            (
                ToolDefinition(
                    name="load_skill",
                    description="Progressive-disclosure Skill Loader: load a registered Skill's full SOP instructions, compliance rules, and tool policy by skill_name.",
                    executor_type=ToolExecutorType.LOCAL_DETERMINISTIC,
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "skill_name": {
                                "type": "string",
                                "description": "Exact registered skill name to load.",
                            },
                            "include_references": {
                                "type": "boolean",
                                "description": "Whether to include mandatory_prereads reference paths.",
                            },
                        },
                        "required": ["skill_name"],
                    },
                ),
                self._tool_load_skill,
            ),
        ]
        for defn, handler in builtins:
            self.register_tool(defn, handler)

    def register_tool(self, definition: ToolDefinition, handler: ToolHandler) -> None:
        """Dynamically register any custom tool, MCP adapter, small model, or ComfyUI workflow."""
        self._definitions[definition.name] = definition
        self._handlers[definition.name] = handler

    def register_openai_tool(
        self,
        openai_tool: Dict[str, Any],
        handler: ToolHandler,
        *,
        executor_type: ToolExecutorType = ToolExecutorType.CLOUD_API,
        is_media: bool = False,
        default_model_hint: str = "",
    ) -> ToolDefinition:
        """Register a tool directly from a standard OpenAI Chat Completions tool schema.

        Accepts either `{"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}`
        or a bare function schema dict `{"name": ..., "description": ..., "parameters": {...}}`.
        """
        defn = ToolDefinition.from_openai_tool(
            openai_tool,
            executor_type=executor_type,
            is_media=is_media,
            default_model_hint=default_model_hint,
        )
        self.register_tool(defn, handler)
        return defn

    async def _run_comfy_with_lineage(self, tool_name: str, workflow_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.comfy:
            raise RuntimeError(f"ComfyUIWorkflowExecutor not configured for '{tool_name}'.")
        async with self.media_sem:
            sig = inspect.signature(self.comfy.run_workflow)
            if "output_dir" in sig.parameters:
                res = await self.comfy.run_workflow(workflow_name, params, output_dir=self.img_dir)
            else:
                res = await self.comfy.run_workflow(workflow_name, params)
        task_id = str(params.get("_task_id") or tool_name)
        artifact_path = str(res.get("path") or "") if isinstance(res, dict) else ""
        if artifact_path and Path(artifact_path).is_file():
            parent_id = str(params.get("_parent_one_id") or self.source_one_id)
            node = LineageNode(
                sku_key=self.wm.fact_sheet.product_key,
                kind="image",
                operation_type=f"comfy_{workflow_name}",
                tool_id=tool_name,
                model_id=f"comfyui:{workflow_name}",
                parent_one_ids=[parent_id],
                ancestor_one_ids=[self.source_one_id, parent_id],
                step=self._next_step(),
                artifact_path=artifact_path,
            )
            self.lineage.append(node)
            res["one_id"] = node.one_id
            self.wm.artifacts[task_id] = {"one_id": node.one_id, "path": artifact_path}
        self.wm.add_message("tool", f"comfy:{workflow_name} executed")
        return res

    def register_comfy_workflow(
        self,
        tool_name: str,
        workflow_name: str,
        description: str,
        parameters_schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Dynamically compile a ComfyUI workflow JSON into an Agent-callable tool."""
        async def _comfy_handler(params: Dict[str, Any]) -> Dict[str, Any]:
            return await self._run_comfy_with_lineage(tool_name, workflow_name, params)

        self.register_tool(
            ToolDefinition(
                name=tool_name,
                description=description,
                executor_type=ToolExecutorType.COMFYUI_WORKFLOW,
                parameters_schema=parameters_schema or {"image_path": "str"},
                is_media=True,
            ),
            _comfy_handler,
        )

    def register_small_model_tool(
        self,
        tool_name: str,
        model_name: str,
        description: str,
        parameters_schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Dynamically register a local/microservice small model (e.g. BiRefNet, upscaler, DINOv2)."""
        async def _small_handler(params: Dict[str, Any]) -> Dict[str, Any]:
            if not self.small_model:
                raise RuntimeError(f"SmallModelExecutor not configured for '{tool_name}'.")
            fn = getattr(self.small_model, "invoke", None) or getattr(self.small_model, "call", None)
            if fn is None:
                raise AttributeError("Configured small_model_executor has neither 'invoke' nor 'call' method.")
            res = await fn(model_name, params)
            self.wm.add_message("tool", f"small_model:{model_name} executed")
            return res

        self.register_tool(
            ToolDefinition(
                name=tool_name,
                description=description,
                executor_type=ToolExecutorType.SMALL_MODEL_SVC,
                parameters_schema=parameters_schema or {"image_path": "str"},
                is_media=False,
            ),
            _small_handler,
        )

    def list_tool_names(self) -> List[str]:
        return list(self._definitions.keys())

    def list_tool_definitions(self, allowed_tools: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Export live ToolDefinition schemas filtered by SkillPolicy allowed_tools (with OpenAI JSON Schema included)."""
        is_restrict = self.policy.skill.tool_policy.mode == "restrict" and self.policy.skill.tool_policy.enforcement == "enforce"
        if allowed_tools is not None and (bool(allowed_tools) or is_restrict):
            allow_set: Optional[set[str]] = set(allowed_tools)
        else:
            allow_set = None
        out: List[Dict[str, Any]] = []
        for name, defn in self._definitions.items():
            if allow_set is not None and name not in allow_set and name != "ask_human":
                continue
            dumped = defn.model_dump()
            dumped["openai_tool"] = defn.to_openai_tool()
            out.append(dumped)
        return out

    def list_openai_tools(
        self,
        allowed_tools: Optional[List[str]] = None,
        *,
        include_skill_loader: bool = False,
        include_skill_tools: bool = False,
        include_ask_human: bool = False,
    ) -> List[Dict[str, Any]]:
        """Export policy-permitted tools (and optionally Skills) in strict OpenAI Chat Completions `tools` format."""
        is_restrict = self.policy.skill.tool_policy.mode == "restrict" and self.policy.skill.tool_policy.enforcement == "enforce"
        if allowed_tools is not None and (bool(allowed_tools) or is_restrict):
            allow_set: Optional[set[str]] = set(allowed_tools)
        elif is_restrict:
            allow_set = set(self.policy.skill.tool_policy.allowed_tools)
        else:
            allow_set = None

        out: List[Dict[str, Any]] = []
        seen_names: set[str] = set()
        for name, defn in self._definitions.items():
            if name == "ask_human" and not include_ask_human:
                continue
            if name == "load_skill" and not include_skill_loader and (allow_set is None or "load_skill" not in allow_set):
                continue
            if allow_set is not None and name not in allow_set:
                if not (name == "ask_human" and include_ask_human) and not (name == "load_skill" and include_skill_loader):
                    continue
            if name == "load_skill":
                out.append(self.skills.get_openai_skill_loader_tool())
            else:
                out.append(defn.to_openai_tool())
            seen_names.add(name)

        if include_skill_loader and "load_skill" not in seen_names:
            out.append(self.skills.get_openai_skill_loader_tool())
            seen_names.add("load_skill")

        if include_skill_tools:
            for st in self.skills.list_openai_skill_tools():
                sname = st["function"]["name"]
                if sname not in seen_names:
                    out.append(st)
                    seen_names.add(sname)
        return out

    async def execute_openai_tool_call(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single OpenAI assistant `tool_call` object and return an OpenAI `role='tool'` message."""
        call_id = str(tool_call.get("id") or f"call_{self._next_step()}")
        fn = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
        name = str(fn.get("name") or tool_call.get("name") or "").strip()
        raw_args = fn.get("arguments") if "arguments" in fn else tool_call.get("arguments", "{}")

        try:
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    raise ValueError(f"Tool arguments for '{name}' must be a JSON object.")
                args = parsed_args
            else:
                args = {}

            if name == "load_skill":
                result = await self._tool_load_skill(args)
            elif name.startswith("use_skill_"):
                resolved_skill = self.skills.resolve_openai_skill_tool_name(name)
                if resolved_skill is None:
                    raise KeyError(f"Unknown OpenAI skill tool: {name}")
                result = await self._tool_load_skill({"skill_name": resolved_skill.name, **args})
            else:
                result = await self.invoke(name, args)
            content = json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            content = json.dumps(
                {"error": str(exc), "error_type": type(exc).__name__, "tool": name},
                ensure_ascii=False,
            )

        return {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": content,
        }

    async def execute_openai_tool_calls(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute a batch of OpenAI `tool_calls` sequentially (preserving read_skill_file preread order)."""
        results: List[Dict[str, Any]] = []
        for tc in tool_calls:
            results.append(await self.execute_openai_tool_call(tc))
        return results

    async def run_openai_tool_loop(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        allowed_tools: Optional[List[str]] = None,
        include_skill_loader: bool = True,
        include_skill_tools: bool = False,
        max_rounds: int = 6,
        temperature: float = 0.2,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run a standard OpenAI Chat Completions multi-turn function/tool-calling loop (compatible with `cfm` / Qwen 3.5)."""
        conv: List[Dict[str, Any]] = [dict(m) for m in messages]
        openai_tools = self.list_openai_tools(
            allowed_tools=allowed_tools,
            include_skill_loader=include_skill_loader,
            include_skill_tools=include_skill_tools,
        )
        eff_model = model or self.text_model or self.llm_model
        tool_history: List[Dict[str, Any]] = []
        last_res: Dict[str, Any] = {}

        for round_idx in range(1, max(1, int(max_rounds)) + 1):
            last_res = await self.client.chat_completion(
                messages=conv,
                model=eff_model,
                temperature=temperature,
                tools=openai_tools if openai_tools else None,
                extra_body=extra_body,
            )
            self.costs.record_llm(
                f"openai_tool_loop_r{round_idx}",
                last_res.get("model") or eff_model or "",
                last_res.get("usage") or {},
                self.model_router,
            )
            assistant_msg = last_res.get("message") or {
                "role": "assistant",
                "content": last_res.get("content", ""),
            }
            conv.append(assistant_msg)
            tcs = last_res.get("tool_calls") or []
            if not tcs:
                return {
                    "model": last_res.get("model") or eff_model,
                    "content": last_res.get("content", ""),
                    "reasoning_content": last_res.get("reasoning_content", ""),
                    "rounds": round_idx,
                    "tool_history": tool_history,
                    "messages": conv,
                }
            tool_msgs = await self.execute_openai_tool_calls(tcs)
            for tc, tm in zip(tcs, tool_msgs):
                tool_history.append({"tool_call": tc, "tool_message": tm})
                conv.append(tm)

        return {
            "model": last_res.get("model") or eff_model,
            "content": last_res.get("content", ""),
            "reasoning_content": last_res.get("reasoning_content", ""),
            "rounds": max(1, int(max_rounds)),
            "tool_history": tool_history,
            "messages": conv,
            "truncated_by_max_rounds": True,
        }

    def _next_step(self) -> int:
        self._step_counter += 1
        return self._step_counter

    async def invoke(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        # ask_human is a system coordination signal; all other tools must pass SkillPolicyGuard
        if tool_name != "ask_human":
            self.policy.check_tool_call(tool_name)
        handler = self._handlers.get(tool_name)
        if not handler:
            raise KeyError(f"Unregistered tool: {tool_name}")
        try:
            return await handler(params)
        except (ImageDeliveryError, ImageDeliveryCancelled) as exc:
            # Only completed image requests carry this marker. Keep cancellation intact.
            self.costs.record_image(str(params.get("_task_id") or tool_name), exc.model, self.model_router)
            raise

    async def _tool_load_skill(self, params: Dict[str, Any]) -> Dict[str, Any]:
        skill_name = str(params.get("skill_name") or "").strip()
        if not skill_name:
            return {"available_skills": self.skills.list_index()}
        skill = self.skills.get(skill_name)
        include_refs = bool(params.get("include_references", True))
        payload: Dict[str, Any] = {
            "name": skill.name,
            "title": skill.title,
            "kind": skill.kind,
            "version": skill.version,
            "description": skill.description,
            "category_banned_ko_terms": skill.category_banned_ko_terms,
            "allowed_tools": skill.tool_policy.allowed_tools,
            "instructions": skill.markdown_body,
        }
        if include_refs:
            payload["mandatory_prereads"] = skill.tool_policy.mandatory_prereads
        self.wm.add_message("tool", f"load_skill({skill.name}) loaded ({len(skill.markdown_body)} chars)")
        return payload

    async def _tool_read_skill_file(self, params: Dict[str, Any]) -> Dict[str, Any]:
        rel_path = str(params.get("relative_path") or "references/image/prompt-rewrite.md")
        extra_names = [s.name for s in getattr(self.policy.skill, "secondary_skills", [])]
        content = self.skills.read_reference_file(
            rel_path,
            skill_name=self.policy.skill.name,
            extra_skill_names=extra_names,
        )
        self.policy.record_file_read(rel_path)
        self.wm.add_message("tool", f"read_skill_file({rel_path}) loaded ({len(content)} chars)")
        return {"relative_path": rel_path, "content": content}

    async def _curate_single_ref(self, img_path: Path, role: ReferenceRole, idx: int) -> Dict[str, Any]:
        uri = encode_image_data_uri(img_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        fs: EvidenceFactSheet = self.wm.fact_sheet
        prompt = (
            f"Analyze this Korean e-commerce reference image (role='{role}') for '{fs.title_raw}'. "
            "Return strict JSON:\n"
            '{"item_count": int, "detected_shapes": [str], "surface_finish": str, '
            '"dominant_colors": [str], "has_visible_logo": bool, '
            '"objective_summary": str, "ref_what": str, "ref_usage": str}\n'
            "Be 100% objective; do NOT invent dimensions or materials not visible."
        )
        res, _ = await metered_chat_json(
            self.client, f"curate_ref_{role}", self.costs, self.model_router,
            model=self.vlm_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                }
            ],
        )
        d = res["data"]
        vis = VisualInventory(
            anchor_image_path=str(img_path),
            item_count=d.get("item_count"),
            detected_shapes=list(d.get("detected_shapes") or []),
            surface_finish=str(d.get("surface_finish") or ""),
            dominant_colors=list(d.get("dominant_colors") or []),
            has_visible_logo=bool(d.get("has_visible_logo", False)),
            objective_summary=str(d.get("objective_summary") or ""),
        )
        default_usage = (
            f"Must preserve exact {vis.item_count} items, shapes {vis.detected_shapes}, and {vis.surface_finish} finish."
            if role == "product"
            else f"Use strictly as '{role}' reference guidance without altering the primary product appearance."
        )
        ledger = ReferenceLedgerItem(
            local_path=str(img_path),
            name=f"{fs.product_id}_{role}_{idx}",
            role=role,
            ref_what=str(d.get("ref_what") or vis.objective_summary),
            ref_usage=str(d.get("ref_usage") or default_usage),
        )
        if role == "product" and fs.visual_inventory is None:
            fs.visual_inventory = vis
        self.wm.reference_ledger.append(ledger)
        return {
            "path": str(img_path),
            "role": role,
            "item_count": vis.item_count,
            "ref_what": ledger.ref_what,
            "ref_usage": ledger.ref_usage,
            "visual_inventory": vis.model_dump(),
        }

    async def _tool_curate_references(self, params: Dict[str, Any]) -> Dict[str, Any]:
        refs_to_curate: List[tuple[Path, ReferenceRole]] = []
        if params.get("references"):
            for item in params["references"]:
                raw_p = str(item.get("path") or "").strip() if isinstance(item, dict) else ""
                if not raw_p:
                    continue
                p = Path(raw_p)
                if p.is_file():
                    role_raw = str(item.get("role") or "product")
                    role: ReferenceRole = role_raw if role_raw in ("product", "style", "logo", "model", "scene") else "product"  # type: ignore[assignment]
                    refs_to_curate.append((p, role))
        else:
            primary = params.get("image_path") or self.source_image_path
            primary_str = str(primary).strip() if primary else ""
            p = Path(primary_str) if primary_str else None
            if (p is None or not p.is_file()) and self.source_image_path and self.source_image_path.is_file():
                p = self.source_image_path
            if p is not None and p.is_file():
                refs_to_curate.append((p, "product"))
            for ex in self.extra_reference_images:
                raw_ep = str(ex.get("path") or "").strip() if isinstance(ex, dict) else ""
                if not raw_ep:
                    continue
                ep = Path(raw_ep)
                if ep.is_file():
                    er = str(ex.get("role") or "style")
                    role_ex: ReferenceRole = er if er in ("product", "style", "logo", "model", "scene") else "style"  # type: ignore[assignment]
                    refs_to_curate.append((ep, role_ex))

        if not refs_to_curate:
            return {
                "path": "",
                "item_count": None,
                "curated_count": 0,
                "references": [],
                "note": "No source reference images supplied; Stage-1 pure T2I shared_anchor mode enabled.",
            }

        results = await gather_settled(
            *(self._curate_single_ref(p, r, idx) for idx, (p, r) in enumerate(refs_to_curate))
        )
        self.wm.add_message(
            "tool",
            f"curate_references -> curated {len(results)} ref(s): {[r['role'] for r in results]}",
        )
        primary_res = results[0]
        return {
            **primary_res,
            "curated_count": len(results),
            "references": results,
        }

    async def _tool_generate_korean_copy(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if self.approved_copy is not None:
            return self._store_korean_copy(self.approved_copy, "human_review", 0.0)
        schema_json = json.dumps(KoreanAIFieldsOutput.model_json_schema(), ensure_ascii=False)
        mem_block = "\n".join(f"- {m}" for m in self.semantic_memories) or "- (none)"
        epi_neg = "\n".join(f"- AVOID: {c.lesson_summary}" for c in self.episodic_cases.get("negative", [])) or "- (none)"
        extra_req = str(params.get("extra_requirements") or "")
        critic_feedback = str(params.get("critic_feedback") or "")

        sys_prompt = (
            "You are a senior Korean e-commerce merchandising copywriter & compliance officer.\n"
            "Generate structured JSON strictly matching the target Pydantic schema.\n"
            "HARD RULES:\n"
            "1. ALL *_ko fields MUST be 100% pure natural Korean (해요체) with ZERO Chinese characters (汉字/Hanzi).\n"
            "2. ZERO fabricated specs: NEVER mention cm/mm/g/weight/grip-strength/ABS/all-season unless explicitly in verified attributes.\n"
            "3. NEVER include banned Korean terms listed in the Pinned Guard.\n"
            "4. NEVER put volatile price/discount/rating into ai_hero_headline_ko or ai_hero_subheadline_ko.\n"
            "5. Keep ai_hero_headline_ko concise (<= 16 Korean chars, single line) and ai_hero_subheadline_ko concise (<= 18 Korean chars, single line).\n"
            "6. When brand is missing, NEVER invent English/Latin brand transliterations (like X-BG/EXBIZ) in ai_title_zh; keep the original Hangul token verbatim.\n\n"
            f"=== ACTIVE SKILL ===\n{self.policy.skill.markdown_body}\n\n"
            f"=== LONG-TERM SEMANTIC MEMORY ===\n{mem_block}\n\n"
            f"=== PAST NEGATIVE LESSONS ===\n{epi_neg}\n"
        )
        user_prompt = (
            f"{self.wm.build_pinned_guard_context()}\n\n"
            f"Visual Inventory: {self.wm.fact_sheet.visual_inventory.model_dump_json() if self.wm.fact_sheet.visual_inventory else '{}'}\n"
            f"Additional User Goal: {extra_req}\n\n"
            f"Output JSON Schema:\n{schema_json}\n"
        )
        if critic_feedback:
            user_prompt += f"\n=== MANDATORY REVISION FROM CRITIC ===\n{critic_feedback}\n"

        res, cost = await metered_chat_json(
            self.client, "generate_korean_copy", self.costs, self.model_router,
            model=params.get("model") or self.text_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.15,
        )
        parsed = KoreanAIFieldsOutput.model_validate(res["data"])
        if self.review_copy_fields:
            # Human revisions remain subject to schema validation and the normal copy critic.
            parsed = KoreanAIFieldsOutput.model_validate({**parsed.model_dump(), **self.review_copy_fields})
        return self._store_korean_copy(parsed, res["model"], cost)

    def _store_korean_copy(self, parsed: KoreanAIFieldsOutput, model: str, cost: float) -> Dict[str, Any]:
        copy_path = self.output_dir / "copy_fields.json"
        copy_path.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
        node = LineageNode(
            sku_key=self.wm.fact_sheet.product_key,
            kind="text_json",
            operation_type="generate_korean_copy",
            tool_id="generate_korean_copy",
            model_id=model,
            parent_one_ids=[self.source_one_id],
            ancestor_one_ids=[self.source_one_id],
            step=self._next_step(),
            artifact_path=str(copy_path),
        )
        self.lineage.append(node)
        out = parsed.model_dump()
        out["one_id"] = node.one_id
        out["artifact_path"] = str(copy_path)
        out["model"] = model
        out["cost_usd"] = round(cost, 6)
        self.wm.artifacts["copy_fields"] = {
            "one_id": node.one_id,
            "path": str(copy_path),
            "headline": parsed.ai_hero_headline_ko,
        }
        self.wm.add_message("tool", f"generate_korean_copy -> title='{parsed.ai_title_ko}'")
        return out

    async def _tool_generate_text_artifact(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate an SOP-governed text deliverable (title, usp, product_summary, review_summary, or custom)."""
        task_type = str(params.get("task_type") or "product_summary").strip()
        output_format = str(params.get("output_format") or ("list" if task_type == "usp" else "string")).strip().lower()
        prep_art = self.wm.artifacts.get("preprocessed_reviews") or {}
        raw_reviews_src = (
            params.get("raw_reviews")
            or prep_art.get("representative_reviews")
            or self.wm.fact_sheet.raw_reviews
            or []
        )
        raw_reviews: List[str] = [str(r) for r in raw_reviews_src if str(r).strip()]
        review_digest_str = str(params.get("review_digest") or prep_art.get("review_digest") or "")
        extra_req = str(params.get("extra_requirements") or "")
        if review_digest_str and task_type in ("review_summary", "usp"):
            extra_req = (f"{extra_req}\nPREPROCESSED REVIEW STATS: {review_digest_str}").strip()
        critic_feedback = str(params.get("critic_feedback") or "")
        task_id = str(params.get("_task_id") or f"text_{task_type}")

        eval_pol = getattr(self.policy.skill, "evaluation_policy", None)
        sop_spec = eval_pol.resolve_text_spec(task_type) if eval_pol is not None else None

        sop_rules_lines: List[str] = []
        if sop_spec is not None:
            if sop_spec.required_language != "any":
                sop_rules_lines.append(f"- Required language: {sop_spec.required_language} (100% pure, zero mixed-script leaks)")
            if sop_spec.min_items is not None or sop_spec.max_items is not None:
                sop_rules_lines.append(f"- Item count: min={sop_spec.min_items}, max={sop_spec.max_items}")
            if sop_spec.min_chars is not None or sop_spec.max_chars is not None:
                sop_rules_lines.append(f"- Character bounds ({'per item' if output_format == 'list' else 'total'}): min={sop_spec.min_chars}, max={sop_spec.max_chars}")
            if sop_spec.banned_terms:
                sop_rules_lines.append(f"- BANNED terms (NEVER use): {sop_spec.banned_terms}")
            if sop_spec.required_keywords:
                sop_rules_lines.append(f"- REQUIRED keywords (MUST include): {sop_spec.required_keywords}")
            if sop_spec.forbid_unverified_numbers:
                sop_rules_lines.append("- ZERO unverified numbers/prices/percentages/dimensions unless explicitly grounded in Source Facts or Raw Reviews.")
            if sop_spec.forbid_pii:
                sop_rules_lines.append("- ZERO PII (never output phone numbers, emails, usernames, or addresses).")
            if sop_spec.max_item_overlap_ratio is not None and output_format == "list":
                sop_rules_lines.append("- Every bullet/USP MUST highlight a completely distinct selling angle with minimal word overlap.")
            for v in sop_spec.semantic_hard_vetoes:
                sop_rules_lines.append(f"- HARD VETO RULE: {v}")
            for c in sop_spec.rubric_criteria:
                sop_rules_lines.append(f"- QUALITY STANDARD: {c}")

        mem_block = "\n".join(f"- {m}" for m in self.semantic_memories) or "- (none)"
        schema_hint = (
            '{"content": ["item 1", "item 2", ...]}'
            if output_format == "list"
            else '{"content": "final string deliverable"}'
        )
        sys_prompt = (
            f"You are a senior e-commerce content strategist generating a `{task_type}` deliverable strictly governed by a Business SOP.\n"
            "Obey EVERY deterministic bound, fact-grounding rule, and hard veto below.\n\n"
            f"=== SOP RULES FOR `{task_type}` ===\n"
            + ("\n".join(sop_rules_lines) or "- Stay 100% grounded in verified facts; zero hallucinated claims.")
            + f"\n\n=== ACTIVE SKILL SOP BODY ===\n{self.policy.skill.markdown_body}\n\n"
            + f"=== SEMANTIC MEMORY ===\n{mem_block}\n\n"
            + f"Return STRICT JSON matching: {schema_hint}"
        )
        reviews_block = (
            f"\nRAW CUSTOMER REVIEWS ({len(raw_reviews)}):\n" + "\n".join(f"- {r}" for r in raw_reviews[:40])
            if raw_reviews
            else ""
        )
        user_prompt = (
            f"{self.wm.build_pinned_guard_context()}\n"
            f"{reviews_block}\n"
            f"Additional Requirements: {extra_req}\n"
        )
        if critic_feedback:
            user_prompt += f"\n=== MANDATORY REVISION FROM AUTO-JUDGE ===\n{critic_feedback}\n"

        res, cost = await metered_chat_json(
            self.client, f"generate_text_{task_type}", self.costs, self.model_router,
            model=params.get("model") or self.text_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.15,
        )
        raw_data = res["data"] if isinstance(res.get("data"), dict) else {}
        content = raw_data.get("content")
        if content is None:
            for alt_key in (task_type, "items", "usps", "summary", "title", "text", "result"):
                if raw_data.get(alt_key) is not None:
                    content = raw_data[alt_key]
                    break
            if content is None and len(raw_data) == 1:
                content = next(iter(raw_data.values()))
        if output_format == "list":
            if isinstance(content, list):
                content = [str(x).strip() for x in content if str(x).strip()]
            elif isinstance(content, str):
                content = [line.lstrip("-•* ").strip() for line in content.splitlines() if line.strip()]
            else:
                content = []
        else:
            if isinstance(content, list):
                content = "\n".join(str(x).strip() for x in content if str(x).strip())
            else:
                content = str(content or "").strip()

        artifact_path = self.output_dir / f"text_{task_id}.json"
        artifact_path.write_text(
            json.dumps({"task_type": task_type, "content": content}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        node = LineageNode(
            sku_key=self.wm.fact_sheet.product_key,
            kind="text_json",
            operation_type=f"generate_text_{task_type}",
            tool_id="generate_text_artifact",
            model_id=res["model"],
            parent_one_ids=[self.source_one_id],
            ancestor_one_ids=[self.source_one_id],
            step=self._next_step(),
            artifact_path=str(artifact_path),
        )
        self.lineage.append(node)
        self.wm.artifacts[task_id] = {"one_id": node.one_id, "task_type": task_type, "path": str(artifact_path)}
        self.wm.add_message("tool", f"generate_text_artifact({task_type}) -> {str(content)[:80]}")
        return {
            "one_id": node.one_id,
            "task_type": task_type,
            "content": content,
            "artifact_path": str(artifact_path),
            "model": res["model"],
            "cost_usd": round(cost, 6),
        }

    async def _tool_generate_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        async with self.media_sem:
            raw_ref = params.get("reference_image_path")
            force_t2i = bool(params.get("force_t2i"))
            ref_path: Optional[Path] = None
            if not force_t2i:
                if raw_ref and str(raw_ref).strip():
                    cand = Path(str(raw_ref).strip())
                    if cand.is_file():
                        ref_path = cand
                if ref_path is None and self.source_image_path and self.source_image_path.is_file():
                    ref_path = self.source_image_path

            # Collect extra style/logo/model reference images if available
            extra_refs: List[Path] = []
            for p_raw in params.get("extra_reference_image_paths") or []:
                p_str = str(p_raw or "").strip()
                if not p_str:
                    continue
                ep = Path(p_str)
                if ep.is_file() and ep != ref_path:
                    extra_refs.append(ep)
            if not extra_refs and ref_path is not None:
                for ex in self.extra_reference_images:
                    p_str = str(ex.get("path") or "").strip()
                    if not p_str:
                        continue
                    ep = Path(p_str)
                    if ep.is_file() and ep != ref_path:
                        extra_refs.append(ep)

            is_t2i = ref_path is None
            task_id = str(params.get("_task_id") or "img")
            attempt = int(params.get("_attempt") or 1)
            suffix = "" if attempt == 1 else f"_try{attempt}"
            out_path = self.img_dir / f"{task_id}{suffix}.png"

            # Reinforce Product Lock + Multi-Ref role instructions from Reference Ledger
            raw_prompt = str(params.get("prompt") or "")
            lock_parts: List[str] = []
            if not is_t2i and self.wm.reference_ledger and "PRODUCT LOCK:" not in raw_prompt:
                for item in self.wm.reference_ledger:
                    tag = "PRODUCT LOCK" if item.role == "product" else f"REFERENCE ({item.role.upper()})"
                    lock_parts.append(f"{tag}: {item.ref_what}. {item.ref_usage}.")
            if extra_refs:
                lock_parts.append(
                    "MULTI-IMAGE REFERENCE ROLES: Image 1 is the strict Product Reference (lock exact product shape/count/material); "
                    "Image 2+ is the Person/Scene Continuity Anchor (preserve the EXACT same person's face, hairstyle, hair color, and outfit across scenes!)."
                )
            if self.wm.personalization_brief and self.wm.personalization_brief.get("visual_conditioning"):
                vis_cond = str(self.wm.personalization_brief["visual_conditioning"]).strip()
                if vis_cond and "AUDIENCE & STYLE CONDITIONING:" not in raw_prompt:
                    lock_parts.append(
                        f"AUDIENCE & STYLE CONDITIONING (strictly preserve Product Lock above): {vis_cond}"
                    )
            full_prompt = ("\n".join(lock_parts) + "\n" + raw_prompt) if lock_parts else raw_prompt

            # Dynamic ModelCatalogRouter selection (benchmark-tuned for multi-item count lock & multi-ref fusion)
            explicit_model = params.get("model") or self.image_model
            ref_item_count = (
                self.wm.fact_sheet.visual_inventory.item_count
                if self.wm.fact_sheet and self.wm.fact_sheet.visual_inventory
                else None
            )
            route = self.model_router.select_image_model(
                tool_hint=str(params.get("tool_hint") or ""),
                typography_mode=params.get("typography_mode"),
                is_anchor=bool(params.get("is_anchor")),
                is_t2i=is_t2i,
                quality_tier=self.quality_tier,
                explicit_model=explicit_model,
                reference_item_count=ref_item_count,
                has_multi_ref=bool(extra_refs),
            )
            aspect_ratio = str(params.get("aspect_ratio") or self.default_aspect_ratio or "1:1")

            if is_t2i:
                gen_res = await self.client.generate_image(
                    prompt=full_prompt,
                    output_path=out_path,
                    model=route.selected_model,
                    fallback_models=route.fallback_models,
                    aspect_ratio=aspect_ratio,
                )
            else:
                assert ref_path is not None
                kwargs_edit: Dict[str, Any] = {
                    "prompt": full_prompt,
                    "reference_image_path": ref_path,
                    "output_path": out_path,
                    "model": route.selected_model,
                    "fallback_models": route.fallback_models,
                    "aspect_ratio": aspect_ratio,
                }
                if extra_refs:
                    kwargs_edit["extra_reference_image_paths"] = extra_refs
                gen_res = await self.client.edit_image(**kwargs_edit)

            # A provider may accept only the primary image after rejecting multi-reference input.
            requested_mode = "t2i" if is_t2i else ("i2i_multi" if extra_refs else "i2i")
            image_metadata = {"mode": gen_res.get("mode") or requested_mode}
            if "ref_count" in gen_res:
                image_metadata["ref_count"] = gen_res["ref_count"]
            cost = self.costs.record_image(task_id, gen_res["model"], self.model_router)
            parent_id = str(params.get("_parent_one_id") or self.source_one_id)
            effective_tool_id = str(params.get("_tool_id_override") or "generate_image")
            effective_op = str(
                params.get("_op_override") or ("generate_image_t2i" if is_t2i else "generate_image")
            )
            node = LineageNode(
                sku_key=self.wm.fact_sheet.product_key,
                kind="anchor" if params.get("is_anchor") else "image",
                operation_type=effective_op,
                tool_id=effective_tool_id,
                model_id=gen_res["model"],
                parent_one_ids=[parent_id],
                ancestor_one_ids=[self.source_one_id] if parent_id == self.source_one_id else [self.source_one_id, parent_id],
                step=self._next_step(),
                artifact_path=str(out_path),
                prompt_hash=_hash_str(full_prompt),
                input_args={
                    "task_id": task_id,
                    "typography_mode": params.get("typography_mode"),
                    **image_metadata,
                    "route_reason": route.route_reason,
                    "cost_usd": round(cost, 6),
                },
            )
            self.lineage.append(node)
            self.wm.artifacts[task_id] = {"one_id": node.one_id, "path": str(out_path), "model": gen_res["model"]}
            self.wm.add_message(
                "tool",
                f"generate_image({task_id}, {'T2I' if is_t2i else 'I2I'}) -> {out_path.name} via {gen_res['model']}",
            )
            return {
                "one_id": node.one_id,
                "path": str(out_path),
                "model": gen_res["model"],
                **image_metadata,
                "route_reason": route.route_reason,
                "cost_usd": round(cost, 6),
                "prompt": full_prompt,
            }

    async def _tool_edit_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        params = dict(params)
        target = (
            params.get("target_image_path")
            or params.get("reference_image_path")
            or params.get("image_path")
            or (str(self.source_image_path) if self.source_image_path else None)
        )
        if target:
            params["reference_image_path"] = target
        params["_tool_id_override"] = "edit_image"
        params["_op_override"] = "edit_image"
        return await self._tool_generate_image(params)

    async def _tool_touch_edit(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Headless Plane-B fast localized edit routed to Nano Banana 2.1 (Lovart Touch Edit parity)."""
        async with self.media_sem:
            raw_target = (
                params.get("target_image_path")
                or params.get("image_path")
                or params.get("base_image_path")
                or self.source_image_path
            )
            if not raw_target or not str(raw_target).strip():
                raise FileNotFoundError("No target_image_path provided for touch_edit.")
            target_path = Path(str(raw_target).strip())
            if not target_path.is_file():
                raise FileNotFoundError(f"Target image not found for touch_edit: {target_path}")
            instruction = str(params.get("instruction") or params.get("prompt") or "")
            edit_prompt = (
                f"Based on this image, apply ONLY this localized touch edit: {instruction}\n"
                "Requirements:\n"
                "- Preserve the main product shape, count, texture, and branding 100% unchanged unless explicitly instructed.\n"
                "- Keep lighting, perspective, and unedited regions seamless and consistent."
            )
            route = self.model_router.select_image_model(
                tool_hint="touch_edit",
                is_surgical_edit=True,
                quality_tier=self.quality_tier,
                explicit_model=params.get("model"),
            )
            task_id = str(params.get("_task_id") or "touch_edit")
            attempt = int(params.get("_attempt") or 1)
            suffix = "" if attempt == 1 else f"_try{attempt}"
            out_path = self.img_dir / f"{task_id}{suffix}_touch_edited.png"
            edit_res = await self.client.edit_image(
                prompt=edit_prompt,
                reference_image_path=target_path,
                output_path=out_path,
                model=route.selected_model,
                fallback_models=route.fallback_models,
            )
            cost = self.costs.record_image(task_id, edit_res["model"], self.model_router)
            parent_id = str(params.get("_parent_one_id") or self.source_one_id)
            node = LineageNode(
                sku_key=self.wm.fact_sheet.product_key,
                kind="image",
                operation_type="touch_edit",
                tool_id="touch_edit",
                model_id=edit_res["model"],
                parent_one_ids=[parent_id],
                ancestor_one_ids=[self.source_one_id, parent_id],
                step=self._next_step(),
                artifact_path=str(out_path),
                prompt_hash=_hash_str(edit_prompt),
                input_args={"instruction": instruction, "route_reason": route.route_reason, "cost_usd": round(cost, 6)},
            )
            self.lineage.append(node)
            self.wm.artifacts[task_id] = {"one_id": node.one_id, "path": str(out_path), "model": edit_res["model"]}
            return {
                "one_id": node.one_id,
                "path": str(out_path),
                "model": edit_res["model"],
                "route_reason": route.route_reason,
                "cost_usd": round(cost, 6),
                "instruction": instruction,
            }

    async def _tool_render_vector_overlay(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_base = (
            params.get("base_image_path")
            or params.get("image_path")
            or params.get("target_image_path")
            or params.get("input_image_path")
            or self.source_image_path
        )
        if not raw_base or not str(raw_base).strip():
            raise FileNotFoundError("No base_image_path provided for render_vector_overlay.")
        base_path = Path(str(raw_base).strip())
        if not base_path.is_file():
            raise FileNotFoundError(f"Base image not found for render_vector_overlay: {base_path}")
        task_id = str(params.get("_task_id") or "vector_overlay")
        attempt = int(params.get("_attempt") or 1)
        suffix = "" if attempt == 1 else f"_try{attempt}"
        out_path = self.img_dir / f"{task_id}{suffix}_vector_ko.png"
        headline = str(params.get("headline_ko") or params.get("headline") or "")
        subheadline = str(params.get("subheadline_ko") or params.get("subheadline") or "")
        vec_res = render_korean_vector_overlay(
            base_image_path=base_path,
            output_path=out_path,
            headline_ko=headline,
            subheadline_ko=subheadline,
            position=str(params.get("position") or "auto"),
        )
        parent_id = str(params.get("_parent_one_id") or self.source_one_id)
        node = LineageNode(
            sku_key=self.wm.fact_sheet.product_key,
            kind="image_vector_overlay",
            operation_type="render_vector_overlay",
            tool_id="render_vector_overlay",
            model_id="pillow_mask_aware_vector",
            parent_one_ids=[parent_id],
            ancestor_one_ids=[self.source_one_id, parent_id],
            step=self._next_step(),
            artifact_path=str(out_path),
            input_args={
                "chosen_corner": vec_res["chosen_corner"],
                "foreground_overlap_ratio": vec_res["foreground_overlap_ratio"],
                "layers": vec_res["text_render_data"],
            },
        )
        self.lineage.append(node)
        self.wm.artifacts[task_id] = {"one_id": node.one_id, "path": str(out_path)}
        self.wm.add_message(
            "tool",
            f"render_vector_overlay({task_id}) -> corner={vec_res['chosen_corner']} overlap={vec_res['foreground_overlap_ratio']}",
        )
        return {
            "one_id": node.one_id,
            "path": str(out_path),
            "model": "pillow_mask_aware_vector",
            "chosen_corner": vec_res["chosen_corner"],
            "foreground_overlap_ratio": vec_res["foreground_overlap_ratio"],
            "text_render_data": vec_res["text_render_data"],
            "cost_usd": 0.0,
        }

    async def _tool_semantic_ocr_text_edit(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_target = (
            params.get("target_image_path")
            or params.get("image_path")
            or params.get("base_image_path")
            or params.get("reference_image_path")
            or self.source_image_path
        )
        if not raw_target or not str(raw_target).strip():
            raise FileNotFoundError("No target_image_path provided for semantic_ocr_text_edit.")
        target_path = Path(str(raw_target).strip())
        if not target_path.is_file():
            raise FileNotFoundError(f"Target image not found for semantic_ocr_text_edit: {target_path}")
        expected_lines: List[str] = list(params.get("expected_lines") or [])
        if not expected_lines:
            for k in ("expected_headline_ko", "headline_ko", "expected_subheadline_ko", "subheadline_ko"):
                if params.get(k):
                    expected_lines.append(str(params[k]))
        ocr_regions = await vlm_semantic_ocr(
            self.client,
            target_path,
            vlm_model=self.vlm_model,
            cost_accumulator=self.costs,
            model_router=self.model_router,
        )
        ok, diffs = verify_track_b_ocr_regions(ocr_regions, expected_lines)
        if ok or not diffs:
            return {
                "path": str(target_path),
                "ocr_ok": True,
                "ocr_regions": ocr_regions,
                "edited": False,
                "cost_usd": 0.0,
            }
        diff0 = diffs[0]
        diff_prompt = build_semantic_text_edit_prompt(
            old_text=diff0["old_text"],
            new_text=diff0["new_text"],
            position_description=diff0["position_description"],
        )
        route = self.model_router.select_image_model(
            tool_hint="text_edit",
            is_surgical_edit=True,
            quality_tier=self.quality_tier,
            explicit_model=params.get("model") or self.image_model,
        )
        task_id = str(params.get("_task_id") or "ocr_fix")
        attempt = int(params.get("_attempt") or 1)
        suffix = "" if attempt == 1 else f"_try{attempt}"
        out_path = self.img_dir / f"{task_id}{suffix}_ocr_edited.png"
        async with self.media_sem:
            edit_res = await self.client.edit_image(
                prompt=diff_prompt,
                reference_image_path=target_path,
                output_path=out_path,
                model=route.selected_model,
                fallback_models=route.fallback_models,
            )
        cost = self.costs.record_image(task_id, edit_res["model"], self.model_router)
        parent_id = str(params.get("_parent_one_id") or self.source_one_id)
        node = LineageNode(
            sku_key=self.wm.fact_sheet.product_key,
            kind="image",
            operation_type="semantic_ocr_text_edit",
            tool_id="semantic_ocr_text_edit",
            model_id=edit_res["model"],
            parent_one_ids=[parent_id],
            ancestor_one_ids=[self.source_one_id, parent_id],
            step=self._next_step(),
            artifact_path=str(out_path),
            prompt_hash=_hash_str(diff_prompt),
            input_args={**diff0, "route_reason": route.route_reason, "cost_usd": round(cost, 6)},
        )
        self.lineage.append(node)
        self.wm.artifacts[task_id] = {"one_id": node.one_id, "path": str(out_path), "model": edit_res["model"]}
        return {
            "one_id": node.one_id,
            "path": str(out_path),
            "model": edit_res["model"],
            "route_reason": route.route_reason,
            "cost_usd": round(cost, 6),
            "ocr_ok": False,
            "ocr_regions": ocr_regions,
            "applied_diff": diff0,
            "edited": True,
        }

    async def _tool_comfy_layer_separation(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return await self._run_comfy_with_lineage("comfy_layer_separation", "layer_separation", params)

    async def _tool_ask_human(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_qs = params.get("questions") or []
        questions: List[ClarificationQuestion] = []
        for idx, q in enumerate(raw_qs[:3]):
            if isinstance(q, dict):
                questions.append(
                    ClarificationQuestion(
                        question_id=str(q.get("question_id") or f"q{idx+1}"),
                        question=str(q.get("question") or ""),
                        options=[str(o) for o in (q.get("options") or [])],
                        allow_free_text=bool(q.get("allow_free_text", True)),
                    )
                )
        if not questions:
            questions.append(
                ClarificationQuestion(
                    question_id="q1",
                    question=str(params.get("question") or "请确认本次视觉风格与文字排版偏好？"),
                    options=["Track A 无字底图 + 矢量韩文", "Track B 原生模型排版", "纯无字场景图"],
                    allow_free_text=True,
                )
            )
        req = AskHumanRequest(
            reason=str(params.get("reason") or "Critical preferences are unspecified; requesting clarification."),
            questions=questions,
        )
        return {"status": "awaiting_human", "ask_human_request": req.model_dump()}

    async def _tool_preprocess_reviews(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Built-in deterministic Coupang review cleaning, deduplication, PII redaction & theme bucketing tool."""
        raw_input = params.get("raw_reviews") or self.wm.fact_sheet.raw_reviews or []
        max_rep = max(4, int(params.get("max_representative") or 30))

        pos_cues = ("좋아", "만족", "예쁘", "깔끔", "고급", "추천", "마음에 들", "편해", "잘 쓰", "실용")
        neg_cues = ("아쉽", "늦", "지연", "느렸", "불량", "파손", "부러", "작아", "불편", "별로", "실망", "허술")
        theme_rules = {
            "design_color": ("색상", "컬러", "디자인", "예쁘", "깔끔", "무광", "고급"),
            "set_variety_usage": ("구성", "다양", "세트", "데일리", "실용", "모양", "쉐입"),
            "shipping_delivery": ("배송", "지연", "늦", "느렸", "발송", "도착"),
            "packaging": ("포장", "박스", "파손", "찌그러"),
            "durability_quality": ("불량", "부러", "마감", "스크래치", "기스", "튼튼", "소재"),
            "size_fit": ("크기", "사이즈", "작", "크"),
        }
        rating_re = re.compile(r"\[(\d(?:\.\d)?)\s*★?\]")

        seen_norm: set[str] = set()
        cleaned: List[str] = []
        pii_redacted = 0
        pos_list: List[str] = []
        neg_list: List[str] = []
        neu_list: List[str] = []
        theme_counts: Dict[str, int] = {k: 0 for k in theme_rules}
        neg_theme_counts: Dict[str, int] = {k: 0 for k in theme_rules}

        for item in raw_input:
            txt = str(item or "").strip()
            if len(txt) < 4:
                continue
            redacted = PII_PHONE_RE.sub("[REDACTED_PHONE]", txt)
            redacted = PII_EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
            if redacted != txt:
                pii_redacted += 1
            norm_key = re.sub(r"\s+", "", redacted.lower())
            if norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)
            cleaned.append(redacted)

            low = redacted.lower()
            m_star = rating_re.search(redacted)
            star_val = float(m_star.group(1)) if m_star else None
            has_neg = any(k in low for k in neg_cues) or (star_val is not None and star_val <= 3.0)
            has_pos = any(k in low for k in pos_cues) or (star_val is not None and star_val >= 4.0)

            for tname, kws in theme_rules.items():
                if any(k in low for k in kws):
                    theme_counts[tname] += 1
                    if has_neg:
                        neg_theme_counts[tname] += 1

            if has_neg:
                neg_list.append(redacted)
            elif has_pos:
                pos_list.append(redacted)
            else:
                neu_list.append(redacted)

        # Balanced representative selection: reserve up to 40% slots for negative/mixed reviews so recurring complaints are never lost!
        neg_quota = min(len(neg_list), max(2, int(max_rep * 0.4)))
        pos_quota = min(len(pos_list), max_rep - neg_quota)
        rem_quota = max(0, max_rep - neg_quota - pos_quota)
        representative = neg_list[:neg_quota] + pos_list[:pos_quota] + neu_list[:rem_quota]
        if len(representative) < max_rep:
            extra = [r for r in cleaned if r not in representative]
            representative.extend(extra[: max_rep - len(representative)])

        active_themes = {k: v for k, v in theme_counts.items() if v > 0}
        active_neg_themes = {k: v for k, v in neg_theme_counts.items() if v > 0}
        digest = (
            f"total_raw={len(raw_input)}, deduped={len(cleaned)}, pii_redacted={pii_redacted}, "
            f"positive={len(pos_list)}, negative_or_mixed={len(neg_list)}, neutral={len(neu_list)}, "
            f"themes={active_themes}, negative_themes={active_neg_themes}"
        )
        out = {
            "total_raw": len(raw_input),
            "deduped_count": len(cleaned),
            "pii_redacted_count": pii_redacted,
            "positive_count": len(pos_list),
            "negative_or_mixed_count": len(neg_list),
            "neutral_count": len(neu_list),
            "theme_counts": active_themes,
            "negative_theme_counts": active_neg_themes,
            "representative_reviews": representative,
            "review_digest": digest,
            "cost_usd": 0.0,
        }
        self.wm.artifacts["preprocessed_reviews"] = out
        self.wm.add_message("tool", f"preprocess_reviews -> {digest}")
        return out

    async def _request_video(self, task_id: str, **kwargs: Any) -> Dict[str, Any]:
        token = video_meter.set(lambda model: self.costs.record_video(task_id, model, self.model_router))
        try:
            return await self.client.generate_video_with_fallback(**kwargs)
        finally:
            video_meter.reset(token)

    async def _tool_generate_video(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Generate an I2V product motion video with automatic silent audio stripping for Coupang autoplay."""
        async with self.media_sem:
            raw_start = (
                params.get("start_frame_path")
                or params.get("reference_image_path")
                or params.get("image_path")
                or self.source_image_path
            )
            if not raw_start or not str(raw_start).strip():
                raise ValueError("generate_video requires a start_frame_path or source_image_path (strictly I2V).")
            start_frame = Path(str(raw_start).strip()).expanduser().resolve()
            if not start_frame.is_file():
                raise FileNotFoundError(f"Start frame not found for generate_video: {start_frame}")

            task_id = str(params.get("_task_id") or "video")
            attempt = int(params.get("_attempt") or 1)
            suffix = "" if attempt == 1 else f"_try{attempt}"
            video_dir = self.output_dir / "ai_videos"
            video_dir.mkdir(parents=True, exist_ok=True)
            raw_mp4 = video_dir / f"{task_id}{suffix}_raw.mp4"
            final_mp4 = video_dir / f"{task_id}{suffix}_silent.mp4"
            if self._pending_videos:
                self._pending_videos.intersection_update(VideoJob.pending_names(video_dir))
                if self._pending_videos and raw_mp4.name not in self._pending_videos:
                    raise RuntimeError("Unresolved video task from a previous run; resume or reconcile it first")

            prompt = str(params.get("prompt") or "")
            if self.wm.personalization_brief and self.wm.personalization_brief.get("visual_conditioning"):
                vis_cond = str(self.wm.personalization_brief["visual_conditioning"]).strip()
                if vis_cond and "AUDIENCE & STYLE CONDITIONING:" not in prompt:
                    prompt = f"AUDIENCE & STYLE CONDITIONING: {vis_cond}\n{prompt}"
            duration_sec = int(params.get("duration_sec") or 5)
            size = str(params.get("size") or "720p")
            silent = bool(params.get("silent", True))
            route = self.model_router.select_video_model(
                tool_hint=str(params.get("tool_hint") or ""),
                quality_tier=self.quality_tier,
                explicit_model=params.get("model"),
            )
            gen_res = await self._request_video(
                task_id,
                prompt=prompt,
                start_frame_path=start_frame,
                output_path=raw_mp4,
                primary_model=route.selected_model,
                start_frame_url=params.get("start_frame_url"),
                duration_sec=duration_sec,
                size=size,
            )
            # Older clients return only the model. Charge them before postprocessing.
            cost = gen_res.get("recorded_video_cost")
            if cost is None:
                cost = self.costs.record_video(task_id, gen_res["model"], self.model_router)
            actual_path = Path(gen_res.get("output_path") or raw_mp4)
            if silent and actual_path.exists():
                strip_audio_track(actual_path, final_mp4)
                delivered_path = final_mp4
            else:
                delivered_path = actual_path

            parent_id = str(params.get("_parent_one_id") or self.source_one_id)
            node = LineageNode(
                sku_key=self.wm.fact_sheet.product_key,
                kind="video",
                operation_type="generate_video",
                tool_id="generate_video",
                model_id=gen_res["model"],
                parent_one_ids=[parent_id],
                ancestor_one_ids=[self.source_one_id] if parent_id == self.source_one_id else [self.source_one_id, parent_id],
                step=self._next_step(),
                artifact_path=str(delivered_path),
                prompt_hash=_hash_str(prompt),
                input_args={
                    "task_id": task_id,
                    "start_frame_path": str(start_frame),
                    "duration_sec": duration_sec,
                    "silent": silent,
                    "route_reason": route.route_reason,
                    "cost_usd": round(cost, 6),
                },
            )
            self.lineage.append(node)
            self.wm.artifacts[task_id] = {"one_id": node.one_id, "path": str(delivered_path), "model": gen_res["model"]}
            if "recorded_video_cost" in gen_res and gen_res.get("task_id"):
                VideoJob(raw_mp4).clear(gen_res["task_id"])
            self.wm.add_message("tool", f"generate_video({task_id}) -> {delivered_path.name} via {gen_res['model']}")
            return {
                "one_id": node.one_id,
                "path": str(delivered_path),
                "raw_path": str(actual_path),
                "start_frame_path": str(start_frame),
                "model": gen_res["model"],
                "duration_sec": duration_sec,
                "silent": silent,
                "route_reason": route.route_reason,
                "cost_usd": round(cost, 6),
                "prompt": prompt,
            }

    async def _tool_understand_item(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run ItemUnderstandingAgent to extract verified selling angles, visual DNA, and candidate target audiences."""
        use_ref = bool(params.get("use_reference_image", True))
        ref_path = self.source_image_path if (use_ref and self.source_image_path and self.source_image_path.exists()) else None
        prep = self.wm.artifacts.get("preprocessed_reviews") or {}
        res = await self.item_agent.analyze(
            fact_sheet=self.wm.fact_sheet,
            reference_image_path=ref_path,
            review_digest=str(prep.get("review_digest") or ""),
            raw_reviews=list(prep.get("representative_reviews") or self.wm.fact_sheet.raw_reviews or []),
            max_audiences=int(params.get("max_audiences") or 4),
            cost_accumulator=self.costs,
        )
        out_path = self.output_dir / "item_understanding.json"
        out_path.write_text(res.model_dump_json(indent=2), encoding="utf-8")
        node = LineageNode(
            sku_key=self.wm.fact_sheet.product_key,
            kind="text_json",
            operation_type="understand_item",
            tool_id="understand_item",
            model_id=res.model_id,
            parent_one_ids=[self.source_one_id],
            ancestor_one_ids=[self.source_one_id],
            step=self._next_step(),
            artifact_path=str(out_path),
        )
        self.lineage.append(node)
        data = res.model_dump()
        data["one_id"] = node.one_id
        data["artifact_path"] = str(out_path)
        self.wm.item_understanding = data
        self.wm.artifacts["item_understanding"] = data
        self.wm.add_message(
            "tool",
            f"understand_item -> {len(res.candidate_audiences)} candidate audience(s): "
            f"{[s.segment_id for s in res.candidate_audiences]}",
        )
        return data

    async def _tool_build_user_profile(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run UserProfileAgent to synthesize structured user persona, interests, and style preferences."""
        ctx_raw = params.get("user_context") or self.user_context or {}
        res = await self.profile_agent.build_profile(ctx_raw, cost_accumulator=self.costs)
        out_path = self.output_dir / "user_profile.json"
        out_path.write_text(res.model_dump_json(indent=2), encoding="utf-8")
        node = LineageNode(
            sku_key=self.wm.fact_sheet.product_key,
            kind="text_json",
            operation_type="build_user_profile",
            tool_id="build_user_profile",
            model_id=res.model_id,
            parent_one_ids=[self.source_one_id],
            ancestor_one_ids=[self.source_one_id],
            step=self._next_step(),
            artifact_path=str(out_path),
        )
        self.lineage.append(node)
        data = res.model_dump()
        data["one_id"] = node.one_id
        data["artifact_path"] = str(out_path)
        self.wm.user_profile = data
        self.wm.artifacts["user_profile"] = data
        self.wm.add_message(
            "tool",
            f"build_user_profile({res.user_id}) -> interests={res.interest_tags[:5]}, conf={res.confidence}",
        )
        return data

    async def _tool_align_personalization_brief(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Align UserProfileResult x ItemUnderstandingResult (or target_segment_id) into a PersonalizationBrief."""
        item_obj = (
            ItemUnderstandingResult.model_validate(self.wm.item_understanding)
            if self.wm.item_understanding
            else None
        )
        profile_obj = (
            UserProfileResult.model_validate(self.wm.user_profile)
            if self.wm.user_profile
            else None
        )
        brief = await self.profile_agent.align_profile_with_item(
            item_understanding=item_obj,
            user_profile=profile_obj,
            target_segment_id=params.get("target_segment_id"),
            cost_accumulator=self.costs,
        )
        out_path = self.output_dir / "personalization_brief.json"
        out_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        data = brief.model_dump()
        data["artifact_path"] = str(out_path)
        self.wm.personalization_brief = data
        self.wm.artifacts["personalization_brief"] = data
        self.wm.add_message(
            "tool",
            f"align_personalization_brief -> mode={brief.mode}, segment={brief.matched_segment_id} ({brief.matched_segment_label})",
        )
        return data

    async def _tool_kb_search(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """On-demand $0 Enterprise Knowledge Base search across Data Catalog tables and domain guides."""
        query = str(params.get("query") or "")
        namespace = params.get("namespace")
        top_k = max(1, min(8, int(params.get("top_k") or 3)))
        if self.kb is None:
            return {"query": query, "hits": [], "note": "KnowledgeBaseRegistry not configured.", "cost_usd": 0.0}
        hits = self.kb.search(query=query, namespace=namespace, top_k=top_k)
        out_hits: List[Dict[str, Any]] = []
        for h in hits:
            hd = h.model_dump()
            out_hits.append(hd)
            self.wm.kb_citations.append(
                {
                    "doc_id": h.doc_id,
                    "title": h.title,
                    "namespace": h.namespace,
                    "table_name": h.table_name,
                    "score": h.score,
                    "via": "tool:kb_search",
                }
            )
            self.wm.kb_notes.append(f"[{h.doc_id}] {h.summary}: {h.snippet[:260]}")
        self.wm.add_message("tool", f"kb_search('{query[:50]}') -> {len(out_hits)} hit(s)")
        return {"query": query, "hits": out_hits, "cost_usd": 0.0}

    async def _tool_kb_describe_table(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """On-demand $0 column-level Data Dictionary lookup (columns, trust levels, join keys, pitfalls)."""
        table_name = str(params.get("table_name") or "").strip()
        if self.kb is None:
            return {
                "table_name": table_name,
                "found": False,
                "available_tables": [],
                "note": "KnowledgeBaseRegistry not configured.",
                "cost_usd": 0.0,
            }
        spec = self.kb.get_table_schema(table_name)
        if spec is None:
            return {
                "table_name": table_name,
                "found": False,
                "available_tables": self.kb.list_tables(),
                "cost_usd": 0.0,
            }
        md = render_table_markdown(spec, compact=False)
        risky = [f"{c.name}({c.trust_level})" for c in spec.risky_columns()]
        self.wm.kb_citations.append(
            {
                "doc_id": f"table:{spec.table_name}",
                "title": f"Data Table `{spec.table_name}` ({spec.domain})",
                "namespace": "data_catalog",
                "table_name": spec.table_name,
                "via": "tool:kb_describe_table",
            }
        )
        pitfall_hint = "; ".join(spec.common_pitfalls[:2])
        self.wm.kb_notes.append(
            f"[table:{spec.table_name}] pk={spec.primary_key}; risky_cols={risky}; pitfalls={pitfall_hint}"
        )
        self.wm.add_message("tool", f"kb_describe_table({spec.table_name}) -> {len(spec.columns)} columns")
        return {
            "table_name": spec.table_name,
            "found": True,
            "schema": spec.model_dump(),
            "markdown": md,
            "risky_columns": risky,
            "cost_usd": 0.0,
        }

    async def _tool_project_memory_read(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """On-demand $0 multi-project memory retrieval with precedence-based conflict resolution."""
        if self.project_memory is None:
            return {
                "project_ids": [],
                "hits": [],
                "context_block": "",
                "note": "ProjectMemoryStore not configured.",
                "cost_usd": 0.0,
            }
        raw_pids = params.get("project_ids")
        if isinstance(raw_pids, str):
            requested = [raw_pids]
        elif isinstance(raw_pids, list):
            requested = [str(p) for p in raw_pids if str(p).strip()]
        else:
            requested = list(self.read_project_ids)

        allowed_read = set(self.read_project_ids)
        unauthorized = [p for p in requested if p not in allowed_read]
        if unauthorized:
            raise PermissionError(
                f"Read denied for project(s) {unauthorized}; authorized readable projects: {self.read_project_ids}"
            )

        if not requested:
            return {
                "project_ids": [],
                "hits": [],
                "context_block": "",
                "note": "No project_ids specified or bound.",
                "cost_usd": 0.0,
            }

        query = str(params.get("query") or "")
        categories = params.get("categories")
        top_k = max(1, min(20, int(params.get("top_k") or 8)))
        res = await self.project_memory.recall_multi_project(
            project_ids=requested,
            query=query,
            categories=categories,
            top_k=top_k,
        )
        if res.context_block:
            if self.wm.project_memory_context:
                self.wm.project_memory_context = f"{self.wm.project_memory_context}\n\n{res.context_block}"
            else:
                self.wm.project_memory_context = res.context_block
        for cit in res.citations:
            self.wm.project_memory_citations.append({**cit, "via": "tool:project_memory_read"})
        self.wm.add_message(
            "tool",
            f"project_memory_read({res.project_ids}, q='{query[:40]}') -> {len(res.hits)} hit(s)",
        )
        return {
            **res.model_dump(),
            "cost_usd": 0.0,
        }

    async def _tool_project_memory_write(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """On-demand $0 atomic write/upsert to 1..N authorized target projects."""
        if self.project_memory is None:
            return {
                "written_projects": [],
                "entries": [],
                "note": "ProjectMemoryStore not configured.",
                "cost_usd": 0.0,
            }
        raw_pids = params.get("project_ids")
        if isinstance(raw_pids, str):
            target_pids = [raw_pids]
        elif isinstance(raw_pids, list):
            target_pids = [str(p) for p in raw_pids if str(p).strip()]
        else:
            target_pids = list(self.write_project_ids or [])

        if not target_pids:
            raise PermissionError("No writable target project_ids specified or authorized.")

        valid_cats = ("brand_guideline", "decision", "preference", "fact", "lesson", "asset_ref")
        cat_raw = str(params.get("category") or "fact").strip().lower()
        cat = cat_raw if cat_raw in valid_cats else "fact"
        res = await self.project_memory.upsert_memory(
            project_ids=target_pids,
            content=str(params.get("content") or ""),
            category=cat,  # type: ignore[arg-type]
            title=str(params.get("title") or ""),
            memory_key=params.get("memory_key"),
            tags=list(params.get("tags") or []),
            importance=float(params.get("importance") if params.get("importance") is not None else 0.7),
            source="agent",
            author=str(params.get("author") or "agent_tool"),
            metadata={"sku_key": self.wm.fact_sheet.product_key},
            allowed_write_project_ids=self.write_project_ids,
        )
        for e in res.entries:
            self.wm.project_memory_writes.append(
                {
                    "memory_id": e.memory_id,
                    "project_id": e.project_id,
                    "memory_key": e.memory_key,
                    "category": e.category,
                    "version": e.version,
                }
            )
        self.wm.add_message(
            "tool",
            f"project_memory_write({res.written_projects}) -> {len(res.entries)} entry(ies)",
        )
        return {
            **res.model_dump(),
            "cost_usd": 0.0,
        }
