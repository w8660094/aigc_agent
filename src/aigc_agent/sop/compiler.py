from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field

from ..tools.media_gateway import OpenLuxClient
from .skill_engine import CompiledSkill, SkillKind, SkillRegistry
from .spec import SOPEvaluationPolicy, TextTaskEvalSpec, VisualEvalSpec


DEFAULT_SOP_TOOLS: List[str] = [
    "read_skill_file",
    "load_skill",
    "kb_search",
    "kb_describe_table",
    "project_memory_read",
    "project_memory_write",
    "curate_references",
    "preprocess_reviews",
    "understand_item",
    "build_user_profile",
    "align_personalization_brief",
    "generate_korean_copy",
    "generate_text_artifact",
    "generate_image",
    "generate_video",
    "edit_image",
    "touch_edit",
    "render_vector_overlay",
    "semantic_ocr_text_edit",
]


class CompiledSOPDraft(BaseModel):
    """Structured output of compiling a human-authored Business SOP into a Multimodal Skill."""

    name: str = Field(description="URL-safe kebab-case skill identifier, e.g. 'sop-electronics-listing'")
    title: str = Field(description="Human-readable title of this business SOP skill")
    description: str = Field(description="Concise 1-2 sentence summary for Progressive-Disclosure Skill Routing")
    kind: SkillKind = "category"
    category_match: List[str] = Field(default_factory=list)
    triggers: List[str] = Field(default_factory=list)
    category_banned_terms: List[str] = Field(default_factory=list)
    allowed_tools: List[str] = Field(default_factory=lambda: list(DEFAULT_SOP_TOOLS))
    evaluation_policy: SOPEvaluationPolicy = Field(default_factory=SOPEvaluationPolicy)
    generation_markdown_body: str = Field(
        description="Clean Markdown generation instructions covering both text deliverables and visual guidelines."
    )
    unmappable_rules: List[str] = Field(
        default_factory=list,
        description="Complex business rules that cannot be enforced purely declaratively and may need a custom JudgeOperator plugin.",
    )


def _slugify_skill_name(raw: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip().lower()).strip("-")
    return s or "business-sop-skill"


def _prune_empty_eval_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Strip default/empty keys from serialized evaluation_policy so generated SKILL.md YAML stays clean."""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, (list, dict)) and not v:
            continue
        if isinstance(v, dict):
            cleaned = _prune_empty_eval_dict(v)
            if cleaned:
                out[k] = cleaned
        else:
            out[k] = v
    return out


def render_skill_markdown(draft: CompiledSOPDraft, version: str = "1.0.0") -> str:
    """Render a CompiledSOPDraft into a valid, human-auditable SKILL.md file with YAML frontmatter."""
    eval_raw = _prune_empty_eval_dict(draft.evaluation_policy.model_dump())
    meta: Dict[str, Any] = {
        "name": _slugify_skill_name(draft.name),
        "title": draft.title.strip() or draft.name,
        "description": draft.description.strip() or f"Compiled Business SOP Skill: {draft.title}",
        "version": version,
        "namespace": "business_sop",
        "kind": draft.kind,
        "category_match": list(draft.category_match),
        "triggers": list(draft.triggers),
        "extended": {
            "default_typography_mode": "track_a_vector",
            "category_banned_ko_terms": list(draft.category_banned_terms),
            "tool_policy": {
                "allowed_tools": list(draft.allowed_tools or DEFAULT_SOP_TOOLS),
                "mandatory_prereads": {},
                "enforcement": "enforce",
                "mode": "restrict",
                "max_parallel_media": 4,
                "max_auto_corrections": 2,
            },
            "evaluation_policy": eval_raw,
        },
    }
    yaml_str = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=100).strip()
    body = draft.generation_markdown_body.strip()
    if draft.unmappable_rules:
        unmapped_md = "\n".join(f"- {r}" for r in draft.unmappable_rules)
        body += f"\n\n## 需工程侧自定义 Judge 算子的复杂规则（Human Review）\n{unmapped_md}\n"
    return f"---\n{yaml_str}\n---\n\n{body}\n"


class SOPCompiler:
    """Offline compiler converting human-written Business SOP docs into drop-in Multimodal SKILL.md bundles.

    Separates every SOP document cleanly into:
    1. Generation standards -> `SKILL.md` Markdown body (consumed by Planner & Generators)
    2. Evaluation standards -> `extended.evaluation_policy` (consumed by TextAutoJudgeEngine & AutoJudgeEngine)
       covering BOTH text deliverables (`title`, `usp`, `product_summary`, `review_summary`, `*`)
       AND visual archetypes (`hero_multi_item`, `callout_tag`, `infographic`, `tryon`, `*`).
    3. Complex non-declarative rules -> `unmappable_rules` report for optional custom JudgeOperator plugins.
    """

    def __init__(self, client: OpenLuxClient, llm_model: Optional[str] = None) -> None:
        self.client = client
        cfm_default = (os.getenv("CFM_MODEL") or "cfm").strip() if (os.getenv("CFM_BASE_URL") or "").strip() else None
        self.llm_model = (
            llm_model
            or (os.getenv("PLANNER_MODEL") or "").strip()
            or (os.getenv("TEXT_LLM_MODEL") or "").strip()
            or (os.getenv("DEFAULT_LLM_MODEL") or "").strip()
            or cfm_default
        )

    async def compile_sop_document(
        self,
        raw_sop_text: str,
        skill_name: Optional[str] = None,
        kind: SkillKind = "category",
    ) -> CompiledSOPDraft:
        schema_json = json.dumps(CompiledSOPDraft.model_json_schema(), ensure_ascii=False)
        sys_prompt = (
            "You are a Business SOP Compiler for an Enterprise Multimodal AIGC Platform (Text + Image).\n"
            "Your job is to parse a human-written Business SOP (Markdown/plain text) and split it cleanly into:\n"
            "1. `generation_markdown_body`: clear, structured generation guidelines for copywriters & designers.\n"
            "2. `evaluation_policy`: strictly typed, machine-executable evaluation rules:\n"
            "   - `text_tasks`: keyed by task type (`*` for global text rules, `title`, `usp`, `product_summary`, `review_summary`, or custom task names).\n"
            "     * Map hard deterministic bounds into L0 fields: `min_chars`, `max_chars`, `min_items`, `max_items`, `required_language` ('ko'|'zh'|'en'|'ja'|'any'), `banned_terms`, `banned_regex`, `required_keywords`, `forbid_unverified_numbers`, `forbid_pii`, `max_item_overlap_ratio` (e.g. 0.45 for USP dedup).\n"
            "     * Map non-regex semantic redlines (e.g. 'must reflect recurring negative reviews', 'no false efficacy claims') into `semantic_hard_vetoes`.\n"
            "     * Map soft quality guidelines into `rubric_criteria` and optionally `rubric_weights` (summing to 1.0 over keys: fact_grounding, sop_adherence, distinctiveness_and_info_density, tone_and_fluency, conciseness_and_clarity).\n"
            "   - `visual_archetypes`: keyed by visual archetype (`*` for global image rules, `hero_multi_item`, `callout_tag`, `infographic`, `tryon`, `multi_ref_story`).\n"
            "     * Map `required_aspect_ratio`, `visual_hard_vetoes`, `rubric_criteria`, `rubric_weights`, `pass_score_threshold`.\n"
            "   - `video_archetypes`: keyed by video archetype (`*`, `product_loop`, `hero_motion`, `tryon_motion`) if the SOP mentions video standards.\n"
            "     * Map `min_duration_sec`, `max_duration_sec`, `require_silent`, `required_aspect_ratio`, `video_hard_vetoes`, `rubric_criteria`, `pass_score_threshold`.\n"
            "3. `unmappable_rules`: list any rule that requires external APIs / custom CV models / database lookup (e.g. 'check SKU inventory DB', 'verify brand logo Pantone Delta-E < 2.0').\n"
            "4. Preserve exact numbers, banned terms, and language from the SOP without inventing rules not present in the source.\n"
            f"Return STRICT JSON matching schema:\n{schema_json}"
        )
        user_msg = (
            f"SUGGESTED SKILL NAME: {skill_name or '(infer kebab-case name)'}\n"
            f"SKILL KIND: {kind}\n\n"
            f"=== RAW HUMAN BUSINESS SOP ===\n{raw_sop_text}\n"
        )
        res = await self.client.chat_json(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
        )
        draft = CompiledSOPDraft.model_validate(res["data"])
        if skill_name:
            draft.name = _slugify_skill_name(skill_name)
        else:
            draft.name = _slugify_skill_name(draft.name)
        draft.kind = kind
        if not draft.allowed_tools:
            draft.allowed_tools = list(DEFAULT_SOP_TOOLS)
        return draft

    async def compile_and_write_skill(
        self,
        raw_sop_text: str,
        skills_root: str | Path,
        skill_name: Optional[str] = None,
        kind: SkillKind = "category",
        version: str = "1.0.0",
    ) -> Dict[str, Any]:
        """Compile SOP -> write `<skills_root>/<name>/SKILL.md` -> round-trip validate with SkillRegistry."""
        draft = await self.compile_sop_document(raw_sop_text, skill_name=skill_name, kind=kind)
        md = render_skill_markdown(draft, version=version)
        root = Path(skills_root).expanduser().resolve()
        skill_dir = root / draft.name
        skill_dir.mkdir(parents=True, exist_ok=True)
        out_path = skill_dir / "SKILL.md"
        out_path.write_text(md, encoding="utf-8")

        # Round-trip verification via SkillRegistry!
        reg = SkillRegistry(root)
        loaded: CompiledSkill = reg.get(draft.name)
        return {
            "skill_name": loaded.name,
            "skill_path": str(out_path),
            "manifest_hash": loaded.manifest_hash[:12],
            "text_task_keys": sorted(loaded.evaluation_policy.text_tasks.keys()),
            "visual_archetype_keys": sorted(loaded.evaluation_policy.visual_archetypes.keys()),
            "video_archetype_keys": sorted(loaded.evaluation_policy.video_archetypes.keys()),
            "unmappable_rules": draft.unmappable_rules,
            "draft": draft.model_dump(),
        }
