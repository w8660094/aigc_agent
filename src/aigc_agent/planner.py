from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import Any, Dict, Iterator, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .tools.media_gateway import OpenLuxClient
from .tools.model_router import CostAccumulator, ModelCatalogRouter
from .tools.registry import REF_TOKEN_RE, inline_openai_json_schema
from .memory.store import EpisodicCase, WorkingMemory
from .schemas import CriticVerdict, EvidenceFactSheet
from .sop.skill_engine import PrereadPaths, preread_paths


class PlanTask(BaseModel):
    task_id: str = Field(description="Unique snake_case task identifier, e.g. 'copy_fields', 'hero_native', 'scene_base'")
    title: str = Field(description="Short human-readable task title")
    tool_name: str = Field(description="Name of a registered tool from AVAILABLE_TOOLS")
    depends_on: List[str] = Field(
        default_factory=list,
        description="List of upstream task_ids that must finish before this task starts",
    )
    goal: str = Field(description="What this step accomplishes")
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Tool parameters; may reference upstream outputs via '{{task_id.key}}'",
    )
    acceptance_criteria: List[str] = Field(
        default_factory=list,
        description="Explicit verifiable acceptance criteria checked by Critic after execution",
    )
    typography_mode: Optional[Literal["track_a_vector", "track_b_native", "none"]] = None
    is_anchor: bool = False


def _template_sources(value: Any) -> Iterator[str]:
    """Follow the same values and token syntax as resolve_template_refs."""
    if isinstance(value, str):
        for match in REF_TOKEN_RE.finditer(value):
            yield match.group(1)
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _template_sources(item)


class ExecutionPlan(BaseModel):
    plan_summary: str
    uses_shared_anchor: bool = False
    reasoning: str = ""
    tasks: List[PlanTask] = Field(min_length=1)

    @field_validator("tasks")
    @classmethod
    def _include_template_dependencies(cls, tasks: List[PlanTask]) -> List[PlanTask]:
        normalized = []
        for task in tasks:
            sources = dict.fromkeys(_template_sources(task.params))
            missing = [tid for tid in sources if tid not in task.depends_on]
            if missing:
                # The orchestrator uses the last explicit dependency as lineage parent.
                task = task.model_copy(update={"depends_on": missing + task.depends_on})
            normalized.append(task)
        return normalized


class ReActRepairDecision(BaseModel):
    thought: str
    action: Literal[
        "refine_prompt",
        "surgical_edit",
        "switch_strategy_to_vector",
        "switch_model",
        "abort_to_dlq",
    ]
    refined_params: Dict[str, Any] = Field(default_factory=dict)
    target_model: Optional[str] = None
    reason: str = ""


def topological_layers(tasks: List[PlanTask]) -> List[List[PlanTask]]:
    """Group DAG tasks into parallel execution stages via Kahn's algorithm.

    Raises ValueError if any dependency is missing or cyclic.
    """
    by_id = {t.task_id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("Duplicate task_id detected in ExecutionPlan.")

    in_deg: Dict[str, int] = {t.task_id: 0 for t in tasks}
    children: Dict[str, List[str]] = defaultdict(list)

    for t in tasks:
        for dep in t.depends_on:
            if dep not in by_id:
                raise ValueError(f"Task '{t.task_id}' depends on unknown task '{dep}'.")
            in_deg[t.task_id] += 1
            children[dep].append(t.task_id)

    queue = deque([tid for tid, deg in in_deg.items() if deg == 0])
    layers: List[List[PlanTask]] = []
    visited = 0

    while queue:
        layer_ids = list(queue)
        queue.clear()
        layers.append([by_id[tid] for tid in layer_ids])
        visited += len(layer_ids)
        for tid in layer_ids:
            for ch in children[tid]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    queue.append(ch)

    if visited != len(tasks):
        raise ValueError("Cyclic dependency detected in ExecutionPlan DAG.")
    return layers


def ensure_mandatory_prereads_in_plan(
    plan: ExecutionPlan, mandatory_prereads: Dict[str, PrereadPaths]
) -> ExecutionPlan:
    """Harness guarantee (Lovart GEN-MEDIA-ROUTING rule):

    Automatically injects read_skill_file tasks BEFORE any image/edit tool if the LLM planner
    forgot them, ensuring read_skill_file never runs in the same parallel batch as media generation.
    """
    existing_ids = {t.task_id for t in plan.tasks}
    existing_preread_id_by_path: Dict[str, str] = {}
    for t in plan.tasks:
        if t.tool_name == "read_skill_file" and t.params.get("relative_path"):
            existing_preread_id_by_path[str(t.params["relative_path"])] = t.task_id

    injected: List[PlanTask] = []
    updated_tasks: List[PlanTask] = []

    for t in plan.tasks:
        for req_path in preread_paths(mandatory_prereads.get(t.tool_name)):
            preread_tid = existing_preread_id_by_path.get(req_path)
            if not preread_tid:
                idx = len(existing_preread_id_by_path) + 1
                while f"preread_{idx}" in existing_ids:
                    idx += 1
                preread_tid = f"preread_{idx}"
                existing_ids.add(preread_tid)
                existing_preread_id_by_path[req_path] = preread_tid
                injected.append(
                    PlanTask(
                        task_id=preread_tid,
                        title=f"Read mandatory guide {req_path}",
                        tool_name="read_skill_file",
                        depends_on=[],
                        goal=f"Load mandatory prompt guidance '{req_path}' before media generation.",
                        params={"relative_path": req_path},
                        acceptance_criteria=["Guide content loaded into WorkingMemory"],
                    )
                )
            if preread_tid not in t.depends_on:
                t = t.model_copy(update={"depends_on": [preread_tid] + list(t.depends_on)})
        updated_tasks.append(t)

    return plan.model_copy(update={"tasks": injected + updated_tasks})


class DynamicTaskPlanner:
    """Decomposes ANY complex natural-language user prompt into a verified multi-step DAG ExecutionPlan."""

    def __init__(
        self,
        client: OpenLuxClient,
        llm_model: Optional[str] = None,
        use_openai_tool_calling: bool = False,
    ) -> None:
        self.client = client
        self.llm_model = llm_model
        self.use_openai_tool_calling = use_openai_tool_calling

    async def plan(
        self,
        user_prompt: str,
        fact_sheet: Optional[EvidenceFactSheet],
        skill_body: str,
        allowed_tools: List[str],
        semantic_memories: List[str],
        episodic_cases: Dict[str, List[EpisodicCase]],
        has_reference_image: bool = True,
        tool_definitions: Optional[List[Dict[str, Any]]] = None,
        openai_tools: Optional[List[Dict[str, Any]]] = None,
        model_catalog_summary: Optional[List[Dict[str, Any]]] = None,
        multi_turn_context: str = "",
        allow_ask_human: bool = False,
        visual_director_guide: str = "",
        personalization_context: str = "",
        kb_context: str = "",
        project_memory_context: str = "",
        cost_accumulator: Optional[CostAccumulator] = None,
        model_router: Optional[ModelCatalogRouter] = None,
    ) -> ExecutionPlan:
        plan_schema = ExecutionPlan.model_json_schema()
        schema_json = json.dumps(plan_schema, ensure_ascii=False)
        usable_tools = list(allowed_tools)
        if allow_ask_human and "ask_human" not in usable_tools:
            usable_tools.append("ask_human")
        if openai_tools:
            tools_block = json.dumps(openai_tools, ensure_ascii=False, indent=2)
        elif tool_definitions:
            # Prefer compact OpenAI function specs when present on tool definitions
            compact = [
                td["openai_tool"] if isinstance(td, dict) and isinstance(td.get("openai_tool"), dict) else td
                for td in tool_definitions
            ]
            tools_block = json.dumps(compact, ensure_ascii=False, indent=2)
        else:
            tools_block = json.dumps(usable_tools, ensure_ascii=False)
        models_block = (
            json.dumps(model_catalog_summary, ensure_ascii=False)
            if model_catalog_summary
            else "default"
        )
        ask_rule = (
            "10. `allow_ask_human=true`: ONLY if the user's request is critically ambiguous (e.g. missing product identity AND style/format) "
            "AND the user did NOT say '直接生成/无需提问', emit a SINGLE `ask_human` task with 1..3 concise options questions. "
            "If the prompt already contains enough direction, execute directly without asking.\n"
            if allow_ask_human
            else "10. `allow_ask_human=false`: Do NOT emit `ask_human`; plan executable tasks directly.\n"
        )
        sys_prompt = (
            "You are a Lovart 2.0-grade Multimodal Design Agent Task Planner.\n"
            "Decompose the user's complex request into a clean, parallelizable multi-step DAG ExecutionPlan.\n"
            "PLANNING RULES:\n"
            "1. Only use tools from AVAILABLE_TOOLS.\n"
            "2. If `has_reference_image=true` AND this is Turn 1 (no prior turn assets), start with `curate_references` (task_id='curate_ref') and make copy/image tasks depend on it.\n"
            "3. If `has_reference_image=false` and multiple images share the same product, create a Stage-1 pure T2I anchor `generate_image` "
            "(task_id='anchor_t2i', is_anchor=true, params={'prompt': '...', 'force_t2i': true, 'tool_hint': 'anchor_t2i'}) FIRST, "
            "then Stage-2 parallel `generate_image` tasks depending on 'anchor_t2i' with params={'reference_image_path': '{{anchor_t2i.path}}', ...}!\n"
            "   Similarly, if multiple storyline scenes share a newly generated person/model (with no uploaded model photo), "
            "generate Scene 1 FIRST, then make Scene 2+ depend on Scene 1 and pass `extra_reference_image_paths: ['{{scene_1_id.path}}']` to lock the exact same person across scenes!\n"
            "4. Before ANY `generate_image`, `edit_image`, or `touch_edit`, include `read_skill_file` with params={'relative_path': 'references/image/prompt-rewrite.md'} as a Stage-0 task (depends_on=[]) and make media tasks depend on it.\n"
            "5. If the user asks for Korean text fields/copy, create `generate_korean_copy` (task_id='copy_fields') so downstream image/vector tasks can reference `{{copy_fields.ai_hero_headline_ko}}` and `{{copy_fields.ai_hero_subheadline_ko}}`.\n"
            "6. Support Dual-Track Typography cleanly:\n"
            "   - Track A (vector overlay): create a clean no-text `generate_image` (typography_mode='track_a_vector') followed by a dependent `render_vector_overlay` task with params={'base_image_path': '{{<img_task>.path}}', 'headline_ko': '{{copy_fields.ai_hero_headline_ko}}', 'subheadline_ko': '{{copy_fields.ai_hero_subheadline_ko}}'}.\n"
            "   - Track B (native text): create `generate_image` (typography_mode='track_b_native', params={'tool_hint': 'native_text', 'expected_lines': [...]}) with explicit expected_lines.\n"
            "7. Independent images MUST share the same depends_on so the orchestrator executes them in parallel!\n"
            "8. Never plan video generation unless explicitly requested.\n"
            "9. If the user prompt quotes exact literal Korean headline/subheadline text, preserve it verbatim in `generate_korean_copy` extra_requirements and in downstream overlay/expected_lines.\n"
            f"{ask_rule}"
            "11. You may pass optional `tool_hint` in `generate_image` params ('studio_hero', 'anchor_t2i', 'native_text', 'infographic', 'callout_tag', 'tryon', 'editorial_fast', 'tier_c_fast') so ModelCatalogRouter picks the optimal model.\n"
            "12. VISUAL DIRECTOR PROMPT COMPILATION: For EVERY `generate_image` task, write a rich 180-350 word director-grade blueprint in `params.prompt` covering: "
            "(a) exact visual archetype & spatial grid (Try-On framing & physical scale; Callout Tag centered hero + 3-4 non-crossing thin leader lines with anchor dots pointing to exact visible parts; Infographic 2x2 or split grid with clean hairline dividers & icons), "
            "(b) strict product fidelity & multi-ref role lock, (c) exact quoted text & typography hierarchy, (d) cohesive lighting/palette, and (e) zero fabricated specs. "
            "Also populate `acceptance_criteria` with 3-4 concrete, archetype-specific visual QA checks for the dynamic VLM Critic!\n\n"
            f"AVAILABLE_TOOLS:\n{tools_block}\n\n"
            f"IMAGE MODEL CATALOG:\n{models_block}\n\n"
            f"VISUAL DIRECTOR BLUEPRINT GUIDE:\n{visual_director_guide[:8000]}\n\n"
            f"ACTIVE SKILL (COMPOSED):\n{skill_body[:4500]}\n"
            f"LONG-TERM SEMANTIC MEMORY:\n{chr(10).join('- ' + m for m in semantic_memories) or '- none'}\n"
            f"PAST EPISODIC LESSONS:\n{chr(10).join('- ' + c.lesson_summary for c in episodic_cases.get('negative', [])) or '- none'}\n"
        )
        user_msg = (
            f"USER COMPLEX PROMPT:\n{user_prompt}\n\n"
            f"HAS_REFERENCE_IMAGE: {has_reference_image}\n"
            f"{multi_turn_context}\n"
            f"{personalization_context}\n"
            f"{kb_context}\n"
            f"{project_memory_context}\n\n"
            f"PRODUCT EVIDENCE:\n{fact_sheet.model_dump_json(indent=2) if fact_sheet else '{}'}\n\n"
            f"Return STRICT JSON matching ExecutionPlan schema:\n{schema_json}"
        )
        if self.use_openai_tool_calling:
            submit_plan_tool = {
                "type": "function",
                "function": {
                    "name": "submit_execution_plan",
                    "description": "Submit the verified multi-step DAG ExecutionPlan.",
                    "parameters": inline_openai_json_schema(plan_schema),
                },
            }
            res = await self.client.chat_json(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.1,
                tools=[submit_plan_tool],
                tool_choice={"type": "function", "function": {"name": "submit_execution_plan"}},
            )
        else:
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
                "dynamic_planner", res.get("model") or self.llm_model or "", res.get("usage") or {}, model_router or ModelCatalogRouter()
            )
        plan = ExecutionPlan.model_validate(res["data"])
        topological_layers(plan.tasks)
        return plan


class ReActDecisionAgent:
    """Autonomous Micro-ReAct Controller invoked when any DAG task fails Critic verification.

    Given the exact Observation (critic issues, score, current strategy, remaining budget),
    autonomously decides whether to refine_prompt, surgical_edit, switch_strategy_to_vector,
    switch_model, or abort_to_dlq.
    """

    def __init__(
        self,
        client: OpenLuxClient,
        llm_model: Optional[str] = None,
        use_openai_tool_calling: bool = False,
    ) -> None:
        self.client = client
        self.llm_model = llm_model
        self.use_openai_tool_calling = use_openai_tool_calling

    async def decide_repair(
        self,
        task: PlanTask,
        verdict: CriticVerdict,
        working_memory: WorkingMemory,
        remaining_retries: int,
        available_fallback_models: List[str],
        cost_accumulator: Optional[CostAccumulator] = None,
        model_router: Optional[ModelCatalogRouter] = None,
    ) -> ReActRepairDecision:
        if remaining_retries <= 0:
            return ReActRepairDecision(
                thought="Auto-correction budget exhausted for this task.",
                action="abort_to_dlq",
                reason="Exhausted max_auto_corrections; routing to human review DLQ.",
            )

        decision_schema = ReActRepairDecision.model_json_schema()
        schema_json = json.dumps(decision_schema, ensure_ascii=False)
        sys_prompt = (
            "You are a Micro-ReAct Repair Controller inside a Multimodal Design Agent.\n"
            "A task just failed automated Critic verification. Inspect the Observation and choose the best repair action:\n"
            "- 'refine_prompt': best for text compliance failures or composition/lighting/product-shape drift on image gen.\n"
            "- 'surgical_edit': best when Track B image product is great but ONLY Korean text spelling/position has a minor typo (triggers VLM OCR diff edit).\n"
            "- 'switch_strategy_to_vector': best when Track B native Korean text keeps failing spelling/overlap — switch to Track A clean base + deterministic vector Korean overlay!\n"
            "- 'switch_model': best when current image model repeatedly distorts product geometry/count; pick from available_fallback_models.\n"
            "- 'abort_to_dlq': only if unrecoverable.\n"
            f"Return STRICT JSON matching schema:\n{schema_json}"
        )
        obs = (
            f"FAILED TASK: {task.model_dump_json(indent=2)}\n\n"
            f"CRITIC VERDICT: {verdict.model_dump_json(indent=2)}\n\n"
            f"REMAINING_RETRIES: {remaining_retries}\n"
            f"AVAILABLE_FALLBACK_MODELS: {available_fallback_models}\n"
            f"{working_memory.build_pinned_guard_context()}"
        )
        if self.use_openai_tool_calling:
            repair_tool = {
                "type": "function",
                "function": {
                    "name": "submit_repair_decision",
                    "description": "Submit the structured Micro-ReAct repair decision.",
                    "parameters": inline_openai_json_schema(decision_schema),
                },
            }
            res = await self.client.chat_json(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": obs},
                ],
                temperature=0.1,
                tools=[repair_tool],
                tool_choice={"type": "function", "function": {"name": "submit_repair_decision"}},
            )
        else:
            res = await self.client.chat_json(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": obs},
                ],
                temperature=0.1,
            )
        if cost_accumulator is not None:
            cost_accumulator.record_llm(
                f"react_repair_{task.task_id}",
                res.get("model") or self.llm_model or "",
                res.get("usage") or {},
                model_router or ModelCatalogRouter(),
            )
        return ReActRepairDecision.model_validate(res["data"])
