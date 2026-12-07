from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from .media_gateway import OpenLuxClient
from .memory import EpisodicCase, WorkingMemory
from .schemas import CriticVerdict, EvidenceFactSheet


SupportedToolName = Literal[
    "read_skill_file",
    "curate_references",
    "generate_korean_copy",
    "generate_image",
    "edit_image",
    "render_vector_overlay",
    "semantic_ocr_text_edit",
    "comfy_layer_separation",
]


class PlanTask(BaseModel):
    task_id: str = Field(description="Unique snake_case task identifier, e.g. 'copy_fields', 'hero_native', 'scene_base'")
    title: str = Field(description="Short human-readable task title")
    tool_name: SupportedToolName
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


class ExecutionPlan(BaseModel):
    plan_summary: str
    uses_shared_anchor: bool = False
    reasoning: str = ""
    tasks: List[PlanTask] = Field(min_length=1)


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
    plan: ExecutionPlan, mandatory_prereads: Dict[str, str]
) -> ExecutionPlan:
    """Harness guarantee (Lovart GEN-MEDIA-ROUTING rule):

    Automatically injects read_skill_file tasks BEFORE any image/edit tool if the LLM planner
    forgot them, ensuring read_skill_file never runs in the same parallel batch as media generation.
    """
    existing_preread_id_by_path: Dict[str, str] = {}
    for t in plan.tasks:
        if t.tool_name == "read_skill_file" and t.params.get("relative_path"):
            existing_preread_id_by_path[str(t.params["relative_path"])] = t.task_id

    injected: List[PlanTask] = []
    updated_tasks: List[PlanTask] = []

    for t in plan.tasks:
        req_path = mandatory_prereads.get(t.tool_name)
        if req_path:
            preread_tid = existing_preread_id_by_path.get(req_path)
            if not preread_tid:
                preread_tid = f"preread_{len(existing_preread_id_by_path) + 1}"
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

    def __init__(self, client: OpenLuxClient, llm_model: Optional[str] = None) -> None:
        self.client = client
        self.llm_model = llm_model

    async def plan(
        self,
        user_prompt: str,
        fact_sheet: Optional[EvidenceFactSheet],
        skill_body: str,
        allowed_tools: List[str],
        semantic_memories: List[str],
        episodic_cases: Dict[str, List[EpisodicCase]],
        has_reference_image: bool = True,
    ) -> ExecutionPlan:
        schema_json = json.dumps(ExecutionPlan.model_json_schema(), ensure_ascii=False)
        usable_tools = [t for t in allowed_tools if t != "generate_video"]
        sys_prompt = (
            "You are a Lovart 2.0-grade Multimodal Design Agent Task Planner.\n"
            "Decompose the user's complex request into a clean, parallelizable multi-step DAG ExecutionPlan.\n"
            "PLANNING RULES:\n"
            "1. Only use tools from ALLOWED_TOOLS.\n"
            "2. If `has_reference_image=true`, start with `curate_references` (task_id='curate_ref') and make all copy/image tasks depend on it.\n"
            "3. If `has_reference_image=false` and multiple images share the same product, create a Stage-1 anchor `generate_image` (is_anchor=true) first, then Stage-2 parallel `generate_image` tasks depending on it.\n"
            "4. Before ANY `generate_image` or `edit_image`, include `read_skill_file` with params={'relative_path': 'references/image/prompt-rewrite.md'} as a Stage-0 task (depends_on=[], parallel with curate_ref) and make image tasks depend on it (never in the same parallel batch as image generation).\n"
            "5. If the user asks for Korean text fields/copy, create `generate_korean_copy` (task_id='copy_fields') so downstream image/vector tasks can reference `{{copy_fields.ai_hero_headline_ko}}` and `{{copy_fields.ai_hero_subheadline_ko}}`.\n"
            "6. Support Dual-Track Typography cleanly:\n"
            "   - Track A (vector overlay): create a clean no-text `generate_image` (typography_mode='track_a_vector') followed by a dependent `render_vector_overlay` task with params={'base_image_path': '{{<img_task>.path}}', 'headline_ko': '{{copy_fields.ai_hero_headline_ko}}', 'subheadline_ko': '{{copy_fields.ai_hero_subheadline_ko}}'}.\n"
            "   - Track B (native text): create `generate_image` (typography_mode='track_b_native') with explicit expected_lines.\n"
            "7. Independent images MUST share the same depends_on so the orchestrator executes them in parallel!\n"
            "8. Never plan video generation unless explicitly requested.\n"
            "9. If the user prompt quotes exact literal Korean headline/subheadline text, preserve it verbatim in `generate_korean_copy` extra_requirements and in downstream overlay/expected_lines.\n\n"
            f"ALLOWED_TOOLS: {usable_tools}\n"
            f"ACTIVE SKILL (COMPOSED):\n{skill_body[:5500]}\n"
            f"LONG-TERM SEMANTIC MEMORY:\n{chr(10).join('- ' + m for m in semantic_memories) or '- none'}\n"
            f"PAST EPISODIC LESSONS:\n{chr(10).join('- ' + c.lesson_summary for c in episodic_cases.get('negative', [])) or '- none'}\n"
        )
        user_msg = (
            f"USER COMPLEX PROMPT:\n{user_prompt}\n\n"
            f"HAS_REFERENCE_IMAGE: {has_reference_image}\n"
            f"PRODUCT EVIDENCE:\n{fact_sheet.model_dump_json(indent=2) if fact_sheet else '{}'}\n\n"
            f"Return STRICT JSON matching ExecutionPlan schema:\n{schema_json}"
        )
        res = await self.client.chat_json(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
        )
        plan = ExecutionPlan.model_validate(res["data"])
        # Validate DAG acyclicity immediately
        topological_layers(plan.tasks)
        return plan


class ReActDecisionAgent:
    """Autonomous Micro-ReAct Controller invoked when any DAG task fails Critic verification.

    Given the exact Observation (critic issues, score, current strategy, remaining budget),
    autonomously decides whether to refine_prompt, surgical_edit, switch_strategy_to_vector,
    switch_model, or abort_to_dlq.
    """

    def __init__(self, client: OpenLuxClient, llm_model: Optional[str] = None) -> None:
        self.client = client
        self.llm_model = llm_model

    async def decide_repair(
        self,
        task: PlanTask,
        verdict: CriticVerdict,
        working_memory: WorkingMemory,
        remaining_retries: int,
        available_fallback_models: List[str],
    ) -> ReActRepairDecision:
        if remaining_retries <= 0:
            return ReActRepairDecision(
                thought="Auto-correction budget exhausted for this task.",
                action="abort_to_dlq",
                reason="Exhausted max_auto_corrections; routing to human review DLQ.",
            )

        schema_json = json.dumps(ReActRepairDecision.model_json_schema(), ensure_ascii=False)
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
        res = await self.client.chat_json(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": obs},
            ],
            temperature=0.1,
        )
        return ReActRepairDecision.model_validate(res["data"])
