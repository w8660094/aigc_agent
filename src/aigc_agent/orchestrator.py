from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .coupang_pack import load_coupang_product_pack
from .critics import verify_korean_text_fields, verify_track_b_ocr_regions, vlm_critique_image, vlm_semantic_ocr
from .media_gateway import ComfyUIWorkflowExecutor, OpenLuxClient, SmallModelExecutor
from .memory import EpisodicCase, LongTermMemoryStore, WorkingMemory
from .planner import (
    DynamicTaskPlanner,
    ExecutionPlan,
    PlanTask,
    ReActDecisionAgent,
    ensure_mandatory_prereads_in_plan,
    topological_layers,
)
from .schemas import (
    CriticVerdict,
    KoreanAIFieldsOutput,
    LineageNode,
    RunTraceEvent,
    utc_now_iso,
)
from .skill_engine import (
    ComposedSkillBundle,
    ProgressiveSkillRouter,
    SkillPolicyGuard,
    SkillRegistry,
    compose_skills,
)
from .tool_registry import UnifiedToolRegistry, resolve_template_refs


class DAGReActOrchestrator:
    """Lovart 2.0-Grade Dynamic Multi-Step DAG + Autonomous ReAct Verification/Repair Orchestrator.

    Given ANY complex natural-language prompt + Coupang product pack:
    1. Macro Gate 1: Deterministic product pack ingestion -> EvidenceFactSheet
    2. Macro Gate 2: Load matched SKILL.md + ToolPolicyGuard + L2/L3 Long-Term Memory
    3. Dynamic Decomposition: DynamicTaskPlanner turns complex prompt -> Multi-Stage DAG ExecutionPlan
    4. Harness Injection: Guarantees mandatory prompt-rewrite pre-reads before media tools
    5. Topological Stage Execution: Runs independent tasks in parallel, resolving `{{task_id.field}}`
    6. Automatic Verification & Autonomous ReAct Repair Loop per task:
       - Text tasks -> Deterministic Fact-Grounding & Korean Purity Verifier
       - Track B Image tasks -> VLM Semantic OCR + Multimodal VLM Critic
       - Track A / Scene Image tasks -> Multimodal VLM Critic
       - On ANY Critic failure -> ReActDecisionAgent autonomously chooses:
         `refine_prompt` | `surgical_edit` | `switch_strategy_to_vector` | `switch_model` | `abort_to_dlq`
    7. Macro Gate Final: Commit plan, task outputs, critic log, one_id Lineage DAG, and L3/L4 memory
    """

    def __init__(
        self,
        client: OpenLuxClient,
        skill_registry: SkillRegistry,
        memory_store: LongTermMemoryStore,
        llm_model: Optional[str] = None,
        vlm_model: Optional[str] = None,
        image_model: Optional[str] = None,
        fallback_image_models: Optional[List[str]] = None,
        small_model_executor: Optional[SmallModelExecutor] = None,
        comfy_executor: Optional[ComfyUIWorkflowExecutor] = None,
    ) -> None:
        self.client = client
        self.skills = skill_registry
        self.memory = memory_store
        self.llm_model = llm_model
        self.vlm_model = vlm_model
        self.image_model = image_model
        self.fallback_image_models = fallback_image_models or [
            "gpt-image-2.6-sunburst",
            "gemini-nano-banana-2.1",
            "gpt-image-1.5",
        ]
        self.small_model = small_model_executor
        self.comfy = comfy_executor
        self.skill_router = ProgressiveSkillRouter(skill_registry, client, llm_model=llm_model)
        self.planner = DynamicTaskPlanner(client, llm_model=llm_model)
        self.react_decider = ReActDecisionAgent(client, llm_model=llm_model)

    async def execute_complex_prompt(
        self,
        user_prompt: str,
        product_json_path: str | Path,
        main_image_path: Optional[str | Path],
        output_dir: str | Path,
        prebuilt_plan: Optional[ExecutionPlan] = None,
        enable_progressive_routing: bool = True,
        max_secondary_skills: int = 2,
    ) -> Dict[str, Any]:
        out_root = Path(output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)

        trace: List[RunTraceEvent] = []
        lineage: List[LineageNode] = []
        step = 0

        def log_event(phase: str, etype: Any, detail: Dict[str, Any]) -> None:
            nonlocal step
            step += 1
            trace.append(RunTraceEvent(step=step, phase=phase, event_type=etype, detail=detail))

        # --- Macro Gate 1: Ingest Product Pack ---
        fact_sheet, ref_img_path = load_coupang_product_pack(product_json_path, main_image_path)
        source_node = LineageNode(
            sku_key=fact_sheet.product_key,
            kind="source",
            operation_type="ingest_product_pack",
            tool_id="coupang_pack_sdk",
            artifact_path=str(ref_img_path),
            step=0,
        )
        lineage.append(source_node)
        log_event("macro_1_ingest", "macro_gate", {"product_key": fact_sheet.product_key})

        # --- Macro Gate 2: Progressive-Disclosure Skill Routing + Multi-Skill Composition + Policy + L2/L3 Memory ---
        if enable_progressive_routing:
            skill_bundle: ComposedSkillBundle = await self.skill_router.route_and_compose(
                user_prompt=user_prompt,
                fact_sheet=fact_sheet,
                max_secondary_skills=max_secondary_skills,
            )
        else:
            primary_skill = self.skills.match_for_category(fact_sheet.category_path, fact_sheet.title_raw)
            skill_bundle = compose_skills(primary_skill, [])

        for term in skill_bundle.merged_banned_ko_terms:
            if term not in fact_sheet.forbidden_claims.banned_ko_terms:
                fact_sheet.forbidden_claims.banned_ko_terms.append(term)
        policy_guard = SkillPolicyGuard(skill_bundle)
        sem_memories = await self.memory.recall_semantic_hierarchy(
            platform=fact_sheet.platform,
            category_leaf=fact_sheet.category_leaf,
            seller_id=fact_sheet.seller_id,
        )
        epi_cases = await self.memory.recall_episodic_cases(fact_sheet.category_leaf, limit_each=3)

        wm = WorkingMemory(
            fact_sheet=fact_sheet,
            remaining_auto_corrections={
                "text": skill_bundle.merged_policy.max_auto_corrections,
                "image": skill_bundle.merged_policy.max_auto_corrections,
            },
        )
        log_event(
            "macro_2_skill_memory",
            "macro_gate",
            {
                "primary_skill": skill_bundle.primary_skill.name,
                "secondary_skills": [s.name for s in skill_bundle.secondary_skills],
                "active_skills": skill_bundle.active_skill_names,
                "skipped_skills": skill_bundle.routing_decision.skipped_skills,
                "routing_reasoning": skill_bundle.routing_decision.reasoning,
                "composed_manifest_hash": skill_bundle.manifest_hash[:12],
                "merged_banned_ko_terms_count": len(skill_bundle.merged_banned_ko_terms),
                "sem_memories": len(sem_memories),
            },
        )

        # --- Dynamic Decomposition: Complex Prompt -> Multi-Stage DAG ---
        if prebuilt_plan is not None:
            raw_plan = prebuilt_plan
        else:
            raw_plan = await self.planner.plan(
                user_prompt=user_prompt,
                fact_sheet=fact_sheet,
                skill_body=skill_bundle.composed_markdown,
                allowed_tools=skill_bundle.merged_policy.allowed_tools,
                semantic_memories=[m.content for m in sem_memories],
                episodic_cases=epi_cases,
                has_reference_image=True,
            )

        plan = ensure_mandatory_prereads_in_plan(raw_plan, skill_bundle.merged_policy.mandatory_prereads)
        layers = topological_layers(plan.tasks)
        log_event(
            "dynamic_plan",
            "react_thought",
            {
                "plan_summary": plan.plan_summary,
                "total_tasks": len(plan.tasks),
                "stage_count": len(layers),
                "stages": [[t.task_id for t in layer] for layer in layers],
            },
        )

        registry = UnifiedToolRegistry(
            client=self.client,
            skill_registry=self.skills,
            policy_guard=policy_guard,
            working_memory=wm,
            output_dir=out_root,
            source_image_path=ref_img_path,
            source_one_id=source_node.one_id,
            lineage=lineage,
            semantic_memories=[m.content for m in sem_memories],
            episodic_cases=epi_cases,
            llm_model=self.llm_model,
            vlm_model=self.vlm_model,
            image_model=self.image_model,
            small_model_executor=self.small_model,
            comfy_executor=self.comfy,
        )

        task_outputs: Dict[str, Dict[str, Any]] = {}
        task_verdicts: Dict[str, List[CriticVerdict]] = {}
        needs_human_review = False

        async def _execute_task_with_verification(task: PlanTask) -> None:
            nonlocal needs_human_review
            max_retries = skill_bundle.merged_policy.max_auto_corrections
            cur_params = resolve_template_refs(task.params, task_outputs)
            cur_params["_task_id"] = task.task_id
            cur_params["typography_mode"] = task.typography_mode
            cur_params["is_anchor"] = task.is_anchor
            if task.depends_on:
                last_dep = task.depends_on[-1]
                if last_dep in task_outputs and "one_id" in task_outputs[last_dep]:
                    cur_params["_parent_one_id"] = task_outputs[last_dep]["one_id"]

            verdicts_for_task: List[CriticVerdict] = []
            task_verdicts[task.task_id] = verdicts_for_task
            cur_tool = task.tool_name

            for attempt in range(1, max_retries + 2):
                cur_params["_attempt"] = attempt
                log_event(
                    f"exec_{task.task_id}",
                    "tool_call",
                    {"task_id": task.task_id, "tool": cur_tool, "attempt": attempt},
                )
                result = await registry.invoke(cur_tool, cur_params)
                task_outputs[task.task_id] = result

                # --- Automatic Verification per Tool Type ---
                verdict: Optional[CriticVerdict] = None
                if cur_tool == "generate_korean_copy":
                    parsed = KoreanAIFieldsOutput.model_validate(
                        {k: v for k, v in result.items() if k not in ("one_id", "model")}
                    )
                    verdict = verify_korean_text_fields(parsed, fact_sheet)

                elif cur_tool in ("generate_image", "edit_image", "render_vector_overlay", "semantic_ocr_text_edit"):
                    img_path = result.get("path")
                    if img_path and Path(img_path).exists():
                        expected_text = ""
                        if task.typography_mode == "track_b_native" and cur_tool != "render_vector_overlay":
                            exp_lines = list(cur_params.get("expected_lines") or [])
                            if not exp_lines and "copy_fields" in task_outputs:
                                cf = task_outputs["copy_fields"]
                                exp_lines = [
                                    str(cf.get("ai_hero_headline_ko") or ""),
                                    str(cf.get("ai_hero_subheadline_ko") or ""),
                                ]
                            expected_text = " / ".join(x for x in exp_lines if x)
                            # Extra Track B Semantic OCR verification before/alongside VLM Critic
                            ocr_regions = await vlm_semantic_ocr(self.client, img_path, vlm_model=self.vlm_model)
                            ocr_ok, ocr_diffs = verify_track_b_ocr_regions(ocr_regions, exp_lines)
                            result["ocr_regions"] = ocr_regions
                            result["ocr_ok"] = ocr_ok
                            result["ocr_diffs"] = ocr_diffs
                        elif cur_tool == "render_vector_overlay":
                            expected_text = (
                                f"{cur_params.get('headline_ko', '')} / {cur_params.get('subheadline_ko', '')}"
                            )

                        verdict = await vlm_critique_image(
                            client=self.client,
                            reference_image_path=ref_img_path,
                            generated_image_path=img_path,
                            fact_sheet=fact_sheet,
                            expected_text_ko=expected_text,
                            vlm_model=self.vlm_model,
                        )
                        # If Track B OCR detected a spelling mismatch, ensure Critic flags it as blocker
                        if (
                            task.typography_mode == "track_b_native"
                            and cur_tool != "render_vector_overlay"
                            and result.get("ocr_ok") is False
                        ):
                            verdict.passed = False
                            verdict.score = min(verdict.score, 0.5)
                            verdict.suggested_fix = (
                                f"Track B OCR mismatch detected: {result.get('ocr_diffs')}. "
                                "Use surgical_edit or switch_strategy_to_vector."
                            )

                if verdict is None:
                    # Non-generative metadata/preread task -> auto-pass
                    break

                verdicts_for_task.append(verdict)
                wm.critic_log.append(verdict)
                result["qc_passed"] = verdict.passed
                result["qc_score"] = verdict.score
                log_event(
                    f"critic_{task.task_id}",
                    "critic",
                    {
                        "task_id": task.task_id,
                        "attempt": attempt,
                        "passed": verdict.passed,
                        "score": verdict.score,
                        "issues": [i.code for i in verdict.issues],
                    },
                )

                if verdict.passed:
                    break

                # Record L4 self-evolve signals for recurring failures
                for issue in verdict.issues:
                    await self.memory.record_evolve_signal(
                        skill_bundle.primary_skill.name, issue.code, issue.message, fact_sheet.product_key
                    )

                # --- Autonomous Micro-ReAct Repair Decision ---
                remaining = (max_retries + 1) - attempt
                decision = await self.react_decider.decide_repair(
                    task=task,
                    verdict=verdict,
                    working_memory=wm,
                    remaining_retries=remaining,
                    available_fallback_models=self.fallback_image_models,
                )
                log_event(
                    f"react_repair_{task.task_id}",
                    "react_thought",
                    {
                        "task_id": task.task_id,
                        "action": decision.action,
                        "thought": decision.thought,
                        "target_model": decision.target_model,
                    },
                )

                if decision.action == "abort_to_dlq" or remaining <= 0:
                    needs_human_review = True
                    break

                if cur_tool == "generate_korean_copy":
                    cur_params["critic_feedback"] = verdict.suggested_fix
                elif decision.action == "surgical_edit" and result.get("path"):
                    cur_tool = "semantic_ocr_text_edit"
                    cur_params["target_image_path"] = result["path"]
                    cur_params["expected_lines"] = cur_params.get("expected_lines") or [
                        str(task_outputs.get("copy_fields", {}).get("ai_hero_headline_ko") or ""),
                        str(task_outputs.get("copy_fields", {}).get("ai_hero_subheadline_ko") or ""),
                    ]
                elif decision.action == "switch_strategy_to_vector" and result.get("path"):
                    # Autonomous cross-track downgrade: generate clean base -> Track A vector overlay
                    clean_prompt = (
                        f"{cur_params.get('prompt', '')}\n"
                        "CRITICAL STRATEGY SWITCH: Remove ALL rendered text/letters completely. "
                        "Leave clean warm-ivory negative space in the top-left corner."
                    )
                    clean_res = await registry.invoke(
                        "generate_image",
                        {
                            "_task_id": f"{task.task_id}_clean_fallback",
                            "_attempt": attempt + 1,
                            "prompt": clean_prompt,
                            "reference_image_path": str(ref_img_path),
                            "typography_mode": "track_a_vector",
                        },
                    )
                    cur_tool = "render_vector_overlay"
                    cf = task_outputs.get("copy_fields", {})
                    cur_params = {
                        "_task_id": task.task_id,
                        "_parent_one_id": clean_res["one_id"],
                        "base_image_path": clean_res["path"],
                        "headline_ko": str(cf.get("ai_hero_headline_ko") or ""),
                        "subheadline_ko": str(cf.get("ai_hero_subheadline_ko") or ""),
                        "position": "auto",
                    }
                elif decision.action == "switch_model" and decision.target_model:
                    cur_params["model"] = decision.target_model
                    cur_params["prompt"] = (
                        f"{cur_params.get('prompt', '')}\nFIX: {verdict.suggested_fix}"
                    )
                else:
                    # refine_prompt
                    cur_params.update(decision.refined_params)
                    cur_params["prompt"] = (
                        f"{cur_params.get('prompt', '')}\nCRITICAL FIX FROM CRITIC: {verdict.suggested_fix}"
                    )

            if verdicts_for_task and not verdicts_for_task[-1].passed:
                needs_human_review = True

            if wm.compact_if_needed():
                log_event("memory_compaction", "compaction", {"remaining_messages": len(wm.messages)})

        # Execute DAG stage-by-stage (parallel within each topological layer!)
        for stage_idx, layer in enumerate(layers):
            log_event(
                f"stage_{stage_idx}",
                "macro_gate",
                {"stage": stage_idx, "parallel_tasks": [t.task_id for t in layer]},
            )
            await asyncio.gather(*[_execute_task_with_verification(t) for t in layer])

        # --- Final Commit & L3 Episodic Writeback ---
        summary = {
            "completed_at": utc_now_iso(),
            "product_key": fact_sheet.product_key,
            "skill_used": skill_bundle.primary_skill.name,
            "active_skills": skill_bundle.active_skill_names,
            "skill_routing": skill_bundle.routing_decision.model_dump(),
            "composed_manifest_hash": skill_bundle.manifest_hash,
            "user_prompt": user_prompt,
            "needs_human_review": needs_human_review,
            "plan": plan.model_dump(),
            "task_outputs": task_outputs,
            "task_verdicts": {
                tid: [v.model_dump() for v in vs] for tid, vs in task_verdicts.items()
            },
            "output_dir": str(out_root),
        }
        (out_root / "evidence_fact_sheet.json").write_text(
            fact_sheet.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_root / "execution_plan.json").write_text(
            plan.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_root / "orchestrator_result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_root / "lineage.json").write_text(
            json.dumps([n.model_dump() for n in lineage], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_root / "trace.json").write_text(
            json.dumps([e.model_dump() for e in trace], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        all_verdicts = [v for vs in task_verdicts.values() for v in vs]
        await self.memory.record_episodic_case(
            EpisodicCase(
                sku_key=fact_sheet.product_key,
                category_leaf=fact_sheet.category_leaf,
                outcome="positive" if not needs_human_review else "negative",
                task_type="image",
                model_id=self.image_model or "gpt-image-2.5-sunburst",
                prompt_or_rule=plan.plan_summary,
                lesson_summary=(
                    f"Dynamic DAG ({len(plan.tasks)} tasks, {len(layers)} stages) "
                    f"dlq={needs_human_review} min_score={min((v.score for v in all_verdicts), default=1.0):.2f}"
                ),
                score=min((v.score for v in all_verdicts), default=1.0),
            )
        )
        return summary
