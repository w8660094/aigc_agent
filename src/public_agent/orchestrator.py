from __future__ import annotations

import json
import os
import time
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ._async import gather_settled
from .extensions import AgentPlugin, PluginSet
from .agents.item_agent import ItemUnderstandingAgent
from .agents.profile_agent import UserProfileAgent
from .agents.schemas import ItemUnderstandingResult, PersonalizationBrief, UserProfileResult
from .kb.store import KnowledgeBaseRegistry
from .judge.image_judge import AutoJudgeEngine, check_aspect_ratio_strict
from .coupang_pack import load_coupang_product_pack
from .judge.text_judge import TextAutoJudgeEngine
from .judge.video_judge import VideoAutoJudgeEngine
from .judge.critics import verify_korean_text_fields, verify_track_b_ocr_regions, vlm_critique_image, vlm_semantic_ocr
from .harness.genome import HarnessArchive, HarnessGenome
from .tools.media_gateway import ComfyUIWorkflowExecutor, OpenLuxClient, SmallModelExecutor
from .memory.project_memory import ProjectMemoryStore
from .memory.store import EpisodicCase, LongTermMemoryStore, WorkingMemory
from .tools.model_router import CostAccumulator, ModelCatalogRouter, QualityTier
from .planner import (
    DynamicTaskPlanner,
    ExecutionPlan,
    PlanTask,
    ReActDecisionAgent,
    ensure_mandatory_prereads_in_plan,
    topological_layers,
)
from .schemas import (
    CriticIssue,
    CriticVerdict,
    EvidenceFactSheet,
    ForbiddenClaims,
    KoreanAIFieldsOutput,
    LineageNode,
    ReferenceLedgerItem,
    RunTraceEvent,
    utc_now_iso,
)
from .memory.session import (
    AskHumanRequest,
    SessionEventBus,
    ThreadAssetRecord,
    ThreadSessionState,
    ThreadSessionStore,
    ThreadTurnRecord,
)
from .sop.skill_engine import (
    ComposedSkillBundle,
    ProgressiveSkillRouter,
    SkillPolicyGuard,
    SkillRegistry,
    compose_skills,
)
from .tools.registry import UnifiedToolRegistry, resolve_template_refs


def _has_media_file(path: Optional[str | Path]) -> bool:
    if not path:
        return False
    try:
        file = Path(path)
        return file.is_file() and file.stat().st_size > 0
    except OSError:
        return False


def _judge_sourceless_anchor(path: Path, expected_ar: str) -> CriticVerdict:
    """A generated anchor has no external reference, so local checks are mandatory."""
    ar_ok, width, height, variance_ok = check_aspect_ratio_strict(path, expected_ar)
    if not width or not height:
        code, reason = "MEDIA_FILE_UNAVAILABLE", "Anchor is unreadable."
    elif width < 256 or height < 256:
        code, reason = "CORRUPT_OR_BLANK_IMAGE", f"Anchor is too small ({width}x{height})."
    elif not ar_ok:
        code, reason = "ASPECT_RATIO_MISMATCH", f"Expected {expected_ar}, got {width}x{height}."
    elif not variance_ok:
        code, reason = "LOW_PIXEL_VARIANCE", "Anchor may be blank."
    else:
        return CriticVerdict(target="image", passed=True, score=0.95)
    return CriticVerdict(
        target="image", passed=False, score=0.0,
        issues=[CriticIssue(code=code, field="path", message=reason)],
    )


class DAGReActOrchestrator:
    """Lovart 2.0-Grade Dynamic Multi-Step DAG + Autonomous ReAct + P0/P1 Orchestrator.

    Capabilities:
    - Macro Gate 1: Product Pack ingestion OR zero-source creative brief -> EvidenceFactSheet
    - Macro Gate 2: Progressive-Disclosure LLM Skill Router + Least-Privilege Multi-Skill Composition + L2/L3 Memory
    - Dynamic Decomposition: DynamicTaskPlanner with live registered Tool schemas + Model Catalog + Multi-Turn Context
    - Stage-1 pure T2I `shared_anchor` (zero-source) OR 1..N Multi-Reference I2I
    - Topological Stage Execution with per-step `CostAccumulator` & live `SessionEventBus` (SSE)
    - Bounded Autonomous Micro-ReAct Verification & Repair (`refine_prompt` | `surgical_edit` | `switch_strategy_to_vector` | `switch_model` | `abort_to_dlq`)
    - Clean `ask_human` suspension when clarification is requested (`allow_ask_human=True`)
    """

    def __init__(
        self,
        client: OpenLuxClient,
        skill_registry: SkillRegistry,
        memory_store: LongTermMemoryStore,
        llm_model: Optional[str] = None,
        planner_model: Optional[str] = None,
        text_model: Optional[str] = None,
        vlm_model: Optional[str] = None,
        image_model: Optional[str] = None,
        fallback_image_models: Optional[List[str]] = None,
        small_model_executor: Optional[SmallModelExecutor] = None,
        comfy_executor: Optional[ComfyUIWorkflowExecutor] = None,
        model_router: Optional[ModelCatalogRouter] = None,
        quality_tier: QualityTier = "quality",
        tool_registrar: Optional[Callable[[UnifiedToolRegistry], None]] = None,
        harness_genome: Optional[HarnessGenome] = None,
        harness_archive: Optional[HarnessArchive] = None,
        judge_registrar: Optional[Callable[[AutoJudgeEngine], None]] = None,
        text_judge_registrar: Optional[Callable[[TextAutoJudgeEngine], None]] = None,
        video_judge_registrar: Optional[Callable[[VideoAutoJudgeEngine], None]] = None,
        kb_registry: Optional[KnowledgeBaseRegistry] = None,
        project_memory: Optional[ProjectMemoryStore] = None,
        use_openai_tool_calling: Optional[bool] = None,
        plugins: Sequence[AgentPlugin] = (),
    ) -> None:
        extensions = PluginSet(plugins)
        tool_registrar = extensions.compose("tools", tool_registrar)
        judge_registrar = extensions.compose("image_judge", judge_registrar)
        text_judge_registrar = extensions.compose("text_judge", text_judge_registrar)
        video_judge_registrar = extensions.compose("video_judge", video_judge_registrar)
        self.client = client
        self.skills = skill_registry
        self.memory = memory_store
        cfm_env_default = (os.getenv("CFM_MODEL") or "cfm").strip() if (os.getenv("CFM_BASE_URL") or "").strip() else None
        self.llm_model = llm_model or (os.getenv("DEFAULT_LLM_MODEL") or "").strip() or cfm_env_default
        self.planner_model = (
            planner_model
            or (os.getenv("PLANNER_MODEL") or "").strip()
            or llm_model
            or self.llm_model
        )
        self.text_model = (
            text_model
            or (os.getenv("TEXT_LLM_MODEL") or "").strip()
            or llm_model
            or self.llm_model
        )
        self.text_judge_model = (
            (os.getenv("TEXT_JUDGE_MODEL") or "").strip()
            or self.text_model
            or self.llm_model
        )
        self.vlm_model = vlm_model
        self.image_model = image_model
        if use_openai_tool_calling is None:
            env_tc = (os.getenv("USE_OPENAI_TOOL_CALLING") or "").strip().lower()
            use_openai_tool_calling = env_tc in ("1", "true", "yes", "on")
        self.use_openai_tool_calling = bool(use_openai_tool_calling)
        self.fallback_image_models = fallback_image_models or [
            "gpt-image-2.6-sunburst",
            "gemini-nano-banana-2.1",
            "doubao-seedream-5-5-261028",
            "gpt-image-1.5",
        ]
        self.small_model = small_model_executor
        self.comfy = comfy_executor
        self.harness_archive = harness_archive
        self._pinned_harness_genome = harness_genome
        self.harness_genome = harness_genome or (
            harness_archive.get_active_genome(image_model or "default") if harness_archive else None
        )
        self.model_router = model_router or ModelCatalogRouter(
            routing_overrides=self.harness_genome.routing_overrides if self.harness_genome else None
        )
        if self.harness_genome and self.harness_genome.routing_overrides and model_router is not None:
            self.model_router.load_routing_overrides(self.harness_genome.routing_overrides)
        self.quality_tier: QualityTier = quality_tier
        self.tool_registrar = tool_registrar
        self.skill_router = ProgressiveSkillRouter(
            skill_registry,
            client,
            llm_model=self.planner_model,
            use_openai_tool_calling=use_openai_tool_calling,
        )
        self.kb = kb_registry
        self.project_memory = project_memory or ProjectMemoryStore(
            db_path=memory_store.db_path,
            export_root=memory_store.db_path.parent / "project_memories",
        )
        self.item_agent = ItemUnderstandingAgent(
            client, llm_model=self.text_model, vlm_model=vlm_model, model_router=self.model_router, kb_registry=kb_registry
        )
        self.profile_agent = UserProfileAgent(
            client, llm_model=self.text_model, model_router=self.model_router, kb_registry=kb_registry
        )
        self.planner = DynamicTaskPlanner(
            client, llm_model=self.planner_model, use_openai_tool_calling=use_openai_tool_calling
        )
        self.react_decider = ReActDecisionAgent(
            client, llm_model=self.planner_model, use_openai_tool_calling=use_openai_tool_calling
        )
        self.auto_judge = AutoJudgeEngine(client, vlm_model=vlm_model)
        if judge_registrar is not None:
            judge_registrar(self.auto_judge)
        self.text_auto_judge = TextAutoJudgeEngine(client, llm_model=self.text_judge_model)
        if text_judge_registrar is not None:
            text_judge_registrar(self.text_auto_judge)
        self.video_auto_judge = VideoAutoJudgeEngine(
            client, vlm_model=vlm_model, small_model_executor=small_model_executor
        )
        if video_judge_registrar is not None:
            video_judge_registrar(self.video_auto_judge)

    @staticmethod
    def _infer_task_archetype(task: PlanTask, params: Dict[str, Any]) -> str:
        hint = " ".join(
            [
                str(params.get("tool_hint") or ""),
                str(task.task_id or ""),
                str(task.title or ""),
                str(task.goal or ""),
            ]
        ).lower()
        if any(k in hint for k in ("callout", "画线", "tag图", "leader")):
            return "callout_tag"
        if any(k in hint for k in ("infographic", "信息图", "2x2", "2×2", "参数", "spec")):
            return "infographic"
        if any(k in hint for k in ("colorway", "色卡", "swatch")):
            return "colorway_grid"
        if any(k in hint for k in ("tryon", "try-on", "试戴", "佩戴", "wearing")):
            return "tryon"
        if any(k in hint for k in ("story", "scene_2", "scene2", "故事")):
            return "multi_ref_story"
        return "hero_multi_item"

    async def execute_complex_prompt(
        self,
        user_prompt: str,
        product_json_path: Optional[str | Path],
        main_image_path: Optional[str | Path],
        output_dir: str | Path,
        prebuilt_plan: Optional[ExecutionPlan] = None,
        enable_progressive_routing: bool = True,
        max_secondary_skills: int = 2,
        extra_reference_images: Optional[List[Dict[str, str]]] = None,
        multi_turn_context: str = "",
        prior_reference_ledger: Optional[List[ReferenceLedgerItem]] = None,
        allow_ask_human: bool = False,
        event_bus: Optional[SessionEventBus] = None,
        thread_id: str = "",
        turn_index: int = 1,
        quality_tier: Optional[QualityTier] = None,
        user_context: Optional[Dict[str, Any]] = None,
        target_segment_id: Optional[str] = None,
        enable_item_understanding: bool = False,
        enable_user_profiling: bool = False,
        project_ids: Optional[List[str]] = None,
        write_project_ids: Optional[List[str]] = None,
        auto_write_project_lesson: bool = False,
        cost_accumulator: Optional[CostAccumulator] = None,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        out_root = Path(output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)

        trace: List[RunTraceEvent] = []
        lineage: List[LineageNode] = []
        costs = cost_accumulator if cost_accumulator is not None else CostAccumulator()
        step = 0

        def log_event(phase: str, etype: Any, detail: Dict[str, Any]) -> None:
            nonlocal step
            step += 1
            ev = RunTraceEvent(step=step, phase=phase, event_type=etype, detail=detail)
            trace.append(ev)
            if event_bus is not None:
                event_bus.publish_trace(ev, thread_id=thread_id, turn_index=turn_index)

        # --- Macro Gate 1: Ingest Product Pack OR Zero-Source Creative Brief ---
        ref_img_path: Optional[Path] = None
        has_valid_pj = bool(str(product_json_path or "").strip()) and Path(str(product_json_path).strip()).is_file()
        has_valid_img = bool(str(main_image_path or "").strip()) and Path(str(main_image_path).strip()).is_file()
        if has_valid_pj:
            fact_sheet, ref_img_path = load_coupang_product_pack(
                str(product_json_path).strip(),
                str(main_image_path).strip() if has_valid_img else None,
            )
            if ref_img_path is not None and not ref_img_path.is_file():
                ref_img_path = None
        else:
            if has_valid_img:
                ref_img_path = Path(str(main_image_path).strip()).expanduser().resolve()
            fact_sheet = EvidenceFactSheet(
                product_key=f"creative:{thread_id or out_root.name}",
                platform="custom",
                product_id=thread_id or out_root.name,
                title_raw=user_prompt[:80],
                category_path=["creative", "ecommerce"],
                category_leaf="ecommerce",
                coverage_status="creative_brief",
                forbidden_claims=ForbiddenClaims(),
            )

        has_valid_extra_refs = any(
            bool(str(ex.get("path") or "").strip()) and Path(str(ex["path"]).strip()).is_file()
            for ex in (extra_reference_images or [])
            if isinstance(ex, dict)
        )
        has_ref_image = ref_img_path is not None or has_valid_extra_refs
        source_node = LineageNode(
            sku_key=fact_sheet.product_key,
            kind="source",
            operation_type="ingest_product_pack" if product_json_path else "ingest_creative_brief",
            tool_id="coupang_pack_sdk" if product_json_path else "creative_brief_intake",
            artifact_path=str(ref_img_path or ""),
            step=0,
        )
        lineage.append(source_node)
        log_event(
            "macro_1_ingest",
            "macro_gate",
            {
                "product_key": fact_sheet.product_key,
                "has_reference_image": has_ref_image,
                "extra_refs_count": len(extra_reference_images or []),
            },
        )

        # --- Macro Gate 2: Progressive-Disclosure Skill Routing + Multi-Skill Composition + Policy + L2/L3 Memory ---
        if enable_progressive_routing:
            skill_bundle: ComposedSkillBundle = await self.skill_router.route_and_compose(
                user_prompt=user_prompt,
                fact_sheet=fact_sheet,
                max_secondary_skills=max_secondary_skills,
                cost_accumulator=costs,
                model_router=self.model_router,
            )
        else:
            primary_skill = self.skills.match_for_category(fact_sheet.category_path, fact_sheet.title_raw)
            skill_bundle = compose_skills(primary_skill, [])

        for term in skill_bundle.merged_banned_ko_terms:
            if term not in fact_sheet.forbidden_claims.banned_ko_terms:
                fact_sheet.forbidden_claims.banned_ko_terms.append(term)
        policy_guard = SkillPolicyGuard(skill_bundle)
        await self.memory.init_schema()
        sem_memories = await self.memory.recall_semantic_hierarchy(
            platform=fact_sheet.platform,
            category_leaf=fact_sheet.category_leaf,
            seller_id=fact_sheet.seller_id,
        )
        epi_cases = await self.memory.recall_episodic_cases(fact_sheet.category_leaf, limit_each=3)

        # Hot-reload active HarnessGenome from archive on every run unless explicitly pinned
        if self._pinned_harness_genome is not None:
            active_genome = self._pinned_harness_genome
        elif self.harness_archive is not None:
            active_genome = self.harness_archive.get_active_genome(self.image_model or "default")
            self.harness_genome = active_genome
            if active_genome is not None:
                self.model_router.load_routing_overrides(active_genome.routing_overrides)
        else:
            active_genome = self.harness_genome

        effective_max_corrections = skill_bundle.merged_policy.max_auto_corrections
        effective_max_parallel: Optional[int] = None
        effective_default_ar = "1:1"
        enable_track_b_ocr_gate = True
        enable_vector_fallback = True
        if active_genome is not None:
            knobs = active_genome.control_knobs
            effective_max_corrections = min(effective_max_corrections, knobs.max_auto_corrections)
            effective_max_parallel = knobs.max_parallel_media
            effective_default_ar = knobs.default_aspect_ratio
            enable_track_b_ocr_gate = knobs.enable_track_b_ocr_gate
            enable_vector_fallback = knobs.enable_vector_fallback_on_ocr_fail

        wm = WorkingMemory(
            fact_sheet=fact_sheet,
            reference_ledger=list(prior_reference_ledger or []),
            remaining_auto_corrections={
                "text": effective_max_corrections,
                "image": effective_max_corrections,
                "video": effective_max_corrections,
            },
        )
        log_event(
            "macro_2_skill_memory",
            "skill_routing",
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

        # --- Macro Gate 2.1: Multi-Project Scoped Memory Recall (general -> specific precedence) ---
        read_pids = [p.strip() for p in (project_ids or []) if p and p.strip()]
        if write_project_ids is not None:
            eff_write_pids: Optional[List[str]] = [p.strip() for p in write_project_ids if p and p.strip()]
        elif read_pids:
            # Safe default (read-many, write-most-specific): prevent accidental mutation of read-only parent projects
            eff_write_pids = [read_pids[-1]]
        else:
            eff_write_pids = None

        planner_project_mem_context = ""
        if read_pids and self.project_memory is not None:
            pm_recall = await self.project_memory.recall_multi_project(
                project_ids=read_pids,
                query=f"{user_prompt} {fact_sheet.category_leaf} {fact_sheet.title_raw}",
                top_k=10,
                max_chars=2200,
                resolve_conflicts=True,
            )
            wm.project_memory_context = pm_recall.context_block
            wm.project_memory_citations.extend(
                [{**c, "via": "macro_2_1_proactive"} for c in pm_recall.citations]
            )
            if pm_recall.context_block:
                planner_project_mem_context = (
                    f"{pm_recall.context_block}\n"
                    f"(Writable project scope for `project_memory_write`: {eff_write_pids or []})"
                )
            log_event(
                "macro_2_1_project_memory",
                "macro_gate",
                {
                    "read_project_ids": read_pids,
                    "write_project_ids": eff_write_pids or [],
                    "recalled_hits": len(pm_recall.hits),
                    "per_project_counts": pm_recall.per_project_counts,
                    "conflicts_resolved": len(pm_recall.conflicts_resolved),
                },
            )

        # --- Macro Gate 2.2: Progressive Knowledge Base Grounding (Data Catalog + Domain Rules) ---
        planner_kb_context = ""
        if self.kb is not None:
            kb_index = self.kb.list_catalog_index()
            kb_query = f"{user_prompt} {fact_sheet.category_leaf} {fact_sheet.title_raw} coupang_product_pack"
            role_kb_block, planner_cites = self.kb.build_role_context(
                "planner", query=kb_query, top_k=2, max_chars=1800
            )
            wm.kb_citations.extend(planner_cites)
            for c in planner_cites:
                wm.kb_notes.append(f"[{c['doc_id']}] {c['title']} (namespace={c['namespace']})")
            compact_index_lines = [
                f"- {it['doc_id']} ({it['namespace']}): {it['summary'][:90]}"
                for it in kb_index[:10]
            ]
            planner_kb_context = (
                "AVAILABLE KNOWLEDGE BASE INDEX (call `kb_describe_table` or `kb_search` if you need exact column specs):\n"
                + "\n".join(compact_index_lines)
                + (f"\n\n{role_kb_block}" if role_kb_block else "")
            )
            log_event(
                "macro_2_2_kb_grounding",
                "kb_lookup",
                {
                    "indexed_docs": len(kb_index),
                    "indexed_tables": self.kb.list_tables(),
                    "proactive_citations": [c["doc_id"] for c in planner_cites],
                },
            )

        # --- Macro Gate 2.5: Parallel Item Understanding + User Profiling -> PersonalizationBrief ---
        should_run_item = enable_item_understanding or (target_segment_id is not None) or (user_context is not None)
        should_run_profile = enable_user_profiling or (user_context is not None)
        item_understanding_obj: Optional[ItemUnderstandingResult] = None
        user_profile_obj: Optional[UserProfileResult] = None
        personalization_brief_obj: Optional[PersonalizationBrief] = None

        if should_run_item or should_run_profile:
            coros: Dict[str, Any] = {}
            if should_run_item:
                coros["item"] = self.item_agent.analyze(
                    fact_sheet=fact_sheet,
                    reference_image_path=ref_img_path,
                    raw_reviews=fact_sheet.raw_reviews,
                    cost_accumulator=costs,
                )
            if should_run_profile:
                coros["profile"] = self.profile_agent.build_profile(
                    user_context or {},
                    cost_accumulator=costs,
                )
            keys = list(coros.keys())
            results_25 = await gather_settled(*coros.values())
            res_map = dict(zip(keys, results_25))
            if "item" in res_map:
                item_understanding_obj = res_map["item"]
                wm.item_understanding = item_understanding_obj.model_dump()
                (out_root / "item_understanding.json").write_text(
                    item_understanding_obj.model_dump_json(indent=2), encoding="utf-8"
                )
            if "profile" in res_map:
                user_profile_obj = res_map["profile"]
                wm.user_profile = user_profile_obj.model_dump()
                (out_root / "user_profile.json").write_text(
                    user_profile_obj.model_dump_json(indent=2), encoding="utf-8"
                )
            personalization_brief_obj = await self.profile_agent.align_profile_with_item(
                item_understanding=item_understanding_obj,
                user_profile=user_profile_obj,
                target_segment_id=target_segment_id,
                cost_accumulator=costs,
            )
            wm.personalization_brief = personalization_brief_obj.model_dump()
            (out_root / "personalization_brief.json").write_text(
                personalization_brief_obj.model_dump_json(indent=2), encoding="utf-8"
            )
            log_event(
                "macro_2_5_personalization",
                "macro_gate",
                {
                    "mode": personalization_brief_obj.mode,
                    "user_id": personalization_brief_obj.user_id,
                    "candidate_audiences_count": (
                        len(item_understanding_obj.candidate_audiences) if item_understanding_obj else 0
                    ),
                    "matched_segment_id": personalization_brief_obj.matched_segment_id,
                    "matched_segment_label": personalization_brief_obj.matched_segment_label,
                    "match_score": personalization_brief_obj.match_score,
                },
            )

        # Build UnifiedToolRegistry BEFORE planning so dynamically registered plugin/ComfyUI tools are visible to Planner!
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
            text_model=self.text_model,
            vlm_model=self.vlm_model,
            image_model=self.image_model,
            small_model_executor=self.small_model,
            comfy_executor=self.comfy,
            model_router=self.model_router,
            cost_accumulator=costs,
            quality_tier=quality_tier or self.quality_tier,
            extra_reference_images=extra_reference_images,
            max_parallel_media_override=effective_max_parallel,
            default_aspect_ratio=effective_default_ar,
            user_context=user_context,
            kb_registry=self.kb,
            project_memory=self.project_memory,
            read_project_ids=read_pids,
            write_project_ids=eff_write_pids,
        )
        if self.tool_registrar is not None:
            self.tool_registrar(registry)

        live_tool_defs = registry.list_tool_definitions(skill_bundle.merged_policy.allowed_tools)
        live_openai_tools = registry.list_openai_tools(
            skill_bundle.merged_policy.allowed_tools,
            include_ask_human=allow_ask_human,
        )

        # Load Visual Director Blueprint Guide compiled through active HarnessGenome (pruned crutches omitted!)
        try:
            base_vd_guide = self.skills.read_reference_file(
                "references/image/prompt-rewrite.md",
                skill_name=skill_bundle.primary_skill.name,
                extra_skill_names=[s.name for s in skill_bundle.secondary_skills],
            )
        except Exception:
            base_vd_guide = ""
        if active_genome is not None:
            vd_guide = active_genome.compile_blueprint_markdown(base_vd_guide)
            log_event(
                "harness_genome_compiled",
                "macro_gate",
                {
                    "genome_id": active_genome.genome_id,
                    "fingerprint": active_genome.fingerprint_hash(),
                    "verbose_blueprint_enabled": active_genome.is_verbose_blueprint_enabled(),
                    "active_crutches": [c.module_id for c in active_genome.active_crutches()],
                    "compiled_blueprint_chars": len(vd_guide),
                    "effective_max_corrections": effective_max_corrections,
                    "enable_track_b_ocr_gate": enable_track_b_ocr_gate,
                    "enable_vector_fallback": enable_vector_fallback,
                },
            )
        else:
            vd_guide = base_vd_guide

        # --- Dynamic Decomposition: Complex Prompt -> Multi-Stage DAG ---
        personalization_ctx_str = ""
        if wm.personalization_brief:
            pb = wm.personalization_brief
            personalization_ctx_str = (
                "PERSONALIZATION & AUDIENCE CONDITIONING (apply to copy tone and visual styling while strictly honoring Product Lock & Fact Guard):\n"
                f"- Mode: {pb.get('mode')} | Matched Cohort: {pb.get('matched_segment_label')} ({pb.get('matched_segment_id')})\n"
                f"- Highlighted Verified Angles: {json.dumps(pb.get('highlighted_angles') or [], ensure_ascii=False)}\n"
                f"- Copy Conditioning: {pb.get('copy_conditioning', '')}\n"
                f"- Visual Conditioning: {pb.get('visual_conditioning', '')}\n"
                f"- Avoid Angles: {json.dumps(pb.get('avoid_angles') or [], ensure_ascii=False)}"
            )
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
                has_reference_image=has_ref_image,
                tool_definitions=live_tool_defs,
                openai_tools=live_openai_tools,
                model_catalog_summary=self.model_router.describe_for_planner(),
                multi_turn_context=multi_turn_context,
                allow_ask_human=allow_ask_human,
                visual_director_guide=vd_guide,
                personalization_context=personalization_ctx_str,
                kb_context=planner_kb_context,
                project_memory_context=planner_project_mem_context,
                cost_accumulator=costs,
                model_router=self.model_router,
            )

        plan = ensure_mandatory_prereads_in_plan(raw_plan, skill_bundle.merged_policy.mandatory_prereads)
        layers = topological_layers(plan.tasks)
        copy_ids = [task.task_id for task in plan.tasks if task.tool_name == "generate_korean_copy"]
        draft_path = out_root / ".review_copy_draft.json"
        review_hash = None
        draft = None
        if len(copy_ids) == 1:
            review_hash = _review_input_hash(
                {"prompt": user_prompt, "product": fact_sheet.product_key, "context": user_context,
                 "segment": target_segment_id, "projects": project_ids, "references": extra_reference_images,
                 "turn": multi_turn_context, "prebuilt": prebuilt_plan.model_dump() if prebuilt_plan else None},
                [Path(str(product_json_path).strip()) if has_valid_pj else None, ref_img_path]
                + [Path(ex["path"]) for ex in (extra_reference_images or []) if isinstance(ex, dict) and ex.get("path")],
            )
            draft = _matching_copy_draft(draft_path, {
                "product_key": fact_sheet.product_key, "user_prompt": user_prompt,
                "task_id": copy_ids[0], "review_input_hash": review_hash,
            })
            if draft:
                registry.review_copy_fields = draft["fields"]
            else:
                registry.approved_copy = _approved_copy_for_repair(out_root, review_hash, copy_ids[0])
        log_event(
            "dynamic_plan",
            "react_thought",
            {
                "plan_summary": plan.plan_summary,
                "uses_shared_anchor": plan.uses_shared_anchor,
                "total_tasks": len(plan.tasks),
                "stage_count": len(layers),
                "stages": [[t.task_id for t in layer] for layer in layers],
            },
        )

        task_outputs: Dict[str, Dict[str, Any]] = {}
        task_verdicts: Dict[str, List[CriticVerdict]] = {}
        blocked_tasks: Dict[str, List[str]] = {}
        needs_human_review = False
        ask_human_pending: Optional[Dict[str, Any]] = None
        anchor_img_path: Optional[Path] = ref_img_path

        async def _execute_task_with_verification(task: PlanTask) -> None:
            nonlocal needs_human_review, ask_human_pending, anchor_img_path
            # Earlier layers have settled. Only the final verdict matters after repairs.
            blockers = [
                dep for dep in task.depends_on
                if dep in blocked_tasks or (task_verdicts[dep] and not task_verdicts[dep][-1].passed)
            ]
            if blockers:
                blocked_tasks[task.task_id] = blockers
                log_event(
                    f"blocked_{task.task_id}",
                    "macro_gate",
                    {"task_id": task.task_id, "blocked_by": blockers},
                )
                return

            max_retries = effective_max_corrections
            cur_params = resolve_template_refs(task.params, task_outputs, strict=True)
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

                # P1: Clean suspension if ask_human was invoked
                if cur_tool == "ask_human" and result.get("status") == "awaiting_human":
                    ask_human_pending = result["ask_human_request"]
                    log_event("ask_human_suspend", "ask_human", ask_human_pending)
                    return

                if result.get("route_reason"):
                    log_event(
                        f"route_{task.task_id}",
                        "model_route",
                        {
                            "task_id": task.task_id,
                            "model": result.get("model"),
                            "mode": result.get("mode"),
                            "route_reason": result.get("route_reason"),
                            "cost_usd": result.get("cost_usd", 0.0),
                        },
                    )

                # --- Automatic Verification per Tool Type ---
                verdict: Optional[CriticVerdict] = None
                unavailable_field = None
                sourceless_anchor = False
                if cur_tool == "generate_korean_copy":
                    parsed = KoreanAIFieldsOutput.model_validate(
                        {
                            k: v
                            for k, v in result.items()
                            if k not in ("one_id", "artifact_path", "model", "cost_usd", "qc_passed", "qc_score")
                        }
                    )
                    verdict = verify_korean_text_fields(parsed, fact_sheet)

                elif cur_tool == "generate_text_artifact":
                    text_task_type = str(result.get("task_type") or cur_params.get("task_type") or "product_summary")
                    sop_text_spec = skill_bundle.merged_evaluation_policy.resolve_text_spec(text_task_type)
                    prep_art = wm.artifacts.get("preprocessed_reviews") or {}
                    eff_reviews = list(
                        cur_params.get("raw_reviews")
                        or prep_art.get("representative_reviews")
                        or fact_sheet.raw_reviews
                        or []
                    )
                    t_judge_res = await self.text_auto_judge.evaluate_text(
                        task_type=text_task_type,
                        generated_output=result.get("content") or "",
                        source_facts=fact_sheet.model_dump(),
                        sop_spec=sop_text_spec,
                        raw_reviews=eff_reviews,
                        task_goal=task.goal,
                        user_prompt=user_prompt,
                        cost_accumulator=costs,
                        model_router=self.model_router,
                    )
                    result["text_judge_vetoed_by"] = t_judge_res.vetoed_by
                    if t_judge_res.rubric is not None:
                        result["text_judge_rubric"] = t_judge_res.rubric.model_dump()
                    verdict = t_judge_res.to_critic_verdict()

                elif cur_tool == "generate_video":
                    vid_path = result.get("path")
                    raw_sf = (
                        result.get("start_frame_path")
                        or cur_params.get("start_frame_path")
                        or cur_params.get("reference_image_path")
                        or cur_params.get("image_path")
                    )
                    vid_ref = Path(str(raw_sf).strip()).expanduser() if raw_sf else anchor_img_path
                    if not _has_media_file(vid_path):
                        unavailable_field = "path"
                    elif not _has_media_file(vid_ref):
                        unavailable_field = "start_frame_path"
                    else:
                        vid_arch = str(cur_params.get("tool_hint") or "product_loop")
                        sop_vid_spec = skill_bundle.merged_evaluation_policy.resolve_video_spec(vid_arch)
                        v_judge_res = await self.video_auto_judge.evaluate_video(
                            reference_image_path=vid_ref,
                            video_path=vid_path,
                            fact_sheet=fact_sheet,
                            archetype=vid_arch,
                            sop_video_spec=sop_vid_spec,
                            work_dir=out_root / "ai_videos" / f"{task.task_id}_qa_try{attempt}",
                            task_goal=task.goal,
                            user_prompt=user_prompt,
                            cost_accumulator=costs,
                            model_router=self.model_router,
                        )
                        result["video_probe"] = v_judge_res.probe.model_dump()
                        result["video_contact_sheet_path"] = v_judge_res.contact_sheet_path
                        result["video_drift_metrics"] = v_judge_res.drift_metrics
                        result["video_judge_vetoed_by"] = v_judge_res.vetoed_by
                        if v_judge_res.rubric is not None:
                            result["video_judge_rubric"] = v_judge_res.rubric.model_dump()
                        verdict = v_judge_res.to_critic_verdict()

                elif cur_tool in (
                    "generate_image",
                    "edit_image",
                    "touch_edit",
                    "render_vector_overlay",
                    "semantic_ocr_text_edit",
                ):
                    img_path = result.get("path")
                    critic_ref = anchor_img_path or (Path(img_path) if img_path else None)
                    if not _has_media_file(img_path):
                        unavailable_field = "path"
                    elif not _has_media_file(critic_ref):
                        unavailable_field = "reference_image_path"
                    else:
                        exp_lines: List[str] = []
                        if task.typography_mode == "track_b_native" and cur_tool != "render_vector_overlay":
                            exp_lines = list(cur_params.get("expected_lines") or [])
                            if not exp_lines:
                                cf = task_outputs.get("copy_fields") or next(
                                    (
                                        v
                                        for v in task_outputs.values()
                                        if isinstance(v, dict) and v.get("ai_hero_headline_ko")
                                    ),
                                    {},
                                )
                                if cf:
                                    exp_lines = [
                                        str(cf.get("ai_hero_headline_ko") or ""),
                                        str(cf.get("ai_hero_subheadline_ko") or ""),
                                    ]
                        elif cur_tool == "render_vector_overlay":
                            exp_lines = [
                                str(cur_params.get("headline_ko") or ""),
                                str(cur_params.get("subheadline_ko") or ""),
                            ]
                        exp_lines = [x.strip() for x in exp_lines if x and x.strip()]

                        archetype = self._infer_task_archetype(task, cur_params)
                        sop_visual_spec = skill_bundle.merged_evaluation_policy.resolve_visual_spec(archetype)
                        expected_ar = str(
                            cur_params.get("aspect_ratio") or sop_visual_spec.required_aspect_ratio or effective_default_ar
                        )
                        if task.is_anchor and ref_img_path is None:
                            sourceless_anchor = True
                            verdict = _judge_sourceless_anchor(Path(img_path), expected_ar)
                        else:
                            is_textless_mode = task.typography_mode == "none"
                            forbid_text_flag = is_textless_mode or (
                                task.typography_mode == "track_a_vector" and cur_tool == "generate_image"
                            )
                            should_ocr = (
                                enable_track_b_ocr_gate
                                and cur_tool != "render_vector_overlay"
                                and (task.typography_mode == "track_b_native" or is_textless_mode)
                            )
                            judge_res = await self.auto_judge.evaluate_image(
                                reference_image_path=critic_ref,
                                generated_image_path=img_path,
                                fact_sheet=fact_sheet,
                                archetype=archetype,
                                expected_aspect_ratio=expected_ar,
                                expected_lines=exp_lines,
                                forbid_text=forbid_text_flag,
                                run_ocr_gate=should_ocr,
                                task_goal=task.goal,
                                acceptance_criteria=task.acceptance_criteria,
                                user_prompt=user_prompt,
                                sop_visual_spec=sop_visual_spec,
                                cost_accumulator=costs,
                                model_router=self.model_router,
                            )
                            if judge_res.deterministic.ocr_checked:
                                result["ocr_regions"] = judge_res.deterministic.ocr_regions
                                result["ocr_ok"] = judge_res.deterministic.ocr_ok
                                result["ocr_diffs"] = judge_res.deterministic.ocr_diffs
                            result["judge_rubric"] = judge_res.rubric.model_dump()
                            result["judge_archetype"] = archetype
                            verdict = judge_res.to_critic_verdict()
                            if (
                                should_ocr
                                and judge_res.deterministic.ocr_ok is False
                                and not verdict.suggested_fix
                            ):
                                verdict.suggested_fix = (
                                    f"Track B OCR mismatch detected: {judge_res.deterministic.ocr_diffs}. "
                                    "Use surgical_edit or switch_strategy_to_vector."
                                )

                if unavailable_field:
                    verdict = CriticVerdict(
                        target="video" if cur_tool == "generate_video" else "image",
                        passed=False,
                        score=0.0,
                        issues=[CriticIssue(
                            code="MEDIA_FILE_UNAVAILABLE",
                            field=unavailable_field,
                            message="Media file required for verification is missing, empty or unreadable.",
                        )],
                    )
                if verdict is None:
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
                    # Publish the anchor only after judging it against the previous reference.
                    if task.is_anchor and verdict.target == "image":
                        anchor_img_path = Path(result["path"])
                    break

                if unavailable_field or sourceless_anchor:
                    # Do not regenerate or publish an unusable reference automatically.
                    needs_human_review = True
                    break

                for issue in verdict.issues:
                    await self.memory.record_evolve_signal(
                        skill_bundle.primary_skill.name, issue.code, issue.message, fact_sheet.product_key
                    )

                # Regenerating the artifact cannot install or enable a required judge.
                if any(issue.code == "MISSING_REQUIRED_JUDGE_OPERATOR" for issue in verdict.issues):
                    needs_human_review = True
                    break

                # --- Autonomous Micro-ReAct Repair Decision ---
                remaining = (max_retries + 1) - attempt
                budget_bucket = (
                    "text"
                    if cur_tool in ("generate_korean_copy", "generate_text_artifact")
                    else ("video" if cur_tool == "generate_video" else "image")
                )
                wm.remaining_auto_corrections[budget_bucket] = max(0, remaining)
                if remaining <= 0:
                    needs_human_review = True
                    break

                decision = await self.react_decider.decide_repair(
                    task=task,
                    verdict=verdict,
                    working_memory=wm,
                    remaining_retries=remaining,
                    available_fallback_models=(
                        ["doubao-seedance-2-5-260628", "wan2.6-i2v", "doubao-seedance-2-5-flash-261115"]
                        if cur_tool == "generate_video"
                        else self.fallback_image_models
                    ),
                    cost_accumulator=costs,
                    model_router=self.model_router,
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

                if decision.action == "abort_to_dlq":
                    needs_human_review = True
                    break

                if cur_tool in ("generate_korean_copy", "generate_text_artifact"):
                    cur_params["critic_feedback"] = verdict.suggested_fix
                elif cur_tool == "generate_video":
                    # Never dispatch image-only surgical_edit / vector overlay on an MP4 video!
                    if decision.action == "switch_model" and decision.target_model:
                        cur_params["model"] = decision.target_model
                    else:
                        cur_params.update(decision.refined_params)
                    cur_params["prompt"] = (
                        f"{cur_params.get('prompt', '')}\nVIDEO FIX FROM CRITIC: {verdict.suggested_fix}"
                    )
                elif decision.action == "surgical_edit" and result.get("path"):
                    cf_any = task_outputs.get("copy_fields") or next(
                        (v for v in task_outputs.values() if isinstance(v, dict) and v.get("ai_hero_headline_ko")),
                        {},
                    )
                    cand_lines = [
                        s.strip()
                        for s in (
                            cur_params.get("expected_lines")
                            or [
                                str(cf_any.get("ai_hero_headline_ko") or ""),
                                str(cf_any.get("ai_hero_subheadline_ko") or ""),
                            ]
                        )
                        if s and str(s).strip()
                    ]
                    if cand_lines:
                        cur_tool = "semantic_ocr_text_edit"
                        cur_params["target_image_path"] = result["path"]
                        cur_params["expected_lines"] = cand_lines
                    else:
                        # No expected text lines -> apply localized visual touch_edit instead of no-op OCR!
                        cur_tool = "touch_edit"
                        cur_params["target_image_path"] = result["path"]
                        cur_params["instruction"] = verdict.suggested_fix or decision.reason or "Fix visual defects."
                elif (
                    decision.action == "switch_strategy_to_vector"
                    and enable_vector_fallback
                    and result.get("path")
                ):
                    clean_prompt = (
                        f"{cur_params.get('prompt', '')}\n"
                        "CRITICAL STRATEGY SWITCH: Remove ALL rendered text/letters completely. "
                        "Leave clean warm-ivory negative space in the top-left corner."
                    )
                    clean_call_params: Dict[str, Any] = {
                        "_task_id": f"{task.task_id}_clean_fallback",
                        "_attempt": attempt + 1,
                        "prompt": clean_prompt,
                        "reference_image_path": str(anchor_img_path) if anchor_img_path else None,
                        "typography_mode": "track_a_vector",
                    }
                    if cur_params.get("aspect_ratio"):
                        clean_call_params["aspect_ratio"] = cur_params["aspect_ratio"]
                    clean_res = await registry.invoke("generate_image", clean_call_params)
                    cur_tool = "render_vector_overlay"
                    cf = task_outputs.get("copy_fields") or next(
                        (v for v in task_outputs.values() if isinstance(v, dict) and v.get("ai_hero_headline_ko")),
                        {},
                    )
                    exp_lines = list(cur_params.get("expected_lines") or [])
                    hl = str(cf.get("ai_hero_headline_ko") or (exp_lines[0] if len(exp_lines) > 0 else ""))
                    sub = str(cf.get("ai_hero_subheadline_ko") or (exp_lines[1] if len(exp_lines) > 1 else ""))
                    cur_params = {
                        "_task_id": task.task_id,
                        "_parent_one_id": clean_res["one_id"],
                        "base_image_path": clean_res["path"],
                        "headline_ko": hl,
                        "subheadline_ko": sub,
                        "position": "auto",
                    }
                elif decision.action == "switch_model" and decision.target_model:
                    cur_params["model"] = decision.target_model
                    cur_params["prompt"] = (
                        f"{cur_params.get('prompt', '')}\nFIX: {verdict.suggested_fix}"
                    )
                else:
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
            await gather_settled(*(_execute_task_with_verification(t) for t in layer))
            if ask_human_pending is not None:
                break

        elapsed_sec = round(time.monotonic() - t0, 2)
        log_event(
            "cost_summary",
            "cost_update",
            {
                "elapsed_sec": elapsed_sec,
                "total_cost_usd": costs.total_cost_usd,
                "image_calls": costs.image_calls,
                "video_calls": costs.video_calls,
                "llm_calls": costs.llm_calls,
                "total_prompt_tokens": costs.total_prompt_tokens,
                "total_completion_tokens": costs.total_completion_tokens,
            },
        )

        status = "incomplete" if blocked_tasks else "completed"
        if ask_human_pending is not None:
            status = "awaiting_human"
        summary = {
            "status": status,
            "completed_at": utc_now_iso(),
            "elapsed_sec": elapsed_sec,
            "product_key": fact_sheet.product_key,
            "skill_used": skill_bundle.primary_skill.name,
            "active_skills": skill_bundle.active_skill_names,
            "skill_routing": skill_bundle.routing_decision.model_dump(),
            "composed_manifest_hash": skill_bundle.manifest_hash,
            "harness_genome_id": active_genome.genome_id if active_genome else None,
            "harness_fingerprint": active_genome.fingerprint_hash() if active_genome else None,
            "user_prompt": user_prompt,
            "needs_human_review": needs_human_review,
            "ask_human_request": ask_human_pending,
            "cost_summary": costs.model_dump(),
            "item_understanding": wm.item_understanding,
            "user_profile": wm.user_profile,
            "personalization_brief": wm.personalization_brief,
            "kb_citations": wm.kb_citations,
            "project_ids": read_pids,
            "write_project_ids": eff_write_pids or [],
            "project_memory_citations": wm.project_memory_citations,
            "project_memory_writes": wm.project_memory_writes,
            "reference_ledger": [r.model_dump() for r in wm.reference_ledger],
            "plan": plan.model_dump(),
            "blocked_tasks": blocked_tasks,
            "review_input_hash": review_hash,
            "task_outputs": task_outputs,
            "task_verdicts": {
                tid: [v.model_dump() for v in vs] for tid, vs in task_verdicts.items()
            },
            "lineage": [n.model_dump() for n in lineage],
            "output_dir": str(out_root),
        }
        if draft:
            summary["review_note"] = draft.get("review_note") or ""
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

        if status == "completed":
            final_verdicts = [vs[-1] for vs in task_verdicts.values() if vs]
            ep_task_type: Any = (
                "video"
                if costs.video_calls > 0
                else ("image" if costs.image_calls > 0 else "text")
            )
            await self.memory.record_episodic_case(
                EpisodicCase(
                    sku_key=fact_sheet.product_key,
                    category_leaf=fact_sheet.category_leaf,
                    outcome="positive" if not needs_human_review else "negative",
                    task_type=ep_task_type,
                    model_id=self.image_model or "dynamic_router",
                    prompt_or_rule=plan.plan_summary,
                    lesson_summary=(
                        f"Dynamic DAG ({len(plan.tasks)} tasks, {len(layers)} stages, cost=${costs.total_cost_usd:.4f}) "
                        f"dlq={needs_human_review} min_score={min((v.score for v in final_verdicts), default=1.0):.2f}"
                    ),
                    score=min((v.score for v in final_verdicts), default=1.0),
                )
            )
            if auto_write_project_lesson and eff_write_pids and self.project_memory is not None:
                min_sc = min((v.score for v in final_verdicts), default=1.0)
                lesson_text = (
                    f"SKU {fact_sheet.product_key} ({plan.plan_summary[:90]}): "
                    f"status={'passed' if not needs_human_review else 'needs_review'}, "
                    f"min_score={min_sc:.2f}, skills={skill_bundle.active_skill_names}, cost=${costs.total_cost_usd:.4f}."
                )
                auto_res = await self.project_memory.upsert_memory(
                    project_ids=eff_write_pids,
                    content=lesson_text,
                    category="lesson",
                    title=f"Run outcome for {fact_sheet.product_key}",
                    tags=[fact_sheet.category_leaf or "ecommerce", "auto_lesson"],
                    importance=0.65 if not needs_human_review else 0.80,
                    source="orchestrator_auto",
                    author="DAGReActOrchestrator",
                    metadata={"product_key": fact_sheet.product_key, "min_score": min_sc},
                    allowed_write_project_ids=eff_write_pids,
                )
                for e in auto_res.entries:
                    wm.project_memory_writes.append(
                        {
                            "memory_id": e.memory_id,
                            "project_id": e.project_id,
                            "memory_key": e.memory_key,
                            "category": e.category,
                            "version": e.version,
                            "via": "auto_write_project_lesson",
                        }
                    )
                summary["project_memory_writes"] = wm.project_memory_writes
                (out_root / "orchestrator_result.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        # Keep the draft through errors and blocked retries. Never remove a newer edit.
        if draft and status == "completed" and not needs_human_review and draft_path.is_file():
            if not draft_path.is_symlink() and json.loads(draft_path.read_bytes()) == draft:
                draft_path.unlink(missing_ok=True)
        return summary


def _review_input_hash(options: Dict[str, Any], files: List[Optional[Path]]) -> str:
    """Bind human copy edits to original inputs, not to regenerated model outputs."""
    digest = sha256(json.dumps(options, sort_keys=True, default=str).encode())
    for path in files:
        if path is None or not path.is_file():
            digest.update(b"missing")
            continue
        file_digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                file_digest.update(chunk)
        digest.update(file_digest.digest())
    return digest.hexdigest()


def _approved_copy_for_repair(root: Path, input_hash: str, task_id: str) -> Optional[KoreanAIFieldsOutput]:
    """Reuse reviewed text when recovering missing media. Never inherit approval of the whole run."""
    checkpoint = root / "orchestrator_result.json"
    if not checkpoint.is_file() or checkpoint.is_symlink():
        return None
    try:
        prior = json.loads(checkpoint.read_bytes())
    except ValueError:
        return None
    if (not isinstance(prior, dict) or prior.get("review_input_hash") != input_hash
            or prior.get("human_reviewed") is not True or prior.get("status") != "completed"
            or prior.get("needs_human_review") is not False or prior.get("blocked_tasks")):
        return None
    outputs = prior.get("task_outputs") or {}
    copy = outputs.get(task_id)
    if not isinstance(copy, dict) or not copy.get("artifact_path"):
        return None
    artifact = root / "copy_fields.json"
    if artifact.is_symlink() or (root / copy["artifact_path"]).resolve() != artifact.resolve():
        raise ValueError("Approved copy path changed; reconcile the checkpoint before retrying")
    reviewed = KoreanAIFieldsOutput.model_validate(copy)
    if not artifact.exists():
        return reviewed
    if KoreanAIFieldsOutput.model_validate_json(artifact.read_bytes()) != reviewed:
        raise ValueError("Approved copy conflicts with the saved file; reconcile it before retrying")
    for task in (prior.get("plan") or {}).get("tasks", []):
        if task.get("tool_name") == "curate_references":
            continue
        media = outputs.get(task.get("task_id")) or {}
        if media.get("path"):
            path = root / media["path"]
            if not path.is_file() or not path.stat().st_size:
                return reviewed
    return None


def _matching_copy_draft(path: Path, identity: Dict[str, str]) -> Optional[Dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        return None
    draft = json.loads(path.read_bytes())
    if not isinstance(draft, dict) or any(draft.get(k) != v for k, v in identity.items()):
        return None
    checkpoint = path.with_name("orchestrator_result.json")
    if not checkpoint.is_file():
        return None
    prior = json.loads(checkpoint.read_bytes())
    if prior.get("review_input_hash") != identity["review_input_hash"] or not prior.get("needs_human_review"):
        return None
    fields = draft.get("fields")
    if not isinstance(fields, dict) or any(
        not k.startswith("ai_") or k not in KoreanAIFieldsOutput.model_fields for k in fields
    ):
        raise ValueError("Invalid reviewed copy fields")
    saved = (prior.get("task_outputs") or {}).get(identity["task_id"]) or {}
    if any(saved.get(k) != v for k, v in fields.items()):
        raise ValueError("Reviewed copy differs from the saved checkpoint; reconcile it before retrying")
    return draft


class ThreadOrchestrator:
    """P1 Multi-Turn Persistent Session Orchestrator with `ask_human` Suspend/Resume & Live SSE EventBus."""

    def __init__(
        self,
        orchestrator: DAGReActOrchestrator,
        session_store: ThreadSessionStore,
    ) -> None:
        self.orchestrator = orchestrator
        self.store = session_store
        self._buses: Dict[str, SessionEventBus] = {}

    def get_event_bus(self, thread_id: str) -> SessionEventBus:
        if thread_id not in self._buses:
            self._buses[thread_id] = SessionEventBus()
        return self._buses[thread_id]

    async def run_turn(
        self,
        user_prompt: str,
        thread_id: Optional[str] = None,
        product_json_path: Optional[str | Path] = None,
        main_image_path: Optional[str | Path] = None,
        extra_reference_images: Optional[List[Dict[str, str]]] = None,
        allow_ask_human: bool = False,
        user_override_note: Optional[str] = None,
        prebuilt_plan: Optional[ExecutionPlan] = None,
        enable_progressive_routing: bool = True,
        quality_tier: Optional[QualityTier] = None,
        user_context: Optional[Dict[str, Any]] = None,
        target_segment_id: Optional[str] = None,
        enable_item_understanding: bool = False,
        enable_user_profiling: bool = False,
        project_ids: Optional[List[str]] = None,
        write_project_ids: Optional[List[str]] = None,
        auto_write_project_lesson: bool = False,
    ) -> Dict[str, Any]:
        if thread_id and self.store.exists(thread_id):
            state = self.store.load(thread_id)
        else:
            state = ThreadSessionState(
                thread_id=thread_id or ThreadSessionState().thread_id,
                product_json_path=str(product_json_path) if product_json_path else None,
                main_image_path=str(main_image_path) if main_image_path else None,
                extra_reference_images=list(extra_reference_images or []),
            )
        if product_json_path and not state.product_json_path:
            state.product_json_path = str(product_json_path)
        if main_image_path and not state.main_image_path:
            state.main_image_path = str(main_image_path)
        if extra_reference_images:
            state.extra_reference_images = list(extra_reference_images)
        if project_ids is not None:
            # Explicit grants (including write-only destinations) belong to the
            # previous project context. On a switch require fresh authorization.
            # None still selects the most specific project; [] stays read-only.
            if project_ids != state.project_ids and state.write_project_ids and write_project_ids is None:
                state.write_project_ids = []
            state.project_ids = list(project_ids)
        if write_project_ids is not None:
            state.write_project_ids = list(write_project_ids)
        if user_override_note:
            state.user_overrides.append(user_override_note)

        turn_index = len(state.turns) + 1
        turn_dir = self.store.thread_dir(state.thread_id) / f"turn_{turn_index:02d}"
        bus = self.get_event_bus(state.thread_id)

        state.status = "running"
        self.store.save(state)
        bus.publish_raw(
            "turn_started",
            {"thread_id": state.thread_id, "turn_index": turn_index, "user_prompt": user_prompt},
        )

        try:
            res = await self.orchestrator.execute_complex_prompt(
                user_prompt=user_prompt,
                product_json_path=state.product_json_path,
                main_image_path=state.main_image_path,
                output_dir=turn_dir,
                prebuilt_plan=prebuilt_plan,
                enable_progressive_routing=enable_progressive_routing,
                extra_reference_images=state.extra_reference_images,
                multi_turn_context=state.build_multi_turn_context(),
                prior_reference_ledger=state.reference_ledger,
                allow_ask_human=allow_ask_human,
                event_bus=bus,
                thread_id=state.thread_id,
                turn_index=turn_index,
                quality_tier=quality_tier,
                user_context=user_context,
                target_segment_id=target_segment_id,
                enable_item_understanding=enable_item_understanding,
                enable_user_profiling=enable_user_profiling,
                project_ids=state.project_ids or None,
                write_project_ids=state.write_project_ids,
                auto_write_project_lesson=auto_write_project_lesson,
            )
        except Exception as exc:
            state.status = "failed"
            state.turns.append(
                ThreadTurnRecord(
                    turn_index=turn_index,
                    user_prompt=user_prompt,
                    status="failed",
                    output_dir=str(turn_dir),
                    completed_at=utc_now_iso(),
                )
            )
            self.store.save(state)
            bus.publish_raw(
                "turn_failed",
                {"thread_id": state.thread_id, "turn_index": turn_index, "error": f"{type(exc).__name__}: {exc}"},
            )
            raise

        state.product_key = res.get("product_key") or state.product_key
        if res.get("reference_ledger"):
            state.reference_ledger = [
                ReferenceLedgerItem.model_validate(r) for r in res["reference_ledger"]
            ]

        blocked = res.get("blocked_tasks") or {}
        incomplete = bool(blocked) or res.get("status") == "incomplete"
        produced: List[ThreadAssetRecord] = []
        for tid, out in (res.get("task_outputs") or {}).items():
            # Rejected inputs must not become usable assets in a later retry.
            if incomplete and isinstance(out, dict) and out.get("qc_passed") is False:
                continue
            asset_path = (out.get("path") or out.get("artifact_path")) if isinstance(out, dict) else None
            if isinstance(out, dict) and out.get("one_id") and asset_path:
                ap_low = str(asset_path).lower()
                rec = ThreadAssetRecord(
                    one_id=str(out["one_id"]),
                    alias=tid,
                    turn_index=turn_index,
                    kind=(
                        "image"
                        if ap_low.endswith((".png", ".jpg", ".jpeg", ".webp"))
                        else ("video" if ap_low.endswith((".mp4", ".mov", ".webm")) else "artifact")
                    ),
                    path=str(asset_path),
                    model_id=str(out.get("model") or ""),
                    summary=f"qc_passed={out.get('qc_passed')} score={out.get('qc_score')}",
                )
                produced.append(rec)
                state.register_asset(rec)

        turn_cost = float((res.get("cost_summary") or {}).get("total_cost_usd") or 0.0)
        state.total_cost_usd = round(state.total_cost_usd + turn_cost, 6)

        if res.get("status") == "awaiting_human" and res.get("ask_human_request"):
            ask_req = AskHumanRequest.model_validate(res["ask_human_request"])
            state.status = "awaiting_human"
            state.pending_ask_human = ask_req
            state.pending_turn_prompt = user_prompt
            turn_rec = ThreadTurnRecord(
                turn_index=turn_index,
                user_prompt=user_prompt,
                status="awaiting_human",
                active_skills=list(res.get("active_skills") or []),
                plan_summary=str((res.get("plan") or {}).get("plan_summary") or ""),
                ask_human_request=ask_req,
                blocked_tasks=blocked,
                needs_human_review=incomplete or bool(res.get("needs_human_review")),
                elapsed_sec=float(res.get("elapsed_sec") or 0.0),
                cost_usd=turn_cost,
                output_dir=str(turn_dir),
            )
            state.turns.append(turn_rec)
            self.store.save(state)
            bus.publish_raw(
                "turn_awaiting_human",
                {"thread_id": state.thread_id, "turn_index": turn_index, "ask_human": ask_req.model_dump()},
            )
        else:
            state.status = "incomplete" if incomplete else "completed"
            state.pending_ask_human = None
            state.pending_turn_prompt = user_prompt if incomplete else None
            turn_rec = ThreadTurnRecord(
                turn_index=turn_index,
                user_prompt=user_prompt,
                status=state.status,
                blocked_tasks=blocked,
                active_skills=list(res.get("active_skills") or []),
                plan_summary=str((res.get("plan") or {}).get("plan_summary") or ""),
                produced_assets=produced,
                needs_human_review=incomplete or bool(res.get("needs_human_review")),
                elapsed_sec=float(res.get("elapsed_sec") or 0.0),
                cost_usd=turn_cost,
                output_dir=str(turn_dir),
                completed_at=utc_now_iso(),
            )
            state.turns.append(turn_rec)
            self.store.save(state)
            bus.publish_raw(
                "turn_incomplete" if incomplete else "turn_completed",
                {
                    "blocked_tasks": blocked,
                    "thread_id": state.thread_id,
                    "turn_index": turn_index,
                    "cost_usd": turn_cost,
                    "produced_count": len(produced),
                    "needs_human_review": turn_rec.needs_human_review,
                },
            )

        return {
            "thread_id": state.thread_id,
            "turn_index": turn_index,
            "thread_status": state.status,
            "total_thread_cost_usd": state.total_cost_usd,
            **res,
        }

    async def resume_turn(
        self,
        thread_id: str,
        human_answers: Dict[str, str],
        prebuilt_plan: Optional[ExecutionPlan] = None,
        enable_progressive_routing: bool = True,
    ) -> Dict[str, Any]:
        """Resume a thread suspended on `ask_human` with the user's structured answers."""
        state = self.store.load(thread_id)
        if state.status != "awaiting_human" or not state.pending_turn_prompt:
            raise ValueError(f"Thread '{thread_id}' is not awaiting human clarification (status={state.status}).")

        if state.turns and state.turns[-1].status == "awaiting_human":
            state.turns[-1].human_answers = dict(human_answers)
            state.turns[-1].status = "incomplete" if state.turns[-1].blocked_tasks else "completed"
            state.turns[-1].completed_at = utc_now_iso()

        answers_text = json.dumps(human_answers, ensure_ascii=False)
        merged_prompt = (
            f"{state.pending_turn_prompt}\n\n"
            f"USER CLARIFICATION ANSWERS (CONFIRMED — DO NOT ASK AGAIN, EXECUTE DIRECTLY):\n{answers_text}"
        )
        state.user_overrides.append(f"Clarification confirmed: {answers_text}")
        state.pending_ask_human = None
        state.pending_turn_prompt = None
        state.status = "idle"
        self.store.save(state)

        return await self.run_turn(
            user_prompt=merged_prompt,
            thread_id=thread_id,
            allow_ask_human=False,
            prebuilt_plan=prebuilt_plan,
            enable_progressive_routing=enable_progressive_routing,
        )
