from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .coupang_pack import load_coupang_product_pack
from .judge.critics import (
    build_semantic_text_edit_prompt,
    verify_korean_text_fields,
    verify_track_b_ocr_regions,
    vlm_critique_image,
    vlm_semantic_ocr,
)
from .tools.media_gateway import OpenLuxClient, SmallModelExecutor, encode_image_data_uri
from .memory.store import EpisodicCase, LongTermMemoryStore, WorkingMemory
from .schemas import (
    EnrichedBundleResult,
    EvidenceFactSheet,
    KoreanAIFieldsOutput,
    LineageNode,
    ReferenceLedgerItem,
    RunTraceEvent,
    TypographyMode,
    VisualInventory,
)
from .sop.skill_engine import (
    ComposedSkillBundle,
    ProgressiveSkillRouter,
    SkillPolicyGuard,
    SkillRegistry,
    compose_skills,
    preread_paths,
)
from .tools.vector_layout import render_korean_vector_overlay
from .judge.video_critic import (
    compute_frame_drift_metrics,
    extract_5frame_contact_sheet,
    strip_audio_track,
    vlm_critique_video_5frames,
)


def _hash_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


class DesignAgentRuntime:
    """Native Python Async Design Agent Runtime (Sprint 2: Dual-Track OCR/Mask + 5-Frame Video Critic).

    Architecture: Macro-Deterministic Gates + Bounded Micro-ReAct Loop
    - Macro Gate 1: Ingest Product Pack -> EvidenceFactSheet (strip SEO description)
    - Macro Gate 2: Load Skill + ToolPolicyGuard + L2/L3 Long-Term Memory
    - Macro Gate 3: VLM Visual Inventory + Reference Ledger (ref_what / ref_usage)
    - Micro-ReAct Phase A: Korean Copy + Deterministic Fact-Grounding & Purity Verifier (<=2 retries)
    - Micro-ReAct Phase B: Dual-Track Images:
        * Track A: Clean Base + Mask-Aware Collision-Free Korean Vector Overlay
        * Track B: Native Korean Render + VLM Semantic OCR -> Surgical Diff-Prompt Edit
        * True Multimodal VLM Critic (reference vs generated)
    - Micro-ReAct Phase C: AI Video (Seedance 2.5 -> Wan 3.0 fallback) + FFmpeg Silent Strip
        + 5-Frame Contact Sheet + DINOv2/CV Drift + Multimodal 5-Frame VLM Temporal Critic
        + Automatic Motion-Degradation Retry
    - Macro Gate 5: Commit ai_enriched/ + one_id Lineage DAG + DLQ flag + L3/L4 Memory writeback
    """

    def __init__(
        self,
        openlux_client: OpenLuxClient,
        skill_registry: SkillRegistry,
        memory_store: LongTermMemoryStore,
        small_model_executor: Optional[SmallModelExecutor] = None,
        llm_model: Optional[str] = None,
        vlm_model: Optional[str] = None,
        image_model: Optional[str] = None,
        video_model: Optional[str] = None,
    ) -> None:
        self.client = openlux_client
        self.skills = skill_registry
        self.memory = memory_store
        self.small_model = small_model_executor
        cfm_env_default = (os.getenv("CFM_MODEL") or "cfm").strip() if (os.getenv("CFM_BASE_URL") or "").strip() else None
        self.llm_model = (
            llm_model
            or (os.getenv("TEXT_LLM_MODEL") or "").strip()
            or (os.getenv("DEFAULT_LLM_MODEL") or "").strip()
            or cfm_env_default
        )
        self.planner_model = (
            (os.getenv("PLANNER_MODEL") or "").strip()
            or llm_model
            or (os.getenv("DEFAULT_LLM_MODEL") or "").strip()
            or cfm_env_default
        )
        self.vlm_model = vlm_model
        self.image_model = image_model
        self.video_model = video_model
        self.skill_router = ProgressiveSkillRouter(skill_registry, openlux_client, llm_model=self.planner_model)

    async def run_product_enrichment(
        self,
        product_json_path: str | Path,
        main_image_path: Optional[str | Path],
        output_dir: str | Path,
        typography_mode: TypographyMode = TypographyMode.TRACK_A_VECTOR,
        generate_images: bool = True,
        generate_video: bool = False,
        max_react_steps: int = 8,
        user_prompt: Optional[str] = None,
        max_secondary_skills: int = 2,
    ) -> EnrichedBundleResult:
        out_root = Path(output_dir).expanduser().resolve()
        img_dir = out_root / "ai_images"
        vid_dir = out_root / "ai_videos"
        out_root.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)
        vid_dir.mkdir(parents=True, exist_ok=True)

        trace: List[RunTraceEvent] = []
        lineage: List[LineageNode] = []
        step = 0

        def log_event(phase: str, etype: Any, detail: Dict[str, Any]) -> None:
            nonlocal step
            step += 1
            trace.append(RunTraceEvent(step=step, phase=phase, event_type=etype, detail=detail))

        # =====================================================================
        # MACRO GATE 1: Deterministic Product Pack Ingestion
        # =====================================================================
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
        log_event(
            "macro_1_ingest",
            "macro_gate",
            {
                "product_key": fact_sheet.product_key,
                "missing_fields": fact_sheet.forbidden_claims.missing_fields,
                "detail_images_found": fact_sheet.detail_images_found,
            },
        )

        # =====================================================================
        # MACRO GATE 2: Load Skill (or Progressive Multi-Skill Bundle) + Policy + Memory
        # =====================================================================
        if user_prompt:
            skill_bundle: ComposedSkillBundle = await self.skill_router.route_and_compose(
                user_prompt=user_prompt,
                fact_sheet=fact_sheet,
                max_secondary_skills=max_secondary_skills,
            )
        else:
            primary_skill = self.skills.match_for_category(fact_sheet.category_path, fact_sheet.title_raw)
            skill_bundle = compose_skills(primary_skill, [])
        skill = skill_bundle
        # Merge category + overlay compliance blacklists (e.g. MFDS beauty + promo terms)
        for term in skill.category_banned_ko_terms:
            if term not in fact_sheet.forbidden_claims.banned_ko_terms:
                fact_sheet.forbidden_claims.banned_ko_terms.append(term)
        policy_guard = SkillPolicyGuard(skill)

        # Validate selected guides once after routing, before any content calls.
        extra_names = [s.name for s in skill.secondary_skills]
        guides: Dict[str, str] = {}

        def load_guides(tool: str, default: str = "") -> str:
            paths = preread_paths(skill.tool_policy.mandatory_prereads.get(tool)) or ([default] if default else [])
            for path in paths:
                if path not in guides:
                    policy_guard.check_tool_call("read_skill_file")
                    guides[path] = self.skills.read_reference_file(path, skill.name, extra_skill_names=extra_names)
                    policy_guard.record_file_read(path)
                    log_event("macro_2_skill_memory", "tool_call", {"tool": "read_skill_file", "path": path})
            return "\n\n".join(guides[path] for path in paths)

        load_guides("curate_references")
        load_guides("generate_korean_copy")
        if generate_images:
            img_guide = load_guides("generate_image", "references/image/prompt-rewrite.md")
            if typography_mode == TypographyMode.TRACK_A_VECTOR:
                load_guides("render_vector_overlay")
            if skill.tool_policy.max_auto_corrections > 0:
                load_guides("edit_image")
                if typography_mode == TypographyMode.TRACK_B_NATIVE:
                    load_guides("semantic_ocr_text_edit")
        if generate_video:
            vid_guide = load_guides("generate_video", "references/video/prompt-rewrite.md")

        await self.memory.init_schema()
        sem_memories = await self.memory.recall_semantic_hierarchy(
            platform=fact_sheet.platform,
            category_leaf=fact_sheet.category_leaf,
            seller_id=fact_sheet.seller_id,
        )
        epi_cases = await self.memory.recall_episodic_cases(fact_sheet.category_leaf, limit_each=3)

        wm = WorkingMemory(
            fact_sheet=fact_sheet,
            remaining_auto_corrections={
                "text": skill.tool_policy.max_auto_corrections,
                "image": skill.tool_policy.max_auto_corrections,
                "video": min(1, skill.tool_policy.max_auto_corrections),
            },
        )
        log_event(
            "macro_2_skill_memory",
            "macro_gate",
            {
                "skill": skill.name,
                "active_skills": skill.active_skill_names,
                "manifest_hash": skill.manifest_hash[:12],
                "semantic_memories_loaded": len(sem_memories),
                "episodic_positive": len(epi_cases["positive"]),
                "episodic_negative": len(epi_cases["negative"]),
            },
        )

        # =====================================================================
        # MACRO GATE 3: VLM Visual Inventory & Reference Ledger
        # =====================================================================
        policy_guard.check_tool_call("curate_references")
        vis_inv, ledger_item = await self._curate_reference_image(fact_sheet, ref_img_path)
        fact_sheet.visual_inventory = vis_inv
        wm.reference_ledger.append(ledger_item)
        wm.add_message(
            "tool",
            f"curate_references -> count={vis_inv.item_count}, shapes={vis_inv.detected_shapes}, finish={vis_inv.surface_finish}",
        )
        log_event(
            "macro_3_curate_references",
            "tool_result",
            {
                "item_count": vis_inv.item_count,
                "detected_shapes": vis_inv.detected_shapes,
                "ref_usage": ledger_item.ref_usage,
            },
        )

        # =====================================================================
        # MICRO-REACT PHASE A: Korean Structured Copy + Hard Critic Loop
        # =====================================================================
        ai_text: Optional[KoreanAIFieldsOutput] = None
        critic_verdicts = []
        text_feedback = ""
        text_model_used = ""
        final_text_verdict = None

        for attempt in range(1 + skill.tool_policy.max_auto_corrections):
            policy_guard.check_tool_call("generate_korean_copy")
            log_event(
                "react_copy",
                "react_thought",
                {"attempt": attempt + 1, "has_critic_feedback": bool(text_feedback)},
            )
            ai_text, text_model_used = await self._generate_korean_copy(
                wm=wm,
                skill_body=skill.markdown_body,
                sem_memories=[m.content for m in sem_memories],
                epi_cases=epi_cases,
                critic_feedback=text_feedback,
            )
            verdict = verify_korean_text_fields(ai_text, fact_sheet)
            final_text_verdict = verdict
            wm.critic_log.append(verdict)
            critic_verdicts.append(verdict)
            log_event(
                "macro_4_text_critic",
                "critic",
                {
                    "attempt": attempt + 1,
                    "passed": verdict.passed,
                    "score": verdict.score,
                    "issue_codes": [i.code for i in verdict.issues],
                },
            )
            if verdict.passed:
                break
            text_feedback = verdict.suggested_fix
            wm.add_message("system", f"TEXT CRITIC REJECTED (attempt {attempt+1}): {text_feedback}")
            for issue in verdict.issues:
                await self.memory.record_evolve_signal(
                    skill.name, issue.code, issue.message, fact_sheet.product_key
                )

        assert ai_text is not None and final_text_verdict is not None
        text_path = out_root / "ai_fields.json"
        text_node = LineageNode(
            sku_key=fact_sheet.product_key,
            kind="text_json",
            operation_type="generate_korean_copy",
            tool_id="generate_korean_copy",
            model_id=text_model_used,
            parent_one_ids=[source_node.one_id],
            ancestor_one_ids=[source_node.one_id],
            step=1,
            artifact_path=str(text_path),
            qc_result=final_text_verdict.model_dump(),
        )
        lineage.append(text_node)
        wm.artifacts["ai_text_fields"] = {"one_id": text_node.one_id, "passed": final_text_verdict.passed}
        if wm.compact_if_needed():
            log_event("memory_compaction", "compaction", {"remaining_messages": len(wm.messages)})

        # =====================================================================
        # MICRO-REACT PHASE B: Dual-Track AI Product Images + OCR/VLM Critic
        # =====================================================================
        generated_images: List[Dict[str, Any]] = []
        lifestyle_scene_path: Optional[Path] = None
        lifestyle_node_id: Optional[str] = None

        if generate_images:
            image_plan = await self._plan_image_prompts(
                wm=wm,
                ai_text=ai_text,
                img_guide=img_guide,
                typography_mode=typography_mode,
            )
            log_event(
                "react_image_plan",
                "react_thought",
                {"typography_mode": typography_mode.value, "planned_count": len(image_plan)},
            )

            batch = image_plan[: skill.tool_policy.max_parallel_media]
            policy_guard.check_tool_call("generate_image")

            async def _run_one_image(spec: Dict[str, Any]) -> Dict[str, Any]:
                role = spec["role"]
                raw_path = img_dir / f"{role}_raw.png"
                gen_res = await self.client.edit_image(
                    prompt=spec["prompt"],
                    reference_image_path=ref_img_path,
                    output_path=raw_path,
                    model=self.image_model,
                )
                img_node = LineageNode(
                    sku_key=fact_sheet.product_key,
                    kind="image",
                    operation_type="generate_image",
                    tool_id="generate_image",
                    model_id=gen_res["model"],
                    parent_one_ids=[source_node.one_id],
                    ancestor_one_ids=[source_node.one_id],
                    step=2,
                    artifact_path=str(raw_path),
                    prompt_hash=_hash_str(spec["prompt"]),
                    input_args={"role": role, "typography_mode": typography_mode.value},
                )
                lineage.append(img_node)

                final_path = raw_path
                final_node = img_node
                expected_text = ""
                extra_meta: Dict[str, Any] = {}

                # Track A: Mask-Aware Collision-Free Korean Vector Overlay
                if role == "hero_clean" and typography_mode == TypographyMode.TRACK_A_VECTOR:
                    policy_guard.check_tool_call("render_vector_overlay")
                    composed_path = img_dir / f"{role}_vector_ko.png"
                    vec_res = render_korean_vector_overlay(
                        base_image_path=raw_path,
                        output_path=composed_path,
                        headline_ko=ai_text.ai_hero_headline_ko,
                        subheadline_ko=ai_text.ai_hero_subheadline_ko,
                        position="auto",
                    )
                    vec_node = LineageNode(
                        sku_key=fact_sheet.product_key,
                        kind="image_vector_overlay",
                        operation_type="render_vector_overlay",
                        tool_id="render_vector_overlay",
                        model_id="pillow_mask_aware_vector",
                        parent_one_ids=[img_node.one_id],
                        ancestor_one_ids=[source_node.one_id, img_node.one_id],
                        step=3,
                        artifact_path=str(composed_path),
                        input_args={
                            "chosen_corner": vec_res["chosen_corner"],
                            "font_scale": vec_res["font_scale"],
                            "foreground_overlap_ratio": vec_res["foreground_overlap_ratio"],
                            "layers": vec_res["text_render_data"],
                        },
                    )
                    lineage.append(vec_node)
                    final_path = composed_path
                    final_node = vec_node
                    expected_text = f"{ai_text.ai_hero_headline_ko} / {ai_text.ai_hero_subheadline_ko}"
                    extra_meta = {
                        "chosen_corner": vec_res["chosen_corner"],
                        "foreground_overlap_ratio": vec_res["foreground_overlap_ratio"],
                    }

                # Track B: Native Rendered Korean Text + VLM Semantic OCR Verification & Surgical Diff Edit
                elif role == "hero_clean" and typography_mode == TypographyMode.TRACK_B_NATIVE:
                    expected_lines = [
                        ln.strip()
                        for ln in (
                            ai_text.ai_hero_headline_ko.splitlines()
                            + ai_text.ai_hero_subheadline_ko.splitlines()
                        )
                        if ln.strip()
                    ]
                    expected_text = " / ".join(expected_lines)
                    ocr_regions = await vlm_semantic_ocr(self.client, final_path, vlm_model=self.vlm_model)
                    ocr_ok, ocr_diffs = verify_track_b_ocr_regions(ocr_regions, expected_lines)
                    extra_meta["ocr_regions"] = ocr_regions
                    extra_meta["ocr_initial_match"] = ocr_ok
                    log_event(
                        "track_b_semantic_ocr",
                        "tool_result",
                        {"ocr_ok": ocr_ok, "regions_count": len(ocr_regions), "diffs": ocr_diffs},
                    )

                    if not ocr_ok and ocr_diffs and wm.remaining_auto_corrections["image"] > 0:
                        wm.remaining_auto_corrections["image"] -= 1
                        policy_guard.check_tool_call("semantic_ocr_text_edit")
                        diff0 = ocr_diffs[0]
                        diff_prompt = build_semantic_text_edit_prompt(
                            old_text=diff0["old_text"],
                            new_text=diff0["new_text"],
                            position_description=diff0["position_description"],
                        )
                        edited_path = img_dir / f"{role}_ocr_edited.png"
                        edit_res = await self.client.edit_image(
                            prompt=diff_prompt,
                            reference_image_path=final_path,
                            output_path=edited_path,
                            model=self.image_model,
                        )
                        ocr_edit_node = LineageNode(
                            sku_key=fact_sheet.product_key,
                            kind="image",
                            operation_type="semantic_ocr_text_edit",
                            tool_id="semantic_ocr_text_edit",
                            model_id=edit_res["model"],
                            parent_one_ids=[final_node.one_id],
                            ancestor_one_ids=final_node.ancestor_one_ids + [final_node.one_id],
                            step=final_node.step + 1,
                            artifact_path=str(edited_path),
                            prompt_hash=_hash_str(diff_prompt),
                            input_args=diff0,
                        )
                        lineage.append(ocr_edit_node)
                        final_path = edited_path
                        final_node = ocr_edit_node
                        extra_meta["semantic_ocr_edit_applied"] = True

                # True Multimodal VLM Critic (reference vs generated image)
                v_verdict = await vlm_critique_image(
                    client=self.client,
                    reference_image_path=ref_img_path,
                    generated_image_path=final_path,
                    fact_sheet=fact_sheet,
                    expected_text_ko=expected_text,
                    vlm_model=self.vlm_model,
                )
                critic_verdicts.append(v_verdict)
                final_node.qc_result = v_verdict.model_dump()

                # Bounded Auto-Correction if visual fidelity fails
                if not v_verdict.passed and wm.remaining_auto_corrections["image"] > 0:
                    wm.remaining_auto_corrections["image"] -= 1
                    policy_guard.check_tool_call("edit_image")
                    fix_prompt = f"{spec['prompt']}\n\nCRITICAL FIX FROM VISUAL QA: {v_verdict.suggested_fix}"
                    fixed_path = img_dir / f"{role}_fixed.png"
                    fix_res = await self.client.edit_image(
                        prompt=fix_prompt,
                        reference_image_path=ref_img_path,
                        output_path=fixed_path,
                        model=self.image_model,
                    )
                    eval_fixed_path = fixed_path
                    if role == "hero_clean" and typography_mode == TypographyMode.TRACK_A_VECTOR:
                        policy_guard.check_tool_call("render_vector_overlay")
                        fixed_vec_path = img_dir / f"{role}_fixed_vector_ko.png"
                        vec_fix = render_korean_vector_overlay(
                            base_image_path=fixed_path,
                            output_path=fixed_vec_path,
                            headline_ko=ai_text.ai_hero_headline_ko,
                            subheadline_ko=ai_text.ai_hero_subheadline_ko,
                            position="auto",
                        )
                        eval_fixed_path = fixed_vec_path
                        extra_meta["chosen_corner"] = vec_fix["chosen_corner"]
                        extra_meta["foreground_overlap_ratio"] = vec_fix["foreground_overlap_ratio"]

                    fix_verdict = await vlm_critique_image(
                        client=self.client,
                        reference_image_path=ref_img_path,
                        generated_image_path=eval_fixed_path,
                        fact_sheet=fact_sheet,
                        expected_text_ko=expected_text,
                        vlm_model=self.vlm_model,
                    )
                    critic_verdicts.append(fix_verdict)
                    fix_node = LineageNode(
                        sku_key=fact_sheet.product_key,
                        kind="image_vector_overlay" if eval_fixed_path != fixed_path else "image",
                        operation_type="auto_correction_edit",
                        tool_id="edit_image",
                        model_id=fix_res["model"],
                        parent_one_ids=[final_node.one_id],
                        ancestor_one_ids=final_node.ancestor_one_ids + [final_node.one_id],
                        step=final_node.step + 1,
                        artifact_path=str(eval_fixed_path),
                        prompt_hash=_hash_str(fix_prompt),
                        qc_result=fix_verdict.model_dump(),
                    )
                    lineage.append(fix_node)
                    final_path = eval_fixed_path
                    final_node = fix_node
                    v_verdict = fix_verdict

                return {
                    "role": role,
                    "one_id": final_node.one_id,
                    "path": str(final_path),
                    "model": final_node.model_id,
                    "qc_passed": v_verdict.passed,
                    "qc_score": v_verdict.score,
                    **extra_meta,
                }

            generated_images = list(await asyncio.gather(*[_run_one_image(s) for s in batch]))
            for gi in generated_images:
                if gi["role"] == "lifestyle_scene":
                    lifestyle_scene_path = Path(gi["path"])
                    lifestyle_node_id = gi["one_id"]
                log_event("macro_4_image_critic", "critic", gi)

        # =====================================================================
        # MICRO-REACT PHASE C: AI Product Video + FFmpeg Silent + 5-Frame Critic
        # =====================================================================
        generated_videos: List[Dict[str, Any]] = []
        video_start_frame = (
            lifestyle_scene_path
            if (lifestyle_scene_path and lifestyle_scene_path.is_file())
            else (ref_img_path if ref_img_path.is_file() else None)
        )
        if generate_video and video_start_frame is not None:
            vid_prompt = (
                "5-second single-take Korean minimalist e-commerce product showcase video starting from the provided frame. "
                f"Product lock: {ledger_item.ref_what}. "
                "Slow, steady slight push-in camera movement with gentle morning window sunlight shifting across the surface. "
                "Keep all product shapes, item count, teeth details, textures, and positions 100% rigid and undistorted. "
                "Zero text, zero watermarks, zero cuts."
            )
            parent_ids = [lifestyle_node_id] if lifestyle_node_id else [source_node.one_id]
            ancestor_ids = [source_node.one_id] + ([lifestyle_node_id] if lifestyle_node_id else [])

            for v_attempt in range(1 + wm.remaining_auto_corrections["video"]):
                policy_guard.check_tool_call("generate_video")
                suffix = "" if v_attempt == 0 else f"_retry{v_attempt}"
                raw_vid_path = vid_dir / f"showcase_5s_raw{suffix}.mp4"
                muted_vid_path = vid_dir / f"showcase_5s_720p_muted{suffix}.mp4"
                frames_dir = vid_dir / f"qc_frames{suffix}"
                sheet_path = vid_dir / f"qc_contact_sheet_5frames{suffix}.jpg"

                vres = await self.client.generate_video_with_fallback(
                    prompt=vid_prompt,
                    start_frame_path=video_start_frame,
                    output_path=raw_vid_path,
                    primary_model=self.video_model,
                    duration_sec=5,
                    size="720p",
                )
                strip_audio_track(raw_vid_path, muted_vid_path)
                sheet_info = extract_5frame_contact_sheet(
                    video_path=muted_vid_path,
                    frames_dir=frames_dir,
                    sheet_path=sheet_path,
                    duration_sec=5.0,
                )
                drift_metrics = await compute_frame_drift_metrics(
                    sheet_info["frame_paths"], small_model_executor=self.small_model
                )
                vid_verdict = await vlm_critique_video_5frames(
                    client=self.client,
                    reference_image_path=ref_img_path,
                    contact_sheet_path=sheet_path,
                    fact_sheet=fact_sheet,
                    drift_metrics=drift_metrics,
                    vlm_model=self.vlm_model,
                )
                critic_verdicts.append(vid_verdict)

                vnode = LineageNode(
                    sku_key=fact_sheet.product_key,
                    kind="video",
                    operation_type="generate_video" if v_attempt == 0 else "video_motion_degrade_retry",
                    tool_id="generate_video",
                    model_id=vres["model"],
                    parent_one_ids=parent_ids,
                    ancestor_one_ids=ancestor_ids,
                    step=4 + v_attempt,
                    artifact_path=str(muted_vid_path),
                    prompt_hash=_hash_str(vid_prompt),
                    input_args={
                        "duration_sec": 5,
                        "size": "720p",
                        "audio_stripped": True,
                        "guide_loaded": bool(vid_guide),
                        "contact_sheet_path": str(sheet_path),
                        "drift_metrics": drift_metrics,
                    },
                    qc_result=vid_verdict.model_dump(),
                )
                lineage.append(vnode)
                log_event(
                    "macro_4_video_5frame_critic",
                    "critic",
                    {
                        "attempt": v_attempt + 1,
                        "model": vres["model"],
                        "passed": vid_verdict.passed,
                        "score": vid_verdict.score,
                        "drift_min_sim": drift_metrics.get("min_sim"),
                        "contact_sheet": str(sheet_path),
                    },
                )

                vid_record = {
                    "one_id": vnode.one_id,
                    "model": vres["model"],
                    "task_id": vres.get("task_id"),
                    "path": str(muted_vid_path),
                    "contact_sheet_path": str(sheet_path),
                    "drift_metrics": drift_metrics,
                    "qc_passed": vid_verdict.passed,
                    "qc_score": vid_verdict.score,
                }
                if vid_verdict.passed or v_attempt >= wm.remaining_auto_corrections["video"]:
                    generated_videos.append(vid_record)
                    break

                # Automatic Motion-Degradation Retry (ReAct observation -> low-motion lighting-shift fallback)
                parent_ids = [vnode.one_id]
                ancestor_ids = ancestor_ids + [vnode.one_id]
                vid_prompt = (
                    "5-second ultra-stable static-camera Korean e-commerce product showcase video starting from the provided frame. "
                    f"Product lock: {ledger_item.ref_what}. "
                    "LOCK CAMERA NEAR-STATIC (minimal <3% micro drift); create visual life ONLY through gentle soft morning window light "
                    "and shadow movement across the marble surface. Zero product motion, zero warping, zero count change, zero text."
                )
                await self.memory.record_evolve_signal(
                    skill.name, "VIDEO_TEMPORAL_RETRY", vid_verdict.suggested_fix or "motion degraded", fact_sheet.product_key
                )

        # =====================================================================
        # MACRO GATE 5: Commit Bundle + DLQ Flag + Lineage + L3 Memory
        # =====================================================================
        needs_human_review = (
            (not final_text_verdict.passed)
            or any(not gi["qc_passed"] for gi in generated_images)
            or any(not gv["qc_passed"] for gv in generated_videos)
        )

        (out_root / "evidence_fact_sheet.json").write_text(
            fact_sheet.model_dump_json(indent=2), encoding="utf-8"
        )
        ai_fields_payload = {
            "product_key": fact_sheet.product_key,
            "skill_used": skill.name,
            "active_skills": skill.active_skill_names,
            "skill_routing": skill.routing_decision.model_dump(),
            "typography_mode": typography_mode.value,
            "needs_human_review": needs_human_review,
            "ai_text_fields": ai_text.model_dump(),
            "ai_images": generated_images,
            "ai_videos": generated_videos,
            "critic_summary": [v.model_dump() for v in critic_verdicts],
        }
        (out_root / "ai_fields.json").write_text(
            json.dumps(ai_fields_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_root / "lineage.json").write_text(
            json.dumps([n.model_dump() for n in lineage], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_root / "trace.json").write_text(
            json.dumps([e.model_dump() for e in trace], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        final_scores = (
            [final_text_verdict.score]
            + [float(gi["qc_score"]) for gi in generated_images]
            + [float(gv["qc_score"]) for gv in generated_videos]
        )
        await self.memory.record_episodic_case(
            EpisodicCase(
                sku_key=fact_sheet.product_key,
                category_leaf=fact_sheet.category_leaf,
                outcome="positive" if not needs_human_review else "negative",
                task_type="video" if generated_videos else ("image" if generated_images else "text"),
                model_id=text_model_used,
                prompt_or_rule=ai_text.ai_hero_headline_ko,
                lesson_summary=(
                    f"SKU {fact_sheet.product_id} mode={typography_mode.value} "
                    f"dlq={needs_human_review} imgs={len(generated_images)} vids={len(generated_videos)}"
                ),
                score=min(final_scores, default=0.0),
            )
        )

        return EnrichedBundleResult(
            product_key=fact_sheet.product_key,
            skill_used=skill.name,
            typography_mode=typography_mode,
            evidence_fact_sheet=fact_sheet,
            reference_ledger=wm.reference_ledger,
            ai_text_fields=ai_text,
            generated_images=generated_images,
            generated_videos=generated_videos,
            critic_verdicts=critic_verdicts,
            lineage=lineage,
            trace=trace,
            output_dir=str(out_root),
        )

    async def _curate_reference_image(
        self, fact_sheet: EvidenceFactSheet, ref_img_path: Path
    ) -> tuple[VisualInventory, ReferenceLedgerItem]:
        uri = encode_image_data_uri(ref_img_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        prompt = (
            f"Analyze this Korean e-commerce product photo for '{fact_sheet.title_raw}'. "
            "Return strict JSON:\n"
            '{"item_count": int, "detected_shapes": [str], "surface_finish": str, '
            '"dominant_colors": [str], "has_visible_logo": bool, '
            '"objective_summary": str, "ref_what": str, "ref_usage": str}\n'
            "Be 100% objective; do NOT invent dimensions or materials not visible."
        )
        res = await self.client.chat_json(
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
            anchor_image_path=str(ref_img_path),
            item_count=d.get("item_count"),
            detected_shapes=list(d.get("detected_shapes") or []),
            surface_finish=str(d.get("surface_finish") or ""),
            dominant_colors=list(d.get("dominant_colors") or []),
            has_visible_logo=bool(d.get("has_visible_logo", False)),
            objective_summary=str(d.get("objective_summary") or ""),
        )
        ledger = ReferenceLedgerItem(
            local_path=str(ref_img_path),
            name=f"{fact_sheet.product_id}_anchor",
            ref_what=str(d.get("ref_what") or vis.objective_summary),
            ref_usage=str(
                d.get("ref_usage")
                or f"Must preserve exact {vis.item_count} items, shapes {vis.detected_shapes}, and {vis.surface_finish} finish."
            ),
        )
        return vis, ledger

    async def _generate_korean_copy(
        self,
        wm: WorkingMemory,
        skill_body: str,
        sem_memories: List[str],
        epi_cases: Dict[str, List[EpisodicCase]],
        critic_feedback: str = "",
    ) -> tuple[KoreanAIFieldsOutput, str]:
        schema_json = json.dumps(KoreanAIFieldsOutput.model_json_schema(), ensure_ascii=False)
        mem_block = "\n".join(f"- {m}" for m in sem_memories) or "- (none)"
        epi_neg = "\n".join(f"- AVOID: {c.lesson_summary}" for c in epi_cases["negative"]) or "- (none)"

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
            f"=== ACTIVE SKILL ===\n{skill_body}\n\n"
            f"=== LONG-TERM SEMANTIC MEMORY ===\n{mem_block}\n\n"
            f"=== PAST NEGATIVE LESSONS ===\n{epi_neg}\n"
        )
        user_prompt = (
            f"{wm.build_pinned_guard_context()}\n\n"
            f"Visual Inventory: {wm.fact_sheet.visual_inventory.model_dump_json() if wm.fact_sheet.visual_inventory else '{}'}\n\n"
            f"Output JSON Schema:\n{schema_json}\n"
        )
        if critic_feedback:
            user_prompt += f"\n=== MANDATORY REVISION FROM CRITIC ===\n{critic_feedback}\n"

        res = await self.client.chat_json(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.15,
        )
        parsed = KoreanAIFieldsOutput.model_validate(res["data"])
        return parsed, res["model"]

    async def _plan_image_prompts(
        self,
        wm: WorkingMemory,
        ai_text: KoreanAIFieldsOutput,
        img_guide: str,
        typography_mode: TypographyMode,
    ) -> List[Dict[str, Any]]:
        ledger = wm.reference_ledger[0]
        if typography_mode == TypographyMode.TRACK_A_VECTOR:
            hero_text_rule = (
                "STRICTLY NO TEXT, NO LETTERS, NO KOREAN/ENGLISH WORDS, NO LOGOS, NO WATERMARKS. "
                "Position the product group slightly lower-right to leave generous clean warm-ivory negative space in the top-left 32% corner."
            )
        else:
            hero_text_rule = (
                f"Render clean minimalist Korean sans-serif typography in the top-left corner with zero overlap over products:\n"
                f"- Line 1 (Bold): \"{ai_text.ai_hero_headline_ko}\"\n"
                f"- Line 2 (Regular): \"{ai_text.ai_hero_subheadline_ko}\"\n"
                "Spell every Hangul character EXACTLY as quoted above. No other text, prices, or watermarks."
            )

        return [
            {
                "role": "hero_clean",
                "prompt": (
                    f"Korean Coupang e-commerce 1:1 studio hero product photograph. "
                    f"PRODUCT LOCK: {ledger.ref_what}. {ledger.ref_usage}. "
                    "Arrange all items cleanly separated on a seamless warm-ivory matte studio sweep with soft diffused top lighting and subtle natural drop shadows. "
                    f"{hero_text_rule}"
                ),
            },
            {
                "role": "lifestyle_scene",
                "prompt": (
                    f"Korean minimalist lifestyle 1:1 e-commerce product photograph on a bright marble and light-oak vanity table. "
                    f"PRODUCT LOCK: {ledger.ref_what}. {ledger.ref_usage}. "
                    "Soft morning window sunlight from the left, subtle ceramic jewelry tray and blurred brass mirror edge in background, shallow depth of field. "
                    "STRICTLY NO TEXT, NO LOGOS, NO PRICE TAGS, NO WATERMARKS."
                ),
            },
        ]
