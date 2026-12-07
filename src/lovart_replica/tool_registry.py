from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

from .critics import build_semantic_text_edit_prompt, verify_track_b_ocr_regions, vlm_semantic_ocr
from .media_gateway import ComfyUIWorkflowExecutor, OpenLuxClient, SmallModelExecutor, encode_image_data_uri
from .memory import EpisodicCase, WorkingMemory
from .schemas import (
    EvidenceFactSheet,
    KoreanAIFieldsOutput,
    LineageNode,
    ReferenceLedgerItem,
    VisualInventory,
)
from .skill_engine import SkillPolicyGuard, SkillRegistry
from .vector_layout import render_korean_vector_overlay


REF_TOKEN_RE = re.compile(r"\{\{([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\}\}")


def resolve_template_refs(obj: Any, task_outputs: Dict[str, Dict[str, Any]]) -> Any:
    """Resolve '{{upstream_task_id.field}}' references recursively in task params."""
    if isinstance(obj, str):
        # Exact full-string reference preserves non-string types (lists/dicts/ints)
        full = REF_TOKEN_RE.fullmatch(obj.strip())
        if full:
            tid, key = full.group(1), full.group(2)
            if tid in task_outputs and key in task_outputs[tid]:
                return task_outputs[tid][key]
            return obj

        def _repl(match: re.Match[str]) -> str:
            tid, key = match.group(1), match.group(2)
            if tid in task_outputs and key in task_outputs[tid]:
                val = task_outputs[tid][key]
                return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
            return match.group(0)

        return REF_TOKEN_RE.sub(_repl, obj)
    if isinstance(obj, list):
        return [resolve_template_refs(x, task_outputs) for x in obj]
    if isinstance(obj, dict):
        return {k: resolve_template_refs(v, task_outputs) for k, v in obj.items()}
    return obj


def _hash_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


ToolHandler = Callable[[Dict[str, Any]], Coroutine[Any, Any, Dict[str, Any]]]


class UnifiedToolRegistry:
    """Centralized, SkillPolicyGuard-enforced Tool Dispatcher for DAG & ReAct execution.

    Every tool call is:
    1. Validated against SkillPolicyGuard (allowlist + mandatory prompt-rewrite pre-reads)
    2. Rate-limited by `max_parallel_media` semaphore for media tools
    3. Automatically tracked in `lineage` with global `one_id`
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
        vlm_model: Optional[str] = None,
        image_model: Optional[str] = None,
        small_model_executor: Optional[SmallModelExecutor] = None,
        comfy_executor: Optional[ComfyUIWorkflowExecutor] = None,
    ) -> None:
        self.client = client
        self.skills = skill_registry
        self.policy = policy_guard
        self.wm = working_memory
        self.output_dir = output_dir
        self.img_dir = output_dir / "ai_images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.source_image_path = source_image_path
        self.source_one_id = source_one_id
        self.lineage = lineage
        self.semantic_memories = semantic_memories
        self.episodic_cases = episodic_cases
        self.llm_model = llm_model
        self.vlm_model = vlm_model
        self.image_model = image_model
        self.small_model = small_model_executor
        self.comfy = comfy_executor
        self.media_sem = asyncio.Semaphore(max(1, policy_guard.skill.tool_policy.max_parallel_media))
        self._step_counter = 0

        self._handlers: Dict[str, ToolHandler] = {
            "read_skill_file": self._tool_read_skill_file,
            "curate_references": self._tool_curate_references,
            "generate_korean_copy": self._tool_generate_korean_copy,
            "generate_image": self._tool_generate_image,
            "edit_image": self._tool_edit_image,
            "render_vector_overlay": self._tool_render_vector_overlay,
            "semantic_ocr_text_edit": self._tool_semantic_ocr_text_edit,
            "comfy_layer_separation": self._tool_comfy_layer_separation,
        }

    def _next_step(self) -> int:
        self._step_counter += 1
        return self._step_counter

    async def invoke(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        # Hard policy enforcement (raises ToolPolicyViolation if blocked or pre-read skipped!)
        self.policy.check_tool_call(tool_name)
        handler = self._handlers.get(tool_name)
        if not handler:
            raise KeyError(f"Unregistered tool: {tool_name}")
        return await handler(params)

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

    async def _tool_curate_references(self, params: Dict[str, Any]) -> Dict[str, Any]:
        img_path = Path(params.get("image_path") or self.source_image_path or "")
        if not img_path.exists():
            raise FileNotFoundError(f"Reference image not found: {img_path}")
        uri = encode_image_data_uri(img_path)
        fs: EvidenceFactSheet = self.wm.fact_sheet
        prompt = (
            f"Analyze this Korean e-commerce product photo for '{fs.title_raw}'. "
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
            anchor_image_path=str(img_path),
            item_count=d.get("item_count"),
            detected_shapes=list(d.get("detected_shapes") or []),
            surface_finish=str(d.get("surface_finish") or ""),
            dominant_colors=list(d.get("dominant_colors") or []),
            has_visible_logo=bool(d.get("has_visible_logo", False)),
            objective_summary=str(d.get("objective_summary") or ""),
        )
        ledger = ReferenceLedgerItem(
            local_path=str(img_path),
            name=f"{fs.product_id}_anchor",
            ref_what=str(d.get("ref_what") or vis.objective_summary),
            ref_usage=str(
                d.get("ref_usage")
                or f"Must preserve exact {vis.item_count} items, shapes {vis.detected_shapes}, and {vis.surface_finish} finish."
            ),
        )
        fs.visual_inventory = vis
        self.wm.reference_ledger.append(ledger)
        self.wm.add_message(
            "tool",
            f"curate_references -> count={vis.item_count}, shapes={vis.detected_shapes}, finish={vis.surface_finish}",
        )
        return {
            "path": str(img_path),
            "item_count": vis.item_count,
            "ref_what": ledger.ref_what,
            "ref_usage": ledger.ref_usage,
            "visual_inventory": vis.model_dump(),
        }

    async def _tool_generate_korean_copy(self, params: Dict[str, Any]) -> Dict[str, Any]:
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

        res = await self.client.chat_json(
            model=params.get("model") or self.llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.15,
        )
        parsed = KoreanAIFieldsOutput.model_validate(res["data"])
        node = LineageNode(
            sku_key=self.wm.fact_sheet.product_key,
            kind="text_json",
            operation_type="generate_korean_copy",
            tool_id="generate_korean_copy",
            model_id=res["model"],
            parent_one_ids=[self.source_one_id],
            ancestor_one_ids=[self.source_one_id],
            step=self._next_step(),
            artifact_path=str(self.output_dir / "ai_fields.json"),
        )
        self.lineage.append(node)
        out = parsed.model_dump()
        out["one_id"] = node.one_id
        out["model"] = res["model"]
        self.wm.artifacts["copy_fields"] = {"one_id": node.one_id, "headline": parsed.ai_hero_headline_ko}
        self.wm.add_message("tool", f"generate_korean_copy -> title='{parsed.ai_title_ko}'")
        return out

    async def _tool_generate_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        async with self.media_sem:
            ref_path = Path(params.get("reference_image_path") or self.source_image_path or "")
            if not ref_path.exists():
                raise FileNotFoundError(f"Reference image missing for generate_image: {ref_path}")

            task_id = str(params.get("_task_id") or "img")
            attempt = int(params.get("_attempt") or 1)
            suffix = "" if attempt == 1 else f"_try{attempt}"
            out_path = self.img_dir / f"{task_id}{suffix}.png"

            ledger = self.wm.reference_ledger[0] if self.wm.reference_ledger else None
            raw_prompt = str(params.get("prompt") or "")
            # Always reinforce Product Lock from Reference Ledger if planner kept prompt brief
            if ledger and "PRODUCT LOCK:" not in raw_prompt:
                full_prompt = f"PRODUCT LOCK: {ledger.ref_what}. {ledger.ref_usage}.\n{raw_prompt}"
            else:
                full_prompt = raw_prompt

            model_override = params.get("model") or self.image_model
            gen_res = await self.client.edit_image(
                prompt=full_prompt,
                reference_image_path=ref_path,
                output_path=out_path,
                model=model_override,
            )
            parent_id = str(params.get("_parent_one_id") or self.source_one_id)
            node = LineageNode(
                sku_key=self.wm.fact_sheet.product_key,
                kind="anchor" if params.get("is_anchor") else "image",
                operation_type="generate_image",
                tool_id="generate_image",
                model_id=gen_res["model"],
                parent_one_ids=[parent_id],
                ancestor_one_ids=[self.source_one_id] if parent_id == self.source_one_id else [self.source_one_id, parent_id],
                step=self._next_step(),
                artifact_path=str(out_path),
                prompt_hash=_hash_str(full_prompt),
                input_args={"task_id": task_id, "typography_mode": params.get("typography_mode")},
            )
            self.lineage.append(node)
            self.wm.artifacts[task_id] = {"one_id": node.one_id, "path": str(out_path), "model": gen_res["model"]}
            self.wm.add_message("tool", f"generate_image({task_id}) -> {out_path.name} via {gen_res['model']}")
            return {
                "one_id": node.one_id,
                "path": str(out_path),
                "model": gen_res["model"],
                "prompt": full_prompt,
            }

    async def _tool_edit_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        params = dict(params)
        params.setdefault("reference_image_path", params.get("target_image_path") or str(self.source_image_path))
        return await self._tool_generate_image(params)

    async def _tool_render_vector_overlay(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_base = (
            params.get("base_image_path")
            or params.get("image_path")
            or params.get("target_image_path")
            or params.get("input_image_path")
            or self.source_image_path
        )
        base_path = Path(str(raw_base))
        task_id = str(params.get("_task_id") or "vector_overlay")
        out_path = self.img_dir / f"{task_id}_vector_ko.png"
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
        }

    async def _tool_semantic_ocr_text_edit(self, params: Dict[str, Any]) -> Dict[str, Any]:
        raw_target = (
            params.get("target_image_path")
            or params.get("image_path")
            or params.get("base_image_path")
            or params.get("reference_image_path")
            or self.source_image_path
        )
        target_path = Path(str(raw_target))
        expected_lines: List[str] = list(params.get("expected_lines") or [])
        if not expected_lines:
            for k in ("expected_headline_ko", "headline_ko", "expected_subheadline_ko", "subheadline_ko"):
                if params.get(k):
                    expected_lines.append(str(params[k]))
        ocr_regions = await vlm_semantic_ocr(self.client, target_path, vlm_model=self.vlm_model)
        ok, diffs = verify_track_b_ocr_regions(ocr_regions, expected_lines)
        if ok or not diffs:
            return {
                "path": str(target_path),
                "ocr_ok": True,
                "ocr_regions": ocr_regions,
                "edited": False,
            }
        diff0 = diffs[0]
        diff_prompt = build_semantic_text_edit_prompt(
            old_text=diff0["old_text"],
            new_text=diff0["new_text"],
            position_description=diff0["position_description"],
        )
        task_id = str(params.get("_task_id") or "ocr_fix")
        out_path = self.img_dir / f"{task_id}_ocr_edited.png"
        edit_res = await self.client.edit_image(
            prompt=diff_prompt,
            reference_image_path=target_path,
            output_path=out_path,
            model=params.get("model") or self.image_model,
        )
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
            input_args=diff0,
        )
        self.lineage.append(node)
        return {
            "one_id": node.one_id,
            "path": str(out_path),
            "model": edit_res["model"],
            "ocr_ok": False,
            "ocr_regions": ocr_regions,
            "applied_diff": diff0,
            "edited": True,
        }

    async def _tool_comfy_layer_separation(self, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.comfy:
            raise RuntimeError("ComfyUIWorkflowExecutor not configured for comfy_layer_separation.")
        return await self.comfy.run_workflow("layer_separation", params)
