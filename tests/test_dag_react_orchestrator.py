from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image

from aigc_agent.memory.store import LongTermMemoryStore
from aigc_agent.orchestrator import DAGReActOrchestrator
from aigc_agent.planner import (
    ExecutionPlan,
    PlanTask,
    ensure_mandatory_prereads_in_plan,
    topological_layers,
)
from aigc_agent.sop.skill_engine import SkillRegistry
from aigc_agent.tools.registry import resolve_template_refs


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def test_topological_layers_and_cycle_detection() -> None:
    tasks = [
        PlanTask(task_id="curate", title="Curate", tool_name="curate_references", depends_on=[], goal="curate"),
        PlanTask(task_id="copy", title="Copy", tool_name="generate_korean_copy", depends_on=["curate"], goal="copy"),
        PlanTask(task_id="img1", title="Hero", tool_name="generate_image", depends_on=["copy"], goal="img1"),
        PlanTask(task_id="img2", title="Scene", tool_name="generate_image", depends_on=["copy"], goal="img2"),
        PlanTask(task_id="vec", title="Vector", tool_name="render_vector_overlay", depends_on=["img2", "copy"], goal="vec"),
    ]
    layers = topological_layers(tasks)
    assert [[t.task_id for t in layer] for layer in layers] == [
        ["curate"],
        ["copy"],
        ["img1", "img2"],  # parallel fan-out!
        ["vec"],
    ]

    cyclic = [
        PlanTask(task_id="a", title="A", tool_name="generate_image", depends_on=["b"], goal="a"),
        PlanTask(task_id="b", title="B", tool_name="generate_image", depends_on=["a"], goal="b"),
    ]
    with pytest.raises(ValueError, match="Cyclic"):
        topological_layers(cyclic)


def test_harness_auto_injects_mandatory_prereads() -> None:
    # LLM planner intentionally forgot read_skill_file before generate_image
    raw_plan = ExecutionPlan(
        plan_summary="2 images without explicit preread",
        tasks=[
            PlanTask(task_id="hero", title="Hero", tool_name="generate_image", depends_on=[], goal="hero"),
            PlanTask(task_id="scene", title="Scene", tool_name="generate_image", depends_on=[], goal="scene"),
        ],
    )
    enforced = ensure_mandatory_prereads_in_plan(
        raw_plan, {"generate_image": "references/image/prompt-rewrite.md"}
    )
    layers = topological_layers(enforced.tasks)
    # Stage 0 MUST be preread_1, Stage 1 MUST be hero & scene in parallel
    assert [t.tool_name for t in layers[0]] == ["read_skill_file"]
    assert {t.task_id for t in layers[1]} == {"hero", "scene"}


def test_template_reference_resolution() -> None:
    outputs = {
        "copy_fields": {"ai_hero_headline_ko": "무광 블랙 집게핀 4종", "ai_hero_subheadline_ko": "데일리 4가지 디자인"},
        "scene_base": {"path": "/tmp/scene.png", "one_id": "one_123"},
    }
    params = {
        "base_image_path": "{{scene_base.path}}",
        "headline_ko": "{{copy_fields.ai_hero_headline_ko}}",
        "prompt": "Render '{{copy_fields.ai_hero_headline_ko}}' cleanly",
    }
    resolved = resolve_template_refs(params, outputs)
    assert resolved["base_image_path"] == "/tmp/scene.png"
    assert resolved["headline_ko"] == "무광 블랙 집게핀 4종"
    assert resolved["prompt"] == "Render '무광 블랙 집게핀 4종' cleanly"


class _MockOpenLuxClient:
    """Deterministic offline mock simulating:
    1) Dynamic complex-prompt -> 5-task DAG plan
    2) Copy Attempt 1 leaking banned claims ('가벼운' + 'X-BG') -> auto-repaired on Attempt 2
    3) Track B hero failing OCR typo on Attempt 1 -> ReAct autonomously switching to Track A vector overlay -> PASS!
    """

    def __init__(self) -> None:
        self.copy_calls = 0
        self.image_calls = 0
        self.ocr_calls = 0

    async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        joined = json.dumps(messages, ensure_ascii=False)

        # 0. Progressive-Disclosure Skill Router call
        if "Progressive-Disclosure Skill Router" in joined:
            return {
                "model": "mock-router",
                "data": {
                    "primary_skill": "kr-coupang-hair-accessories",
                    "secondary_skills": ["kr-minimal-editorial-lookbook"],
                    "reasoning": "Matched hair accessories category + Korean vanity lookbook overlay.",
                    "skipped_skills": [],
                },
                "usage": {},
            }

        # 1. DynamicTaskPlanner call
        if "ExecutionPlan" in joined:
            return {
                "model": "mock-planner",
                "data": {
                    "plan_summary": "5-step parallel Korean e-commerce enrichment DAG (no video)",
                    "uses_shared_anchor": True,
                    "reasoning": "Curate reference -> copy -> parallel Track B hero + Track A scene base -> Track A vector overlay",
                    "tasks": [
                        {
                            "task_id": "curate_ref",
                            "title": "盘点参考图",
                            "tool_name": "curate_references",
                            "depends_on": [],
                            "goal": "Lock 4 matte black clips",
                            "params": {},
                            "acceptance_criteria": ["count == 4"],
                        },
                        {
                            "task_id": "copy_fields",
                            "title": "生成韩语文字字段",
                            "tool_name": "generate_korean_copy",
                            "depends_on": ["curate_ref"],
                            "goal": "Generate zero-hallucination Korean copy",
                            "params": {"extra_requirements": "해요체"},
                            "acceptance_criteria": ["zero Hanzi", "zero fabricated specs"],
                        },
                        {
                            "task_id": "hero_native",
                            "title": "Track B 原生韩文主图",
                            "tool_name": "generate_image",
                            "depends_on": ["copy_fields"],
                            "goal": "Generate studio hero with native Korean text",
                            "typography_mode": "track_b_native",
                            "params": {
                                "prompt": "Warm ivory studio shot with '{{copy_fields.ai_hero_headline_ko}}'",
                                "expected_lines": [
                                    "{{copy_fields.ai_hero_headline_ko}}",
                                    "{{copy_fields.ai_hero_subheadline_ko}}",
                                ],
                            },
                            "acceptance_criteria": ["exact Hangul OCR match", "4 clips intact"],
                        },
                        {
                            "task_id": "scene_base",
                            "title": "Track A 梳妆台无字底图",
                            "tool_name": "generate_image",
                            "depends_on": ["copy_fields"],
                            "goal": "Clean marble vanity base image",
                            "typography_mode": "track_a_vector",
                            "params": {"prompt": "Korean marble vanity, no text"},
                            "acceptance_criteria": ["no stray text", "4 clips intact"],
                        },
                        {
                            "task_id": "scene_vector",
                            "title": "Track A 矢量叠加韩文",
                            "tool_name": "render_vector_overlay",
                            "depends_on": ["scene_base", "copy_fields"],
                            "goal": "Overlay collision-free Korean vector text",
                            "typography_mode": "track_a_vector",
                            "params": {
                                "base_image_path": "{{scene_base.path}}",
                                "headline_ko": "{{copy_fields.ai_hero_headline_ko}}",
                                "subheadline_ko": "{{copy_fields.ai_hero_subheadline_ko}}",
                            },
                            "acceptance_criteria": ["zero overlap"],
                        },
                    ],
                },
                "usage": {},
            }

        # 2. curate_references VLM call
        if "Analyze this Korean e-commerce product photo" in joined:
            return {
                "model": "mock-vlm",
                "data": {
                    "item_count": 4,
                    "detected_shapes": ["cloud", "rectangle", "crescent", "ribbon"],
                    "surface_finish": "matte black",
                    "dominant_colors": ["black"],
                    "has_visible_logo": False,
                    "objective_summary": "Four matte black plastic claw hair clips.",
                    "ref_what": "4 matte black plastic claw clips",
                    "ref_usage": "Lock exact 4 shapes and matte finish",
                },
                "usage": {},
            }

        # 3. generate_korean_copy (Attempt 1 intentionally violates compliance; Attempt 2 fixes it!)
        if "KoreanAIFieldsOutput" in joined or "ai_selling_points_ko" in joined:
            self.copy_calls += 1
            if self.copy_calls == 1:
                return {
                    "model": "mock-llm",
                    "data": {
                        "platform": "coupang",
                        "product_id": "6561756988",
                        "ai_title_ko": "엑스비지 무광 집게핀 4종 세트",
                        "ai_title_zh": "X-BG 哑光抓夹4件套",  # triggers BRAND_TRANSLITERATION_LEAK!
                        "ai_summary_ko": "가벼운 플라스틱 집게핀 4종 세트예요.",  # triggers UNVERIFIED_CLAIM_LEAK!
                        "ai_selling_points_ko": ["포인트 1", "포인트 2", "포인트 3"],
                        "ai_video_script_15s_ko": {"duration_sec": 15, "aspect": "1:1", "scenes": [], "note": ""},
                        "ai_hero_headline_ko": "무광 블랙 집게핀 4종",
                        "ai_hero_subheadline_ko": "데일리 4가지 디자인",
                        "missing_data_guard_notes_ko": ["누락 필드 제외했어요."],
                    },
                    "usage": {},
                }
            return {
                "model": "mock-llm",
                "data": {
                    "platform": "coupang",
                    "product_id": "6561756988",
                    "ai_title_ko": "엑스비지 무광 집게핀 4종 세트 블랙",
                    "ai_title_zh": "엑스비지 哑光抓夹4件套 黑色发夹",
                    "ai_summary_ko": "차분한 무광 블랙 색상의 플라스틱 집게핀 4종 세트예요.",
                    "ai_selling_points_ko": [
                        "무광 블랙 마감으로 단정한 분위기를 연출해요.",
                        "서로 다른 4가지 쉐입 구성이에요.",
                        "플라스틱 소재 데일리 헤어핀 세트예요.",
                    ],
                    "ai_video_script_15s_ko": {"duration_sec": 15, "aspect": "1:1", "scenes": [], "note": ""},
                    "ai_hero_headline_ko": "무광 블랙 집게핀 4종",
                    "ai_hero_subheadline_ko": "데일리 4가지 디자인",
                    "missing_data_guard_notes_ko": ["브랜드 및 상세 이미지가 없어 치수를 제외했어요."],
                },
                "usage": {},
            }

        # 4. VLM Semantic OCR (intentionally returns typo on Track B first check)
        if "Extract every visible text block" in joined:
            self.ocr_calls += 1
            return {
                "model": "mock-vlm",
                "data": {
                    "regions": [
                        {"text": "무광 블랙 집게핀 4종 셋트(오타)", "position_description": "top-left, line 1"},
                        {"text": "데일리 4가지 디자인", "position_description": "top-left, line 2"},
                    ]
                },
                "usage": {},
            }

        # 5. ReAct Repair Controller (chooses switch_strategy_to_vector for Track B OCR failure!)
        if "Micro-ReAct Repair Controller" in joined:
            if "generate_korean_copy" in joined:
                return {
                    "model": "mock-react",
                    "data": {
                        "thought": "Deterministic critic caught banned claim & brand transliteration; refine copy.",
                        "action": "refine_prompt",
                        "refined_params": {},
                        "reason": "Fix compliance violations.",
                    },
                    "usage": {},
                }
            return {
                "model": "mock-react",
                "data": {
                    "thought": "Track B native Korean OCR failed; switch to deterministic Track A vector overlay.",
                    "action": "switch_strategy_to_vector",
                    "refined_params": {},
                    "reason": "Guarantee zero Hangul spelling errors via Track A.",
                },
                "usage": {},
            }

        # 6. Multimodal VLM Image Critic (real 5-dim rubric schema)
        return {
            "model": "mock-vlm-critic",
            "data": {
                "rubric": {
                    "subject_fidelity": 5,
                    "archetype_execution": 5,
                    "layout_and_composition": 5,
                    "cleanliness_and_zero_contamination": 5,
                    "commercial_polish": 5,
                },
                "visual_passed": True,
                "issues": [],
                "suggested_fix": "",
            },
            "usage": {},
        }

    async def edit_image(self, prompt: str, reference_image_path: Any, output_path: Any, **kwargs: Any) -> Dict[str, Any]:
        from PIL import ImageDraw

        self.image_calls += 1
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (512, 512), color=(248, 244, 236))
        ImageDraw.Draw(img).rectangle([180, 180, 380, 380], fill=(28, 28, 28))
        img.save(out)
        return {"model": kwargs.get("model") or "mock-gpt-image-2.5", "output_path": str(out)}


def test_end_to_end_dag_with_autonomous_text_retry_and_track_b_to_a_strategy_switch(tmp_path: Path) -> None:
    async def _run() -> Dict[str, Any]:
        store = LongTermMemoryStore(tmp_path / "mem.db")
        await store.init_schema()
        mock_client = _MockOpenLuxClient()
        orch = DAGReActOrchestrator(
            client=mock_client,  # type: ignore[arg-type]
            skill_registry=SkillRegistry(REPO_ROOT / "skills"),
            memory_store=store,
        )
        return await orch.execute_complex_prompt(
            user_prompt="请拆解多步任务：文案 + Track B 原生字主图 + Track A 梳妆台矢量图（无视频）",
            product_json_path=SAMPLE_JSON,
            main_image_path=SAMPLE_IMG,
            output_dir=tmp_path / "dag_out",
        )

    summary = asyncio.run(_run())

    # 1. Whole complex DAG passed with zero DLQ items after autonomous retries!
    assert summary["needs_human_review"] is False
    # 2. Mandatory prompt-rewrite preread was auto-injected before image tools!
    task_names = [t["tool_name"] for t in summary["plan"]["tasks"]]
    assert "read_skill_file" in task_names
    # 3. Text copy failed Attempt 1 (banned claim + brand leak) -> auto-repaired on Attempt 2!
    assert len(summary["task_verdicts"]["copy_fields"]) == 2
    assert summary["task_verdicts"]["copy_fields"][0]["passed"] is False
    assert summary["task_verdicts"]["copy_fields"][1]["passed"] is True
    # 4. Track B hero failed OCR on Attempt 1 -> ReAct autonomously switched to Track A vector overlay -> PASSED!
    assert len(summary["task_verdicts"]["hero_native"]) == 2
    assert summary["task_verdicts"]["hero_native"][0]["passed"] is False
    assert summary["task_verdicts"]["hero_native"][1]["passed"] is True
    assert summary["task_outputs"]["hero_native"]["model"] == "pillow_mask_aware_vector"
    # 5. Artifacts & Lineage persisted
    out_dir = Path(summary["output_dir"])
    assert (out_dir / "execution_plan.json").exists()
    assert (out_dir / "lineage.json").exists()
    assert (out_dir / "trace.json").exists()


@pytest.mark.parametrize("action, attempts", [("abort_to_dlq", 1), ("refine_prompt", 3)])
def test_failed_copy_blocks_only_its_descendants(tmp_path: Path, action: str, attempts: int) -> None:
    class FailingCopyClient(_MockOpenLuxClient):
        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            response = await super().chat_json(messages, **kwargs)
            data = response["data"]
            if "tasks" in data:
                # The overlay only depends on the base, so blocking must propagate.
                tasks = {t["task_id"]: t for t in data["tasks"]}
                tasks["scene_vector"]["depends_on"] = ["scene_base"]
                tasks["scene_vector"]["params"] = {"base_image_path": "{{scene_base.path}}", "headline_ko": "세트"}
                # Keep an independent branch runnable in the same layer as the images.
                for tid, parent in [("other", "curate_ref"), ("other_end", "other")]:
                    data["tasks"].append(dict(tasks["curate_ref"], task_id=tid, depends_on=[parent]))
            elif "ai_title_zh" in data:
                data["ai_title_zh"] = "X-BG 哑光抓夹4件套"
            elif "action" in data:
                data["action"] = action
            return response

    client = FailingCopyClient()

    async def run() -> Dict[str, Any]:
        store = LongTermMemoryStore(tmp_path / "mem.db")
        await store.init_schema()
        orch = DAGReActOrchestrator(
            client=client,  # type: ignore[arg-type]
            skill_registry=SkillRegistry(REPO_ROOT / "skills"),
            memory_store=store,
        )
        return await orch.execute_complex_prompt(
            user_prompt="生成韩语文案及主图",
            product_json_path=SAMPLE_JSON,
            main_image_path=SAMPLE_IMG,
            output_dir=tmp_path / "out",
        )

    summary = asyncio.run(run())
    assert summary["needs_human_review"]
    assert len(summary["task_verdicts"]["copy_fields"]) == attempts
    assert summary["task_outputs"]["copy_fields"]["qc_passed"] is False
    assert "other_end" in summary["task_outputs"]
    assert client.image_calls == 0
    assert summary["blocked_tasks"] == {
        "hero_native": ["copy_fields"],
        "scene_base": ["copy_fields"],
        "scene_vector": ["scene_base"],
    }
    assert summary["blocked_tasks"].keys().isdisjoint(summary["task_outputs"])
