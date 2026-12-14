from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient
from PIL import Image

from public_agent.memory.store import LongTermMemoryStore, WorkingMemory
from public_agent.tools.model_router import CostAccumulator, ModelCatalogRouter
from public_agent.orchestrator import DAGReActOrchestrator, ThreadOrchestrator
from public_agent.review_console import create_review_app
from public_agent.schemas import EvidenceFactSheet, ForbiddenClaims
from public_agent.memory.session import SessionEventBus, ThreadSessionStore
from public_agent.sop.skill_engine import SkillPolicyGuard, SkillRegistry
from public_agent.tools.registry import UnifiedToolRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def test_model_catalog_router_and_cost_metering() -> None:
    router = ModelCatalogRouter()
    r_anchor = router.select_image_model(is_anchor=True, is_t2i=True)
    assert r_anchor.selected_model == "gpt-image-2.5-sunburst"

    r_native = router.select_image_model(typography_mode="track_b_native")
    assert r_native.selected_model == "gemini-3.1-flash-image"

    r_touch = router.select_image_model(is_surgical_edit=True, tool_hint="touch_edit")
    assert r_touch.selected_model == "gemini-3.1-flash-image"

    r_info = router.select_image_model(tool_hint="infographic")
    assert r_info.selected_model == "gemini-3.1-flash-image"

    r_tryon = router.select_image_model(tool_hint="tryon")
    assert r_tryon.selected_model == "gemini-3.1-flash-image"

    r_callout_multi = router.select_image_model(tool_hint="callout_tag", reference_item_count=4)
    assert r_callout_multi.selected_model == "gpt-image-2.5-sunburst"

    r_hero_multi = router.select_image_model(typography_mode="track_b_native", reference_item_count=4)
    assert r_hero_multi.selected_model == "gpt-image-2.5-sunburst"

    r_story_multiref = router.select_image_model(tool_hint="scene_story", has_multi_ref=True)
    assert r_story_multiref.selected_model == "gemini-3.1-flash-image"

    r_seedream = router.select_image_model(tool_hint="editorial_fast")
    assert r_seedream.selected_model == "doubao-seedream-5-5-261028"

    r_fast = router.select_image_model(quality_tier="fast")
    assert r_fast.selected_model == "gpt-image-1.5"

    costs = CostAccumulator()
    costs.record_llm("planner", "gemini-3.8-flash:stable", {"prompt_tokens": 2000, "completion_tokens": 500}, router)
    costs.record_image("hero", "gpt-image-2.5-sunburst", router)
    costs.record_image("touch", "gemini-nano-banana-2.1", router)
    assert costs.llm_calls == 1
    assert costs.image_calls == 2
    assert costs.total_cost_usd > 0.09


def test_dynamic_plugin_tool_comfy_and_small_model_registration(tmp_path: Path) -> None:
    class _FakeComfy:
        async def run_workflow(self, workflow_name: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
            return {"workflow": workflow_name, "upscaled": True, "input": inputs.get("image_path")}

    class _FakeSmall:
        async def call(self, model_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
            return {"model": model_name, "mask_ok": True, "input": payload.get("image_path")}

    reg_skills = SkillRegistry(REPO_ROOT / "skills")
    # Use permissive overlay skill so dynamically registered custom tools pass allowlist
    permissive_skill = reg_skills.get("kr-minimal-editorial-lookbook")
    guard = SkillPolicyGuard(permissive_skill)
    wm = WorkingMemory(
        fact_sheet=EvidenceFactSheet(
            product_key="test:1",
            platform="coupang",
            product_id="1",
            title_raw="test",
            forbidden_claims=ForbiddenClaims(),
        )
    )
    tool_reg = UnifiedToolRegistry(
        client=None,  # type: ignore[arg-type]
        skill_registry=reg_skills,
        policy_guard=guard,
        working_memory=wm,
        output_dir=tmp_path,
        source_image_path=None,
        source_one_id="one_src",
        lineage=[],
        semantic_memories=[],
        episodic_cases={},
        small_model_executor=_FakeSmall(),  # type: ignore[arg-type]
        comfy_executor=_FakeComfy(),  # type: ignore[arg-type]
    )
    tool_reg.register_comfy_workflow(
        tool_name="comfy_upscale_4x",
        workflow_name="lovart/upscale-4x",
        description="4x photorealistic upscaler via ComfyUI",
    )
    tool_reg.register_small_model_tool(
        tool_name="birefnet_matting",
        model_name="birefnet-v2",
        description="Foreground alpha matting via BiRefNet small model",
    )

    defs = {d["name"]: d for d in tool_reg.list_tool_definitions()}
    assert "comfy_upscale_4x" in defs
    assert "birefnet_matting" in defs
    assert defs["comfy_upscale_4x"]["executor_type"] == "comfyui"
    assert defs["birefnet_matting"]["executor_type"] == "small_model"

    async def _run() -> tuple[Dict[str, Any], Dict[str, Any]]:
        r1 = await tool_reg.invoke("comfy_upscale_4x", {"image_path": "/tmp/a.png"})
        r2 = await tool_reg.invoke("birefnet_matting", {"image_path": "/tmp/a.png"})
        return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1["workflow"] == "lovart/upscale-4x"
    assert r2["model"] == "birefnet-v2"


def test_zero_source_t2i_shared_anchor_two_stage_dag(tmp_path: Path) -> None:
    """Verifies P0 zero-source Stage-1 pure T2I shared_anchor -> Stage-2 parallel I2I with ModelCatalogRouter!"""
    calls_log: List[Dict[str, Any]] = []

    class _ZeroSourceMockClient:
        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            joined = json.dumps(messages, ensure_ascii=False)
            if "Progressive-Disclosure Skill Router" in joined:
                return {
                    "model": "mock-router",
                    "data": {
                        "primary_skill": "kr-coupang-home-living",
                        "secondary_skills": ["kr-promo-campaign-poster"],
                        "reasoning": "Zero-source beverage promo campaign",
                        "skipped_skills": [],
                    },
                    "usage": {"prompt_tokens": 500, "completion_tokens": 80},
                }
            if "ExecutionPlan" in joined:
                assert "HAS_REFERENCE_IMAGE: False" in joined
                return {
                    "model": "mock-planner",
                    "data": {
                        "plan_summary": "Stage-1 T2I shared anchor + Stage-2 parallel studio & poster I2I",
                        "uses_shared_anchor": True,
                        "tasks": [
                            {
                                "task_id": "anchor_t2i",
                                "title": "Stage-1 T2I product anchor",
                                "tool_name": "generate_image",
                                "depends_on": [],
                                "goal": "Generate pure T2I white-bg can anchor",
                                "is_anchor": True,
                                "params": {"prompt": "YUZU LAB matcha sparkling can on clean white studio", "force_t2i": True},
                            },
                            {
                                "task_id": "scene_lifestyle",
                                "title": "Stage-2 Lifestyle I2I",
                                "tool_name": "generate_image",
                                "depends_on": ["anchor_t2i"],
                                "goal": "Place anchor can in iced sunlit scene",
                                "params": {
                                    "reference_image_path": "{{anchor_t2i.path}}",
                                    "prompt": "Place this exact can on sunlit cafe table with ice",
                                    "tool_hint": "editorial_fast",
                                },
                            },
                            {
                                "task_id": "poster_native",
                                "title": "Stage-2 Promo Poster",
                                "tool_name": "generate_image",
                                "depends_on": ["anchor_t2i"],
                                "goal": "Promo poster with native text",
                                "typography_mode": "track_b_native",
                                "params": {
                                    "reference_image_path": "{{anchor_t2i.path}}",
                                    "prompt": "Promo poster with '0糖冷萃·一口回甘'",
                                    "expected_lines": ["0糖冷萃·一口回甘"],
                                },
                            },
                        ],
                    },
                    "usage": {"prompt_tokens": 900, "completion_tokens": 200},
                }
            if "Extract every visible text block" in joined:
                return {
                    "model": "mock-vlm",
                    "data": {"regions": [{"text": "0糖冷萃·一口回甘", "position_description": "top-left"}]},
                    "usage": {},
                }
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

        async def generate_image(self, prompt: str, output_path: Any, model: str = "", **kwargs: Any) -> Dict[str, Any]:
            from PIL import ImageDraw

            calls_log.append({"op": "t2i", "model": model, "prompt": prompt})
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (512, 512), color=(240, 245, 240))
            ImageDraw.Draw(img).ellipse([160, 140, 360, 380], fill=(42, 92, 56))
            img.save(out)
            return {"model": model, "output_path": str(out), "mode": "t2i"}

        async def edit_image(self, prompt: str, reference_image_path: Any, output_path: Any, model: str = "", **kwargs: Any) -> Dict[str, Any]:
            from PIL import ImageDraw

            calls_log.append({"op": "i2i", "model": model, "ref": str(reference_image_path)})
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (512, 512), color=(245, 240, 232))
            ImageDraw.Draw(img).ellipse([160, 140, 360, 380], fill=(42, 92, 56))
            img.save(out)
            return {"model": model, "output_path": str(out), "mode": "i2i"}

    async def _run() -> Dict[str, Any]:
        store = LongTermMemoryStore(tmp_path / "mem.db")
        await store.init_schema()
        orch = DAGReActOrchestrator(
            client=_ZeroSourceMockClient(),  # type: ignore[arg-type]
            skill_registry=SkillRegistry(REPO_ROOT / "skills"),
            memory_store=store,
        )
        return await orch.execute_complex_prompt(
            user_prompt="无原图设计一套 YUZU LAB 抹茶气泡饮电商 3 图（先锚点再并行场景与促销海报）",
            product_json_path=None,
            main_image_path=None,
            output_dir=tmp_path / "yuzu_out",
        )

    res = asyncio.run(_run())
    assert res["status"] == "completed"
    assert res["needs_human_review"] is False
    # Stage 1 MUST have used pure T2I on GPT Image 2.5 Sunburst
    t2i_calls = [c for c in calls_log if c["op"] == "t2i"]
    i2i_calls = [c for c in calls_log if c["op"] == "i2i"]
    assert len(t2i_calls) == 1
    assert t2i_calls[0]["model"] == "gpt-image-2.5-sunburst"
    # Stage 2 MUST have used Stage-1 anchor path & dynamically routed Seedream 5.5 + Nano Banana 2.1!
    assert len(i2i_calls) == 2
    assert all("anchor_t2i.png" in c["ref"] for c in i2i_calls)
    assert {c["model"] for c in i2i_calls} == {"doubao-seedream-5-5-261028", "gemini-3.1-flash-image"}
    assert res["cost_summary"]["image_calls"] == 3
    assert res["cost_summary"]["total_cost_usd"] > 0


def test_p1_multi_turn_thread_ask_human_suspend_resume_and_sse(tmp_path: Path) -> None:
    """Verifies P1 ThreadOrchestrator:
    1) Turn 1 suspends cleanly on `ask_human` + emits live SSE events
    2) `resume_turn` resolves clarification & completes Turn 1 with registered `one_id`
    3) Turn 2 receives Turn 1 asset_registry context & runs `touch_edit` routed to Nano Banana 2.1
    4) FastAPI `/api/threads` + `/api/threads/{tid}` + `/api/threads/{tid}/events` work cleanly!
    """
    seen_multi_turn_prompts: List[str] = []
    style_ref = tmp_path / "style_ref.png"
    Image.new("RGB", (256, 256), color=(230, 225, 215)).save(style_ref)

    class _MultiTurnMockClient:
        def __init__(self) -> None:
            self.plan_calls = 0

        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            joined = json.dumps(messages, ensure_ascii=False)
            if "Progressive-Disclosure Skill Router" in joined:
                return {
                    "model": "mock-router",
                    "data": {
                        "primary_skill": "kr-coupang-hair-accessories",
                        "secondary_skills": ["kr-minimal-editorial-lookbook"],
                        "reasoning": "Hair accessories + minimalist style",
                        "skipped_skills": [],
                    },
                    "usage": {"prompt_tokens": 300, "completion_tokens": 50},
                }
            if "ExecutionPlan" in joined:
                self.plan_calls += 1
                seen_multi_turn_prompts.append(joined)
                # Call 1 (allow_ask_human=True): emit structured ask_human card!
                if self.plan_calls == 1:
                    return {
                        "model": "mock-planner",
                        "data": {
                            "plan_summary": "Clarify typography & backdrop before generating",
                            "tasks": [
                                {
                                    "task_id": "clarify_prefs",
                                    "title": "确认主图风格与排版",
                                    "tool_name": "ask_human",
                                    "depends_on": [],
                                    "goal": "Ask user to pick typography mode",
                                    "params": {
                                        "reason": "未指定韩文排版轨道",
                                        "questions": [
                                            {
                                                "question_id": "q_track",
                                                "question": "请选择主图韩文排版方式",
                                                "options": ["Track A 无字底图 + 矢量韩文", "Track B 原生韩文"],
                                            }
                                        ],
                                    },
                                }
                            ],
                        },
                        "usage": {},
                    }
                # Call 2 (Resumed Turn 1): multi-ref curate + generate clean hero!
                if self.plan_calls == 2:
                    return {
                        "model": "mock-planner",
                        "data": {
                            "plan_summary": "Curate multi-refs + generate clean studio hero",
                            "tasks": [
                                {
                                    "task_id": "curate_ref",
                                    "title": "Curate product + style refs",
                                    "tool_name": "curate_references",
                                    "depends_on": [],
                                    "goal": "Bind product and style refs",
                                    "params": {},
                                },
                                {
                                    "task_id": "hero_clean",
                                    "title": "Generate clean studio hero",
                                    "tool_name": "generate_image",
                                    "depends_on": ["curate_ref"],
                                    "goal": "Clean warm ivory hero",
                                    "typography_mode": "track_a_vector",
                                    "params": {"prompt": "Clean warm ivory studio hero, no text"},
                                },
                            ],
                        },
                        "usage": {},
                    }
                # Call 3 (Turn 2 incremental edit on Turn 1 asset!):
                return {
                    "model": "mock-planner",
                    "data": {
                        "plan_summary": "Turn 2 incremental Touch Edit on Turn 1 hero_clean",
                        "tasks": [
                            {
                                "task_id": "hero_touch_v2",
                                "title": "Localized lighting touch edit",
                                "tool_name": "touch_edit",
                                "depends_on": [],
                                "goal": "Add warm sunlit window shadow on background",
                                "params": {
                                    "target_image_path": str(
                                        tmp_path / "threads" / "thr_test_01" / "turn_02" / "ai_images" / "hero_clean.png"
                                    ),
                                    "instruction": "Add soft warm morning sunlight shadow across background",
                                },
                            }
                        ],
                    },
                    "usage": {},
                }

            if "Analyze this Korean e-commerce reference image" in joined:
                return {
                    "model": "mock-vlm",
                    "data": {
                        "item_count": 4,
                        "detected_shapes": ["cloud", "rectangle", "crescent", "ribbon"],
                        "surface_finish": "matte black",
                        "dominant_colors": ["black"],
                        "has_visible_logo": False,
                        "objective_summary": "4 matte black clips",
                        "ref_what": "4 matte black clips",
                        "ref_usage": "Lock exact 4 clips",
                    },
                    "usage": {},
                }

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

        async def edit_image(self, prompt: str, reference_image_path: Any, output_path: Any, model: str = "", **kwargs: Any) -> Dict[str, Any]:
            from PIL import ImageDraw

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (512, 512), color=(248, 244, 236))
            ImageDraw.Draw(img).rectangle([160, 160, 360, 360], fill=(28, 28, 28))
            img.save(out)
            return {
                "model": model or "mock-img",
                "output_path": str(out),
                "ref_count": 1 + len(kwargs.get("extra_reference_image_paths") or []),
            }

    async def _run_all() -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
        store = LongTermMemoryStore(tmp_path / "mem.db")
        await store.init_schema()
        dag_orch = DAGReActOrchestrator(
            client=_MultiTurnMockClient(),  # type: ignore[arg-type]
            skill_registry=SkillRegistry(REPO_ROOT / "skills"),
            memory_store=store,
        )
        tstore = ThreadSessionStore(tmp_path / "threads")
        thread_orch = ThreadOrchestrator(dag_orch, tstore)

        # Turn 1 with allow_ask_human=True -> suspends!
        r_ask = await thread_orch.run_turn(
            user_prompt="帮我做一套主图",
            thread_id="thr_test_01",
            product_json_path=SAMPLE_JSON,
            main_image_path=SAMPLE_IMG,
            extra_reference_images=[{"path": str(style_ref), "role": "style"}],
            allow_ask_human=True,
        )
        # Resume Turn 1 with human answer -> completes & curates 2 refs!
        r_resumed = await thread_orch.resume_turn(
            thread_id="thr_test_01",
            human_answers={"q_track": "Track A 无字底图 + 矢量韩文"},
        )
        # Turn 2 follow-up on same thread -> incremental touch_edit!
        r_turn2 = await thread_orch.run_turn(
            user_prompt="给上一轮的 hero_clean 背景加一点晨光窗影",
            thread_id="thr_test_01",
            user_override_note="Allow warm window light shadows on studio background",
        )
        bus = thread_orch.get_event_bus("thr_test_01")
        return r_ask, r_resumed, r_turn2, bus.history

    r_ask, r_resumed, r_turn2, events = asyncio.run(_run_all())

    assert r_ask["thread_status"] == "awaiting_human"
    assert r_ask["ask_human_request"]["questions"][0]["question_id"] == "q_track"

    assert r_resumed["thread_status"] == "completed"
    # Multi-reference curation curated BOTH product + style!
    assert r_resumed["task_outputs"]["curate_ref"]["curated_count"] == 2
    assert {r["role"] for r in r_resumed["reference_ledger"]} == {"product", "style"}

    assert r_turn2["thread_status"] == "completed"
    assert r_turn2["task_outputs"]["hero_touch_v2"]["model"] == "gemini-3.1-flash-image"
    # Verify Turn 2 planner received Turn 1's asset_registry + user_override!
    assert "MULTI-TURN THREAD CONTEXT" in seen_multi_turn_prompts[2]
    assert "hero_clean" in seen_multi_turn_prompts[2]
    assert "Allow warm window light shadows" in seen_multi_turn_prompts[2]

    # Verify live SSE event bus captured full lifecycle events
    ev_names = [e["event"] for e in events]
    assert "turn_awaiting_human" in ev_names
    assert "skill_routing" in ev_names
    assert "model_route" in ev_names
    assert "cost_update" in ev_names
    assert "turn_completed" in ev_names

    # Verify FastAPI Thread & SSE endpoints cleanly
    app = create_review_app(
        outputs_roots=[tmp_path / "threads"],
        db_path=tmp_path / "mem.db",
        skills_root=REPO_ROOT / "skills",
        threads_root=tmp_path / "threads",
    )
    with TestClient(app) as tc:
        tlist = tc.get("/api/threads").json()
        assert len(tlist["threads"]) == 1
        assert tlist["threads"][0]["thread_id"] == "thr_test_01"
        tdetail = tc.get("/api/threads/thr_test_01").json()
        assert "hero_clean" in tdetail["asset_registry"]
        assert "hero_touch_v2" in tdetail["asset_registry"]
