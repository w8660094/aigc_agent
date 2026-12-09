from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import httpx
from fastapi.testclient import TestClient
from PIL import Image

from aigc_agent.judge.text_eval_suite import COUPANG_SAMPLE_FACTS
from aigc_agent.memory.session import ThreadSessionStore
from aigc_agent.memory.store import LongTermMemoryStore, WorkingMemory
from aigc_agent.orchestrator import DAGReActOrchestrator, ThreadOrchestrator
from aigc_agent.planner import ExecutionPlan, PlanTask, ReActRepairDecision
from aigc_agent.review_console import create_review_app
from aigc_agent.schemas import CriticVerdict, EvidenceFactSheet, ForbiddenClaims
from aigc_agent.sop.skill_engine import SkillPolicyGuard, SkillRegistry
from aigc_agent.sop.spec import (
    TextTaskEvalSpec,
    VideoEvalSpec,
    merge_text_specs,
    merge_video_specs,
)
from aigc_agent.tools.media_gateway import OpenLuxClient, SmallModelExecutor
from aigc_agent.tools.registry import UnifiedToolRegistry
from aigc_agent.tools.vector_layout import render_korean_vector_overlay


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"


def _make_png_bytes(color=(245, 240, 232)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_bug1_small_model_tool_calls_invoke_on_real_executor(tmp_path: Path) -> None:
    """BUG 1: SmallModelExecutor exposes .invoke(), not .call(). Verify registry dispatches cleanly."""

    class _InvokeOnlyExecutor:
        def __init__(self) -> None:
            self.calls: List[tuple] = []

        async def invoke(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
            self.calls.append((endpoint, payload))
            return {"ok": True, "endpoint": endpoint, "payload": payload}

    assert hasattr(SmallModelExecutor, "invoke")

    exec_obj = _InvokeOnlyExecutor()
    reg_skills = SkillRegistry(REPO_ROOT / "skills")
    guard = SkillPolicyGuard(reg_skills.get("kr-minimal-editorial-lookbook"))
    wm = WorkingMemory(
        fact_sheet=EvidenceFactSheet(
            product_key="test:bug1",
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
        source_one_id="src_1",
        lineage=[],
        semantic_memories=[],
        episodic_cases={"positive": [], "negative": []},
        small_model_executor=exec_obj,  # type: ignore[arg-type]
    )
    tool_reg.register_small_model_tool(
        tool_name="bg_matte_cutout",
        model_name="birefnet-v2",
        description="Foreground matte extraction",
    )

    res = asyncio.run(tool_reg.invoke("bg_matte_cutout", {"image_path": "a.png"}))
    assert res["ok"] is True
    assert res["endpoint"] == "birefnet-v2"
    assert len(exec_obj.calls) == 1


def test_bug2_video_fallback_routes_wan_primary_to_wan_endpoint(tmp_path: Path, monkeypatch) -> None:
    """BUG 2: Passing a wan* primary_model must dispatch to generate_video_wan_i2v, not Seedance."""
    client = OpenLuxClient(api_key="test-key")
    called: List[tuple] = []

    async def _fake_seedance(prompt: str, start_frame_path, output_path, model: str, **kwargs):
        called.append(("seedance", model))
        Path(output_path).write_bytes(b"mp4-seedance")
        return {"path": str(output_path), "model": model, "task_id": "s1"}

    async def _fake_wan(prompt: str, start_frame_path, output_path, model: str, **kwargs):
        called.append(("wan_i2v", model))
        Path(output_path).write_bytes(b"mp4-wan")
        return {"path": str(output_path), "model": model, "task_id": "w1"}

    monkeypatch.setattr(client, "generate_video_seedance", _fake_seedance)
    monkeypatch.setattr(client, "generate_video_wan_i2v", _fake_wan)

    frame = tmp_path / "frame.png"
    frame.write_bytes(_make_png_bytes())
    out_mp4 = tmp_path / "out.mp4"

    res = asyncio.run(
        client.generate_video_with_fallback(
            prompt="Subtle studio turntable",
            start_frame_path=frame,
            output_path=out_mp4,
            primary_model="wan2.6-i2v",
        )
    )
    assert res["model"] == "wan2.6-i2v"
    assert called == [("wan_i2v", "wan2.6-i2v")]

    # Seedance primary still routes to seedance first
    called.clear()
    res2 = asyncio.run(
        client.generate_video_with_fallback(
            prompt="Subtle studio turntable",
            start_frame_path=frame,
            output_path=out_mp4,
            primary_model="doubao-seedance-2-5-flash-261115",
        )
    )
    assert res2["model"] == "doubao-seedance-2-5-flash-261115"
    assert called == [("seedance", "doubao-seedance-2-5-flash-261115")]


def test_bug3_openai_image_endpoints_honor_aspect_ratio(tmp_path: Path, monkeypatch) -> None:
    """BUG 3: OpenAI-compatible generate_image and edit_image must map aspect_ratio to non-square size."""
    assert OpenLuxClient._aspect_ratio_to_openai_size("16:9") == "1536x1024"
    assert OpenLuxClient._aspect_ratio_to_openai_size("4:3") == "1536x1024"
    assert OpenLuxClient._aspect_ratio_to_openai_size("9:16") == "1024x1536"
    assert OpenLuxClient._aspect_ratio_to_openai_size("3:4") == "1024x1536"
    assert OpenLuxClient._aspect_ratio_to_openai_size("1:1") == "1024x1024"

    b64_png = base64.b64encode(_make_png_bytes()).decode("ascii")
    captured_requests: List[Dict[str, Any]] = []

    async def _fake_post(self, url: str, **kwargs):
        captured_requests.append({"url": url, "json": kwargs.get("json"), "data": kwargs.get("data")})
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {"data": [{"b64_json": b64_png}]}
        return resp

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    client = OpenLuxClient(api_key="test-key")

    out_gen = tmp_path / "gen_16_9.png"
    asyncio.run(
        client.generate_image(
            prompt="Wide editorial banner",
            output_path=out_gen,
            model="gpt-image-1.5",
            aspect_ratio="16:9",
        )
    )
    assert captured_requests[-1]["json"]["size"] == "1536x1024"

    ref = tmp_path / "ref.png"
    ref.write_bytes(_make_png_bytes())
    out_edit = tmp_path / "edit_9_16.png"
    asyncio.run(
        client.edit_image(
            prompt="Vertical detail cut",
            reference_image_path=ref,
            output_path=out_edit,
            model="gpt-image-1.5",
            aspect_ratio="9:16",
        )
    )
    assert captured_requests[-1]["data"]["size"] == "1024x1536"


def test_bug4_and_bug5_video_repair_no_image_crash_and_no_wasted_final_decide_repair(tmp_path: Path) -> None:
    """BUG 4 & BUG 5:
    - Video failures never dispatch image-only surgical_edit/vector overlay on .mp4 files.
    - When remaining == 0, orchestrator skips calling decide_repair (no wasted LLM call).
    - Episodic memory records accurate task_type ('video'), not hardcoded 'image'.
    """
    mem_db = tmp_path / "mem.db"
    mem = LongTermMemoryStore(mem_db)
    asyncio.run(mem.init_schema())
    skills = SkillRegistry(REPO_ROOT / "skills")
    orch = DAGReActOrchestrator(
        client=MagicMock(),
        skill_registry=skills,
        memory_store=mem,
        image_model="gpt-image-1.5",
    )

    decide_calls = 0
    video_prompts: List[str] = []

    async def _fake_decide_repair(**kwargs) -> ReActRepairDecision:
        nonlocal decide_calls
        decide_calls += 1
        # Adversarially return surgical_edit even for a video task (Bug 4 trigger!)
        return ReActRepairDecision(
            thought="testing video guard",
            action="surgical_edit",
            reason="adversarial image edit suggestion on mp4",
            refined_params={},
        )

    async def _fake_video_judge(**kwargs):
        fake_res = MagicMock()
        fake_res.probe.model_dump.return_value = {"duration_sec": 5.0, "has_audio": False}
        fake_res.contact_sheet_path = ""
        fake_res.drift_metrics = {"min_similarity": 0.62}
        fake_res.vetoed_by = "video_identity_drift"
        fake_res.rubric = None
        fake_res.to_critic_verdict.return_value = CriticVerdict(
            target="video",
            passed=False,
            score=0.55,
            failure_codes=["VIDEO_PRODUCT_IDENTITY_DRIFT"],
            suggested_fix="Keep camera locked on the matte black hair clip without morphing.",
        )
        return fake_res

    orch.react_decider.decide_repair = _fake_decide_repair  # type: ignore[method-assign]
    orch.video_auto_judge.evaluate_video = _fake_video_judge  # type: ignore[method-assign]

    orig_invoke = UnifiedToolRegistry.invoke

    async def _patched_invoke(self, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "generate_video":
            video_prompts.append(str(params.get("prompt", "")))
            mp4_path = self.output_dir / f"{params.get('output_name', 'vid')}.mp4"
            mp4_path.parent.mkdir(parents=True, exist_ok=True)
            mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            self.costs.record_video(params.get("output_name", "vid"), "doubao-seedance-2-5-flash-261115", self.model_router)
            return {"path": str(mp4_path), "model": "doubao-seedance-2-5-flash-261115", "one_id": "v1"}
        if tool_name in ("semantic_ocr_text_edit", "render_vector_overlay"):
            raise AssertionError(f"Image-only tool '{tool_name}' must never be called on a video!")
        return await orig_invoke(self, tool_name, params)

    UnifiedToolRegistry.invoke = _patched_invoke  # type: ignore[method-assign]
    try:
        frame = tmp_path / "start.png"
        frame.write_bytes(_make_png_bytes())
        plan = ExecutionPlan(
            plan_summary="Offline video self-repair regression test",
            tasks=[
                PlanTask(
                    task_id="vid_1",
                    title="Showcase video",
                    tool_name="generate_video",
                    goal="Generate short showcase video",
                    params={
                        "prompt": "Slow turntable reveal",
                        "start_frame_path": str(frame),
                        "output_name": "vid_1",
                    },
                )
            ],
        )
        res = asyncio.run(
            orch.execute_complex_prompt(
                user_prompt="Generate a short showcase video",
                product_json_path=SAMPLE_JSON,
                main_image_path=frame,
                output_dir=tmp_path / "run_vid",
                prebuilt_plan=plan,
                enable_progressive_routing=False,
            )
        )
    finally:
        UnifiedToolRegistry.invoke = orig_invoke  # type: ignore[method-assign]

    assert res["needs_human_review"] is True
    # Final failed attempt (remaining == 0) must NOT waste an LLM call to decide_repair
    assert len(video_prompts) >= 2
    assert decide_calls == len(video_prompts) - 1
    assert "VIDEO FIX FROM CRITIC:" in video_prompts[1]

    # Verify episodic memory recorded task_type == 'video'
    fact_data = json.loads((tmp_path / "run_vid" / "evidence_fact_sheet.json").read_text(encoding="utf-8"))
    cases = asyncio.run(mem.recall_episodic_cases(category_leaf=fact_data["category_leaf"], limit_each=5))
    all_cases = cases.get("positive", []) + cases.get("negative", [])
    assert any(c.task_type == "video" for c in all_cases)


def test_bug6_review_console_blocks_sibling_prefix_and_vector_rerender_traversal(tmp_path: Path) -> None:
    """BUG 6: Path traversal via sibling prefix (/sku_1 -> /sku_10) and vector_rerender base_image_rel must be blocked."""
    tmp_skills = tmp_path / "skills"
    shutil.copytree(REPO_ROOT / "skills", tmp_skills)
    out_root = tmp_path / "outputs"

    sku1 = out_root / "sku_1"
    sku10 = out_root / "sku_10"
    (sku1 / "ai_images").mkdir(parents=True)
    sku10.mkdir(parents=True)

    (sku1 / "ai_fields.json").write_text(json.dumps({"product_key": "k1"}), encoding="utf-8")
    (sku1 / "ai_images" / "hero.png").write_bytes(_make_png_bytes())
    (sku10 / "secret.txt").write_text("TOP_SECRET_DATA", encoding="utf-8")
    (sku10 / "secret.png").write_bytes(_make_png_bytes())

    app = create_review_app(
        outputs_roots=[out_root],
        db_path=tmp_path / "mem.db",
        skills_root=tmp_skills,
    )
    with TestClient(app) as client:
        # Legitimate asset inside sku_1 succeeds
        r_ok = client.get("/api/skus/sku_1/asset/ai_images/hero.png")
        assert r_ok.status_code == 200

        # Sibling-prefix traversal into sku_10 must be rejected (404)
        r_trav = client.get("/api/skus/sku_1/asset/%2e%2e/sku_10/secret.txt")
        assert r_trav.status_code == 404
        assert "TOP_SECRET_DATA" not in r_trav.text

        # vector-rerender base_image_rel outside run_dir must be rejected (400)
        r_vec = client.post(
            "/api/skus/sku_1/vector-rerender",
            json={
                "headline_ko": "테스트",
                "subheadline_ko": "",
                "base_image_rel": "../sku_10/secret.png",
            },
        )
        assert r_vec.status_code == 400


def test_bug7_sop_merge_clamps_inverted_bounds_and_vector_layout_normalizes_position(tmp_path: Path) -> None:
    """BUG 7: Conflicting SOP bounds clamp min<=max; vector_layout normalizes top_left and empty subheadline."""
    t_a = TextTaskEvalSpec(min_chars=50, max_chars=100, min_items=5, max_items=6)
    t_b = TextTaskEvalSpec(min_chars=10, max_chars=40, min_items=1, max_items=3)
    t_merged = merge_text_specs(t_a, t_b)
    assert t_merged.min_chars is not None and t_merged.max_chars is not None
    assert t_merged.min_chars <= t_merged.max_chars
    assert t_merged.max_chars == 40
    assert t_merged.min_items is not None and t_merged.max_items is not None
    assert t_merged.min_items <= t_merged.max_items
    assert t_merged.max_items == 3

    v_a = VideoEvalSpec(min_duration_sec=10.0, max_duration_sec=15.0)
    v_b = VideoEvalSpec(min_duration_sec=3.0, max_duration_sec=8.0)
    v_merged = merge_video_specs(v_a, v_b)
    assert v_merged.min_duration_sec is not None and v_merged.max_duration_sec is not None
    assert v_merged.min_duration_sec <= v_merged.max_duration_sec
    assert v_merged.max_duration_sec == 8.0

    # vector_layout underscore normalization & empty subheadline
    base_img = tmp_path / "clean.png"
    base_img.write_bytes(_make_png_bytes())
    out_img = tmp_path / "overlay.png"
    res = render_korean_vector_overlay(
        base_image_path=base_img,
        output_path=out_img,
        headline_ko="매트 블랙 헤어핀",
        subheadline_ko="",
        position="top_left",
    )
    assert out_img.exists()
    assert res["chosen_corner"] in ("top-left", "top-right", "bottom-left", "bottom-right")
    assert "_" not in res["chosen_corner"]

    # Fixture key aligned with EvidenceFactSheet
    assert "attributes" in COUPANG_SAMPLE_FACTS
    assert "attributes_verified" not in COUPANG_SAMPLE_FACTS


def test_bug8_thread_orchestrator_forwards_personalization_and_classifies_video_assets(tmp_path: Path) -> None:
    """BUG 8: ThreadOrchestrator.run_turn forwards personalization kwargs and tags .mp4 assets as kind='video'."""
    captured_kwargs: Dict[str, Any] = {}

    class _StubOrch:
        async def execute_complex_prompt(self, **kwargs) -> Dict[str, Any]:
            captured_kwargs.update(kwargs)
            return {
                "status": "completed",
                "product_key": "coupang:test:8",
                "task_outputs": {
                    "vid_node": {"path": str(tmp_path / "clip.mp4"), "one_id": "clip_01"},
                    "img_node": {"path": str(tmp_path / "hero.png"), "one_id": "hero_01"},
                },
                "costs": {"total_cost_usd": 0.05},
            }

    store = ThreadSessionStore(tmp_path / "threads")
    thread_orch = ThreadOrchestrator(orchestrator=_StubOrch(), session_store=store)  # type: ignore[arg-type]

    res = asyncio.run(
        thread_orch.run_turn(
            user_prompt="Make a personalized showcase video",
            user_context={"user_id": "u-99", "recent_clicks": ["매트 헤어핀"]},
            target_segment_id="office_commuter",
            enable_item_understanding=True,
            enable_user_profiling=True,
        )
    )
    assert captured_kwargs["user_context"] == {"user_id": "u-99", "recent_clicks": ["매트 헤어핀"]}
    assert captured_kwargs["target_segment_id"] == "office_commuter"
    assert captured_kwargs["enable_item_understanding"] is True
    assert captured_kwargs["enable_user_profiling"] is True

    state = store.load(res["thread_id"])
    assert state.asset_registry["vid_node"].kind == "video"
    assert state.asset_registry["img_node"].kind == "image"
