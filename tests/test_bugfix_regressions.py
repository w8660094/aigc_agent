from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.judge.text_eval_suite import COUPANG_SAMPLE_FACTS
from public_agent.memory.session import ThreadSessionStore
from public_agent.memory.store import LongTermMemoryStore, WorkingMemory
from public_agent.orchestrator import DAGReActOrchestrator, ThreadOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask, ReActRepairDecision
from public_agent.review_console import create_review_app
from public_agent.schemas import CriticVerdict, EvidenceFactSheet, ForbiddenClaims
from public_agent.sop.skill_engine import SkillPolicyGuard, SkillRegistry
from public_agent.sop.spec import (
    TextTaskEvalSpec,
    VideoEvalSpec,
    merge_text_specs,
    merge_video_specs,
)
from public_agent.tools.media_gateway import OpenLuxClient, SmallModelExecutor
from public_agent.tools.registry import UnifiedToolRegistry
from public_agent.tools.vector_layout import render_korean_vector_overlay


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
        return httpx.Response(
            200,
            json={"data": [{"b64_json": b64_png}]},
            request=httpx.Request("POST", url),
        )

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
    from public_agent.judge.video_judge import VideoAutoJudgeResult, VideoProbeInfo
    from public_agent.schemas import CriticIssue

    mem_db = tmp_path / "mem.db"
    mem = LongTermMemoryStore(mem_db)
    asyncio.run(mem.init_schema())
    skills = SkillRegistry(REPO_ROOT / "skills")
    orch = DAGReActOrchestrator(
        client=OpenLuxClient(api_key="test-key"),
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

    async def _fake_video_judge(**kwargs) -> VideoAutoJudgeResult:
        return VideoAutoJudgeResult(
            archetype="product_loop",
            passed=False,
            score=0.55,
            probe=VideoProbeInfo(exists=True, file_size_bytes=1024, duration_sec=5.0, width=720, height=720, has_audio=False),
            contact_sheet_path="",
            drift_metrics={"min_sim": 0.62},
            vetoed_by=["op_video_frames_and_drift_guard"],
            issues=[
                CriticIssue(
                    code="VIDEO_PRODUCT_IDENTITY_DRIFT",
                    severity="blocker",
                    field="temporal_drift",
                    message="Product drifted across frames.",
                )
            ],
            suggested_fix="Keep camera locked on the matte black hair clip without morphing.",
        )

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



def test_round2_empty_fallback_models_and_json_extract_and_comfy_safe_sub(tmp_path: Path, monkeypatch) -> None:
    """Round 2:
    - fallback_models=[] MUST NOT silently fall back to default models during single-model probing.
    - extract_json_object handles multiple fenced blocks & trailing braces cleanly.
    - ComfyUIWorkflowExecutor._substitute_params safely preserves quotes/newlines without breaking JSON.
    """
    from public_agent.tools.media_gateway import ComfyUIWorkflowExecutor, extract_json_object

    attempted_models: List[str] = []

    async def _always_fail_post(self, url: str, **kwargs):
        if kwargs.get("json"):
            attempted_models.append(str(kwargs["json"].get("model")))
        elif kwargs.get("data"):
            attempted_models.append(str(kwargs["data"].get("model")))
        raise httpx.ConnectError("simulated failure")

    monkeypatch.setattr(httpx.AsyncClient, "post", _always_fail_post)
    client = OpenLuxClient(api_key="test-key")

    try:
        asyncio.run(
            client.generate_image(
                prompt="Strict single model probe",
                output_path=tmp_path / "strict.png",
                model="only-this-model",
                fallback_models=[],
            )
        )
        raise AssertionError("Expected RuntimeError when primary fails with fallback_models=[]")
    except RuntimeError:
        pass
    assert attempted_models == ["only-this-model"]

    # Multiple fenced blocks + trailing text with braces
    raw = 'Here is result:\n```json\n{"a": 1, "b": {"c": 2}}\n```\nAnd a note {not json}\n```\nignored\n```'
    assert extract_json_object(raw) == {"a": 1, "b": {"c": 2}}

    # ComfyUI JSON-safe substitution with quotes & newlines
    tpl = {"1": {"inputs": {"text": "{{prompt}}", "seed": "{{seed}}"}}}
    res = ComfyUIWorkflowExecutor._substitute_params(tpl, {"prompt": 'Line 1 "quoted"\nLine 2', "seed": 42})
    assert res["1"]["inputs"]["text"] == 'Line 1 "quoted"\nLine 2'
    assert res["1"]["inputs"]["seed"] == 42
    assert json.loads(json.dumps(res)) == res


def test_round2_judge_no_legacy_mock_hack_cove_no_inflation_and_corrupt_image(tmp_path: Path) -> None:
    """Round 2:
    - AutoJudgeEngine rejects malformed VLM JSON missing 'rubric' (no legacy mock pass bypass!).
    - CoVe soft-contrast warning NEVER inflates archetype_execution from 2 back to 3.
    - Corrupt 0-byte image returns CORRUPT_OR_BLANK_IMAGE cleanly without crashing.
    - TextAutoJudgeEngine checks fabricated numbers even when source_facts is empty & enforces 'ja'.
    - VideoAutoJudgeEngine handles missing contact_sheet_path='' without Path('').exists() bug.
    """
    from PIL import ImageDraw
    from public_agent.judge.image_judge import AutoJudgeEngine
    from public_agent.judge.text_judge import TextAutoJudgeEngine
    from public_agent.judge.video_judge import VideoAutoJudgeEngine, VideoJudgeContext

    fs = EvidenceFactSheet(
        product_key="coupang:r2:1",
        platform="coupang",
        product_id="1",
        title_raw="매트 블랙 헤어핀",
        forbidden_claims=ForbiddenClaims(),
    )

    ref_img = tmp_path / "ref.png"
    im = Image.new("RGB", (512, 512), color=(244, 240, 234))
    ImageDraw.Draw(im).rectangle([120, 120, 380, 380], fill=(24, 24, 24))
    im.save(ref_img)

    # 1. Corrupt 0-byte file does not crash PIL
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not-a-valid-png")

    class _BadJsonVLM:
        async def chat_json(self, **kwargs):
            return {"model": "test-vlm", "data": {"passed": True, "score": 0.99}, "usage": {}}

    eng_bad = AutoJudgeEngine(_BadJsonVLM())  # type: ignore[arg-type]
    r_corrupt = asyncio.run(eng_bad.evaluate_image(ref_img, corrupt_img, fs, run_ocr_gate=False))
    assert r_corrupt.passed is False
    assert any(i.code == "CORRUPT_OR_BLANK_IMAGE" for i in r_corrupt.issues)

    # 2. Missing 'rubric' in VLM response MUST fail with INVALID_JUDGE_RUBRIC_JSON (no legacy bypass!)
    r_missing = asyncio.run(eng_bad.evaluate_image(ref_img, ref_img, fs, run_ocr_gate=False))
    assert r_missing.passed is False
    assert r_missing.score == 0.0
    assert any(i.code == "INVALID_JUDGE_RUBRIC_JSON" for i in r_missing.issues)

    # 3. CoVe: callout 1 fails (drops archetype_execution to 2), callout 2 has soft contrast -> must stay <= 2!
    class _CoVeVLM:
        async def chat_json(self, **kwargs):
            return {
                "model": "test-vlm",
                "data": {
                    "rubric": {
                        "subject_fidelity": 5,
                        "archetype_execution": 4,
                        "layout_and_composition": 5,
                        "cleanliness_and_zero_contamination": 5,
                        "commercial_polish": 5,
                    },
                    "callout_checks": [
                        {
                            "label": "callout_1",
                            "dot_touches_product_surface": False,
                            "dot_at_text_end_instead_of_product": False,
                            "dot_high_contrast": True,
                            "distinct_target": True,
                        },
                        {
                            "label": "callout_2",
                            "dot_touches_product_surface": True,
                            "dot_at_text_end_instead_of_product": False,
                            "dot_high_contrast": False,
                            "distinct_target": True,
                        },
                    ],
                    "issues": [],
                    "suggested_fix": "",
                },
                "usage": {},
            }

    eng_cove = AutoJudgeEngine(_CoVeVLM())  # type: ignore[arg-type]
    r_cove = asyncio.run(eng_cove.evaluate_image(ref_img, ref_img, fs, archetype="callout_tag", run_ocr_gate=False))
    assert r_cove.rubric.archetype_execution <= 2
    assert r_cove.passed is False

    # 4. TextAutoJudgeEngine: empty source_facts still catches fabricated cm/% and enforces 'ja'
    t_eng = TextAutoJudgeEngine(client=None)
    t_res = asyncio.run(
        t_eng.evaluate_text(
            task_type="title",
            generated_output="超值 50cm 99% 折扣",
            source_facts="",
            sop_spec=TextTaskEvalSpec(forbid_unverified_numbers=True),
        )
    )
    assert t_res.passed is False
    assert any(i.code == "FABRICATED_NUMERIC_SPEC" for i in t_res.issues)

    t_ja = asyncio.run(
        t_eng.evaluate_text(
            task_type="title",
            generated_output="English only title",
            source_facts="English only title",
            sop_spec=TextTaskEvalSpec(required_language="ja"),
        )
    )
    assert t_ja.passed is False
    assert any(i.code == "WRONG_LANGUAGE" for i in t_ja.issues)

    # 5. VideoAutoJudgeEngine handles missing contact_sheet_path="" cleanly
    v_eng = VideoAutoJudgeEngine(client=_BadJsonVLM())  # type: ignore[arg-type]
    v_ctx = VideoJudgeContext(
        reference_image_path=ref_img,
        video_path=tmp_path / "dummy.mp4",
        fact_sheet=fs,
        client=_BadJsonVLM(),
    )
    v_ctx.shared["contact_sheet_path"] = ""
    v_out = asyncio.run(v_eng._op_video_vlm_rubric(v_ctx))
    assert v_out.passed is False
    assert any(i.code == "MISSING_CONTACT_SHEET" for i in v_out.issues)


def test_round2_skill_policy_restrict_empty_fail_closed_and_evolver_reject_guard(tmp_path: Path) -> None:
    """Round 2:
    - Disjoint restrict-mode skills produce empty allowed_tools and FAIL CLOSED (never allow all tools!).
    - SkillSelfEvolver.reject_proposal refuses to overwrite an already-approved proposal.
    """
    from public_agent.sop.skill_engine import CompiledSkill, ToolPolicy, ToolPolicyViolation, compose_skills
    from public_agent.sop.skill_evolver import SkillSelfEvolver

    s1 = CompiledSkill(
        name="s1",
        title="S1",
        description="d1",
        tool_policy=ToolPolicy(mode="restrict", enforcement="enforce", allowed_tools=["tool_a"]),
        markdown_body="body1",
        source_path="s1/SKILL.md",
        manifest_hash="h1",
    )
    s2 = CompiledSkill(
        name="s2",
        title="S2",
        description="d2",
        tool_policy=ToolPolicy(mode="restrict", enforcement="enforce", allowed_tools=["tool_b"]),
        markdown_body="body2",
        source_path="s2/SKILL.md",
        manifest_hash="h2",
    )
    bundle = compose_skills(s1, [s2])
    assert bundle.merged_policy.mode == "restrict"
    assert bundle.merged_policy.allowed_tools == []
    guard = SkillPolicyGuard(bundle)
    try:
        guard.check_tool_call("generate_image")
        raise AssertionError("Empty restrict allowlist must fail closed!")
    except ToolPolicyViolation:
        pass

    # Evolver reject_proposal guard on already-approved proposal
    tmp_skills = tmp_path / "skills"
    shutil.copytree(REPO_ROOT / "skills", tmp_skills)
    db_path = tmp_path / "mem.db"

    async def _run_evolver():
        mem = LongTermMemoryStore(db_path)
        await mem.init_schema()
        reg = SkillRegistry(tmp_skills)
        evolver = SkillSelfEvolver(db_path, reg)
        await evolver.init_schema()
        for i in range(3):
            await mem.record_evolve_signal("kr-coupang-beauty", "HUMAN_BANNED_TERM:테스트금지어", "avoid", f"sku_{i}")
        props = await evolver.scan_and_propose(min_samples=3)
        assert len(props) == 1
        assert "crutch:id=HUMAN_BANNED_TERM:테스트금지어" in props[0].unified_diff
        await evolver.approve_proposal(props[0].proposal_id)
        try:
            await evolver.reject_proposal(props[0].proposal_id)
            raise AssertionError("reject_proposal must reject already-approved proposal!")
        except ValueError:
            pass

    asyncio.run(_run_evolver())


def test_round2_thread_store_safety_and_failed_turn_and_text_artifact_registry(tmp_path: Path) -> None:
    """Round 2:
    - ThreadSessionStore.exists() never creates directories and blocks '../' traversal.
    - ThreadOrchestrator transitions status to 'failed' on exception and registers artifact_path outputs.
    """
    store = ThreadSessionStore(tmp_path / "threads")
    assert store.exists("does_not_exist") is False
    assert not (tmp_path / "threads" / "does_not_exist").exists()
    assert store.exists("../outside") is False
    try:
        store.load("../outside")
        raise AssertionError("Expected FileNotFoundError for traversal thread_id")
    except FileNotFoundError:
        pass

    class _FailingOrch:
        async def execute_complex_prompt(self, **kwargs):
            raise RuntimeError("boom")

    t_fail = ThreadOrchestrator(orchestrator=_FailingOrch(), session_store=store)  # type: ignore[arg-type]
    try:
        asyncio.run(t_fail.run_turn(user_prompt="trigger error", thread_id="thr_err"))
        raise AssertionError("Expected RuntimeError")
    except RuntimeError:
        pass
    st_err = store.load("thr_err")
    assert st_err.status == "failed"

    class _TextArtifactOrch:
        async def execute_complex_prompt(self, **kwargs):
            return {
                "status": "completed",
                "product_key": "coupang:txt:1",
                "task_outputs": {
                    "usp_node": {"artifact_path": str(tmp_path / "text_usp.json"), "one_id": "txt_01"},
                },
                "cost_summary": {"total_cost_usd": 0.01},
            }

    t_txt = ThreadOrchestrator(orchestrator=_TextArtifactOrch(), session_store=store)  # type: ignore[arg-type]
    r_txt = asyncio.run(t_txt.run_turn(user_prompt="generate usp", thread_id="thr_txt"))
    st_txt = store.load(r_txt["thread_id"])
    assert "usp_node" in st_txt.asset_registry
    assert st_txt.asset_registry["usp_node"].kind == "artifact"


def test_round2_preread_dedup_kb_summary_strict_segment_and_rsi_knob_validation(tmp_path: Path) -> None:
    """Round 2:
    - ensure_mandatory_prereads_in_plan avoids duplicating existing 'preread_1' task_id.
    - KnowledgeBaseRegistry preserves frontmatter summary even when body is empty.
    - ItemUnderstandingResult.get_segment(..., strict=True) returns None on unknown id.
    - render_korean_vector_overlay wraps long spaceless Korean text cleanly.
    - MetaHarnessRSIProposer ignores out-of-bounds control_knob_updates without corrupting archive JSON.
    """
    from public_agent.agents.schemas import CandidateAudienceSegment, ItemUnderstandingResult
    from public_agent.harness.genome import HarnessArchive
    from public_agent.harness.rsi_proposer import MetaHarnessRSIProposer
    from public_agent.kb.store import KnowledgeBaseRegistry
    from public_agent.planner import ensure_mandatory_prereads_in_plan, topological_layers

    plan = ExecutionPlan(
        plan_summary="Collision test",
        tasks=[
            PlanTask(task_id="preread_1", title="Custom", tool_name="kb_search", goal="search", params={"query": "x"}),
            PlanTask(task_id="img_1", title="Img", tool_name="generate_image", goal="img", params={"prompt": "p"}),
        ],
    )
    fixed_plan = ensure_mandatory_prereads_in_plan(plan, {"generate_image": "references/image/prompt-rewrite.md"})
    layers = topological_layers(fixed_plan.tasks)
    assert len(layers) == 2
    assert len({t.task_id for t in fixed_plan.tasks}) == 3

    # KB summary precedence with empty body
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "empty_body.md").write_text("---\ndoc_id: g1\ntitle: EmptyBody\nsummary: Keep this summary\n---\n", encoding="utf-8")
    kb = KnowledgeBaseRegistry(kb_dir)
    doc = kb.get_doc("g1")
    assert doc is not None and doc.summary == "Keep this summary"

    # Strict segment lookup
    item = ItemUnderstandingResult(
        product_key="k",
        core_positioning="p",
        candidate_audiences=[CandidateAudienceSegment(segment_id="seg_1", label="L1", priority_rank=1)],
    )
    assert item.get_segment("unknown_seg", strict=True) is None
    assert item.get_segment("seg_1", strict=True) is not None

    # Spaceless long Korean headline wrapping
    base_img = tmp_path / "base.png"
    base_img.write_bytes(_make_png_bytes())
    out_img = tmp_path / "wrapped.png"
    vec = render_korean_vector_overlay(
        base_image_path=base_img,
        output_path=out_img,
        headline_ko="프리미엄매트블랙헤어집게핀데일리사종세트",
        subheadline_ko="",
    )
    assert out_img.exists()
    assert len(vec["text_render_data"]) >= 2

    # RSI proposer validates control_knob_updates
    runs_dir = tmp_path / "runs"
    for i in range(2):
        rdir = runs_dir / f"r{i}"
        rdir.mkdir(parents=True)
        (rdir / "orchestrator_result.json").write_text(
            json.dumps(
                {
                    "task_outputs": {"img": {"model": "m1"}},
                    "task_verdicts": {
                        "img": [{"passed": False, "score": 0.4, "issues": [{"code": "NEW_DEFECT_X", "message": "bad"}]}]
                    },
                }
            ),
            encoding="utf-8",
        )

    class _BadKnobLLM:
        async def chat_json(self, **kwargs):
            return {
                "model": "test",
                "data": {
                    "proposal_title": "Bad knob test",
                    "rationale": "testing validation",
                    "new_crutch_module": {
                        "module_id": "crutch_fix_x",
                        "category": "blueprint",
                        "title": "Fix X",
                        "content": "Always fix X cleanly.",
                        "prunable": True,
                        "applies_to_archetypes": ["hero_multi_item"],
                        "target_failure_code": "NEW_DEFECT_X",
                    },
                    "control_knob_updates": {"max_auto_corrections": 99},  # Out of bounds (le=3)!
                },
                "usage": {},
            }

    archive = HarnessArchive(tmp_path / "archive")
    archive.ensure_baseline()
    proposer = MetaHarnessRSIProposer(
        client=_BadKnobLLM(),  # type: ignore[arg-type]
        archive=archive,
        skills_root=REPO_ROOT / "skills",
        sample_product_json=SAMPLE_JSON,
        sample_image=REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg",
    )
    cand = asyncio.run(proposer.propose_additive_evolution(runs_dir, min_failure_count=2))
    assert cand is not None
    # Reload from archive must succeed cleanly and preserve valid max_auto_corrections <= 3
    reloaded = archive.load_genome(cand.genome_id)
    assert reloaded.control_knobs.max_auto_corrections <= 3



def test_round2_all_builtin_category_skills_expose_modern_tools() -> None:
    """Round 2 (caught by live E2E smoke test):
    All built-in category SKILL.md files must include KB, review, item/profile, and SOP text tools in allowed_tools.
    """
    reg = SkillRegistry(REPO_ROOT / "skills")
    required = {
        "kb_search",
        "kb_describe_table",
        "preprocess_reviews",
        "understand_item",
        "build_user_profile",
        "align_personalization_brief",
        "generate_text_artifact",
        "generate_image",
    }
    for name in (
        "core-general-visual-design",
        "kr-coupang-hair-accessories",
        "kr-coupang-beauty",
        "kr-coupang-fashion",
        "kr-coupang-home-living",
    ):
        sk = reg.get(name)
        missing = required - set(sk.tool_policy.allowed_tools)
        assert not missing, f"Skill '{name}' missing built-in tools in allowed_tools: {missing}"


def test_round3_comfyui_full_poll_and_download_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 3: ComfyUIWorkflowExecutor must submit /prompt, poll /history/{id}, and download output via /view."""
    import httpx
    from public_agent.tools.media_gateway import ComfyUIWorkflowExecutor

    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / "bg_clean.json").write_text(
        json.dumps({"1": {"inputs": {"image": "{{image_path}}"}}}),
        encoding="utf-8",
    )
    png_bytes = _make_png_bytes()
    seen_urls: list[str] = []

    class _LocalComfyTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.polls = 0

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            seen_urls.append(f"{request.method} {request.url.path}")
            if request.url.path == "/prompt":
                return httpx.Response(200, json={"prompt_id": "pid_123"})
            if request.url.path == "/history/pid_123":
                self.polls += 1
                if self.polls == 1:
                    return httpx.Response(200, json={})
                return httpx.Response(
                    200,
                    json={
                        "pid_123": {
                            "status": {"status_str": "success", "completed": True},
                            "outputs": {
                                "9": {
                                    "images": [
                                        {"filename": "clean_0001.png", "subfolder": "", "type": "output"}
                                    ]
                                }
                            },
                        }
                    },
                )
            if request.url.path == "/view":
                return httpx.Response(200, content=png_bytes, headers={"content-type": "image/png"})
            return httpx.Response(404)

    orig_client = httpx.AsyncClient

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = _LocalComfyTransport()
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _patched_client)

    out_dir = tmp_path / "comfy_out"
    executor = ComfyUIWorkflowExecutor("http://127.0.0.1:8188", wf_dir)
    res = asyncio.run(
        executor.run_workflow(
            "bg_clean",
            {"image_path": "in.png"},
            output_dir=out_dir,
            wait=True,
            poll_interval_sec=0.01,
            max_wait_sec=5.0,
        )
    )
    assert res["status"] == "completed"
    assert res["prompt_id"] == "pid_123"
    assert res["path"] and Path(res["path"]).is_file()
    assert Path(res["path"]).read_bytes() == png_bytes
    assert "POST /prompt" in seen_urls
    assert "GET /history/pid_123" in seen_urls
    assert "GET /view" in seen_urls


def test_round3_required_operators_enforced_across_all_three_judges(tmp_path: Path) -> None:
    """Round 3: SOP `required_operators` must fail-closed with MISSING_REQUIRED_JUDGE_OPERATOR in Image/Text/Video Judges."""
    from public_agent.judge.image_judge import AutoJudgeEngine
    from public_agent.judge.text_judge import TextAutoJudgeEngine
    from public_agent.judge.video_judge import VideoAutoJudgeEngine
    from public_agent.sop.spec import TextTaskEvalSpec, VideoEvalSpec, VisualEvalSpec

    class _NeverCalledClient:
        async def chat_json(self, **kwargs):
            raise AssertionError("LLM/VLM should be short-circuited or not override required_operators veto")

    # 1. TextAutoJudgeEngine
    t_judge = TextAutoJudgeEngine(_NeverCalledClient())  # type: ignore[arg-type]
    t_res = asyncio.run(
        t_judge.evaluate_text(
            task_type="title",
            generated_output="매트 블랙 헤어집게핀 4종 데일리 세트",
            source_facts={"title_raw": "매트 블랙 헤어집게핀 4종"},
            sop_spec=TextTaskEvalSpec(required_operators=["op_custom_enterprise_legal_veto"]),
        )
    )
    assert t_res.passed is False
    assert t_res.score == 0.0
    assert any(i.code == "MISSING_REQUIRED_JUDGE_OPERATOR" for i in t_res.issues)

    # 2. Image AutoJudgeEngine
    img = tmp_path / "img.png"
    img.write_bytes(_make_png_bytes())
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, img)
    i_judge = AutoJudgeEngine(_NeverCalledClient())  # type: ignore[arg-type]
    i_res = asyncio.run(
        i_judge.evaluate_image(
            reference_image_path=img,
            generated_image_path=img,
            fact_sheet=fact_sheet,
            archetype="hero_multi_item",
            run_ocr_gate=False,
            sop_visual_spec=VisualEvalSpec(required_operators=["op_visual_brand_watermark_guard"]),
        )
    )
    assert i_res.passed is False
    assert i_res.score == 0.0
    assert any(i.code == "MISSING_REQUIRED_JUDGE_OPERATOR" for i in i_res.issues)

    # 3. VideoAutoJudgeEngine (offline synthetic mp4 via ffmpeg)
    import subprocess
    from public_agent.judge.video_critic import get_ffmpeg_binary

    mp4 = tmp_path / "silent.mp4"
    subprocess.run(
        [
            get_ffmpeg_binary(),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=ivory:s=256x256:d=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    v_judge = VideoAutoJudgeEngine(_NeverCalledClient())  # type: ignore[arg-type]
    v_res = asyncio.run(
        v_judge.evaluate_video(
            reference_image_path=img,
            video_path=mp4,
            fact_sheet=fact_sheet,
            archetype="product_loop",
            sop_video_spec=VideoEvalSpec(required_operators=["op_video_logo_guard"]),
            work_dir=tmp_path / "vid_qa",
        )
    )
    assert v_res.passed is False
    assert v_res.score == 0.0
    assert any(i.code == "MISSING_REQUIRED_JUDGE_OPERATOR" for i in v_res.issues)


def test_round3_judge_and_ocr_cost_accumulator_metering(tmp_path: Path) -> None:
    """Round 3: AutoJudgeEngine, TextAutoJudgeEngine, and vlm_semantic_ocr must record LLM spend into CostAccumulator."""
    from public_agent.judge.critics import vlm_semantic_ocr
    from public_agent.judge.image_judge import AutoJudgeEngine
    from public_agent.judge.text_judge import TextAutoJudgeEngine
    from public_agent.sop.spec import TextTaskEvalSpec
    from public_agent.tools.model_router import CostAccumulator, ModelCatalogRouter

    class _MeteredClient:
        async def chat_json(self, **kwargs):
            sys_msg = str((kwargs.get("messages") or [{}])[0].get("content", ""))
            if "OCR" in sys_msg:
                return {
                    "model": "gemini-3.1-pro-preview",
                    "data": {"regions": [{"text": "무광 블랙", "position_description": "top-left"}]},
                    "usage": {"prompt_tokens": 500, "completion_tokens": 100},
                }
            if "Text Auto-Judge" in sys_msg:
                return {
                    "model": "gemini-3.1-pro-preview",
                    "data": {
                        "fact_grounding": 5,
                        "sop_adherence": 5,
                        "distinctiveness_and_info_density": 4,
                        "tone_and_fluency": 5,
                        "conciseness_and_clarity": 5,
                        "semantic_vetoes_triggered": [],
                        "defects": [],
                        "overall_comment": "clean",
                    },
                    "usage": {"prompt_tokens": 600, "completion_tokens": 150},
                }
            return {
                "model": "gemini-3.1-pro-preview",
                "data": {
                    "subject_fidelity": 5,
                    "archetype_execution": 5,
                    "layout_and_composition": 5,
                    "cleanliness_and_zero_contamination": 5,
                    "commercial_polish": 5,
                    "issues": [],
                    "suggested_fix": "",
                },
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            }

    client = _MeteredClient()
    router = ModelCatalogRouter()
    costs = CostAccumulator()
    img = tmp_path / "img.png"
    img.write_bytes(_make_png_bytes())
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, img)

    asyncio.run(vlm_semantic_ocr(client, img, cost_accumulator=costs, model_router=router))  # type: ignore[arg-type]
    asyncio.run(
        TextAutoJudgeEngine(client).evaluate_text(  # type: ignore[arg-type]
            task_type="title",
            generated_output="매트 블랙 헤어집게핀 4종 데일리 세트",
            source_facts={"title_raw": "매트 블랙 헤어집게핀 4종"},
            sop_spec=TextTaskEvalSpec(required_language="ko"),
            cost_accumulator=costs,
            model_router=router,
        )
    )
    asyncio.run(
        AutoJudgeEngine(client).evaluate_image(  # type: ignore[arg-type]
            reference_image_path=img,
            generated_image_path=img,
            fact_sheet=fact_sheet,
            archetype="hero_multi_item",
            run_ocr_gate=False,
            cost_accumulator=costs,
            model_router=router,
        )
    )

    assert costs.llm_calls == 3
    assert costs.total_cost_usd > 0.0
    phases = {b["phase"] for b in costs.breakdown}
    assert "vlm_semantic_ocr" in phases
    assert "text_judge_title" in phases
    assert "image_judge_hero_multi_item" in phases


def test_round3_copy_fields_real_file_and_forbid_text_mode(tmp_path: Path) -> None:
    """Round 3: generate_korean_copy writes copy_fields.json matching LineageNode (not dangling ai_fields.json),
    and typography_mode='none' sets forbid_text=True on AutoJudgeEngine."""
    from public_agent.memory.store import LongTermMemoryStore
    from public_agent.orchestrator import DAGReActOrchestrator
    from public_agent.planner import ExecutionPlan, PlanTask

    seen_forbid_flags: list[bool] = []

    class _Client:
        async def chat_json(self, **kwargs):
            return {
                "model": "gemini-3.1-pro-preview",
                "data": {
                    "platform": "coupang",
                    "product_id": "6561756988",
                    "ai_title_ko": "엑스비지 무광 집게핀 4종 세트 블랙 데일리 머리핀",
                    "ai_title_zh": "엑스비지 哑光抓夹4件套 黑色日常发夹",
                    "ai_summary_ko": "무광 마감의 블랙 플라스틱 집게핀 4종 세트예요.",
                    "ai_selling_points_ko": [
                        "무광 블랙 마감으로 단정한 인상을 줘요.",
                        "서로 다른 4가지 디자인이 한 세트로 구성되어 있어요.",
                        "플라스틱 소재로 일상 스타일링에 활용하기 좋아요.",
                    ],
                    "ai_video_script_15s_ko": {"duration_sec": 15, "aspect": "1:1", "scenes": [], "note": ""},
                    "ai_hero_headline_ko": "무광 블랙 집게핀 4종",
                    "ai_hero_subheadline_ko": "데일리 4가지 디자인",
                    "missing_data_guard_notes_ko": [],
                },
                "usage": {"prompt_tokens": 100, "completion_tokens": 100},
            }

        async def edit_image(self, prompt: str, reference_image_path, output_path, **kwargs):
            Path(output_path).write_bytes(_make_png_bytes())
            return {"model": "gemini-3-pro-image-preview", "path": str(output_path)}

    ref_img = tmp_path / "ref.png"
    ref_img.write_bytes(_make_png_bytes())
    mem = LongTermMemoryStore(tmp_path / "mem.db")
    orch = DAGReActOrchestrator(
        client=_Client(),  # type: ignore[arg-type]
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=mem,
    )

    orig_eval = orch.auto_judge.evaluate_image

    async def _spy_eval(*args, **kwargs):
        seen_forbid_flags.append(bool(kwargs.get("forbid_text")))
        # Return passing AutoJudgeResult without calling VLM
        from public_agent.judge.image_judge import AutoJudgeResult, DeterministicImageChecks, RubricScores

        return AutoJudgeResult(
            archetype=kwargs.get("archetype", "hero_multi_item"),
            passed=True,
            score=0.95,
            deterministic=DeterministicImageChecks(),
            rubric=RubricScores(
                subject_fidelity=5,
                archetype_execution=5,
                layout_and_composition=5,
                cleanliness_and_zero_contamination=5,
                commercial_polish=5,
            ),
        )

    orch.auto_judge.evaluate_image = _spy_eval  # type: ignore[method-assign]
    plan = ExecutionPlan(
        plan_summary="Copy + textless image test",
        tasks=[
            PlanTask(task_id="copy", title="Korean Copy", goal="copy", tool_name="generate_korean_copy", params={}),
            PlanTask(
                task_id="clean_img",
                title="Clean Studio Image",
                goal="clean product scene without any text",
                tool_name="generate_image",
                typography_mode="none",
                params={"prompt": "clean marble scene, zero text"},
            ),
        ],
    )
    out_dir = tmp_path / "out"
    res = asyncio.run(
        orch.execute_complex_prompt(
            user_prompt="Generate copy and a textless studio shot",
            product_json_path=SAMPLE_JSON,
            main_image_path=ref_img,
            output_dir=out_dir,
            prebuilt_plan=plan,
            enable_progressive_routing=False,
        )
    )
    assert res["status"] == "completed"
    copy_file = out_dir / "copy_fields.json"
    assert copy_file.is_file()
    assert not (out_dir / "ai_fields.json").exists()
    lineage = json.loads((out_dir / "lineage.json").read_text(encoding="utf-8"))
    copy_nodes = [n for n in lineage if n["operation_type"] == "generate_korean_copy"]
    assert len(copy_nodes) == 1 and copy_nodes[0]["artifact_path"] == str(copy_file)
    assert seen_forbid_flags == [True]


def test_round3_l1_safety_errors_surfaced_evolver_fresh_db_and_batch_traversal(tmp_path: Path) -> None:
    """Round 3:
    1) L1 safety/watermark operator surfaces microservice errors explicitly (warning vs fail-closed blocker).
    2) SkillSelfEvolver.scan_and_propose() works on a brand-new SQLite DB without prior LongTermMemoryStore init.
    3) AsyncBatchRunner rejects path-traversal sku_id values.
    """
    from public_agent.batch_runner import AsyncBatchRunner, BatchSKUItem
    from public_agent.judge.l1_operators import make_visual_safety_and_watermark_operator
    from public_agent.judge.operators import JudgeExecutionContext
    from public_agent.sop.skill_evolver import SkillSelfEvolver

    class _FailingSmallModel:
        async def invoke(self, model_name: str, payload: dict):
            raise RuntimeError(f"endpoint {model_name} unreachable")

    img = tmp_path / "img.png"
    img.write_bytes(_make_png_bytes())
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, img)
    ctx = JudgeExecutionContext(
        reference_image_path=img,
        generated_image_path=img,
        fact_sheet=fact_sheet,
    )

    # Default fail-open: emits warnings, does not veto
    _, h_open = make_visual_safety_and_watermark_operator(
        small_model_executor=_FailingSmallModel(),  # type: ignore[arg-type]
        fail_closed_on_error=False,
    )
    out_open = asyncio.run(h_open(ctx))
    assert out_open.passed is True
    assert {i.code for i in out_open.issues} == {"L1_NSFW_SERVICE_ERROR", "L1_WATERMARK_SERVICE_ERROR"}
    assert all(i.severity == "warning" for i in out_open.issues)

    # Strict fail-closed: emits blockers and triggers veto
    _, h_closed = make_visual_safety_and_watermark_operator(
        small_model_executor=_FailingSmallModel(),  # type: ignore[arg-type]
        fail_closed_on_error=True,
    )
    out_closed = asyncio.run(h_closed(ctx))
    assert out_closed.passed is False
    assert out_closed.veto_triggered is True
    assert all(i.severity == "blocker" for i in out_closed.issues)

    # Fresh DB scan_and_propose must not crash with `no such table: skill_evolve_signals`
    evolver = SkillSelfEvolver(tmp_path / "brand_new_dir" / "fresh.db", SkillRegistry(REPO_ROOT / "skills"))
    proposals = asyncio.run(evolver.scan_and_propose())
    assert proposals == []

    # AsyncBatchRunner rejects unsafe traversal sku_id
    class _GuardRuntime:
        async def run_product_enrichment(self, *args, **kwargs):
            raise AssertionError("Should never execute for unsafe sku_id")

    runner = AsyncBatchRunner(runtime=_GuardRuntime(), output_root=tmp_path / "batch_out")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsafe sku_id"):
        asyncio.run(
            runner.run_batch(
                [BatchSKUItem(sku_id="../escape", product_json_path=SAMPLE_JSON, main_image_path=img)]
            )
        )


def test_round4_text_and_video_judges_fail_closed_on_missing_rubric_and_accept_flat_rubric(tmp_path: Path) -> None:
    """Round 4: TextAutoJudgeEngine & VideoAutoJudgeEngine must fail-closed with INVALID_JUDGE_RUBRIC_JSON
    when LLM/VLM omits rubric keys (never silently default every dimension to 3/5)."""
    import subprocess
    from public_agent.judge.text_judge import TextAutoJudgeEngine
    from public_agent.judge.video_critic import get_ffmpeg_binary
    from public_agent.judge.video_judge import VideoAutoJudgeEngine
    from public_agent.sop.spec import TextTaskEvalSpec

    class _MalformedClient:
        async def chat_json(self, **kwargs):
            return {"model": "test-llm", "data": {"passed": True, "score": 0.99}, "usage": {}}

    t_res = asyncio.run(
        TextAutoJudgeEngine(_MalformedClient()).evaluate_text(  # type: ignore[arg-type]
            task_type="title",
            generated_output="매트 블랙 헤어집게핀 4종 데일리 세트",
            source_facts={"title_raw": "매트 블랙 헤어집게핀 4종"},
            sop_spec=TextTaskEvalSpec(required_language="ko"),
        )
    )
    assert t_res.passed is False
    assert t_res.score == 0.0
    assert any(i.code == "INVALID_JUDGE_RUBRIC_JSON" for i in t_res.issues)

    img = tmp_path / "ref.png"
    img.write_bytes(_make_png_bytes())
    mp4 = tmp_path / "short.mp4"
    subprocess.run(
        [
            get_ffmpeg_binary(),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=ivory:s=256x256:d=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, img)
    v_res = asyncio.run(
        VideoAutoJudgeEngine(_MalformedClient()).evaluate_video(  # type: ignore[arg-type]
            reference_image_path=img,
            video_path=mp4,
            fact_sheet=fact_sheet,
            work_dir=tmp_path / "vqa",
        )
    )
    assert v_res.passed is False
    assert v_res.score == 0.0
    assert any(i.code == "INVALID_JUDGE_RUBRIC_JSON" for i in v_res.issues)


def test_round4_skill_compose_restrict_empty_fail_closed_and_symlink_containment(tmp_path: Path) -> None:
    """Round 4:
    1) compose_skills must NOT skip mode='restrict' skills with allowed_tools=[] (must fail-closed!).
    2) SkillRegistry.read_reference_file must block symlinks escaping skills_root.
    """
    from public_agent.sop.skill_engine import CompiledSkill, ToolPolicy, ToolPolicyViolation, compose_skills

    s_allow = CompiledSkill(
        name="base-skill",
        title="Base",
        description="Base",
        tool_policy=ToolPolicy(allowed_tools=["generate_image"], mode="restrict", enforcement="enforce"),
        markdown_body="body",
        source_path=str(tmp_path / "base/SKILL.md"),
        manifest_hash="h1",
    )
    s_deny_all = CompiledSkill(
        name="lockdown-overlay",
        title="Lockdown",
        description="Lockdown",
        kind="campaign",
        tool_policy=ToolPolicy(allowed_tools=[], mode="restrict", enforcement="enforce"),
        markdown_body="body",
        source_path=str(tmp_path / "lock/SKILL.md"),
        manifest_hash="h2",
    )
    bundle = compose_skills(s_allow, [s_deny_all])
    assert bundle.merged_policy.mode == "restrict"
    assert bundle.merged_policy.allowed_tools == []
    guard = SkillPolicyGuard(bundle)
    with pytest.raises(ToolPolicyViolation):
        guard.check_tool_call("generate_image")

    # Symlink escape check in SkillRegistry.read_reference_file
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    skills_dir = tmp_path / "skills"
    core_ref = skills_dir / "_core" / "references"
    core_ref.mkdir(parents=True)
    link_path = core_ref / "leak.md"
    link_path.symlink_to(outside)

    reg = SkillRegistry(skills_dir)
    with pytest.raises(ToolPolicyViolation):
        reg.read_reference_file("references/leak.md")


def test_round4_registry_ignores_empty_extra_ref_and_records_edit_image_lineage(tmp_path: Path) -> None:
    """Round 4:
    1) Empty extra_reference_images path '' must NOT resolve to CWD '.' (Path('').exists() == True bug).
    2) _tool_edit_image must record operation_type='edit_image' and tool_id='edit_image' in LineageNode.
    """
    seen_extra: list[Any] = []

    class _ImgClient:
        async def edit_image(self, prompt: str, reference_image_path, output_path, **kwargs):
            seen_extra.append(kwargs.get("extra_reference_image_paths"))
            Path(output_path).write_bytes(_make_png_bytes())
            return {"model": "gemini-3-pro-image-preview", "path": str(output_path)}

    ref_img = tmp_path / "ref.png"
    ref_img.write_bytes(_make_png_bytes())
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, ref_img)
    wm = WorkingMemory(fact_sheet=fact_sheet)
    skills = SkillRegistry(REPO_ROOT / "skills")
    sk = skills.get("kr-coupang-hair-accessories")
    guard = SkillPolicyGuard(sk)
    guard.record_file_read("references/image/prompt-rewrite.md")
    lineage: list[Any] = []

    reg = UnifiedToolRegistry(
        client=_ImgClient(),  # type: ignore[arg-type]
        skill_registry=skills,
        policy_guard=guard,
        working_memory=wm,
        output_dir=tmp_path / "out",
        source_image_path=ref_img,
        source_one_id="src_1",
        lineage=lineage,
        semantic_memories=[],
        episodic_cases={},
        extra_reference_images=[{"path": "", "role": "style"}, {"path": "   ", "role": "model"}],
    )
    res = asyncio.run(reg.invoke("edit_image", {"target_image_path": str(ref_img), "prompt": "brighten lighting"}))
    assert res["path"] and Path(res["path"]).is_file()
    assert seen_extra == [None]
    assert lineage[-1].tool_id == "edit_image"
    assert lineage[-1].operation_type == "edit_image"


def test_round4_security_guards_genome_comfy_console_thread_and_vector_layout(tmp_path: Path) -> None:
    """Round 4:
    1) HarnessArchive blocks path traversal in genome_id.
    2) ComfyUIWorkflowExecutor blocks path traversal in workflow_name.
    3) Review Console returns HTTP 400 (not 500) on invalid thread_id and directory base_image_rel='.'.
    4) render_korean_vector_overlay normalizes invalid position ('center') to a real valid corner.
    5) L1 exposure guard fails closed when generated_image_path is missing.
    """
    from public_agent.harness.genome import HarnessArchive, HarnessGenome
    from public_agent.judge.l1_operators import make_visual_exposure_and_color_operator
    from public_agent.judge.operators import JudgeExecutionContext
    from public_agent.tools.media_gateway import ComfyUIWorkflowExecutor

    # 1. HarnessArchive traversal guard
    archive = HarnessArchive(tmp_path / "archive")
    with pytest.raises(ValueError, match="Unsafe genome_id"):
        archive.save_genome(HarnessGenome(genome_id="../evil"))
    with pytest.raises(KeyError):
        archive.load_genome("../evil")

    # 2. ComfyUI workflow_name traversal guard
    wf_dir = tmp_path / "wfs"
    wf_dir.mkdir()
    comfy = ComfyUIWorkflowExecutor("http://127.0.0.1:8188", wf_dir)
    with pytest.raises(ValueError, match="Unsafe ComfyUI workflow_name"):
        asyncio.run(comfy.run_workflow("../secret", {}))

    # 3. Review Console thread_id & vector-rerender '.' directory guard
    runs_root = tmp_path / "outputs"
    sku_dir = runs_root / "sku_r4"
    sku_dir.mkdir(parents=True)
    (sku_dir / "ai_fields.json").write_text(json.dumps({"product_key": "sku_r4", "needs_human_review": False}), encoding="utf-8")

    class _EmptyClient:
        pass

    orch = DAGReActOrchestrator(
        client=_EmptyClient(),  # type: ignore[arg-type]
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=LongTermMemoryStore(tmp_path / "mem.db"),
    )
    t_orch = ThreadOrchestrator(orchestrator=orch, session_store=ThreadSessionStore(tmp_path / "threads"))
    app = create_review_app(
        outputs_roots=[runs_root],
        db_path=tmp_path / "mem.db",
        skills_root=REPO_ROOT / "skills",
        thread_orchestrator=t_orch,
        harness_archive_root=tmp_path / "archive2",
    )
    with TestClient(app) as tc:
        r_dir = tc.post(
            "/api/skus/sku_r4/vector-rerender",
            json={"base_image_rel": ".", "headline_ko": "테스트", "subheadline_ko": ""},
        )
        assert r_dir.status_code == 400
        r_turn = tc.post("/api/threads/turn", json={"user_prompt": "hi", "thread_id": "../evil"})
        assert r_turn.status_code == 400
        r_sse = tc.get("/api/threads/..evil/events")
        assert r_sse.status_code == 400

    # 4. Vector layout invalid position normalization + empty headline handling
    base_img = tmp_path / "base.png"
    base_img.write_bytes(_make_png_bytes())
    out_img = tmp_path / "out.png"
    vec = render_korean_vector_overlay(
        base_image_path=base_img,
        output_path=out_img,
        headline_ko="",
        subheadline_ko="서브 헤드라인만 표시",
        position="center",
    )
    assert vec["chosen_corner"] in ("top-left", "top-right", "bottom-left", "bottom-right")
    assert vec["text_render_data"]
    assert all(r["role"].startswith("subheadline_") for r in vec["text_render_data"])

    # 5. L1 exposure guard fails closed on missing image
    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, base_img)
    _, exp_handler = make_visual_exposure_and_color_operator()
    exp_out = exp_handler(
        JudgeExecutionContext(
            reference_image_path=base_img,
            generated_image_path=tmp_path / "does_not_exist.png",
            fact_sheet=fact_sheet,
        )
    )
    assert exp_out.passed is False
    assert exp_out.veto_triggered is True


def test_round4_rsi_distill_yaml_safe_session_bus_bounded_and_short_video_sheet(tmp_path: Path) -> None:
    """Round 4:
    1) Positive distillation SKILL.md parses cleanly with YAML even when skill names contain quotes/colons.
    2) SessionEventBus bounds history to max_history.
    3) extract_5frame_contact_sheet succeeds cleanly on ultra-short (<0.5s) videos.
    """
    import subprocess
    import yaml
    from public_agent.harness.genome import HarnessArchive
    from public_agent.harness.rsi_proposer import MetaHarnessRSIProposer
    from public_agent.judge.video_critic import extract_5frame_contact_sheet, get_ffmpeg_binary
    from public_agent.memory.session import SessionEventBus

    # 1. YAML-safe positive distillation
    out_root = tmp_path / "runs"
    for i in range(3):
        rd = out_root / f"r{i}"
        rd.mkdir(parents=True)
        (rd / "orchestrator_result.json").write_text(
            json.dumps(
                {
                    "needs_human_review": False,
                    "active_skills": ['skill:"quoted":special'],
                    "task_verdicts": {"t1": [{"passed": True, "score": 0.95}]},
                    "cost_summary": {"total_cost_usd": 0.05},
                    "plan": {"plan_summary": "Great plan"},
                }
            ),
            encoding="utf-8",
        )
    proposer = MetaHarnessRSIProposer(
        client=None,  # type: ignore[arg-type]
        archive=HarnessArchive(tmp_path / "arch"),
        skills_root=REPO_ROOT / "skills",
        sample_product_json=SAMPLE_JSON,
        sample_image=REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg",
    )
    drafts = proposer.distill_positive_workflow_skill_drafts(out_root, min_positive_samples=3)
    assert len(drafts) == 1
    fm = drafts[0]["markdown_draft"].split("---", 2)[1]
    parsed_fm = yaml.safe_load(fm)
    assert parsed_fm["name"] == "auto-distilled-workflow-1"

    # 2. SessionEventBus bounded history
    bus = SessionEventBus(max_history=50)
    for i in range(80):
        bus.publish_raw("ping", {"i": i})
    assert len(bus.history) == 50
    assert bus.history[0]["data"]["i"] == 30

    # 3. Ultra-short 0.3s video contact sheet extraction
    mp4 = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            get_ffmpeg_binary(),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=ivory:s=128x128:d=0.3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    info = extract_5frame_contact_sheet(mp4, tmp_path / "frames", tmp_path / "sheet.jpg", duration_sec=0.3, thumb_size=64)
    assert len(info["frame_paths"]) == 5
    assert Path(info["contact_sheet_path"]).is_file()


def test_round5_korean_chinese_no_space_regex_catches_attached_dims_percent_and_brand() -> None:
    """Round 5: Unicode \\b misses Hangul/Hanzi-adjacent tokens ('11cm의', '18g으로', '할인50%', 'X-BG哑光').
    ASCII lookaround regexes must catch all of them while avoiding false positives on words like '2024model'."""
    from public_agent.judge.critics import DIM_WEIGHT_RE, LATIN_BRAND_TOKEN_RE, verify_korean_text_fields
    from public_agent.judge.text_judge import PERCENT_RE, TextAutoJudgeEngine
    from public_agent.schemas import KoreanAIFieldsOutput, VideoScript15s
    from public_agent.sop.spec import TextTaskEvalSpec

    assert DIM_WEIGHT_RE.search("11cm의 대형 사이즈") is not None
    assert DIM_WEIGHT_RE.search("초경량 18g으로 편안해요") is not None
    assert DIM_WEIGHT_RE.search("크기11.5cm") is not None
    assert DIM_WEIGHT_RE.search("2024model edition") is None
    assert PERCENT_RE.search("최대할인50% 적용") is not None
    assert "X-BG" in LATIN_BRAND_TOKEN_RE.findall("X-BG哑光抓夹4件套")

    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, REPO_ROOT / "tests/fixtures/coupang_6561756988_main.jpg")
    dirty = KoreanAIFieldsOutput(
        platform="coupang",
        product_id="6561756988",
        ai_title_ko="무광 집게핀 4종 세트",
        ai_title_zh="X-BG哑光抓夹4件套",
        ai_summary_ko="11cm의 크기와 18g으로 제작된 집게핀 세트예요.",
        ai_selling_points_ko=["포인트1", "포인트2", "포인트3"],
        ai_video_script_15s_ko=VideoScript15s(),
        ai_hero_headline_ko="무광 블랙 집게핀 4종",
        ai_hero_subheadline_ko="데일리 4가지 디자인",
        missing_data_guard_notes_ko=[],
    )
    v = verify_korean_text_fields(dirty, fact_sheet)
    codes = {i.code for i in v.issues}
    assert "FABRICATED_NUMERIC_SPEC" in codes
    assert "BRAND_TRANSLITERATION_LEAK" in codes

    t_res = asyncio.run(
        TextAutoJudgeEngine(client=None).evaluate_text(
            task_type="title",
            generated_output="무광 블랙 헤어집게핀 4종 특가할인50% 세트",
            source_facts={"title_raw": "무광 블랙 헤어집게핀 4종"},
            sop_spec=TextTaskEvalSpec(required_language="ko", forbid_unverified_numbers=True),
        )
    )
    assert t_res.passed is False
    assert any(i.code == "FABRICATED_PERCENTAGE" for i in t_res.issues)


def test_round5_partial_custom_weights_no_dilution_and_negative_weights_rejected() -> None:
    """Round 5: Partial custom_weights summing to 1.0 must NOT dilute with omitted default weights,
    and negative custom weights must be rejected cleanly back to defaults across all 3 Judges."""
    from public_agent.judge.image_judge import RubricScores, compute_weighted_rubric_score
    from public_agent.judge.text_judge import TextRubricScores, compute_text_weighted_rubric_score
    from public_agent.judge.video_judge import VideoRubricScores, compute_video_weighted_rubric_score

    # Image Judge: 100% weight on subject_fidelity=5 while others=0 must yield 1.0 (not diluted!)
    img_r = RubricScores(
        subject_fidelity=5,
        archetype_execution=0,
        layout_and_composition=0,
        cleanliness_and_zero_contamination=0,
        commercial_polish=0,
    )
    assert compute_weighted_rubric_score(img_r, "hero_multi_item", {"hero_multi_item": {"subject_fidelity": 1.0}}) == 1.0
    # Negative custom weights rejected -> falls back to default hero_multi_item weights (0.30 * 5 / 5 = 0.30)
    assert (
        compute_weighted_rubric_score(
            img_r,
            "hero_multi_item",
            {"hero_multi_item": {"subject_fidelity": 2.0, "commercial_polish": -1.0}},
        )
        == 0.3
    )

    # Text Judge: 100% weight on fact_grounding=5 while others=0 must yield 1.0
    txt_r = TextRubricScores(
        fact_grounding=5,
        sop_adherence=0,
        distinctiveness_and_info_density=0,
        tone_and_fluency=0,
        conciseness_and_clarity=0,
    )
    assert compute_text_weighted_rubric_score(txt_r, "title", {"fact_grounding": 1.0}) == 1.0
    assert compute_text_weighted_rubric_score(txt_r, "title", {"fact_grounding": 2.0, "tone_and_fluency": -1.0}) == 0.3

    # Video Judge: 100% weight on subject_fidelity=5 while others=0 must yield 1.0
    vid_r = VideoRubricScores(
        subject_fidelity=5,
        temporal_consistency=0,
        motion_naturalness=0,
        sop_adherence=0,
        commercial_polish=0,
    )
    assert compute_video_weighted_rubric_score(vid_r, {"subject_fidelity": 1.0}) == 1.0
    assert compute_video_weighted_rubric_score(vid_r, {"subject_fidelity": 2.0, "commercial_polish": -1.0}) == 0.3


def test_round5_pairwise_judges_safe_confidence_and_evolver_exact_crutch_pruning_and_empty_paths(tmp_path: Path) -> None:
    """Round 5:
    1) Pairwise text/image judges tolerate None / non-numeric / percentage confidence without TypeError.
    2) SkillSelfEvolver.prune_obsolete_crutch uses exact boundary so 'ERR' does NOT delete 'ERR_2'.
    3) DAGReActOrchestrator tolerates empty string product_json_path='' / main_image_path='' without IsADirectoryError.
    """
    from public_agent.judge.image_judge import AutoJudgeEngine
    from public_agent.judge.text_judge import TextAutoJudgeEngine
    from public_agent.sop.skill_evolver import SkillSelfEvolver

    # 1. Safe confidence in pairwise_compare_texts & pairwise_compare_images
    class _WeirdConfClient:
        async def chat_json(self, **kwargs):
            user_str = str((kwargs.get("messages") or [{}])[-1].get("content", ""))
            # Pick A in AB pass and RIGHT (=A) in BA pass
            is_ab = "CANDIDATE LEFT:\n\"A\"" in user_str or kwargs.get("_ab")
            return {
                "model": "test-llm",
                "data": {"winner": "LEFT" if is_ab else "RIGHT", "confidence": None, "reasoning": "ok"},
                "usage": {},
            }

    pw_t = asyncio.run(
        TextAutoJudgeEngine(_WeirdConfClient()).pairwise_compare_texts(  # type: ignore[arg-type]
            task_type="title",
            candidate_a="A",
            candidate_b="B",
            source_facts={"title_raw": "T"},
        )
    )
    assert pw_t.winner == "A"
    assert pw_t.position_consistent is True
    assert 0.0 <= pw_t.confidence <= 1.0

    # 2. Exact crutch ID pruning in SkillSelfEvolver
    skills_dir = tmp_path / "skills"
    sk_dir = skills_dir / "demo-skill"
    sk_dir.mkdir(parents=True)
    (sk_dir / "SKILL.md").write_text(
        "---\n"
        "name: demo-skill\n"
        "title: Demo\n"
        "description: Demo\n"
        "version: 1.0.0\n"
        "kind: category\n"
        "---\n\n"
        "## 决策规则\n"
        "- [自进化规则 v1.0.1] Rule 1 <!-- crutch:id=ERR model=default -->\n"
        "- [自进化规则 v1.0.2] Rule 2 <!-- crutch:id=ERR_2 model=default -->\n",
        encoding="utf-8",
    )
    evolver = SkillSelfEvolver(tmp_path / "ev.db", SkillRegistry(skills_dir))
    res = evolver.prune_obsolete_crutch("demo-skill", "ERR")
    assert res["removed"] == 1
    remaining_md = (sk_dir / "SKILL.md").read_text(encoding="utf-8")
    assert "crutch:id=ERR " not in remaining_md
    assert "crutch:id=ERR_2 " in remaining_md

    # 3. Orchestrator handles empty string paths cleanly (falls back to creative brief instead of IsADirectoryError)
    class _PlanClient:
        async def chat_json(self, **kwargs):
            return {"model": "test", "data": {"content": "테스트 상품 요약입니다."}, "usage": {}}

    orch = DAGReActOrchestrator(
        client=_PlanClient(),  # type: ignore[arg-type]
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=LongTermMemoryStore(tmp_path / "m.db"),
    )
    plan = ExecutionPlan(
        plan_summary="empty path guard",
        tasks=[
            PlanTask(
                task_id="ask",
                title="Ask",
                goal="Clarify",
                tool_name="ask_human",
                params={"reason": "need info"},
            )
        ],
    )
    out = asyncio.run(
        orch.execute_complex_prompt(
            user_prompt="creative brief",
            product_json_path="",
            main_image_path="",
            output_dir=tmp_path / "empty_path_out",
            prebuilt_plan=plan,
            enable_progressive_routing=False,
            extra_reference_images=[{"path": ""}],
        )
    )
    assert out["status"] == "awaiting_human"
    assert out["product_key"].startswith("creative:")


def test_round6_restrict_empty_list_tool_defs_and_curate_empty_ref_and_genome_guards(tmp_path: Path) -> None:
    """Round 6:
    1) UnifiedToolRegistry.list_tool_definitions([]) under mode='restrict' must NOT expose all tools.
    2) _tool_curate_references must ignore empty path '' (no Path('').exists() == True CWD crash).
    3) HarnessArchive blocks rejecting an active genome and blocks traversal in fingerprint model_id.
    """
    from public_agent.harness.genome import HarnessArchive, ModelCapabilityFingerprint
    from public_agent.sop.skill_engine import CompiledSkill, ToolPolicy

    fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, REPO_ROOT / "tests/fixtures/coupang_6561756988_main.jpg")
    wm = WorkingMemory(fact_sheet=fact_sheet)
    locked_skill = CompiledSkill(
        name="locked",
        title="Locked",
        description="Locked",
        tool_policy=ToolPolicy(allowed_tools=[], mode="restrict", enforcement="enforce"),
        markdown_body="body",
        source_path=str(tmp_path / "SKILL.md"),
        manifest_hash="h",
    )
    reg = UnifiedToolRegistry(
        client=None,  # type: ignore[arg-type]
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        policy_guard=SkillPolicyGuard(locked_skill),
        working_memory=wm,
        output_dir=tmp_path / "out",
        source_image_path=None,
        source_one_id="src",
        lineage=[],
        semantic_memories=[],
        episodic_cases={},
        extra_reference_images=[{"path": "", "role": "style"}],
    )
    defs = reg.list_tool_definitions(allowed_tools=[])
    assert [d["name"] for d in defs] == ["ask_human"]

    # curate_references with empty extra_reference_images must return curated_count=0 (not crash on CWD!)
    cur_res = asyncio.run(reg._tool_curate_references({"references": [{"path": "", "role": "product"}]}))
    assert cur_res["curated_count"] == 0

    # HarnessArchive: cannot reject active genome; blocks traversal in fingerprint model_id
    archive = HarnessArchive(tmp_path / "arch")
    base = archive.ensure_baseline()
    with pytest.raises(ValueError, match="Cannot reject active genome"):
        archive.reject_genome(base.genome_id)
    with pytest.raises(ValueError, match="Unsafe fingerprint model_id"):
        archive.save_fingerprint(ModelCapabilityFingerprint(model_id="../evil_fp"))
    with pytest.raises(KeyError):
        archive.load_fingerprint("../evil_fp")


def test_round6_model_router_dedup_negative_tokens_and_console_reject_active_400(tmp_path: Path) -> None:
    """Round 6:
    1) ModelCatalogRouter deduplicates duplicate models in routing_overrides and clamps negative tokens to 0.
    2) Review Console returns HTTP 400 when attempting to reject an active genome, and escapes single quotes in HTML.
    """
    from public_agent.tools.model_router import ModelCatalogRouter

    router = ModelCatalogRouter(routing_overrides={"callout_tag": ["m1", "m1", "m2", "m2"]})
    dec = router.select_image_model(tool_hint="callout_tag")
    assert dec.selected_model == "m1"
    assert dec.fallback_models[0] == "m2"
    assert "m1" not in dec.fallback_models
    assert len(dec.fallback_models) == len(set(dec.fallback_models))
    assert router.estimate_llm_cost("gpt-5.4", -100, -50) == 0.0

    app = create_review_app(
        outputs_roots=[tmp_path / "out"],
        db_path=tmp_path / "mem.db",
        skills_root=REPO_ROOT / "skills",
        harness_archive_root=tmp_path / "arch",
    )
    with TestClient(app) as tc:
        r_idx = tc.get("/")
        assert r_idx.status_code == 200
        assert "&#39;" in r_idx.text
        r_rej = tc.post("/api/harness/genomes/gen_baseline_iter2/reject")
        assert r_rej.status_code == 400
