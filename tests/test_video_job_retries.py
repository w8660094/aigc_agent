import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.sop.skill_engine import SkillRegistry
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.tools.model_router import ModelCatalogRouter


ROOT = Path(__file__).resolve().parents[1]
SEED = "doubao-seedance-2-5-flash-261115"
WAN = "wan2.6-i2v"
VIDEO = "https://offline.invalid/result.mp4"


@pytest.fixture
def gateway(monkeypatch):
    posts = []
    replies = []
    original = httpx.AsyncClient

    async def respond(request):
        if request.method == "POST":
            posts.append(request.url.path)
        if not replies:
            pytest.fail("Unexpected video request")
        reply = replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return await reply()
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    client = OpenLuxClient(base_url="https://offline.invalid", api_key="offline")
    return client, posts, replies


def generate(client, tmp_path, model):
    return asyncio.run(client.generate_video_with_fallback(
        prompt="test", start_frame_path="unused", start_frame_url="https://offline.invalid/frame",
        output_path=tmp_path / "out.mp4", primary_model=model,
    ))


@pytest.mark.parametrize("model", [SEED, WAN])
@pytest.mark.parametrize("stage", ["submit", "missing_id", "server_error", "poll", "poll_404"])
def test_uncertain_job_never_resubmits(gateway, tmp_path, model, stage):
    client, posts, replies = gateway
    replies.extend({
        "submit": [httpx.ReadTimeout("submit")],
        "missing_id": [{}],
        "server_error": [httpx.Response(503)],
        "poll": [{"id": "job"}, httpx.ReadTimeout("poll")],
        "poll_404": [{"id": "job"}, httpx.Response(404)],
    }[stage])
    with pytest.raises((httpx.HTTPError, ValueError, RuntimeError)):
        generate(client, tmp_path, model)
    assert len(posts) == 1
    assert not replies


@pytest.mark.parametrize("model", [SEED, WAN])
def test_deadline_includes_slow_get(gateway, tmp_path, model):
    client, posts, replies = gateway

    async def slow_poll():
        await asyncio.Event().wait()

    replies.extend([{"task_id": "late"}, slow_poll])
    method = client.generate_video_seedance if model == SEED else client.generate_video_wan_i2v
    operation = method("test", "unused", tmp_path / "out.mp4", model=model,
                       start_frame_url="https://offline.invalid/frame", max_wait_sec=0.05, poll_interval_sec=0.01)
    with pytest.raises(TimeoutError, match="late"):
        asyncio.run(asyncio.wait_for(operation, timeout=1))
    assert len(posts) == 1 and not replies


@pytest.mark.parametrize("model", [SEED, WAN])
@pytest.mark.parametrize("invalid", [{"poll_interval_sec": 0}, {"max_wait_sec": -1}])
def test_invalid_timing_rejected_before_submit(gateway, tmp_path, model, invalid):
    client, posts, _ = gateway
    method = client.generate_video_seedance if model == SEED else client.generate_video_wan_i2v
    with pytest.raises(ValueError):
        asyncio.run(method("test", "unused", tmp_path / "out.mp4",
                           start_frame_url="https://offline.invalid/frame", **invalid))
    assert not posts


@pytest.mark.parametrize("first", [
    [httpx.Response(422)],
    [{"output": {"task_id": "bad"}}, {"output": {"task_status": "FAILED"}}],
])
def test_explicit_rejection_or_terminal_failure_allows_fallback(gateway, tmp_path, first):
    client, posts, replies = gateway
    replies.extend(first + [{"id": "ok"}, {"status": "running"},
                            {"status": "succeeded", "content": {"video_url": VIDEO}},
                            httpx.Response(200, content=b"video")])
    result = generate(client, tmp_path, WAN)
    assert len(posts) == 2 and not replies
    assert result["model"] == SEED and result["task_id"] == "ok"
    assert Path(result["output_path"]).read_bytes() == b"video"


@pytest.mark.parametrize("model", [SEED, WAN])
@pytest.mark.parametrize("stage", ["missing_url", "download", "empty"])
def test_completed_job_delivery_failure_counted_once(gateway, tmp_path, model, stage):
    client, posts, replies = gateway
    if model == WAN:
        replies.extend([{"output": {"task_id": "done"}},
                        {"output": {"task_status": "SUCCEEDED",
                                    "results": [] if stage == "missing_url" else [{"url": VIDEO}]}}])
    else:
        replies.extend([{"id": "done"}, {"status": "completed", "video_url": None if stage == "missing_url" else VIDEO}])
    if stage != "missing_url":
        replies.append(httpx.Response(403 if stage == "download" else 200))
    registries = []
    orch = DAGReActOrchestrator(client, SkillRegistry(ROOT / "skills"), LongTermMemoryStore(tmp_path / "db"),
                                tool_registrar=registries.append)
    task = PlanTask(task_id="clip", title="Clip", goal="Clip", tool_name="generate_video",
                    params={"model": model, "silent": False})
    with pytest.raises(RuntimeError, match="done"):
        asyncio.run(orch.execute_complex_prompt(
            user_prompt="Clip", product_json_path=ROOT / "tests/fixtures/coupang_pid_6561756988_product.json",
            main_image_path=ROOT / "tests/fixtures/coupang_6561756988_main.jpg", output_dir=tmp_path / "run",
            prebuilt_plan=ExecutionPlan(plan_summary="Clip", tasks=[task]), enable_progressive_routing=False,
        ))
    registry, = registries
    assert len(posts) == registry.costs.video_calls == 1 and not replies
    assert registry.costs.total_cost_usd == ModelCatalogRouter().estimate_video_cost(model) > 0
    assert registry.costs.breakdown[-1]["model"] == model
    assert not any(node.kind == "video" for node in registry.lineage)


def test_wan_success_uses_nested_results(gateway, tmp_path):
    client, posts, replies = gateway
    replies.extend([{"output": {"task_id": "wan-job"}},
                    {"output": {"task_status": "SUCCEEDED", "results": [{"url": VIDEO}]}},
                    httpx.Response(200, content=b"wan")])
    result = generate(client, tmp_path, WAN)
    assert len(posts) == 1 and not replies
    assert result["task_id"] == "wan-job" and result["model"] == WAN
    assert Path(result["output_path"]).read_bytes() == b"wan"


def test_failed_local_write_reports_completed_fallback_model(gateway, tmp_path):
    client, posts, replies = gateway
    (tmp_path / "out.mp4").mkdir()
    replies.extend([httpx.Response(400), {"id": "fallback-job"},
                    {"status": "success", "video_url": VIDEO}, httpx.Response(200, content=b"video")])
    with pytest.raises(RuntimeError, match="fallback-job") as caught:
        generate(client, tmp_path, WAN)
    assert caught.value.model == SEED
    assert isinstance(caught.value.__cause__, OSError)
    assert len(posts) == 2 and not replies


def test_poll_timeout_never_starts_fallback(gateway, tmp_path, monkeypatch):
    client, posts, replies = gateway
    original = client.generate_video_seedance

    async def short_deadline(**kwargs):
        return await original(max_wait_sec=0.05, **kwargs)

    async def slow_poll():
        await asyncio.Event().wait()

    monkeypatch.setattr(client, "generate_video_seedance", short_deadline)
    replies.extend([{"id": "busy"}, slow_poll])
    with pytest.raises(TimeoutError, match="busy"):
        asyncio.run(asyncio.wait_for(client.generate_video_with_fallback(
            "test", "unused", tmp_path / "out.mp4", primary_model=SEED,
            start_frame_url="https://offline.invalid/frame",
        ), timeout=1))
    assert len(posts) == 1 and not replies


@pytest.mark.parametrize("model", [WAN, SEED])
def test_new_client_resumes_same_job_after_poll_failure(gateway, tmp_path, model):
    client, posts, replies = gateway
    replies.extend([{"id": "original"}, httpx.ReadTimeout("poll")])
    with pytest.raises(RuntimeError, match="original"):
        generate(client, tmp_path, model)
    other = OpenLuxClient(base_url=client.base_url, api_key="offline")
    replies.extend([{"status": "completed", "video_url": VIDEO}, httpx.Response(200, content=b"resumed")])
    result = generate(other, tmp_path, model)
    assert result["task_id"] == "original" and len(posts) == 1 and not replies
    assert Path(result["output_path"]).read_bytes() == b"resumed"


def test_lost_submit_response_blocks_blind_replay(gateway, tmp_path):
    client, posts, replies = gateway
    replies.append(httpx.ReadTimeout("submit"))
    with pytest.raises(httpx.ReadTimeout):
        generate(client, tmp_path, SEED)
    with pytest.raises(RuntimeError, match="unknown"):
        generate(client, tmp_path, SEED)
    assert len(posts) == 1


def test_unknown_job_cannot_be_reused_with_changed_input(gateway, tmp_path):
    client, posts, replies = gateway
    replies.extend([{"id": "existing"}, []])
    with pytest.raises(RuntimeError, match="existing"):
        generate(client, tmp_path, SEED)
    with pytest.raises(RuntimeError, match="different"):
        asyncio.run(client.generate_video_with_fallback(
            "new prompt", "unused", tmp_path / "out.mp4", primary_model=SEED,
            start_frame_url="https://offline.invalid/frame"))
    assert len(posts) == 1


@pytest.mark.parametrize("failure", [asyncio.CancelledError(), httpx.Response(403)])
def test_resuming_failed_delivery_only_charges_completed_job_once(gateway, tmp_path, failure):
    client, posts, replies = gateway
    replies.extend([httpx.Response(422), {"id": "fallback"}, {"status": "completed", "video_url": VIDEO}, failure])
    registries = []
    orch = DAGReActOrchestrator(client, SkillRegistry(ROOT / "skills"), LongTermMemoryStore(tmp_path / "db"),
                               tool_registrar=registries.append)
    task = PlanTask(task_id="clip", title="Clip", goal="Clip", tool_name="generate_video",
                    params={"model": WAN, "silent": False})
    def run():
        return asyncio.run(orch.execute_complex_prompt(
            user_prompt="Clip", product_json_path=ROOT / "tests/fixtures/coupang_pid_6561756988_product.json",
            main_image_path=ROOT / "tests/fixtures/coupang_6561756988_main.jpg", output_dir=tmp_path / "run",
            prebuilt_plan=ExecutionPlan(plan_summary="Clip", tasks=[task]), enable_progressive_routing=False,
        ))
    with pytest.raises(asyncio.CancelledError if isinstance(failure, asyncio.CancelledError) else RuntimeError):
        run()
    assert registries[0].costs.video_calls == 1
    assert registries[0].costs.breakdown[-1]["model"] == SEED
    replies.extend([{"status": "completed", "video_url": VIDEO}, httpx.Response(200, content=b"resumed")])
    result = asyncio.run(registries[0].invoke("generate_video", {"model": WAN, "silent": False, "_task_id": "clip"}))
    assert result["cost_usd"] == 0
    assert registries[0].costs.video_calls == 1
    assert len(posts) == 2 and not replies


def test_completed_job_cannot_revert_to_failed_and_start_fallback(gateway, tmp_path):
    client, posts, replies = gateway
    replies.extend([{"id": "accepted", "task_id": "other"}, {"status": "completed", "video_url": VIDEO},
                    httpx.Response(403), {"status": "failed"}])
    with pytest.raises(RuntimeError, match="accepted"):
        generate(client, tmp_path, SEED)
    with pytest.raises(RuntimeError, match="Conflicting"):
        generate(client, tmp_path, SEED)
    assert len(posts) == 1 and not replies


def _run_clip(client, tmp_path, registries, name="clip"):
    orch = DAGReActOrchestrator(client, SkillRegistry(ROOT / "skills"), LongTermMemoryStore(tmp_path / "db"),
                                tool_registrar=registries.append)
    task = PlanTask(task_id=name, title="Clip", goal="Clip", tool_name="generate_video",
                    params={"model": SEED, "silent": True})
    return asyncio.run(orch.execute_complex_prompt(
        user_prompt="Clip", product_json_path=ROOT / "tests/fixtures/coupang_pid_6561756988_product.json",
        main_image_path=ROOT / "tests/fixtures/coupang_6561756988_main.jpg", output_dir=tmp_path / "run",
        prebuilt_plan=ExecutionPlan(plan_summary="Clip", tasks=[task]), enable_progressive_routing=False,
    ))


@pytest.mark.parametrize("previous", ["other_clip", "clip_try2"])
def test_replanned_task_cannot_bypass_previous_submission(gateway, tmp_path, previous):
    client, posts, replies = gateway
    replies.extend([{"id": "uncertain"}, httpx.ReadTimeout("poll")])
    with pytest.raises(RuntimeError, match="uncertain"):
        _run_clip(client, tmp_path, [], previous)
    with pytest.raises(RuntimeError, match="Unresolved"):
        _run_clip(client, tmp_path, [])
    assert len(posts) == 1 and not replies


@pytest.mark.parametrize("corrupt", [False, True])
def test_local_postprocessing_retry_never_reposts(gateway, tmp_path, monkeypatch, corrupt):
    client, posts, replies = gateway
    registries = []
    replies.extend([{"id": "ready"}, {"status": "completed", "video_url": VIDEO},
                    httpx.Response(200, content=b"valid")])
    def interrupt(raw, final):
        raise OSError("strip interrupted")
    monkeypatch.setattr("public_agent.tools.registry.strip_audio_track", interrupt)
    with pytest.raises(OSError, match="strip interrupted"):
        _run_clip(client, tmp_path, registries)
    if corrupt:
        (tmp_path / "run/ai_videos/clip_raw.mp4").write_bytes(b"wrong")
        replies.extend([{"status": "completed", "video_url": VIDEO}, httpx.Response(200, content=b"valid")])
    def verify_input(raw, final):
        assert raw.read_bytes() == b"valid"
        raise OSError("verified retry")
    monkeypatch.setattr("public_agent.tools.registry.strip_audio_track", verify_input)
    with pytest.raises(OSError, match="verified retry"):
        _run_clip(client, tmp_path, registries)
    assert len(posts) == 1 and not replies
    assert [r.costs.video_calls for r in registries] == [1, 0]
