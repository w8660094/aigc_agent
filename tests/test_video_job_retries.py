import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from aigc_agent.memory.store import LongTermMemoryStore
from aigc_agent.orchestrator import DAGReActOrchestrator
from aigc_agent.planner import ExecutionPlan, PlanTask
from aigc_agent.sop.skill_engine import SkillRegistry
from aigc_agent.tools.media_gateway import OpenLuxClient
from aigc_agent.tools.model_router import ModelCatalogRouter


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
        if isinstance(reply, Exception):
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
