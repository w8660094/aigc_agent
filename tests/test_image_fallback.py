import asyncio
import base64
from pathlib import Path

import httpx
import pytest
from PIL import Image

from public_agent.memory import WorkingMemory
from public_agent.schemas import EvidenceFactSheet, ForbiddenClaims
from public_agent.sop.skill_engine import SkillPolicyGuard, SkillRegistry
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.tools.registry import UnifiedToolRegistry


@pytest.fixture
def refs(tmp_path):
    paths = [tmp_path / "product.png", tmp_path / "style.png"]
    for path in paths:
        Image.new("RGB", (8, 8)).save(path)
    return paths


@pytest.mark.parametrize("status", [401, 429, 503])
@pytest.mark.parametrize("operation", ["generate", "edit", "gemini"])
def test_image_errors_do_not_trigger_format_retries(monkeypatch, tmp_path, refs, operation, status):
    calls = []

    async def post(self, url, **kwargs):
        calls.append(url)
        return httpx.Response(status, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    client = OpenLuxClient(api_key="test")
    model = "gemini-3.1-flash-image" if operation == "gemini" else "gpt-image-1.5"
    kwargs = dict(prompt="test", output_path=tmp_path / "out.png", model=model, fallback_models=[])
    with pytest.raises(RuntimeError):
        if operation == "edit":
            asyncio.run(client.edit_image(reference_image_path=refs[0], extra_reference_image_paths=refs[1:], **kwargs))
        else:
            asyncio.run(client.generate_image(**kwargs))
    assert len(calls) == 1


@pytest.mark.parametrize("operation", ["generate", "edit"])
def test_duplicate_image_fallbacks_are_attempted_once(monkeypatch, tmp_path, refs, operation):
    models = []

    async def post(self, url, **kwargs):
        models.append((kwargs.get("json") or kwargs["data"])["model"])
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    client = OpenLuxClient(api_key="test")
    kwargs = dict(prompt="test", output_path=tmp_path / "out.png", model="first", fallback_models=["second", "second"])
    with pytest.raises(RuntimeError):
        if operation == "edit":
            asyncio.run(client.edit_image(reference_image_path=refs[0], **kwargs))
        else:
            asyncio.run(client.generate_image(**kwargs))
    assert models == ["first", "second"]


@pytest.fixture
def registry(tmp_path, refs):
    skills = SkillRegistry(Path(__file__).resolve().parents[1] / "skills")
    tools = UnifiedToolRegistry(
        client=OpenLuxClient(api_key="test"),
        skill_registry=skills,
        policy_guard=SkillPolicyGuard(skills.get("kr-minimal-editorial-lookbook")),
        working_memory=WorkingMemory(fact_sheet=EvidenceFactSheet(
            product_key="test:1", platform="coupang", product_id="1", title_raw="test", forbidden_claims=ForbiddenClaims(),
        )),
        output_dir=tmp_path, source_image_path=refs[0], source_one_id="one_src",
        lineage=[], semantic_memories=[], episodic_cases={},
    )
    asyncio.run(tools.invoke("read_skill_file", {"relative_path": "references/image/prompt-rewrite.md"}))
    return tools


@pytest.mark.parametrize("statuses, expected_mode", [([200], "i2i_multi"), ([422, 200], "i2i"), ([400, 415, 200], "i2i")])
def test_edit_reports_references_used_by_successful_request(monkeypatch, registry, refs, statuses, expected_mode):
    counts = []

    async def post(self, url, **kwargs):
        files = kwargs.get("files")
        counts.append(len(files) if isinstance(files, list) else 1)
        return httpx.Response(
            statuses[len(counts) - 1], request=httpx.Request("POST", url),
            json={"data": [{"b64_json": base64.b64encode(refs[0].read_bytes()).decode()}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    result = asyncio.run(registry.invoke("edit_image", {
        "prompt": "test", "model": "gpt-image-1.5", "extra_reference_image_paths": refs[1:],
    }))
    assert counts == [2] + [1] * (len(statuses) - 1)
    for record in (result, registry.lineage[-1].input_args):
        assert record["mode"] == expected_mode
        assert record["ref_count"] == counts[-1]


@pytest.mark.parametrize("tool", ["generate_image", "edit_image"])
@pytest.mark.parametrize("failure", ["forbidden", "timeout", "empty", "cancel", "invalid", "write", "submit_timeout"])
def test_delivery_failure_never_generates_again(monkeypatch, registry, refs, tool, failure):
    calls = []
    model = "gpt-image-1.5"

    async def post(self, url, **kwargs):
        calls.append("POST")
        if failure == "submit_timeout":
            raise httpx.ReadTimeout("submit status unknown")
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"data": [{"url": "https://offline.invalid/result"}]})

    async def get(self, url, **kwargs):
        calls.append("GET")
        if failure == "timeout":
            raise httpx.ReadTimeout("download timed out")
        if failure == "cancel":
            raise asyncio.CancelledError()
        body = {"invalid": b"<html>Error</html>", "empty": b""}.get(failure, refs[0].read_bytes())
        return httpx.Response(403 if failure == "forbidden" else 200, content=body,
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    if failure == "write":
        (registry.img_dir / "hero.png").mkdir()
    expected = asyncio.CancelledError if failure == "cancel" else RuntimeError
    with pytest.raises(expected):
        asyncio.run(registry.invoke(tool, {
            "_task_id": "hero", "prompt": "test", "model": model, "force_t2i": tool == "generate_image",
        }))
    assert not registry.lineage
    if failure == "submit_timeout":
        assert calls == ["POST"]
        assert registry.costs.image_calls == 0
    else:
        assert calls == ["POST", "GET"]
        assert registry.costs.image_calls == 1
        assert registry.costs.total_cost_usd == registry.model_router.estimate_image_cost(model) > 0
        assert registry.costs.breakdown[0]["phase"] == "hero"


@pytest.mark.parametrize("model", ["gemini-3.1-flash-image", "gpt-image-1.5"])
def test_inline_result_decode_failure_is_not_replayed(monkeypatch, registry, model):
    calls = []

    async def post(self, url, **kwargs):
        calls.append(url)
        bad = base64.b64encode(b"bad image").decode()
        if "generateContent" in url:
            payload = {"candidates": [{"content": {"parts": [{"inlineData": {"data": bad}}]}}]}
        else:
            payload = {"data": [{"b64_json": bad}]}
        return httpx.Response(200, request=httpx.Request("POST", url), json=payload)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(RuntimeError):
        asyncio.run(registry.invoke("generate_image", {"force_t2i": True, "prompt": "test", "model": model}))
    assert len(calls) == registry.costs.image_calls == 1
    assert registry.costs.breakdown[0]["model"] == model
    assert not registry.lineage


def test_probe_budget_includes_completed_image_when_download_fails(monkeypatch, tmp_path):
    from public_agent.harness.eval_suite import run_l2_visual_capability_probes
    from public_agent.harness.genome import HarnessArchive

    root = Path(__file__).resolve().parents[1]
    calls = []

    async def post(self, url, **kwargs):
        calls.append(url)
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"data": [{"url": "https://offline.invalid/result"}]})

    async def get(self, url, **kwargs):
        return httpx.Response(403, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    report, _ = asyncio.run(run_l2_visual_capability_probes(
        OpenLuxClient(api_key="test"), "gpt-image-1.5", HarnessArchive(tmp_path / "archive").ensure_baseline(),
        root / "tests/fixtures/coupang_pid_6561756988_product.json",
        root / "tests/fixtures/coupang_6561756988_main.jpg", tmp_path,
        probe_ids=["grid_2x2_infographic_ar"], repeats=2, max_budget_usd=0.025,
    ))
    assert len(calls) == 1
    assert report.budget_exhausted and report.total_cost_usd == 0.025
