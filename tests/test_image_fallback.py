import asyncio
import base64
from pathlib import Path

import httpx
import pytest
from PIL import Image

from aigc_agent.memory import WorkingMemory
from aigc_agent.schemas import EvidenceFactSheet, ForbiddenClaims
from aigc_agent.sop.skill_engine import SkillPolicyGuard, SkillRegistry
from aigc_agent.tools.media_gateway import OpenLuxClient
from aigc_agent.tools.registry import UnifiedToolRegistry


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


@pytest.mark.parametrize("statuses, expected_mode", [([200], "i2i_multi"), ([422, 200], "i2i"), ([400, 415, 200], "i2i")])
def test_edit_reports_references_used_by_successful_request(monkeypatch, tmp_path, refs, statuses, expected_mode):
    counts = []

    async def post(self, url, **kwargs):
        files = kwargs.get("files")
        counts.append(len(files) if isinstance(files, list) else 1)
        return httpx.Response(
            statuses[len(counts) - 1], request=httpx.Request("POST", url),
            json={"data": [{"b64_json": base64.b64encode(refs[0].read_bytes()).decode()}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    skills = SkillRegistry(Path(__file__).resolve().parents[1] / "skills")
    registry = UnifiedToolRegistry(
        client=OpenLuxClient(api_key="test"),
        skill_registry=skills,
        policy_guard=SkillPolicyGuard(skills.get("kr-minimal-editorial-lookbook")),
        working_memory=WorkingMemory(fact_sheet=EvidenceFactSheet(
            product_key="test:1", platform="coupang", product_id="1", title_raw="test", forbidden_claims=ForbiddenClaims(),
        )),
        output_dir=tmp_path, source_image_path=refs[0], source_one_id="one_src",
        lineage=[], semantic_memories=[], episodic_cases={},
    )
    result = asyncio.run(registry.invoke("edit_image", {
        "prompt": "test", "model": "gpt-image-1.5", "extra_reference_image_paths": refs[1:],
    }))
    assert counts == [2] + [1] * (len(statuses) - 1)
    for record in (result, registry.lineage[-1].input_args):
        assert record["mode"] == expected_mode
        assert record["ref_count"] == counts[-1]
