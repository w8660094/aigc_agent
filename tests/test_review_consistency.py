import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from aigc_agent.batch_runner import AsyncBatchRunner
from aigc_agent.review_console import create_review_app
from aigc_agent.tools.vector_layout import render_korean_vector_overlay


@pytest.fixture
def console(tmp_path):
    run = tmp_path / "outputs" / "sku"
    run.mkdir(parents=True)
    app = create_review_app([run.parent], tmp_path / "mem.db", Path(__file__).resolve().parents[1] / "skills")
    with TestClient(app) as client:
        yield client, run


@pytest.mark.parametrize("dag", [False, True])
def test_draft_after_approval_reopens_sku_for_batch_resume(console, dag):
    client, run = console
    checkpoint = run / ("orchestrator_result.json" if dag else "ai_fields.json")
    payload = {"needs_human_review": True}
    if dag:
        payload.update(status="completed", task_outputs={"copy_fields": {"ai_title_ko": "old"}})
    checkpoint.write_text(json.dumps(payload))
    engine = {"orchestrator": object()} if dag else {"runtime": object()}
    runner = AsyncBatchRunner(output_root=run.parent, **engine)

    assert client.post("/api/skus/sku/review", json={"review_note": "checked"}).status_code == 200
    assert runner._is_already_passed(run)
    draft = {"ai_title_ko": "new", "mark_approved": False}
    for _ in range(2):
        assert client.post("/api/skus/sku/review", json=draft).status_code == 200
        assert not runner._is_already_passed(run)
        sku = client.get("/api/skus?filter=dlq").json()["skus"][0]
        assert not sku["human_reviewed"] and sku["review_note"] == "checked"
        assert sku["ai_text_fields"]["ai_title_ko"] == "new"

    assert client.post("/api/skus/sku/review", json={"review_note": ""}).status_code == 200
    sku = client.get("/api/skus?filter=passed").json()["skus"][0]
    assert sku["human_reviewed"] and sku["review_note"] == ""
    assert runner._is_already_passed(run)


@pytest.mark.parametrize("status", ["awaiting_human", "failed", "completed", None])
def test_incomplete_or_pending_run_cannot_be_approved(console, status):
    client, run = console
    checkpoint = run / ("orchestrator_result.json" if status else "ai_fields.json")
    original = json.dumps({"status": status, "needs_human_review": False})
    checkpoint.write_text(original)
    if status in ("completed", None):
        (run / f".{checkpoint.name}.pending").touch()

    assert client.get("/api/skus?filter=passed").json()["total"] == 0
    assert client.get("/api/skus?filter=dlq").json()["skus"][0]["review_blocked_reason"]
    assert client.post("/api/skus/sku/review", json={"mark_approved": True}).status_code == 409
    assert checkpoint.read_text() == original


def test_dag_review_preserves_actual_task_and_updates_local_copy(console):
    client, run = console
    checkpoint = run / "orchestrator_result.json"
    artifact = run / "copy_fields.json"
    fields = {"ai_title_ko": "old", "ai_title_zh": "keep"}
    artifact.write_text(json.dumps(fields))
    output = {**fields, "artifact_path": str(artifact), "one_id": "original"}
    checkpoint.write_text(json.dumps({
        "status": "completed", "needs_human_review": True,
        "plan": {"tasks": [{"task_id": "listing", "tool_name": "generate_korean_copy"}]},
        "task_outputs": {"listing": output},
    }))
    assert client.get("/api/skus").json()["skus"][0]["ai_text_fields"] == output
    change = {"ai_title_ko": "edited", "review_note": "verified"}
    assert client.post("/api/skus/sku/review", json=change).status_code == 200
    assert json.loads(checkpoint.read_text())["task_outputs"] == {"listing": {**output, "ai_title_ko": "edited"}}
    assert json.loads(artifact.read_text()) == {**fields, "ai_title_ko": "edited"}
    sku = client.get("/api/skus?filter=passed").json()["skus"][0]
    assert sku["human_reviewed"] and sku["review_note"] == "verified"


def test_approval_without_copy_does_not_fabricate_a_dag_task(console):
    client, run = console
    checkpoint = run / "orchestrator_result.json"
    checkpoint.write_text(json.dumps({"status": "completed", "needs_human_review": True, "task_outputs": {}}))
    assert client.post("/api/skus/sku/review", json={"review_note": "image checked"}).status_code == 200
    assert json.loads(checkpoint.read_text())["task_outputs"] == {}
    sku = client.get("/api/skus?filter=passed").json()["skus"][0]
    assert sku["human_reviewed"] and sku["review_note"] == "image checked"


@pytest.mark.parametrize("invalid", [False, True])
def test_canonical_copy_edit_checks_artifact_before_approval(console, invalid):
    client, run = console
    checkpoint = run / "orchestrator_result.json"
    artifact = run / "copy_fields.json"
    artifact.write_text("{" if invalid else '{"ai_title_ko":"old"}')
    output = {"ai_title_ko": "old", "artifact_path": str(artifact)}
    original = json.dumps({"status": "completed", "task_outputs": {"copy_fields": output}})
    checkpoint.write_text(original)
    response = client.post("/api/skus/sku/review", json={"ai_title_ko": "new"})
    if invalid:
        assert response.status_code == 409
        assert checkpoint.read_text() == original and artifact.read_text() == "{"
    else:
        assert response.status_code == 200
        assert json.loads(artifact.read_text()) == {"ai_title_ko": "new"}


def test_missing_review_flag_is_not_passed(console):
    client, run = console
    (run / "ai_fields.json").write_text("{}")
    assert client.get("/api/skus?filter=passed").json()["total"] == 0


def test_interrupted_review_cannot_skip_or_approve_inconsistent_copy(console, monkeypatch):
    client, run = console
    checkpoint = run / "orchestrator_result.json"
    artifact = run / "copy_fields.json"
    artifact.write_text('{"ai_title_ko":"old"}')
    output = {"ai_title_ko": "old", "artifact_path": str(artifact)}
    checkpoint.write_text(json.dumps({
        "status": "completed", "needs_human_review": False,
        "human_reviewed": True, "task_outputs": {"copy_fields": output},
    }))
    runner = AsyncBatchRunner(output_root=run.parent, orchestrator=object())
    replace = Path.replace

    def fail_final_write(path, target):
        if target == checkpoint and json.loads(path.read_text())["human_reviewed"]:
            raise OSError("simulated checkpoint failure")
        return replace(path, target)

    edit = {"ai_title_ko": "new"}
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_final_write)
        with pytest.raises(OSError, match="simulated checkpoint failure"):
            client.post("/api/skus/sku/review", json=edit)
    assert json.loads(artifact.read_text())["ai_title_ko"] == "new"
    assert not runner._is_already_passed(run)
    assert client.post("/api/skus/sku/review", json={}).status_code == 409
    assert client.post("/api/skus/sku/review", json=edit).status_code == 200
    assert runner._is_already_passed(run)
    assert json.loads(checkpoint.read_text())["task_outputs"]["copy_fields"]["ai_title_ko"] == "new"


def test_console_serves_valid_javascript(console):
    client, _ = console
    script = client.get("/").text.split("<script>")[1].split("</script>")[0]
    assert r"'\n\n--- conflicts_resolved ---\n'" in script
    if node := shutil.which("node"):
        subprocess.run([node, "--check"], input=script, text=True, check=True)


def test_repeat_vector_preview_uses_original_image(console):
    client, run = console
    (run / "ai_fields.json").write_text('{"needs_human_review":true}')
    images = run / "ai_images"
    images.mkdir()
    base = images / "z_original.png"
    Image.new("RGB", (512, 512), "white").save(base)
    url = "/api/skus/sku/vector-rerender"
    first = {"headline_ko": "First", "subheadline_ko": "1", "position": "top-left"}
    second = {"headline_ko": "Second", "subheadline_ko": "2", "position": "bottom-right"}
    assert client.post(url, json=first).status_code == 200
    assert client.post(url, json=second).status_code == 200
    expected = run / "expected.png"
    render_korean_vector_overlay(base_image_path=base, output_path=expected, **second)
    assert (images / "human_vector_rerender.png").read_bytes() == expected.read_bytes()
    sku = client.get("/api/skus").json()["skus"][0]
    assert sku["raw_image_candidates"] == ["ai_images/z_original.png"]
    assert client.get(sku["vector_preview_url"]).content == expected.read_bytes()
    assert sku["needs_human_review"] and not sku["ai_images"]
    base.unlink()
    assert client.post(url, json=first).status_code == 400
