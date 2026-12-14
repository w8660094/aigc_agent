import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from public_agent.batch_runner import AsyncBatchRunner
from public_agent.review_console import create_review_app
from public_agent.tools.vector_layout import render_korean_vector_overlay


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
    assert not (run / ".review_copy_draft.json").exists()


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


def test_conflict_before_open_rejects_full_form_and_allows_explicit_draft_adoption(console):
    client, run = console
    artifact = run / "copy_fields.json"
    artifact.write_text('{"ai_title_ko":"newer","ai_summary_ko":"keep"}')
    output = {"artifact_path": str(artifact), "ai_title_ko": "old", "ai_summary_ko": "keep"}
    checkpoint = run / "orchestrator_result.json"
    checkpoint.write_text(json.dumps({
        "status": "completed", "needs_human_review": False, "task_outputs": {"copy_fields": output},
    }))
    before = checkpoint.read_bytes(), artifact.read_bytes()
    sku, = client.get("/api/skus").json()["skus"]
    revision = sku["revision"]
    # Old clients send all displayed fields, including unchanged values.
    url = "/api/skus/sku/review"
    stale = {"revision": revision, "ai_title_ko": "old", "ai_summary_ko": "keep", "mark_approved": True}
    assert client.post(url, json=stale).status_code == 409
    assert client.post(url, json={"ai_title_ko": "other"}).status_code == 409
    assert sku["needs_human_review"] and sku["review_blocked_reason"]
    assert sku["copy_conflicts"] == {"ai_title_ko": {"checkpoint": "old", "artifact": "newer"}}
    assert client.get("/api/skus?filter=passed").json()["total"] == 0
    adopt = {"accept_copy_artifact": True, "mark_approved": False}
    assert client.post(url, json=adopt).status_code == 409
    assert client.post(url, json={**adopt, "revision": revision, "mark_approved": True}).status_code == 409
    assert (checkpoint.read_bytes(), artifact.read_bytes()) == before

    artifact.write_text('{"ai_title_ko":"latest","ai_summary_ko":"keep"}')
    assert client.post(url, json={**adopt, "revision": revision}).status_code == 409
    fresh, = client.get("/api/skus").json()["skus"]
    assert client.post(url, json={**adopt, "revision": fresh["revision"]}).status_code == 200
    draft, = client.get("/api/skus").json()["skus"]
    assert not draft["copy_conflicts"] and not draft["review_blocked_reason"]
    assert draft["ai_text_fields"] == {**output, "ai_title_ko": "latest"}
    assert draft["needs_human_review"] and not draft["human_reviewed"]
    assert client.post(url, json={"revision": draft["revision"]}).status_code == 200
    assert client.get("/api/skus?filter=passed").json()["total"] == 1


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_blocked_descendants_allow_drafts_only_outside_pending_batch(console, status):
    client, run = console
    checkpoint = run / "orchestrator_result.json"
    payload = {"status": status, "task_outputs": {"copy_fields": {"ai_title_ko": "bad"}},
               "blocked_tasks": {"scene": ["copy_fields"]}, "needs_human_review": False}
    checkpoint.write_text(json.dumps(payload))
    sku, = client.get("/api/skus").json()["skus"]
    url = "/api/skus/sku/review"
    edit = {"ai_title_ko": "repair", "revision": sku["revision"]}
    assert client.post(url, json=edit).status_code == 409
    assert sku["review_blocked_reason"] and sku["needs_human_review"]
    assert client.get("/api/skus?filter=passed").json()["total"] == 0
    edit["mark_approved"] = False
    pending = run / f".{checkpoint.name}.pending"
    pending.touch()
    assert client.post(url, json=edit).status_code == 409
    assert json.loads(checkpoint.read_text()) == payload
    sidecar = run / ".review_copy_draft.json"
    assert not sidecar.exists()
    assert "缺少输入指纹" in sku["review_blocked_reason"]
    pending.unlink()
    assert client.post(url, json=edit).status_code == 200
    updated = json.loads(checkpoint.read_text())
    assert updated["task_outputs"]["copy_fields"]["ai_title_ko"] == "repair"
    assert updated["needs_human_review"] and not updated["human_reviewed"]
    assert updated["blocked_tasks"] == payload["blocked_tasks"]
    assert json.loads(sidecar.read_text())["review_input_hash"] is None
    assert client.post(url, json={"mark_approved": True}).status_code == 409


@pytest.mark.parametrize("content", ["{", "[]"])
def test_malformed_checkpoint_does_not_hide_healthy_runs(console, content):
    client, run = console
    (run / "ai_fields.json").write_text('{"needs_human_review":false}')
    other = run.parent / "broken"
    other.mkdir()
    broken = other / "orchestrator_result.json"
    broken.write_text(content)
    good, = client.get("/api/skus?filter=passed").json()["skus"]
    assert good["run_name"] == "sku"
    bad, = client.get("/api/skus?filter=dlq").json()["skus"]
    assert bad["review_blocked_reason"] and bad["run_name"] == "broken"
    assert client.post("/api/skus/broken/review", json={}).status_code == 409
    assert broken.read_text() == content


def test_console_submits_only_edited_fields_and_adopts_as_draft(console):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to run the console form")
    client, _ = console
    script = client.get("/").text.split("<script>")[1].split("</script>")[0]
    save = script[script.index("async function saveSku("):script.index("async function rerenderVector(")]
    harness = r"""
    const assert = require('node:assert/strict');
    const requests = [];
    const inputs = {
      'card-sku': {dataset: {revision: 'initial'}},
      'title-ko-sku': {tagName: 'INPUT', value: 'edited', defaultValue: 'old'},
      'hero-h-sku': {tagName: 'INPUT', value: 'two lines', defaultValue: 'two\n lines'},
      'sum-ko-sku': {tagName: 'TEXTAREA', value: '', defaultValue: 'clear this'},
    };
    const document = {getElementById: id => inputs[id] || {tagName:'INPUT', value:'', defaultValue:''}};
    const fetch = async (url, req) => { requests.push(JSON.parse(req.body)); return {ok: true}; };
    const loadData = () => {};
    (async () => {
      await saveSku('sku');
      assert.deepEqual(requests[0], {revision:'initial', mark_approved:true, accept_copy_artifact:false,
                                     ai_title_ko:'edited', ai_summary_ko:'', evolve_pattern_key:null});
      await saveSku('sku', false, true);
      assert.deepEqual(requests[1], {revision:'initial', mark_approved:false, accept_copy_artifact:true});
    })().catch(err => {console.error(err); process.exitCode = 1;});
    """
    subprocess.run([node], input=save + harness, text=True, check=True)


def test_blocked_copy_draft_tracks_only_reviewed_fields_for_the_same_input(console):
    client, run = console
    checkpoint = run / "orchestrator_result.json"
    artifact = run / "copy_fields.json"
    sidecar = run / ".review_copy_draft.json"
    fields = {"ai_title_ko": "bad", "ai_title_zh": "regenerate", "ai_summary_ko": "old"}
    artifact.write_text(json.dumps(fields))
    binding = {"product_key": "item", "user_prompt": "make copy", "review_input_hash": "first"}
    checkpoint.write_text(json.dumps({
        **binding, "status": "incomplete", "blocked_tasks": {"scene": ["listing"]},
        "plan": {"tasks": [{"task_id": "listing", "tool_name": "generate_korean_copy"}]},
        "task_outputs": {"listing": {**fields, "artifact_path": str(artifact)}},
    }))

    def save(**edits):
        sku, = client.get("/api/skus").json()["skus"]
        data = {**edits, "mark_approved": False, "revision": sku["revision"]}
        assert client.post("/api/skus/sku/review", json=data).status_code == 200

    save(ai_title_ko="repaired", ai_title_zh="regenerate", review_note="checked")
    expected = {**binding, "task_id": "listing", "fields": {"ai_title_ko": "repaired"}, "review_note": "checked"}
    assert json.loads(sidecar.read_text()) == expected
    # Accepting a local edit records only that difference and retains the prior edit.
    artifact.write_text(json.dumps({**fields, "ai_title_ko": "repaired", "ai_summary_ko": "new"}))
    save(accept_copy_artifact=True)
    expected["fields"]["ai_summary_ko"] = "new"
    assert json.loads(sidecar.read_text()) == expected
    # Reusing the output directory for a different input must not carry over edits.
    checkpoint.write_text(json.dumps({**json.loads(checkpoint.read_text()), "review_input_hash": "second"}))
    save(ai_summary_ko="replacement")
    updated = json.loads(sidecar.read_text())
    assert updated["fields"] == {"ai_summary_ko": "replacement"}
    assert updated["review_input_hash"] == "second"


@pytest.mark.parametrize("kind", ["malformed", "symlink", "stale"])
def test_blocked_draft_is_checked_before_writing_copy(console, kind):
    client, run = console
    checkpoint = run / "orchestrator_result.json"
    artifact = run / "copy_fields.json"
    fields = {"ai_title_ko": "original"}
    artifact.write_text(json.dumps(fields))
    checkpoint.write_text(json.dumps({
        "status": "incomplete", "blocked_tasks": {"scene": ["copy_fields"]},
        "task_outputs": {"copy_fields": {**fields, "artifact_path": str(artifact)}},
    }))
    before = checkpoint.read_bytes(), artifact.read_bytes()
    sku, = client.get("/api/skus").json()["skus"]
    sidecar = run / ".review_copy_draft.json"
    if kind == "symlink":
        sidecar.symlink_to(checkpoint)
    else:
        sidecar.write_text("{" if kind == "malformed" else '{"fields":{"ai_title_ko":"original"}}')
    data = {"mark_approved": False, "ai_title_ko": "overwrite", "revision": sku["revision"]}
    assert client.post("/api/skus/sku/review", json=data).status_code == 409
    assert (checkpoint.read_bytes(), artifact.read_bytes()) == before
