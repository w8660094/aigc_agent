import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from public_agent.review_console import create_review_app


def _write(run, key, dag=False):
    run.mkdir(parents=True, exist_ok=True)
    path = run / ("orchestrator_result.json" if dag else "ai_fields.json")
    data = {"product_key": key, "needs_human_review": True}
    if dag:
        data.update(status="completed", task_outputs={"copy_fields": {"ai_title_ko": key}})
    else:
        data["ai_text_fields"] = {"ai_title_ko": key}
    path.write_text(json.dumps(data))
    return path


def _app(root, *roots):
    return create_review_app(list(roots), root / "review.db", Path(__file__).resolve().parents[1] / "skills")


def _items(client):
    return {s["product_key"]: s for s in client.get("/api/skus").json()["skus"]}


@pytest.mark.parametrize("shared", [False, True])
def test_same_name_checkpoints_are_independently_reviewable(tmp_path, shared):
    a, b = tmp_path / "a", tmp_path / "b"
    first = _write(a / "sku", "first")
    second = _write((a if shared else b) / "sku", "second", dag=shared)
    before = first.read_bytes()
    with TestClient(_app(tmp_path, a, b, a / "sku")) as client:
        items = _items(client)
        assert set(items) == {"first", "second"}
        ids = {key: value["run_id"] for key, value in items.items()}
        assert ids["first"] != ids["second"]
        change = {"ai_title_ko": "edited"}
        assert client.post("/api/skus/sku/review", json=change).status_code == 409
        assert client.post(f"/api/skus/{ids['second']}/review", json=change).status_code == 200
        assert first.read_bytes() == before
        assert json.loads(second.read_text())["human_reviewed"]
        assert _items(client)["second"]["ai_text_fields"]["ai_title_ko"] == "edited"
        assert client.get("/api/skus?filter=dlq").json()["total"] == 1
    with TestClient(_app(tmp_path, b, a)) as client:
        assert {k: v["run_id"] for k, v in _items(client).items()} == ids


def test_ambiguous_legacy_route_cannot_read_or_write_first_match(tmp_path):
    base = tmp_path / "out"
    for key in ("a", "b"):
        _write(base / key / "sku", key)
    with TestClient(_app(tmp_path, base)) as client:
        url = "/api/skus/sku"
        assert client.post(url + "/review", json={}).status_code == 409
        assert client.get(url + "/asset/ai_fields.json").status_code == 409
        assert client.post(url + "/vector-rerender", json={"headline_ko": "A", "subheadline_ko": "B"}).status_code == 409
        for key, sku in _items(client).items():
            asset = client.get(f"/api/skus/{sku['run_id']}/asset/ai_fields.json")
            assert asset.json()["product_key"] == key


def test_shared_preview_files_do_not_overwrite_each_other(tmp_path):
    run = tmp_path / "out" / "sku"
    _write(run, "runtime")
    _write(run, "dag", dag=True)
    (run / "ai_images").mkdir()
    Image.new("RGB", (512, 512), "white").save(run / "ai_images/hero_clean_raw.png")
    with TestClient(_app(tmp_path, run.parent)) as client:
        previews = {}
        for key, sku in _items(client).items():
            res = client.post(f"/api/skus/{sku['run_id']}/vector-rerender",
                              json={"headline_ko": key, "subheadline_ko": "subtitle"})
            assert res.status_code == 200
            previews[key] = client.get(res.json()["vector_preview_url"]).content
        assert len(set(previews.values())) == 2
        for key, sku in _items(client).items():
            assert client.get(sku["vector_preview_url"]).content == previews[key]
            assert sku["raw_image_candidates"] == ["ai_images/hero_clean_raw.png"]


def test_stale_review_cannot_overwrite_newer_decision(tmp_path):
    run = tmp_path / "out" / "sku"
    path = _write(run, "first", dag=True)
    with TestClient(_app(tmp_path, run.parent)) as client:
        item = _items(client)["first"]
        stale = {"ai_title_ko": "stale", "revision": item.get("revision")}
        url = "/api/skus/sku/review"
        assert client.post(url, json={"ai_title_ko": "latest", "mark_approved": False}).status_code == 200
        before = path.read_bytes()
        assert client.post(url, json=stale).status_code == 409
        assert path.read_bytes() == before
        fresh = _items(client)["first"]["revision"]
        assert client.post(url, json={"revision": fresh}).status_code == 200


def test_reused_name_with_identical_contents_rejects_stale_form(tmp_path):
    root = tmp_path / "out"
    original = _write(root / "a" / "sku", "key")
    with TestClient(_app(tmp_path, root)) as client:
        item = _items(client)["key"]
        original.unlink()
        replacement = _write(root / "b" / "sku", "key")
        body = {"revision": item.get("revision"), "review_note": "wrong run"}
        assert client.post("/api/skus/sku/review", json=body).status_code == 409
        assert "review_note" not in json.loads(replacement.read_text())


def test_only_one_writer_can_accept_same_revision(tmp_path):
    run = tmp_path / "out" / "sku"
    path = _write(run, "key")
    gate = Barrier(2)
    with TestClient(_app(tmp_path, run.parent)) as a, TestClient(_app(tmp_path, run.parent)) as b:
        revision = _items(a)["key"].get("revision")

        def submit(client, title):
            gate.wait(timeout=10)
            request = {"revision": revision, "ai_title_ko": title}
            return client.post("/api/skus/sku/review", json=request).status_code

        with ThreadPoolExecutor(2) as pool:
            statuses = list(pool.map(submit, (a, b), ("one", "two")))
        assert sorted(statuses) == [200, 409]
        title = json.loads(path.read_text())["ai_text_fields"]["ai_title_ko"]
        assert title == ("one", "two")[statuses.index(200)]


def test_review_detects_copy_changed_outside_checkpoint(tmp_path):
    run = tmp_path / "out" / "sku"
    path = _write(run, "original", dag=True)
    artifact = run / "copy_fields.json"
    data = json.loads(path.read_text())
    data["task_outputs"]["copy_fields"]["artifact_path"] = str(artifact)
    path.write_text(json.dumps(data))
    artifact.write_text('{"ai_title_ko":"original"}')
    with TestClient(_app(tmp_path, run.parent)) as client:
        sku = _items(client)["original"]
        artifact.write_text('{"ai_title_ko":"newer"}')
        body = {"revision": sku.get("revision"), "ai_title_ko": "stale"}
        assert client.post("/api/skus/sku/review", json=body).status_code == 409
        assert json.loads(artifact.read_text())["ai_title_ko"] == "newer"
        assert json.loads(path.read_text()) == data
