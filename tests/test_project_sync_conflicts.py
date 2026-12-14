import asyncio

import pytest

from public_agent.memory import ProjectMemoryStore


@pytest.mark.parametrize("archive", [False, True])
def test_stale_edit_cannot_replace_or_archive_newer_memory(tmp_path, archive):
    async def run():
        store = ProjectMemoryStore(tmp_path / "memory.db", export_root=tmp_path / "projects")
        await store.upsert_memory("brand", "first", memory_key="rule")
        path = tmp_path / "projects/brand/entries/rule.md"
        old = path.read_text(encoding="utf-8")
        await store.upsert_memory("brand", "second", memory_key="rule")
        stale = old.replace("status: active", "status: archived") if archive else old.replace("first", "edited")
        path.write_text(stale, encoding="utf-8")
        with pytest.raises(ValueError, match="version conflict"):
            await store.upsert_memory(["other", "brand"], "pending", memory_key="note")
        assert path.read_text(encoding="utf-8") == stale
        entry, = await store.list_project_memories("brand", sync_disk_edits=False)
        assert (entry.content, entry.version) == ("second", 2)
        # A rolled-back fan-out must not be reimported on a later read.
        assert not await store.list_project_memories("other")

    asyncio.run(run())


def test_disk_roundtrip_and_title_preserving_upsert_are_idempotent(tmp_path):
    async def run():
        store = ProjectMemoryStore(tmp_path / "memory.db", export_root=tmp_path / "projects")
        await store.upsert_memory("brand", "same", memory_key="rule", title="Guide", importance=0.7654321)
        assert (await store.sync_from_disk())["updated"] == 0
        result = await store.upsert_memory("brand", "same", memory_key="rule", importance=0.7654321)
        entry, = result.entries
        assert (entry.title, entry.importance, entry.version) == ("Guide", 0.7654321, 1)

    asyncio.run(run())


def test_tag_change_advances_version_and_invalidates_old_copy(tmp_path):
    async def run():
        store = ProjectMemoryStore(tmp_path / "memory.db", export_root=tmp_path / "projects")
        await store.upsert_memory("brand", "same", memory_key="rule")
        path = tmp_path / "projects/brand/entries/rule.md"
        old = path.read_text(encoding="utf-8")
        result = await store.upsert_memory("brand", "same", memory_key="rule", tags=["new"])
        assert result.entries[0].version == 2
        path.write_text(old, encoding="utf-8")
        with pytest.raises(ValueError, match="version conflict"):
            await store.sync_from_disk(["brand"])
        entry, = await store.list_project_memories("brand", sync_disk_edits=False)
        assert entry.tags == ["new"]

    asyncio.run(run())


def test_conflicted_project_does_not_break_console_or_other_sync(tmp_path):
    from pathlib import Path

    from fastapi.testclient import TestClient

    from public_agent.review_console import create_review_app

    db = tmp_path / "db"
    store = ProjectMemoryStore(db, export_root=tmp_path / "projects")
    app = create_review_app([tmp_path / "runs"], db, Path(__file__).resolve().parents[1] / "skills",
                            project_memory_store=store)
    with TestClient(app, raise_server_exceptions=False) as client:
        write = "/api/memories/projects/write"
        data = {"project_ids": ["a", "b"], "content": "first", "memory_key": "rule"}
        assert client.post(write, json=data).status_code == 200
        a = tmp_path / "projects/a/entries/rule.md"
        b = tmp_path / "projects/b/entries/rule.md"
        old = a.read_text()
        assert client.post(write, json={**data, "project_ids": ["a"], "content": "second"}).status_code == 200
        a.write_text(old)
        b.write_text(b.read_text().replace("first", "human"))
        for route in ("overview", "projects"):
            res = client.get("/api/memories/" + route)
            assert res.status_code == 200
            projects = {p["project_id"]: p for p in res.json()["projects"]}
            assert "version conflict" in projects["a"]["sync_conflict"]
            assert not projects["b"].get("sync_conflict")
        assert client.get("/api/memories/projects/b").json()["entries"][0]["content"] == "human"
        assert client.get("/api/memories/projects/a").status_code == 409
        assert client.get("/api/memories/projects-recall?project_ids=a").status_code == 409
        assert client.post(write, json=data).status_code == 409
        assert client.post("/api/memories/projects/a/archive", json={"memory_key": "rule"}).status_code == 409
        assert a.read_text() == old


@pytest.mark.parametrize("copy_by_id", [True, False])
def test_duplicate_entry_preserves_both_files_and_committed_version(tmp_path, copy_by_id):
    async def run():
        store = ProjectMemoryStore(tmp_path / "db", export_root=tmp_path / "projects")
        await store.upsert_memory("a", "first", memory_key="rule")
        a = tmp_path / "projects/a/entries/rule.md"
        b = a.with_name("rule_copy.md")
        a.write_text(a.read_text().replace("first", "human"))
        b.write_text(a.read_text().replace("human", "copy") if copy_by_id else "---\nmemory_key: rule\n---\ncopy")
        with pytest.raises(ValueError, match="duplicate"):
            await store.sync_from_disk(["a"])
        assert "human" in a.read_text() and "copy" in b.read_text()
        entry, = await store.list_project_memories("a", sync_disk_edits=False)
        assert (entry.content, entry.version) == ("first", 1)

    asyncio.run(run())


def test_second_project_export_error_rolls_back_files_and_database(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    async def run():
        root = tmp_path / "projects"
        store = ProjectMemoryStore(tmp_path / "db", export_root=root)
        await store.upsert_memory(["a", "b"], "first", memory_key="rule")
        files = {p: p.read_bytes() for p in root.rglob("*.md")}
        replace = os.replace

        def fail_second(source, target):
            if Path(target) == root / "b/MEMORY.md":
                raise OSError("simulated I/O failure")
            return replace(source, target)

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", fail_second)
            with pytest.raises(OSError, match="simulated"):
                await store.upsert_memory(["a", "b"], "second", memory_key="rule")
        assert {p: p.read_bytes() for p in root.rglob("*.md")} == files
        entries = await store.list_project_memories(["a", "b"])
        assert [(e.content, e.version) for e in entries] == [("first", 1)] * 2
        await store.upsert_memory(["a", "b"], "retry", memory_key="rule")
        assert all(e.version == 2 for e in await store.list_project_memories(["a", "b"]))

    asyncio.run(run())


@pytest.mark.parametrize("committed", [False, True])
def test_new_store_recovers_export_interrupted_at_commit(tmp_path, monkeypatch, committed):
    import aiosqlite

    async def run():
        root = tmp_path / "projects"
        store = ProjectMemoryStore(tmp_path / "db", export_root=root)
        await store.upsert_memory(["a", "b"], "first", memory_key="rule")
        commit = aiosqlite.Connection.commit

        async def interrupted(db):
            if not db.in_transaction:  # schema initialization
                return await commit(db)
            if committed:
                await commit(db)
            raise asyncio.CancelledError()

        with monkeypatch.context() as patch:
            patch.setattr(aiosqlite.Connection, "commit", interrupted)
            with pytest.raises(asyncio.CancelledError):
                await store.upsert_memory(["a", "b"], "second", memory_key="rule")
        assert list(root.glob(".memory-*.undo"))
        reopened = ProjectMemoryStore(tmp_path / "db", export_root=root)
        entries = await reopened.list_project_memories(["a", "b"])
        expected = ("second", 2) if committed else ("first", 1)
        assert [(e.content, e.version) for e in entries] == [expected] * 2
        for project in ("a", "b"):
            assert expected[0] in (root / project / "entries/rule.md").read_text()
        assert not list(root.glob(".memory-*.undo"))

    asyncio.run(run())
