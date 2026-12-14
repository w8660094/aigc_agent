import asyncio

import pytest

from aigc_agent.memory import ProjectMemoryStore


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
