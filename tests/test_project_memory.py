from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from public_agent.memory import (
    LongTermMemoryStore,
    ProjectMemoryStore,
    ThreadSessionStore,
    validate_project_id,
)
from public_agent.orchestrator import DAGReActOrchestrator, ThreadOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.sop.skill_engine import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def test_multi_project_read_precedence_conflict_resolution_and_bilingual_search(tmp_path: Path) -> None:
    """Simultaneous multi-project read merges memories across 3 projects and resolves same memory_key
    by left->right precedence (general brand -> channel -> specific campaign)."""

    async def _run() -> None:
        store = ProjectMemoryStore(tmp_path / "memory.db", export_root=tmp_path / "project_memories")
        await store.init_schema()

        # Project 1 (Broadest): Brand Global Guidelines
        await store.upsert_memory(
            "brand-global",
            "默认主图背景使用暖米白大理石（#F7F4EE），禁止杂乱道具。",
            category="brand_guideline",
            title="默认主图背景",
            memory_key="hero_bg_palette",
            tags=["视觉", "背景", "marble"],
            importance=0.9,
        )
        await store.upsert_memory(
            "brand-global",
            "品牌调性定位：圣水洞极简高级感，全程采用自然韩语 해요체。",
            category="brand_guideline",
            title="品牌文案调性",
            memory_key="brand_tone",
            tags=["调性", "해요체"],
            importance=0.95,
        )

        # Project 2 (Channel): Coupang Korea Rules
        await store.upsert_memory(
            "coupang-kr",
            "Coupang 1:1 主图严禁在图片内烧录韩元价格、星级评分或未经证实的尺寸。",
            category="decision",
            title="Coupang主图红线",
            memory_key="coupang_visual_redline",
            tags=["coupang", "合规"],
            importance=0.95,
        )

        # Project 3 (Most Specific): Q4 Hair Campaign overrides `hero_bg_palette`!
        await store.upsert_memory(
            "hair-q4-campaign",
            "Q4 大促发饰活动限定：主图背景改用浅香槟丝绸质感底纹，但保留左上角 30% 纯净留白。",
            category="decision",
            title="Q4发饰活动限定背景",
            memory_key="hero_bg_palette",
            tags=["Q4", "发饰", "背景", "丝绸"],
            importance=0.92,
        )

        # Simultaneous read across all 3 projects (ordered general -> specific)
        recall = await store.recall_multi_project(
            project_ids=["brand-global", "coupang-kr", "hair-q4-campaign"],
            query="主图 背景 文案 调性 coupang",
            top_k=10,
        )

        assert recall.per_project_counts == {
            "brand-global": 2,
            "coupang-kr": 1,
            "hair-q4-campaign": 1,
        }
        # Conflict on `hero_bg_palette` must be resolved in favor of `hair-q4-campaign`!
        assert len(recall.conflicts_resolved) == 1
        assert recall.conflicts_resolved[0]["memory_key"] == "hero_bg_palette"
        assert recall.conflicts_resolved[0]["winner_project_id"] == "hair-q4-campaign"
        assert recall.conflicts_resolved[0]["overridden_projects"] == ["brand-global"]

        # Merged recall has 3 effective memories (brand_tone + coupang_visual_redline + overridden hero_bg_palette)
        keys = {h.entry.memory_key for h in recall.hits}
        assert keys == {"brand_tone", "coupang_visual_redline", "hero_bg_palette"}
        bg_hit = next(h for h in recall.hits if h.entry.memory_key == "hero_bg_palette")
        assert bg_hit.entry.project_id == "hair-q4-campaign"
        assert "香槟丝绸" in bg_hit.entry.content
        assert bg_hit.overridden_projects == ["brand-global"]
        assert "MULTI-PROJECT MEMORY CONTEXT" in recall.context_block

        # Verify Claude-Code-style MEMORY.md auto-exports exist for all 3 projects
        for pid in ("brand-global", "coupang-kr", "hair-q4-campaign"):
            md = tmp_path / "project_memories" / pid / "MEMORY.md"
            assert md.is_file()
            assert f"# Project Memory Index — `{pid}`" in md.read_text(encoding="utf-8")

    asyncio.run(_run())


def test_multi_project_fanout_write_permissions_versioning_and_markdown_roundtrip(tmp_path: Path) -> None:
    """Simultaneous write into multiple projects, idempotent version bump, strict write permission boundary,
    archival, path traversal validation, and human Markdown import."""

    async def _run() -> None:
        store = ProjectMemoryStore(tmp_path / "memory.db", export_root=tmp_path / "pmem")

        # 1. Path traversal guard
        with pytest.raises(ValueError, match="Invalid project_id"):
            validate_project_id("../escape")

        # 2. Simultaneous fan-out write to 2 projects in one atomic call
        w1 = await store.upsert_memory(
            project_ids=["proj-alpha", "proj-beta"],
            content="抓夹多件套信息图统一使用 2x2 圆角卡片结构，禁用扁平剪影。",
            category="decision",
            title="信息图版式规范",
            memory_key="infographic_layout",
            tags=["infographic", "2x2"],
            importance=0.85,
            allowed_write_project_ids=["proj-alpha", "proj-beta"],
        )
        assert w1.written_projects == ["proj-alpha", "proj-beta"]
        assert len(w1.entries) == 2
        assert all(e.version == 1 for e in w1.entries)
        assert set(w1.exported_markdown_paths.keys()) == {"proj-alpha", "proj-beta"}

        # 3. Idempotent upsert on same `memory_key` increments version to v2
        w2 = await store.upsert_memory(
            project_ids=["proj-alpha"],
            content="抓夹多件套信息图统一使用 2x2 圆角白卡 + 细线分割，每卡展示真实3D实物。",
            category="decision",
            title="信息图版式规范v2",
            memory_key="infographic_layout",
            tags=["3D"],
            importance=0.90,
            allowed_write_project_ids=["proj-alpha", "proj-beta"],
        )
        assert w2.entries[0].version == 2
        assert "3D" in w2.entries[0].tags and "infographic" in w2.entries[0].tags

        # 4. Strict write permission isolation: writing to read-only `brand-readonly` raises PermissionError
        with pytest.raises(PermissionError, match="Write denied"):
            await store.upsert_memory(
                project_ids=["proj-alpha", "brand-readonly"],
                content="Should be blocked",
                allowed_write_project_ids=["proj-alpha"],
            )

        # 5. Soft archive removes entry from active recall and updates MEMORY.md
        archived_n = await store.archive_memory(
            "proj-beta",
            memory_key="infographic_layout",
            allowed_write_project_ids=["proj-beta"],
        )
        assert archived_n == 1
        beta_entries = await store.list_project_memories("proj-beta")
        assert beta_entries == []

        # 6. Import human-authored PROJECT.md into a new project
        human_md = tmp_path / "PROJECT.md"
        human_md.write_text(
            "# Human Project Notes\n\n"
            "## brand_guideline\n"
            "- `key=color_rule` 严禁高饱和荧光色背景，统一使用低饱和奶油系。\n"
            "## lesson\n"
            "- 多件套发饰必须逐件点名轮廓形状以防漏件。\n",
            encoding="utf-8",
        )
        count = await store.import_markdown_file("proj-imported", human_md)
        assert count == 2
        imp_entries = await store.list_project_memories("proj-imported")
        assert len(imp_entries) == 2
        assert any(e.memory_key == "color_rule" and e.category == "brand_guideline" for e in imp_entries)

    asyncio.run(_run())


def test_orchestrator_and_thread_multi_project_memory_end_to_end(tmp_path: Path) -> None:
    """End-to-end linkage:
    1) Pre-seed 2 projects (`brand-core` + `q4-campaign`).
    2) Run DAGReActOrchestrator with Macro Gate 2.1 multi-project recall, in-DAG `project_memory_read`
       & multi-target `project_memory_write`, plus `auto_write_project_lesson=True`.
    3) Verify read/write isolation AND ThreadOrchestrator persistence across turns.
    """

    class _SimpleTextClient:
        async def chat_json(self, **kwargs):
            sys_msg = str((kwargs.get("messages") or [{}])[0].get("content", ""))
            if "Text Auto-Judge" in sys_msg:
                return {
                    "model": "test-llm",
                    "data": {
                        "rubric": {
                            "fact_grounding": 5,
                            "sop_adherence": 5,
                            "distinctiveness_and_info_density": 5,
                            "tone_and_fluency": 5,
                            "conciseness_and_clarity": 5,
                        },
                        "issues": [],
                        "suggested_fix": "",
                    },
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                }
            return {
                "model": "test-llm",
                "data": {"content": "무광 블랙 플라스틱 집게핀 4종 데일리 세트"},
                "usage": {"prompt_tokens": 100, "completion_tokens": 30},
            }

    async def _run() -> None:
        db_path = tmp_path / "memory.db"
        ltm = LongTermMemoryStore(db_path)
        pm = ProjectMemoryStore(db_path, export_root=tmp_path / "project_memories")
        await pm.upsert_memory(
            "brand-core",
            "品牌统一规则：严禁夸张功效词，标题保持 35 字以内自然韩语。",
            category="brand_guideline",
            memory_key="title_rule",
            importance=0.95,
        )
        await pm.upsert_memory(
            "q4-campaign",
            "Q4 活动补充：发饰类标题优先突出 '무광 블랙' 与 '4종 세트' 核心属性。",
            category="decision",
            memory_key="q4_focus",
            importance=0.90,
        )

        orch = DAGReActOrchestrator(
            client=_SimpleTextClient(),  # type: ignore[arg-type]
            skill_registry=SkillRegistry(REPO_ROOT / "skills"),
            memory_store=ltm,
            project_memory=pm,
        )

        plan = ExecutionPlan(
            plan_summary="Multi-project read + generate title + fan-out write memory",
            tasks=[
                PlanTask(
                    task_id="read_pm",
                    title="Read Multi-Project Memories",
                    tool_name="project_memory_read",
                    goal="Inspect both brand-core and q4-campaign rules",
                    params={"project_ids": ["brand-core", "q4-campaign"], "query": "标题 发饰"},
                ),
                PlanTask(
                    task_id="gen_title",
                    title="Generate Korean Title",
                    tool_name="generate_text_artifact",
                    depends_on=["read_pm"],
                    goal="Generate Coupang title",
                    params={"task_type": "title", "output_format": "string"},
                ),
                PlanTask(
                    task_id="write_pm",
                    title="Write Decision to Multiple Projects",
                    tool_name="project_memory_write",
                    depends_on=["gen_title"],
                    goal="Persist validated title pattern to both q4-campaign and hair-archive",
                    params={
                        "project_ids": ["q4-campaign", "hair-archive"],
                        "category": "lesson",
                        "title": "Validated Hair Clip Title Pattern",
                        "memory_key": "hair_clip_title_pattern",
                        "content": "发饰标题突出 '무광 블랙' + '4종 세트' 一次通过自动质检。",
                        "importance": 0.85,
                    },
                ),
            ],
        )

        # Use ThreadOrchestrator so we also verify multi-turn persistence of project_ids!
        t_orch = ThreadOrchestrator(orch, ThreadSessionStore(tmp_path / "threads"))
        res = await t_orch.run_turn(
            user_prompt="读取品牌和Q4活动项目记忆，生成合规标题，并将经验写入两个项目。",
            product_json_path=SAMPLE_JSON,
            main_image_path=SAMPLE_IMG,
            prebuilt_plan=plan,
            enable_progressive_routing=False,
            project_ids=["brand-core", "q4-campaign"],
            write_project_ids=["q4-campaign", "hair-archive"],
            auto_write_project_lesson=True,
        )

        assert res["status"] == "completed"
        assert res["project_ids"] == ["brand-core", "q4-campaign"]
        assert res["write_project_ids"] == ["q4-campaign", "hair-archive"]
        assert len(res["project_memory_citations"]) >= 2
        # Both explicit fan-out write (2 projects) + auto_write_project_lesson (2 projects) = 4 write records!
        assert len(res["project_memory_writes"]) == 4

        # Verify both target projects actually have the written memories & MEMORY.md files
        q4_entries = await pm.list_project_memories("q4-campaign")
        archive_entries = await pm.list_project_memories("hair-archive")
        assert any(e.memory_key == "hair_clip_title_pattern" for e in q4_entries)
        assert any(e.memory_key == "hair_clip_title_pattern" for e in archive_entries)
        assert any(e.source == "orchestrator_auto" for e in archive_entries)
        assert (tmp_path / "project_memories" / "hair-archive" / "MEMORY.md").is_file()

        # Verify `brand-core` (read-only!) was NEVER polluted!
        brand_entries = await pm.list_project_memories("brand-core")
        assert len(brand_entries) == 1
        assert brand_entries[0].memory_key == "title_rule"

        # Verify ThreadSessionState persisted project bindings for Turn 2+
        loaded_state = t_orch.store.load(res["thread_id"])
        assert loaded_state.project_ids == ["brand-core", "q4-campaign"]
        assert loaded_state.write_project_ids == ["q4-campaign", "hair-archive"]

        # Verify `orchestrator_result.json` on disk matches the updated `project_memory_writes`
        disk_res = json.loads((Path(res["output_dir"]) / "orchestrator_result.json").read_text(encoding="utf-8"))
        assert len(disk_res["project_memory_writes"]) == 4

    asyncio.run(_run())


def test_long_term_memory_plaintext_markdown_auto_sync(tmp_path: Path) -> None:
    """L2 Semantic Memory and L3 Episodic Cases automatically sync to human-readable Markdown files."""
    from public_agent.memory import EpisodicCase, SemanticMemoryItem

    async def _run() -> None:
        ltm = LongTermMemoryStore(tmp_path / "memory.db", export_root=tmp_path / "memory_views")
        await ltm.init_schema()

        await ltm.upsert_semantic_memory(
            SemanticMemoryItem(
                scope_level="platform",
                scope_key="coupang",
                dimension="aesthetic_memory",
                content="主图保持 1:1 比例，严禁价格标签与星级角标。",
            )
        )
        await ltm.record_episodic_case(
            EpisodicCase(
                sku_key="6561756988",
                category_leaf="hair_accessories",
                outcome="positive",
                task_type="image",
                model_id="gemini-2.5-flash-image",
                prompt_or_rule="clean warm beige marble studio hero",
                lesson_summary="四件套发夹主体居中且无幻觉配件，一次通过 VLM 质检。",
                score=0.94,
            )
        )

        sem_md = tmp_path / "memory_views" / "SEMANTIC_MEMORY.md"
        epi_md = tmp_path / "memory_views" / "EPISODIC_CASES.md"
        assert sem_md.is_file()
        assert epi_md.is_file()
        assert "严禁价格标签" in sem_md.read_text(encoding="utf-8")
        assert "四件套发夹主体居中" in epi_md.read_text(encoding="utf-8")

        sems = await ltm.list_semantic_memories()
        epis = await ltm.list_episodic_cases()
        assert len(sems) == 1
        assert len(epis) == 1

        views = await ltm.export_markdown_views()
        assert Path(views["semantic_md"]).is_file()
        assert Path(views["episodic_md"]).is_file()

    asyncio.run(_run())


def test_project_memory_bidirectional_disk_sync_and_archive(tmp_path: Path) -> None:
    """Claude-Code-style `MEMORY.md` + `entries/<slug>.md` YAML-frontmatter files with bidirectional sync:
    1) Agent writes create `entries/<key>.md` and linked `MEMORY.md`.
    2) Human directly edits `entries/<key>.md` on disk -> next recall auto-syncs & bumps version to v2.
    3) Human drops a brand-new `.md` file into `entries/` (and even a brand-new project dir!) -> auto-discovered.
    4) Archiving moves the entry file from `entries/` into `archived/`.
    """

    async def _run() -> None:
        export_root = tmp_path / "project_memories"
        store = ProjectMemoryStore(tmp_path / "memory.db", export_root=export_root)
        await store.init_schema()

        await store.upsert_memory(
            "brand-core",
            "主图背景统一使用暖米白大理石。",
            category="brand_guideline",
            title="主图背景规范",
            memory_key="hero_bg",
            tags=["visual"],
            importance=0.9,
        )

        entry_file = export_root / "brand-core" / "entries" / "hero_bg.md"
        index_file = export_root / "brand-core" / "MEMORY.md"
        assert entry_file.is_file()
        assert index_file.is_file()
        assert "[主图背景规范](entries/hero_bg.md)" in index_file.read_text(encoding="utf-8")

        # Human directly edits `entries/hero_bg.md` on disk!
        orig_text = entry_file.read_text(encoding="utf-8")
        edited_text = orig_text.replace(
            "主图背景统一使用暖米白大理石。",
            "主图背景升级为低饱和浅燕麦色亚麻布纹，左上角留白 30%。",
        )
        entry_file.write_text(edited_text, encoding="utf-8")

        # Human also drops a brand-new plain Markdown file without YAML frontmatter!
        new_human_file = export_root / "brand-core" / "entries" / "shipping_redline.md"
        new_human_file.write_text(
            "# 物流文案红线\n\n严禁承诺次日达或免运费，除非 SKU 事实表包含 Rocket 标识。\n",
            encoding="utf-8",
        )

        # Human even creates a brand-new project directory directly on disk!
        disk_proj_entries = export_root / "human-new-proj" / "entries"
        disk_proj_entries.mkdir(parents=True, exist_ok=True)
        (disk_proj_entries / "launch_rule.md").write_text(
            "---\ncategory: decision\ntitle: 新品首发规则\nimportance: 0.88\ntags: [launch]\n---\n\n"
            "新品首周优先生成 1:1 主图与韩语 5 点卖点。\n",
            encoding="utf-8",
        )

        # Automatic discovery in list_projects()
        projs = await store.list_projects()
        proj_ids = {p["project_id"] for p in projs}
        assert {"brand-core", "human-new-proj"}.issubset(proj_ids)

        # Next multi-project recall auto-syncs all human disk edits & new files!
        recall = await store.recall_multi_project(["brand-core", "human-new-proj"], query="背景 物流 新品")
        by_key = {h.entry.memory_key: h.entry for h in recall.hits}
        assert "hero_bg" in by_key
        assert by_key["hero_bg"].version == 2
        assert "浅燕麦色亚麻布纹" in by_key["hero_bg"].content
        assert by_key["hero_bg"].source == "human_disk_sync"

        assert "shipping_redline" in by_key
        assert by_key["shipping_redline"].title == "物流文案红线"
        assert "Rocket" in by_key["shipping_redline"].content

        assert "launch_rule" in by_key
        assert by_key["launch_rule"].project_id == "human-new-proj"

        # Repeated read with no further edits must NOT bump version again (idempotent)
        recall2 = await store.recall_multi_project(["brand-core"], query="背景")
        hero_entry = next(h.entry for h in recall2.hits if h.entry.memory_key == "hero_bg")
        assert hero_entry.version == 2

        # Archiving via API moves `entries/hero_bg.md` into `archived/hero_bg.md`
        affected = await store.archive_memory("brand-core", memory_key="hero_bg")
        assert affected == 1
        assert not entry_file.exists()
        assert (export_root / "brand-core" / "archived" / "hero_bg.md").is_file()

        # Archiving via human frontmatter edit (`status: archived`) also moves file to `archived/`
        redline_text = new_human_file.read_text(encoding="utf-8")
        new_human_file.write_text(redline_text.replace("status: active", "status: archived"), encoding="utf-8")
        remaining = await store.list_project_memories("brand-core")
        assert remaining == []
        assert not new_human_file.exists()
        assert (export_root / "brand-core" / "archived" / "shipping_redline.md").is_file()

    asyncio.run(_run())


def test_review_console_memory_center_apis_and_ui(tmp_path: Path) -> None:
    """Review Console exposes plaintext Memory Center REST APIs and UI tab."""
    from fastapi.testclient import TestClient
    from public_agent.review_console import create_review_app

    app = create_review_app(
        outputs_roots=[tmp_path / "outputs"],
        db_path=tmp_path / "memory.db",
        skills_root=REPO_ROOT / "skills",
    )

    with TestClient(app) as client:
        # 1. HTML includes the new Memory Center tab
        html = client.get("/").text
        assert "记忆中心 (Memory)" in html

        # 2. Simultaneous multi-project write via API
        r_write = client.post(
            "/api/memories/projects/write",
            json={
                "project_ids": ["brand-core", "kr-q4"],
                "category": "brand_guideline",
                "memory_key": "tone_guide",
                "title": "韩语敬语风格",
                "content": "全程使用自然韩语 해요체，禁止生硬机翻。",
                "tags": ["ko", "tone"],
                "importance": 0.9,
            },
        )
        assert r_write.status_code == 200
        assert r_write.json()["written_projects"] == ["brand-core", "kr-q4"]

        # 3. Override `tone_guide` in `kr-q4`
        r_override = client.post(
            "/api/memories/projects/write",
            json={
                "project_ids": ["kr-q4"],
                "category": "decision",
                "memory_key": "tone_guide",
                "title": "Q4大促短促有力风格",
                "content": "Q4 大促主图标题采用 12 字以内极简韩语体言止。",
                "importance": 0.95,
            },
        )
        assert r_override.status_code == 200

        # 4. Overview returns projects + L2/L3 plaintext views
        r_ov = client.get("/api/memories/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert len(ov["projects"]) == 2
        assert "# L2 Semantic Memory View" in ov["semantic_md_content"]
        assert "# L3 Episodic Cases View" in ov["episodic_md_content"]

        # 5. Project detail returns plaintext MEMORY.md & entry file paths
        r_proj = client.get("/api/memories/projects/brand-core")
        assert r_proj.status_code == 200
        pd = r_proj.json()
        assert pd["project_id"] == "brand-core"
        assert len(pd["entries"]) == 1
        assert "entries/tone_guide.md" in pd["memory_md_content"]
        entry_id = pd["entries"][0]["memory_id"]
        assert entry_id in pd["entry_files"]

        # 6. Multi-project recall resolves conflict in favor of right-hand `kr-q4`
        r_rec = client.get("/api/memories/projects-recall", params={"project_ids": "brand-core,kr-q4", "query": "韩语"})
        assert r_rec.status_code == 200
        rec = r_rec.json()
        assert len(rec["conflicts_resolved"]) == 1
        assert rec["conflicts_resolved"][0]["winner_project_id"] == "kr-q4"
        assert "12 字以内极简韩语体言止" in rec["context_block"]

        # 7. Archive entry in brand-core via API
        r_arch = client.post(
            "/api/memories/projects/brand-core/archive",
            json={"memory_id": entry_id},
        )
        assert r_arch.status_code == 200
        assert r_arch.json()["affected"] == 1
        assert client.get("/api/memories/projects/brand-core").json()["entries"] == []
