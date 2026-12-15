import asyncio
from pathlib import Path

import pytest

from public_agent.kb.schemas import KnowledgeDoc
from public_agent.kb.store import KnowledgeBaseRegistry
from public_agent.memory import LongTermMemoryStore, ProjectMemoryStore, ThreadSessionStore
from public_agent.orchestrator import DAGReActOrchestrator, ThreadOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.sop.skill_engine import SkillRegistry


def thread(tmp_path):
    db = tmp_path / "memory.db"
    memory = ProjectMemoryStore(db)
    dag = DAGReActOrchestrator(
        client=object(), skill_registry=SkillRegistry(Path(__file__).resolve().parents[1] / "skills"),
        memory_store=LongTermMemoryStore(db), project_memory=memory,
    )
    return ThreadOrchestrator(dag, ThreadSessionStore(tmp_path / "threads")), memory


def turn(agent, tool="project_memory_read", params=None, **kwargs):
    plan = ExecutionPlan(plan_summary="scope", tasks=[
        PlanTask(task_id="memory", title="Memory", goal="Test scope", tool_name=tool, params=params or {}),
    ])
    return agent.run_turn(user_prompt="scope", prebuilt_plan=plan, enable_progressive_routing=False, **kwargs)


@pytest.mark.parametrize("tool", ["project_memory_read", "project_memory_write"])
def test_unbound_tool_cannot_select_its_own_projects(tmp_path, tool):
    async def run():
        agent, memory = thread(tmp_path)
        await memory.upsert_memory("other", "original")
        with pytest.raises(PermissionError):
            await turn(agent, tool, {"project_ids": ["other"], "content": "unexpected"})
        assert [e.content for e in await memory.list_project_memories("other")] == ["original"]

    asyncio.run(run())


@pytest.mark.parametrize("scope, expected", [([], []), (None, ["child"])])
def test_read_only_or_default_write_scope_survives_reload(tmp_path, scope, expected):
    async def run():
        agent, _ = thread(tmp_path)
        first = await turn(agent, project_ids=["parent", "child"], write_project_ids=scope)
        assert first["write_project_ids"] == expected
        reloaded, memory = thread(tmp_path)
        second = await turn(reloaded, thread_id=first["thread_id"], auto_write_project_lesson=True)
        assert second["write_project_ids"] == expected
        assert bool(await memory.list_project_memories("child")) == bool(expected)
        assert not await memory.list_project_memories("parent")

    asyncio.run(run())


def test_role_filter_applies_before_ranking_and_citation():
    kb = KnowledgeBaseRegistry()
    kb.register_doc(KnowledgeDoc(doc_id="other", title="winter launch", content="other notes",
                                 applies_to_agents=["profile_agent"]))
    kb.register_doc(KnowledgeDoc(doc_id="shared", title="shared", content="winter"))
    kb.register_doc(KnowledgeDoc(doc_id="item", title="item", applies_to_agents=["item_agent"]))
    assert kb.search("winter launch")[0].doc_id == "other"
    context, cites = kb.build_role_context("item_agent", query="winter launch", top_k=2)
    assert {c["doc_id"] for c in cites} == {"shared", "item"}
    assert "other notes" not in context


@pytest.mark.parametrize("previous, requested, expected", [
    (["origin", "shared-archive"], None, []),
    ([], None, []),
    (None, None, ["next"]),
    (["origin"], ["next", "archive"], ["next", "archive"]),
])
def test_project_switch_does_not_inherit_explicit_write_grants(tmp_path, previous, requested, expected):
    async def run():
        agent, _ = thread(tmp_path)
        first = await turn(agent, project_ids=["origin"], write_project_ids=previous)
        reloaded, memory = thread(tmp_path)
        second = await turn(reloaded, thread_id=first["thread_id"], project_ids=["next"],
                            write_project_ids=requested, auto_write_project_lesson=True)
        assert second["write_project_ids"] == expected
        third = await turn(reloaded, thread_id=first["thread_id"], project_ids=["next"])
        assert third["write_project_ids"] == expected
        for project in ["origin", "shared-archive", "next", "archive"]:
            assert bool(await memory.list_project_memories(project)) == (project in expected)

    asyncio.run(run())
