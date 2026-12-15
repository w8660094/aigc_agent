import asyncio

import pytest

from public_agent.extensions import AgentPlugin, EXTENSION_API_VERSION
from public_agent.judge.operators import JudgeOperatorOutput
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.sop.skill_engine import SkillRegistry


def engine(tmp_path, **kwargs):
    return DAGReActOrchestrator(
        client=object(), skill_registry=SkillRegistry(tmp_path / "skills"),
        memory_store=LongTermMemoryStore(tmp_path / "memory.db"), **kwargs,
    )


def test_extensions_keep_legacy_registrars_and_compose_in_order(tmp_path):
    calls = []
    plugins = [
        AgentPlugin("first", 1, tools=lambda t: calls.append(("first", t)),
                    image_judge=lambda x: calls.append(("image", x)),
                    text_judge=lambda x: calls.append(("text", x)),
                    video_judge=lambda x: calls.append(("video", x))),
        AgentPlugin("second", 1, tools=lambda t: calls.append(("second", t))),
    ]
    e = engine(tmp_path, plugins=plugins, tool_registrar=lambda t: calls.append(("legacy", t)))
    assert calls == [("image", e.auto_judge), ("text", e.text_auto_judge),
                     ("video", e.video_auto_judge)]
    plugins.clear()
    calls.clear()
    for target in ("one", "two"):
        e.tool_registrar(target)
    assert calls == [(tag, target) for target in ("one", "two") for tag in ("legacy", "first", "second")]


@pytest.mark.parametrize("invalid", [
    AgentPlugin("future", EXTENSION_API_VERSION + 1), AgentPlugin("not-a-version", True),
    AgentPlugin(" ", 1), AgentPlugin(" same ", 1), AgentPlugin("invalid", 1, tools=123),
])
def test_invalid_plugins_fail_before_registration(tmp_path, invalid):
    calls = []
    with pytest.raises((TypeError, ValueError)):
        engine(tmp_path, plugins=[AgentPlugin("same", 1, text_judge=calls.append), invalid])
    assert calls == []


def test_registrar_failure_is_not_ignored(tmp_path):
    async def async_hook(target):
        pass

    with pytest.raises(TypeError, match="synchronous"):
        engine(tmp_path, plugins=[AgentPlugin("async", 1, tools=async_hook)])
    with pytest.raises(TypeError, match="synchronous"):
        engine(tmp_path, plugins=[AgentPlugin("wrapped", 1, text_judge=lambda x: async_hook(x))])

    def fail(target):
        raise RuntimeError("plugin error")

    with pytest.raises(RuntimeError, match="plugin error"):
        engine(tmp_path, plugins=[AgentPlugin("broken", 1, text_judge=fail)])


def test_plugin_veto_runs_before_a_model_call(tmp_path):
    def register(judge):
        def block(ctx):
            return JudgeOperatorOutput(
                operator_id="local_block", role="hard_veto", cost_tier="L0_deterministic",
                passed=False, veto_triggered=True, short_circuit_triggered=True, fail_score_cap=0.0,
            )

        judge.register_hard_veto("local_block", block, applies_to_task_types=["title"])

    e = engine(tmp_path, plugins=[AgentPlugin("policy", 1, text_judge=register)])
    verdict = asyncio.run(e.text_auto_judge.evaluate_text(
        task_type="title", generated_output="테스트 상품", source_facts={"title": "테스트 상품"},
    ))
    assert not verdict.passed
    assert verdict.short_circuited_by == "local_block"
