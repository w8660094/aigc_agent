import pytest

from public_agent.planner import ExecutionPlan, PlanTask, topological_layers
from public_agent.tools.registry import resolve_template_refs


def task(name, **kwargs):
    return PlanTask(task_id=name, title=name, goal=name, tool_name="generate_image", **kwargs)


def test_template_producers_run_before_consumers_and_preserve_explicit_dependencies():
    scene = task("scene", depends_on=["product"], params={
        "prompt": "Style: {{anchor.style}} / {{product.name}}",
        "extra_reference_image_paths": ["{{anchor.path}}"],
        "options": {"notes": ["Add {{copy.title}}"]},
    })
    plan = ExecutionPlan(plan_summary="references", tasks=[
        scene, task("anchor", depends_on=["product"]), task("product"), task("copy"),
    ])
    layers = topological_layers(plan.tasks)
    assert [[t.task_id for t in layer] for layer in layers] == [["product", "copy"], ["anchor"], ["scene"]]
    assert plan.tasks[0].depends_on == ["anchor", "copy", "product"]
    assert scene.depends_on == ["product"]
    assert resolve_template_refs(plan.tasks[0].params, {
        "product": {"name": "clip"}, "anchor": {"path": "ref.png", "style": "warm"}, "copy": {"title": "set"},
    }) == {"prompt": "Style: warm / clip", "extra_reference_image_paths": ["ref.png"], "options": {"notes": ["Add set"]}}


@pytest.mark.parametrize("producer, error", [("missing", "unknown task"), ("scene", "Cyclic"), ("child", "Cyclic")])
def test_invalid_template_edges_fail_before_execution(producer, error):
    plan = ExecutionPlan(plan_summary="invalid", tasks=[
        task("scene", params={"prompt": "Render {{" + producer + ".name}}"}),
        task("child", depends_on=["scene"]),
    ])
    with pytest.raises(ValueError, match=error):
        topological_layers(plan.tasks)


@pytest.mark.parametrize("ref", ["{{source.missing}}", "Render {{source.missing}} now"])
def test_unresolved_field_stops_before_media_call(ref, tmp_path):
    import asyncio
    from pathlib import Path
    from unittest.mock import AsyncMock
    from public_agent.memory.store import LongTermMemoryStore
    from public_agent.orchestrator import DAGReActOrchestrator
    from public_agent.sop.skill_engine import SkillRegistry

    guides = SkillRegistry(Path(__file__).resolve().parents[1] / "skills")
    client = AsyncMock()
    client.generate_image.side_effect = AssertionError("Unexpected paid call")
    orch = DAGReActOrchestrator(client, guides, LongTermMemoryStore(tmp_path / "memory.db"))
    plan = ExecutionPlan(plan_summary="bad reference", tasks=[
        PlanTask(task_id="source", title="read", goal="read", tool_name="read_skill_file",
                 params={"relative_path": "references/image/prompt-rewrite.md"}),
        task("hero", params={"prompt": ref}),
    ])
    with pytest.raises(ValueError, match=r"source\.missing"):
        asyncio.run(orch.execute_complex_prompt(
            user_prompt="Hero", product_json_path=None, main_image_path=None,
            prebuilt_plan=plan, output_dir=tmp_path / "out", enable_progressive_routing=False,
        ))
    client.generate_image.assert_not_awaited()


def test_strict_resolution_preserves_types_and_legacy_mode():
    params = {"nested": ["{{a.x}}", "Count {{a.n}}", "{{a.flag}}", "{{a.empty}}"]}
    assert resolve_template_refs(params, {}) == params
    with pytest.raises(ValueError, match=r"a\.x"):
        resolve_template_refs(params, {"a": {}}, strict=True)
    output = {"a": {"x": [1, 2], "n": 0, "flag": False, "empty": None}}
    assert resolve_template_refs(params, output, strict=True) == {"nested": [[1, 2], "Count 0", False, None]}
