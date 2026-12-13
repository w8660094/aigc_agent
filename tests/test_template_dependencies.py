import pytest

from aigc_agent.planner import ExecutionPlan, PlanTask, topological_layers
from aigc_agent.tools.registry import resolve_template_refs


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
