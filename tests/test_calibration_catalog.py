"""Calibration CLI preflight and per-product judge binding, without paid calls."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from public_agent.judge.image_judge import DeterministicImageChecks, PairwiseJudgeResult


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import calibrate_auto_judge as script

    monkeypatch.setattr(script, "OpenLuxClient", lambda: pytest.fail("Unexpected client initialization"))
    products = []
    for i, (sku, split) in enumerate([("cup", "dev"), ("ball", "dev"), ("bowl", "regression"), ("pen", "holdout")]):
        (tmp_path / f"{sku}.json").write_text(json.dumps({"product_id": sku}))
        Image.new("RGB", (16, 16), (12, 50, i)).save(tmp_path / f"{sku}.png")
        products.append({
            "sku_id": sku, "family_id": sku, "category": sku, "split": split,
            "product_json": f"{sku}.json", "image": f"{sku}.png",
            "probes": [{"probe_id": "hero", "archetype": "studio_hero", "goal": sku,
                        "prompt_template": "Show item", "acceptance_criteria": [sku]}],
        })
    products[0]["visual_inventory"] = {"item_count": 2}
    manifest = tmp_path / "dataset.json"
    manifest.write_text(json.dumps({"version": "v1", "products": products}))
    gold = tmp_path / "labels.json"
    report = tmp_path / "result.json"

    def run(labels, *extra):
        gold.write_text(json.dumps(labels))
        asyncio.run(script.main(["--dataset", str(manifest), "--labels", str(gold), "--output", str(report), *extra]))
        return json.loads(report.read_text()) if report.exists() else None

    return script, run


def case(sku):
    return {"id": sku, "sku_id": sku, "probe_id": "hero", "path": f"{sku}.png", "gt_pass": True, "gt_tier": 4}


def test_calibration_offline_preflight(cli):
    _, run = cli
    assert run({"cases": [case("bowl")]}, "--split", "regression", "--check-only") is None


@pytest.mark.parametrize("patch", [
    {"sku_id": "pen"}, {"sku_id": "bowl"}, {"probe_id": "unknown"}, {"path": "../cup.png"},
    {"path": "ball.json"}, {"path": "absent.png"}, {"gt_pass": "false"}, {"gt_tier": 10}, {"id": "cup"},
])
def test_all_labels_are_checked_before_calls(cli, patch):
    _, run = cli
    with pytest.raises(SystemExit, match="2"):
        run({"cases": [case("cup"), {**case("ball"), **patch}]})


def test_holdout_not_available_for_calibration(cli):
    _, run = cli
    with pytest.raises(SystemExit, match="2"):
        run({"cases": [case("pen")]}, "--split", "holdout")


@pytest.mark.parametrize("with_pairs", [True, False])
def test_judges_use_matching_product_and_inventory(cli, monkeypatch, with_pairs):
    script, run = cli
    mocked = SimpleNamespace(passed=True, score=0.9, issues=[], deterministic=DeterministicImageChecks(),
                             filtered_hallucinated_issues=[], rubric=DeterministicImageChecks())
    legacy = AsyncMock(return_value=mocked)
    hybrid = AsyncMock(return_value=mocked)
    pair = AsyncMock(return_value=PairwiseJudgeResult(
        winner="A", position_consistent=True, pass_ab_choice="A", pass_ba_mapped_choice="A"))
    monkeypatch.setattr(script, "OpenLuxClient", object)
    monkeypatch.setattr(script, "vlm_critique_image", legacy)
    monkeypatch.setattr(script, "AutoJudgeEngine", lambda client: SimpleNamespace(
        evaluate_image=hybrid, pairwise_compare_images=pair))
    labels = {"cases": [case("cup"), case("ball")]}
    if with_pairs:
        labels["pairs"] = [{"pair_id": "p", "sku_id": "ball", "probe_id": "hero", "a": "ball.png",
                            "b": "cup.png", "gt_winner": "A"}]
    result = run(labels)
    assert result["dataset_version"] == "v1" and len(result["dataset_digest"]) == 64
    for judge in (legacy, hybrid):
        cup, ball = [call.kwargs for call in judge.await_args_list]
        assert cup["fact_sheet"].visual_inventory.item_count == 2
        assert ball["fact_sheet"].visual_inventory is None
        for args in (cup, ball):
            assert args["task_goal"] == args["reference_image_path"].stem == args["fact_sheet"].product_id
    assert [r["sku_id"] for r in result["hybrid_auto_judge"]["per_case"]] == ["cup", "ball"]
    if with_pairs:
        assert pair.await_args.kwargs["reference_image_path"].stem == "ball"
        assert result["pairwise_summary"]["gt_agreement_rate"] == 1
    else:
        assert result["pairwise_summary"]["gt_agreement_rate"] is None
        pair.assert_not_awaited()


def test_pairs_are_checked_before_running_valid_single_cases(cli):
    _, run = cli
    pair = {"pair_id": "p", "sku_id": "pen", "probe_id": "hero",
            "a": "ball.png", "b": "cup.png", "gt_winner": "A"}
    with pytest.raises(SystemExit, match="2"):
        run({"cases": [case("cup")], "pairs": [pair]})


def test_legacy_fixture_preserves_labels_without_loading_a_model(cli, monkeypatch, capsys):
    script, _ = cli
    monkeypatch.setattr(script, "_gold_image", lambda root, value: root / value)
    asyncio.run(script.main(["--check-only"]))
    assert "15 cases and 6 pairs (legacy)" in capsys.readouterr().out
