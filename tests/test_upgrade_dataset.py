"""Offline coverage of catalog-backed, development-only adaptation and trace curation."""

import asyncio
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from public_agent.harness.genome import HarnessArchive
from public_agent.harness.model_upgrade_adapter import DevelopmentSample, ModelUpgradeAdapter
from public_agent.judge.image_judge import AutoJudgeEngine


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def catalog(tmp_path):
    folder = tmp_path / "demo"
    runpy.run_path(str(ROOT / "scripts/make_benchmark_demo.py"))["make_demo"](folder)
    path = folder / "dataset.yaml"
    data = yaml.safe_load(path.read_text())
    # Reuse a legacy probe ID on a different product and archetype.
    probe = data["products"][0]["probes"][0]
    probe["probe_id"] = "grid_2x2_infographic_ar"
    path.write_text(yaml.safe_dump(data))
    return path


def test_custom_probe_used_for_fingerprint_pruning_and_routing(tmp_path, catalog, monkeypatch):
    sample = DevelopmentSample.load(ROOT, catalog, "demo-coaster")
    archive = HarnessArchive(tmp_path / "archive")
    prompts, inventories = [], []

    class Client:
        async def edit_image(self, prompt, reference_image_path, output_path, **kwargs):
            prompts.append(prompt)
            output_path.write_bytes(reference_image_path.read_bytes())

    async def judge(self, fact_sheet, **kwargs):
        inventories.append(fact_sheet.visual_inventory)
        return SimpleNamespace(
            deterministic=SimpleNamespace(aspect_ratio_ok=True, ocr_ok=None), issues=[], score=1, passed=True,
        )

    monkeypatch.setattr(AutoJudgeEngine, "evaluate_image", judge)
    adapter = ModelUpgradeAdapter(Client(), archive, ROOT / "skills", sample=sample)
    report = asyncio.run(adapter.adapt_image_model("offline", tmp_path, enable_pairwise_tiebreak=False))
    assert len(prompts) == 2 and prompts[0] != prompts[1]
    assert all("coaster" in prompt and "claw clip" not in prompt for prompt in prompts)
    assert all(v.item_count == 1 and v.anchor_image_path == str(sample.image) for v in inventories)
    assert report.updated_routing_overrides["studio_hero"][0] == "offline"
    assert "offline" not in report.updated_routing_overrides["infographic"]
    assert adapter.archive.load_fingerprint("offline").sample_count == 1
    assert not archive.list_fingerprints() and not archive.list_genomes()
    other = DevelopmentSample.load(ROOT, catalog, "demo-ball")
    assert not ModelUpgradeAdapter(Client(), archive, ROOT / "skills", sample=other).archive.list_fingerprints()


@pytest.mark.parametrize("ids", [[], ["hero", "missing"], ["hero", "hero"]])
def test_malformed_probe_request_never_creates_a_fingerprint(tmp_path, catalog, ids):
    sample = DevelopmentSample.load(ROOT, catalog, "demo-ball")
    adapter = ModelUpgradeAdapter(object(), HarnessArchive(tmp_path / "archive"), ROOT / "skills", sample=sample)
    with pytest.raises(ValueError, match="probe IDs"):
        asyncio.run(adapter.adapt_image_model("offline", tmp_path, probe_ids=ids))
    assert not adapter.archive.list_genomes() and not adapter.archive.list_fingerprints()


@pytest.mark.parametrize("sku_id", ["demo-bowl", "demo-clock", "missing", None])
def test_reject_non_dev_and_partial_arguments(catalog, sku_id):
    with pytest.raises(ValueError):
        DevelopmentSample.load(ROOT, catalog, sku_id)
    with pytest.raises(ValueError):
        DevelopmentSample.load(ROOT, None, "demo-ball")


def test_rsi_only_uses_selected_development_traces(tmp_path, catalog, monkeypatch, capsys):
    for sku in ["demo-ball", "demo-coaster", "demo-bowl", "demo-clock"]:
        folder = tmp_path / "runs" / sku
        folder.mkdir(parents=True)
        result = {"product_key": f"coupang:{sku}:0", "task_verdicts": {
            "hero": [{"passed": False, "issues": [{"code": sku}]}],
        }}
        (folder / "orchestrator_result.json").write_text(json.dumps(result))
    script = str(ROOT / "scripts/run_rsi_cycle.py")
    monkeypatch.setattr(sys, "argv", [script, "--dataset", str(catalog), "--sku-id", "demo-ball",
                                      "--outputs-root", str(tmp_path / "runs"), "--min-failures", "1",
                                      "--archive-root", str(tmp_path / "archive")])
    runpy.run_path(script, run_name="__main__")
    report = json.loads(capsys.readouterr().out.split("\n", 1)[1])
    assert report["runs_scanned"] == 1 and report["failure_clusters"][0]["pattern_key"] == "demo-ball"


@pytest.mark.parametrize("args", [
    ["--sku-id", "demo-clock"], ["--sku-id", "demo-ball", "--probes", "hero", "unknown"],
    ["--sku-id", "demo-ball", "--max-budget-usd", "NaN"], ["--sku-id", "demo-ball", "--candidate-model", " "],
])
def test_cli_rejects_bad_inputs_before_client_init(tmp_path, catalog, monkeypatch, args):
    from public_agent.tools import media_gateway

    script = str(ROOT / "scripts/adapt_new_model.py")
    monkeypatch.setattr(media_gateway, "OpenLuxClient", lambda: pytest.fail("unexpected client initialization"))
    monkeypatch.setattr(sys, "argv", [script, "--candidate-model", "offline", "--dataset", str(catalog),
                                      "--archive-root", str(tmp_path / "archive"), *args])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(script, run_name="__main__")
    assert exit_info.value.code == 2 and not (tmp_path / "archive").exists()
