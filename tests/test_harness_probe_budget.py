import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from public_agent.harness.eval_suite import run_l2_visual_capability_probes
from public_agent.harness.genome import HarnessArchive, ModelCapabilityFingerprint
from public_agent.harness.model_upgrade_adapter import ModelUpgradeAdapter
from public_agent.judge.image_judge import AutoJudgeEngine
from public_agent.tools.model_router import ModelCatalogRouter


ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "tests/fixtures/coupang_pid_6561756988_product.json"
IMAGE = ROOT / "tests/fixtures/coupang_6561756988_main.jpg"
PROBE = "grid_2x2_infographic_ar"


class OfflineClient:
    comparisons = 0

    async def edit_image(self, output_path, **kwargs):
        output_path.write_bytes(IMAGE.read_bytes())

    async def chat_json(self, **kwargs):
        self.comparisons += 1
        return {"model": "offline", "data": {"winner": "TIE"}, "usage": {"prompt_tokens": 2000}}


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    async def judge(*args, **kwargs):
        return SimpleNamespace(
            deterministic=SimpleNamespace(aspect_ratio_ok=True, ocr_ok=True), issues=[], score=1.0, passed=True,
        )

    monkeypatch.setattr(AutoJudgeEngine, "evaluate_image", judge)
    return ModelUpgradeAdapter(OfflineClient(), HarnessArchive(tmp_path / "archive"), ROOT / "skills", PACK, IMAGE)


@pytest.mark.parametrize("budget, probes", [(0.0, [PROBE]), (0.05, [PROBE]), (1.0, [])])
def test_incomplete_probe_run_preserves_previous_fingerprint(adapter, tmp_path, budget, probes):
    original = ModelCapabilityFingerprint(model_id="offline", overall_score=0.87, sample_count=3)
    adapter.archive.save_fingerprint(original)
    with pytest.raises(ValueError, match="probe"):
        asyncio.run(adapter.adapt_image_model(
            "offline", tmp_path / "run", max_budget_usd=budget, probe_ids=probes, repeats=2,
        ))
    assert adapter.archive.load_fingerprint("offline") == original
    assert not adapter.archive.list_genomes(status="proposed")


def test_judge_error_keeps_image_cost_in_probe_breakdown(adapter, tmp_path, monkeypatch):
    async def fail(*args, **kwargs):
        raise RuntimeError("offline judge error")

    monkeypatch.setattr(AutoJudgeEngine, "evaluate_image", fail)
    report, _ = asyncio.run(run_l2_visual_capability_probes(
        adapter.client, "offline", adapter.archive.ensure_baseline(), PACK, IMAGE, tmp_path, probe_ids=[PROBE],
    ))
    assert not report.passed
    assert report.probe_outcomes[0].cost_usd == report.total_cost_usd == 0.05


def test_partial_ablation_cannot_prune_a_module(adapter, tmp_path):
    report = asyncio.run(adapter.adapt_image_model(
        "offline", tmp_path, max_budget_usd=0.16, probe_ids=[PROBE], repeats=2,
    ))
    assert report.pruned_crutch_ids == []
    assert report.ablation_results[0].decision == "skipped_budget"
    assert adapter.client.comparisons == 0


@pytest.mark.parametrize("budget, calls", [(0.1, 0), (1.0, 2)])
def test_pairwise_cost_and_budget(adapter, tmp_path, budget, calls):
    report = asyncio.run(adapter.adapt_image_model(
        "offline", tmp_path, max_budget_usd=budget, probe_ids=[PROBE],
    ))
    assert adapter.client.comparisons == calls
    pair_cost = calls * ModelCatalogRouter().estimate_llm_cost("offline", 2000, 0)
    assert report.total_adaptation_cost_usd == pytest.approx(0.1 + pair_cost)
    assert report.ablation_results[0].cost_usd == pytest.approx(0.05 + pair_cost)


def test_failed_pairwise_pass_preserves_sibling_cost_and_does_not_prune(adapter, tmp_path):
    async def compare(**kwargs):
        adapter.client.comparisons += 1
        if adapter.client.comparisons == 1:
            raise RuntimeError("first comparison failed")
        await asyncio.sleep(0.01)
        return {"model": "offline", "data": {"winner": "TIE"}, "usage": {"prompt_tokens": 2000}}

    adapter.client.chat_json = compare
    report = asyncio.run(adapter.adapt_image_model("offline", tmp_path, probe_ids=[PROBE]))
    assert report.total_adaptation_cost_usd == pytest.approx(0.101)
    assert not report.pruned_crutch_ids
    assert report.ablation_results[0].decision == "skipped_error"


@pytest.mark.parametrize("failure_at", [1, 2])
def test_one_failed_repeat_does_not_replace_fingerprint(adapter, tmp_path, monkeypatch, failure_at):
    original = ModelCapabilityFingerprint(model_id="offline", overall_score=0.87, sample_count=3)
    adapter.archive.save_fingerprint(original)
    evaluate = AutoJudgeEngine.evaluate_image
    calls = 0

    async def intermittent(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failure_at:
            raise RuntimeError("offline judge failed")
        return await evaluate(*args, **kwargs)

    monkeypatch.setattr(AutoJudgeEngine, "evaluate_image", intermittent)
    with pytest.raises(ValueError, match="probe"):
        asyncio.run(adapter.adapt_image_model("offline", tmp_path, repeats=2, probe_ids=[PROBE]))
    assert adapter.archive.load_fingerprint("offline") == original
    assert not adapter.archive.list_genomes(status="proposed")


def test_failed_ablation_repeat_is_not_evidence_for_a_module(adapter, tmp_path, monkeypatch):
    evaluate = AutoJudgeEngine.evaluate_image

    async def intermittent(*args, **kwargs):
        path = kwargs["generated_image_path"]
        if "ablation_" in path.parent.name and path.stem.endswith("_r2"):
            raise RuntimeError("offline judge failed")
        return await evaluate(*args, **kwargs)

    monkeypatch.setattr(AutoJudgeEngine, "evaluate_image", intermittent)
    report = asyncio.run(adapter.adapt_image_model("offline", tmp_path, repeats=2, probe_ids=[PROBE]))
    assert report.ablation_results[0].decision == "skipped_error"
    assert not report.pruned_crutch_ids and not report.retained_crutch_ids
    assert report.total_adaptation_cost_usd == pytest.approx(0.2)
    assert adapter.client.comparisons == 0


@pytest.mark.parametrize("data", [{}, {"winner": "unknown"}, None])
def test_invalid_comparison_is_not_a_tie(adapter, tmp_path, data):
    async def compare(**kwargs):
        return {"model": "offline", "data": data, "usage": {"prompt_tokens": 2000}}

    adapter.client.chat_json = compare
    report = asyncio.run(adapter.adapt_image_model("offline", tmp_path, probe_ids=[PROBE]))
    assert report.ablation_results[0].decision == "skipped_error"
    assert not report.pruned_crutch_ids
    assert report.total_adaptation_cost_usd == pytest.approx(0.102)


def test_both_failed_comparisons_keep_returned_usage(adapter, tmp_path):
    class DecodeError(ValueError):
        model = "offline"
        usage = {"prompt_tokens": 2000}

    async def compare(**kwargs):
        raise DecodeError("invalid comparison")

    adapter.client.chat_json = compare
    report = asyncio.run(adapter.adapt_image_model("offline", tmp_path, probe_ids=[PROBE]))
    assert report.ablation_results[0].decision == "skipped_error"
    assert report.total_adaptation_cost_usd == pytest.approx(0.102)


def test_unchanged_probe_input_does_not_trigger_ablation_or_token_savings(adapter, tmp_path):
    calls = []
    generate = adapter.client.edit_image

    async def record(**kwargs):
        calls.append(kwargs)
        return await generate(**kwargs)

    adapter.client.edit_image = record
    report = asyncio.run(adapter.adapt_image_model(
        "offline", tmp_path, probe_ids=["multi_ref_person_continuity"], extra_person_anchor=IMAGE,
    ))
    assert len(calls) == 1 and adapter.client.comparisons == 0
    assert not report.pruned_crutch_ids and not report.retained_crutch_ids
    assert report.total_tokens_saved == 0
    assert report.ablation_results[0].decision == "skipped_unchanged"
