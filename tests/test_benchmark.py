"""Run the real scoring pipeline with local images and deterministic transport doubles."""
import asyncio
import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml

from public_agent.harness.benchmark import Variant, compare_variants
from public_agent.harness.dataset import load_dataset
from public_agent.harness.eval_suite import run_l2_visual_capability_probes
from public_agent.harness.genome import default_baseline_genome

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


@pytest.fixture
def demo(tmp_path):
    folder = tmp_path / "fixture"
    runpy.run_path(str(SCRIPTS / "make_benchmark_demo.py"))["make_demo"](folder)
    return folder


def offline(folder, output, **kwargs):
    return asyncio.run(compare_variants(load_dataset(folder / "dataset.yaml"), folder / "baseline",
                                        folder / "candidate", output, **kwargs))


def test_cli_demo_pairs_by_product_and_explains_regressions(demo, tmp_path, monkeypatch):
    dest = tmp_path / "experiment"
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--dataset", str(demo / "dataset.yaml"),
                                      "--baseline-dir", str(demo / "baseline"),
                                      "--candidate-dir", str(demo / "candidate"), "--output-dir", str(dest)])
    script = runpy.run_path(str(SCRIPTS / "run_benchmark.py"))
    assert script["main"]() == 0
    report = json.loads((dest / "report.json").read_text())
    assert report["mode"] == "offline_geometry" and report["split"] == "regression"
    assert report["complete"] and report["overall"]["matched"] == 3
    assert report["overall"]["improved"] == 2 and report["overall"]["regressed"] == 1
    assert report["overall"]["delta"]["pass_rate"] == 0.333333
    assert report["details"][0]["baseline"]["cost_usd"] is None
    assert report["details"][0]["baseline"]["issue_codes"] == ["ASPECT_RATIO_MISMATCH"]
    assert report["by_category"]["auto"]["delta"]["pass_rate"] == -1
    assert report["overall"]["baseline"]["estimated_cost_usd"] is None
    assert {row["sku_id"] for row in report["details"]} == {"demo-placemat", "demo-bowl", "demo-reflector"}
    assert "auto" in (dest / "report.md").read_text()
    with pytest.raises(FileExistsError):
        offline(demo, dest)


def test_incomplete_inputs_never_favor_the_available_side(demo, tmp_path):
    (demo / "baseline/demo-bowl/hero.png").unlink()
    (demo / "candidate/demo-reflector/hero.png").write_bytes(b"invalid")
    result = offline(demo, tmp_path / "out")
    metrics = result["overall"]
    assert not result["complete"] and metrics["matched"] == 1
    assert metrics["baseline"]["errors"] == {"missing_image": 1}
    assert metrics["candidate"]["errors"] == {"unreadable_image": 1}
    assert metrics["improved"] == 1 and metrics["regressed"] == 0
    assert result["by_category"]["auto"]["delta"]["pass_rate"] is None
    assert result["by_category"]["pet"]["candidate"]["pass_rate"] is None


def test_holdout_requires_opt_in_and_has_no_per_product_diagnostics(demo, tmp_path):
    dest = tmp_path / "final"
    with pytest.raises(ValueError, match="holdout"):
        offline(demo, dest, split="holdout")
    assert not dest.exists()
    result = offline(demo, dest, split="holdout", allow_holdout=True)
    assert result["complete"] and "details" not in result
    assert "demo-clock" not in (dest / "report.json").read_text()


class Client:
    def __init__(self, fault=None):
        self.edits = []
        self.chats = []
        self.fault = fault

    async def edit_image(self, **kwargs):
        self.edits.append(kwargs)
        assert kwargs["fallback_models"] == []
        if self.fault == "submit":
            raise RuntimeError("do not leak raw errors")
        kwargs["output_path"].write_bytes(kwargs["reference_image_path"].read_bytes())
        return {"model": kwargs["model"], "ref_count": 1 if self.fault == "single_ref" else 2}

    async def chat_json(self, messages, **kwargs):
        self.chats.append(kwargs)
        assert kwargs["fallback_models"] == [] and kwargs["model"] == "fixed-judge"
        if len(messages) == 1:
            data = {} if self.fault == "ocr" else {"regions": []}
        else:
            data = {"rubric": dict(subject_fidelity=5, archetype_execution=5, layout_and_composition=5,
                                   cleanliness_and_zero_contamination=5, commercial_polish=5),
                    "visual_passed": True, "issues": []}
            if self.fault == "rubric":
                del data["rubric"]["commercial_polish"]
        model = "other" if self.fault == "ocr_model" and len(messages) == 1 else "fixed-judge"
        return {"data": data, "model": model, "usage": {"prompt_tokens": 2000}}


def live(demo, output, client, budget=1, **kwargs):
    candidate = default_baseline_genome()
    candidate.control_knobs.enable_track_b_ocr_gate = False
    candidate.control_knobs.enable_visual_director_blueprint = False
    return asyncio.run(compare_variants(
        load_dataset(demo / "dataset.yaml"), Variant("source"), Variant("trial", candidate), output,
        client=client, judge_model="fixed-judge", max_budget_usd=budget, **kwargs,
    ))


def test_matching_inputs_fixed_judge_and_repeat_artifacts(demo, tmp_path):
    client = Client()
    dest = tmp_path / "out"
    result = live(demo, dest, client, repeats=2)
    assert result["complete"] and result["overall"]["matched"] == 6
    assert len(client.edits) == 12 and len(client.chats) == 24  # same OCR gate even if disabled by candidate
    assert result["variants"]["baseline"]["fingerprint"] != result["variants"]["candidate"]["fingerprint"]
    assert [req["model"] for req in client.edits[:4]] == ["source", "trial", "trial", "source"]
    for a, b in zip(client.edits[::2], client.edits[1::2]):
        assert a["reference_image_path"] == b["reference_image_path"]
        assert a["prompt"] != b["prompt"]
        assert "all 4 shapes" not in a["prompt"] + b["prompt"]
    assert result["overall"]["baseline"]["estimated_cost_usd"] > 0.3
    assert result["overall"]["delta"]["estimated_cost_usd"] == 0
    replay = asyncio.run(compare_variants(load_dataset(demo / "dataset.yaml"), dest / "baseline",
                                         dest / "candidate", tmp_path / "replay", repeats=2))
    assert replay["complete"] and replay["overall"]["matched"] == 6


@pytest.mark.parametrize("fault", ["submit", "ocr", "rubric", "ocr_model"])
def test_invalid_evidence_not_a_loss_and_failed_judgment_still_metered(demo, tmp_path, fault):
    result = live(demo, tmp_path / "run", Client(fault))
    assert not result["complete"]
    assert result["overall"]["matched"] == 0
    assert result["overall"]["delta"]["pass_rate"] is None
    assert "do not leak" not in json.dumps(result)
    for side in ("baseline", "candidate"):
        m = result["overall"][side]
        assert m["errors"] == {"execution_error": 3}
        if fault != "submit":
            assert m["estimated_cost_usd"] > 0.15


def test_multi_reference_downgrade_is_charged_but_not_compared(demo, tmp_path):
    manifest = demo / "dataset.yaml"
    data = yaml.safe_load(manifest.read_text())
    for item in data["products"][:3]:
        item["probes"][0]["requires_multi_ref"] = True
        item["extra_person_anchor"] = "baseline/demo-ball/hero.png"
    manifest.write_text(yaml.safe_dump(data))
    client = Client("single_ref")
    report = live(demo, tmp_path / "out", client, split="dev")
    assert not report["complete"] and not client.chats
    assert report["overall"]["matched"] == 0
    assert report["overall"]["candidate"]["estimated_cost_usd"] == 0.15


def test_holdout_temporary_artifacts_are_removed(demo, tmp_path):
    client = Client()
    result = live(demo, tmp_path / "out", client, split="holdout", allow_holdout=True)
    assert result["complete"] and "details" not in result
    assert len(client.edits) == 6 and not any(c["output_path"].exists() for c in client.edits)


def test_budget_is_shared_across_both_variants_and_all_products(demo, tmp_path):
    client = Client()
    report = live(demo, tmp_path / "out", client, budget=0.19)
    assert len(client.edits) == 2
    assert report["budget_exhausted"] and not report["complete"]
    assert report["overall"]["matched"] == 1 and report["overall"]["pairs"] == 3
    assert report["overall"]["baseline"]["errors"] == {"budget": 2}


@pytest.mark.parametrize("budget", [-1, 0, float("nan"), float("inf")])
def test_invalid_budget_has_no_side_effects(demo, tmp_path, budget):
    client = Client()
    with pytest.raises(ValueError, match="budget"):
        live(demo, tmp_path / "out", client, budget=budget)
    assert not client.edits and not (tmp_path / "out").exists()


def test_low_level_cannot_fall_back_to_legacy_or_evaluate_holdout_implicitly(demo, tmp_path):
    product = load_dataset(demo / "dataset.yaml").select("holdout", allow_holdout=True)[0]
    client = Client()
    args = (client, "source", default_baseline_genome(), product.product_json, product.image, tmp_path / "result")
    with pytest.raises(ValueError, match="explicit visual probes"):
        asyncio.run(run_l2_visual_capability_probes(*args))
    with pytest.raises(ValueError, match="holdout"):
        asyncio.run(run_l2_visual_capability_probes(*args, probes=product.probes, split="holdout"))
    assert not client.edits


def test_unexpected_judge_cost_stops_the_other_side_and_keeps_report(demo, tmp_path):
    class ExpensiveJudge(Client):
        async def chat_json(self, **kwargs):
            result = await super().chat_json(**kwargs)
            result["usage"] = {"prompt_tokens": 60000}
            return result

    client = ExpensiveJudge()
    output = tmp_path / "result"
    report = live(demo, output, client, budget=0.1)
    assert len(client.edits) == 1 and report["budget_exhausted"] and not report["complete"]
    assert report["overall"]["matched"] == 0
    assert report["overall"]["baseline"]["estimated_cost_usd"] == 0.11
    assert report["overall"]["candidate"]["errors"] == {"budget": 3}
    assert (output / "report.json").exists()
