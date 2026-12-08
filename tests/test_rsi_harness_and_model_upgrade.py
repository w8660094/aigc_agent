from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from aigc_agent.eval_suite import run_l0_deterministic_gate
from aigc_agent.harness_genome import (
    CrutchModule,
    HarnessArchive,
    HarnessGenome,
    ModelCapabilityFingerprint,
    default_baseline_genome,
)
from aigc_agent.model_router import ModelCatalogRouter
from aigc_agent.model_upgrade_adapter import ModelUpgradeAdapter
from aigc_agent.review_console import create_review_app
from aigc_agent.rsi_proposer import GEPATraceCurator, MetaHarnessRSIProposer
from aigc_agent.skill_engine import SkillRegistry
from aigc_agent.skill_evolver import SkillSelfEvolver


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def test_harness_genome_dgm_archive_pareto_and_model_binding_rollback(tmp_path: Path) -> None:
    archive = HarnessArchive(tmp_path / "archive")
    base = archive.ensure_baseline()
    assert base.genome_id == "gen_baseline_iter2"
    assert base.status == "active"

    # Candidate A: strictly better quality & lower cost (Pareto winner!)
    g_fast_good = HarnessGenome(
        genome_id="gen_v2_fast",
        parent_genome_id=base.genome_id,
        status="proposed",
        model_binding_key="default",
        overall_quality_score=0.95,
        compliance_pass_rate=1.0,
        est_cost_per_sku_usd=0.035,
        avg_latency_sec=20.0,
    )
    # Candidate B: dominated (worse score, higher cost, slower)
    g_dominated = HarnessGenome(
        genome_id="gen_v2_worse",
        parent_genome_id=base.genome_id,
        status="proposed",
        overall_quality_score=0.80,
        compliance_pass_rate=1.0,
        est_cost_per_sku_usd=0.090,
        avg_latency_sec=50.0,
    )
    # Candidate C: fails compliance -> MUST be blocked from approval & Pareto frontier!
    g_noncompliant = HarnessGenome(
        genome_id="gen_v2_unsafe",
        parent_genome_id=base.genome_id,
        status="proposed",
        overall_quality_score=0.99,
        compliance_pass_rate=0.85,
        est_cost_per_sku_usd=0.01,
        avg_latency_sec=10.0,
    )
    for g in (g_fast_good, g_dominated, g_noncompliant):
        archive.save_genome(g)

    frontier_ids = [g.genome_id for g in archive.pareto_frontier()]
    assert "gen_v2_fast" in frontier_ids
    assert "gen_v2_worse" not in frontier_ids
    assert "gen_v2_unsafe" not in frontier_ids

    with pytest.raises(ValueError, match="compliance_pass_rate"):
        archive.approve_genome("gen_v2_unsafe")

    # Approve & bind -> then test instant rollback!
    active = archive.approve_genome("gen_v2_fast", model_key="default")
    assert active.status == "active"
    assert archive.get_active_genome("default").genome_id == "gen_v2_fast"  # type: ignore[union-attr]

    # Separate model binding for an older fallback model preserves its own crutches!
    archive.bind_active_genome("gpt-image-1.5", base.genome_id)
    assert archive.get_active_genome("gpt-image-1.5").genome_id == base.genome_id  # type: ignore[union-attr]

    rolled = archive.rollback_genome("default")
    assert rolled.genome_id == base.genome_id
    assert rolled.status == "active"


def test_data_driven_pareto_routing_zero_code_model_upgrade() -> None:
    fp_old = ModelCapabilityFingerprint(
        model_id="gpt-image-2.5-sunburst",
        probe_scores={
            "callout_anchor_precision": 0.92,
            "multi_item_count_lock": 0.94,
            "grid_2x2_infographic_ar": 0.90,
        },
        overall_score=0.92,
        est_unit_cost_usd=0.055,
        avg_latency_sec=40.0,
    )
    fp_nextgen = ModelCapabilityFingerprint(
        model_id="gpt-image-3.0-nextgen",
        probe_scores={
            "callout_anchor_precision": 0.96,
            "multi_item_count_lock": 0.96,
            "grid_2x2_infographic_ar": 0.97,
        },
        overall_score=0.963,
        est_unit_cost_usd=0.030,
        avg_latency_sec=18.0,
    )
    matrix = ModelCatalogRouter.recompute_pareto_routing_matrix([fp_old, fp_nextgen])
    assert matrix["callout_tag"][0] == "gpt-image-3.0-nextgen"
    assert matrix["infographic"][0] == "gpt-image-3.0-nextgen"

    # Zero-code routing switch via HarnessGenome overrides!
    router = ModelCatalogRouter(routing_overrides=matrix)
    decision = router.select_image_model(tool_hint="callout_tag", reference_item_count=4)
    assert decision.selected_model == "gpt-image-3.0-nextgen"
    assert "gpt-image-2.5-sunburst" in decision.fallback_models


def test_l0_gate_and_model_upgrade_leave_one_crutch_out_pruning(tmp_path: Path) -> None:
    """Simulates a stronger next-gen base model where:
    - Verbose 350-word blueprint crutch is OBSOLETE -> automatically PRUNED (saves 220 tokens!)
    - White anchor dot crutch is STILL NEEDED -> automatically RETAINED!
    """
    archive = HarnessArchive(tmp_path / "archive")
    base = archive.ensure_baseline()

    l0 = run_l0_deterministic_gate(base, REPO_ROOT / "skills", SAMPLE_JSON, SAMPLE_IMG)
    assert l0.passed is True
    assert l0.total_cost_usd == 0.0

    class _NextGenMockClient:
        def __init__(self) -> None:
            self.last_prompt_by_out: Dict[str, str] = {}

        async def edit_image(self, prompt: str, reference_image_path: Any, output_path: Any, **kwargs: Any) -> Dict[str, Any]:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (1024, 1024), color=(248, 245, 240)).save(out)
            self.last_prompt_by_out[str(out)] = prompt
            return {"model": kwargs.get("model") or "nextgen-image-v4", "output_path": str(out)}

        async def chat_json(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
            joined = json.dumps(messages, ensure_ascii=False)
            if "Extract every visible text block" in joined:
                return {
                    "model": "mock-vlm",
                    "data": {
                        "regions": [
                            {"text": "무광 매트 텍스처", "position_description": "top-right"},
                            {"text": "4가지 데일리 쉐입", "position_description": "top-left"},
                            {"text": "촘촘한 이빨 구조", "position_description": "bottom-right"},
                            {"text": "무광 블랙 집게핀 4종 가이드", "position_description": "top"},
                            {"text": "구름 쉐입", "position_description": "tl"},
                            {"text": "스퀘어 오픈", "position_description": "tr"},
                            {"text": "반달 아치", "position_description": "bl"},
                            {"text": "리본 루프", "position_description": "br"},
                        ]
                    },
                    "usage": {},
                }
            # Simulate VLM Critic:
            # - callout_anchor_precision drops to 0.70 when WHITE anchor dot crutch is removed!
            # - grid_2x2_infographic_ar stays 0.96 even when verbose blueprint crutch is removed!
            last_p = list(self.last_prompt_by_out.values())[-1] if self.last_prompt_by_out else ""
            if "callout tag diagram" in last_p.lower():
                has_white_dot_crutch = "WHITE (#FFFFFF)" in last_p
                return {
                    "model": "mock-vlm-critic",
                    "data": {
                        "passed": has_white_dot_crutch,
                        "score": 0.95 if has_white_dot_crutch else 0.68,
                        "issues": [] if has_white_dot_crutch else [{"code": "DOT_LOW_CONTRAST", "severity": "blocker", "field": "dots", "message": "Dark dot invisible on black clip"}],
                        "suggested_fix": "",
                    },
                    "usage": {},
                }
            return {
                "model": "mock-vlm-critic",
                "data": {"passed": True, "score": 0.96, "issues": [], "suggested_fix": ""},
                "usage": {},
            }

    adapter = ModelUpgradeAdapter(
        client=_NextGenMockClient(),  # type: ignore[arg-type]
        archive=archive,
        skills_root=REPO_ROOT / "skills",
        sample_product_json=SAMPLE_JSON,
        sample_image=SAMPLE_IMG,
    )
    report = asyncio.run(
        adapter.adapt_image_model(
            candidate_model_id="nextgen-image-v4",
            output_dir=tmp_path / "upgrade_run",
            max_budget_usd=1.50,
            probe_ids=["callout_anchor_precision", "grid_2x2_infographic_ar"],
            run_pruning=True,
        )
    )
    assert report.l0_passed is True
    assert "crutch_verbose_visual_director_blueprint" in report.pruned_crutch_ids
    assert "crutch_callout_white_dots" in report.retained_crutch_ids
    assert report.total_tokens_saved == 220
    assert Path(report.markdown_report_path).exists()

    # Verify compiled blueprint on proposed genome actually omits the pruned crutch!
    proposed = archive.load_genome(report.proposed_genome_id)
    compiled_md = proposed.compile_blueprint_markdown()
    assert "crutch_verbose_visual_director_blueprint" not in compiled_md
    assert "crutch_callout_white_dots" in compiled_md


def test_gepa_curator_additive_rsi_and_skill_crutch_pruning(tmp_path: Path) -> None:
    outputs_root = tmp_path / "outputs"
    # Create 3 runs with recurring real critic failure + transient 503 noise + 3 positive runs
    for i in range(3):
        rdir = outputs_root / f"fail_run_{i}"
        rdir.mkdir(parents=True)
        (rdir / "orchestrator_result.json").write_text(
            json.dumps(
                {
                    "needs_human_review": True,
                    "active_skills": ["kr-coupang-hair-accessories"],
                    "task_outputs": {"callout": {"model": "gemini-3.1-flash-image"}},
                    "task_verdicts": {
                        "callout": [
                            {
                                "passed": False,
                                "score": 0.45,
                                "issues": [
                                    {"code": "ANCHOR_OFFSET", "message": "Anchor dot fell on empty background"},
                                    {"code": "TRANSIENT", "message": "HTTP 503 upstream_unavailable"},
                                ],
                            }
                        ]
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        pdir = outputs_root / f"pos_run_{i}"
        pdir.mkdir(parents=True)
        (pdir / "orchestrator_result.json").write_text(
            json.dumps(
                {
                    "needs_human_review": False,
                    "active_skills": ["kr-coupang-hair-accessories", "kr-minimal-editorial-lookbook"],
                    "plan": {"plan_summary": f"High-score Korean editorial set {i}"},
                    "cost_summary": {"total_cost_usd": 0.08},
                    "task_outputs": {"scene": {"model": "gpt-image-2.5-sunburst"}},
                    "task_verdicts": {"scene": [{"passed": True, "score": 0.96, "issues": []}]},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    curator = GEPATraceCurator()
    cur_rep = curator.curate_outputs_root(outputs_root, min_failure_count=2, min_positive_samples=3)
    assert cur_rep.runs_scanned == 6
    assert cur_rep.noise_events_filtered == 3
    assert len(cur_rep.failure_clusters) == 1
    assert cur_rep.failure_clusters[0].pattern_key == "ANCHOR_OFFSET"
    assert len(cur_rep.positive_patterns) == 1
    assert cur_rep.positive_patterns[0].sample_count == 3

    class _MockRSIClient:
        async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
            return {
                "model": "mock-meta",
                "data": {
                    "proposal_title": "Add explicit anchor-dot target lock crutch",
                    "rationale": "Fixes recurring ANCHOR_OFFSET on callout diagrams.",
                    "new_crutch_module": {
                        "module_id": "crutch_anchor_dot_surface_lock",
                        "category": "blueprint",
                        "title": "Anchor Dot Surface Lock",
                        "content": "Every callout anchor dot must intersect the dark silhouette boundary directly.",
                        "introduced_for_model": "gemini-3.1-flash-image",
                        "prunable": True,
                        "enabled": True,
                        "est_tokens": 45,
                        "sunset_probe": "callout_anchor_precision",
                    },
                    "control_knob_updates": {},
                },
                "usage": {},
            }

    archive = HarnessArchive(tmp_path / "archive")
    archive.ensure_baseline()
    proposer = MetaHarnessRSIProposer(
        client=_MockRSIClient(),  # type: ignore[arg-type]
        archive=archive,
        skills_root=REPO_ROOT / "skills",
        sample_product_json=SAMPLE_JSON,
        sample_image=SAMPLE_IMG,
    )
    cand = asyncio.run(proposer.propose_additive_evolution(outputs_root, min_failure_count=2))
    assert cand is not None
    assert cand.status == "proposed"
    assert any(c.module_id == "crutch_anchor_dot_surface_lock" for c in cand.crutch_modules)

    drafts = proposer.distill_positive_workflow_skill_drafts(outputs_root, min_positive_samples=3)
    assert len(drafts) == 1
    assert "auto-distilled-workflow-1" in drafts[0]["markdown_draft"]

    # Test SkillSelfEvolver subtractive crutch pruning on a temporary SKILL.md copy
    tmp_skills = tmp_path / "skills"
    sdir = tmp_skills / "test-skill"
    sdir.mkdir(parents=True)
    (sdir / "SKILL.md").write_text(
        "---\nname: test-skill\ntitle: Test\nversion: '1.0.1'\nkind: category\n---\n\n"
        "## 决策规则\n"
        "- Permanent rule.\n"
        "- [自进化规则 v1.0.1] Old crutch <!-- crutch:id=OLD_CRUTCH model=v1 -->\n",
        encoding="utf-8",
    )
    evolver = SkillSelfEvolver(tmp_path / "mem.db", SkillRegistry(tmp_skills))
    prune_res = evolver.prune_obsolete_crutch("test-skill", "OLD_CRUTCH")
    assert prune_res["removed"] == 1
    assert "OLD_CRUTCH" not in (sdir / "SKILL.md").read_text(encoding="utf-8")


def test_review_console_harness_hitl_governance_apis(tmp_path: Path) -> None:
    archive_root = tmp_path / "harness_archive"
    archive = HarnessArchive(archive_root)
    base = archive.ensure_baseline()
    cand = default_baseline_genome()
    cand.genome_id = "gen_api_test_01"
    cand.parent_genome_id = base.genome_id
    cand.status = "proposed"
    cand.overall_quality_score = 0.96
    cand.est_cost_per_sku_usd = 0.03
    archive.save_genome(cand)
    archive.save_fingerprint(
        ModelCapabilityFingerprint(model_id="gpt-image-2.5-sunburst", probe_scores={"multi_item_count_lock": 0.95}, overall_score=0.95)
    )

    app = create_review_app(
        outputs_roots=[tmp_path / "outputs"],
        db_path=tmp_path / "mem.db",
        skills_root=REPO_ROOT / "skills",
        harness_archive_root=archive_root,
    )
    with TestClient(app) as tc:
        g_list = tc.get("/api/harness/genomes").json()
        assert g_list["total"] == 2
        assert "gen_api_test_01" in g_list["pareto_frontier_ids"]

        fps = tc.get("/api/harness/fingerprints").json()
        assert fps["total"] == 1

        app_res = tc.post("/api/harness/genomes/gen_api_test_01/approve").json()
        assert app_res["status"] == "approved"
        assert app_res["active_bindings"]["default"][-1] == "gen_api_test_01"

        rb_res = tc.post("/api/harness/rollback/default").json()
        assert rb_res["status"] == "rolled_back"
        assert rb_res["active_genome"]["genome_id"] == base.genome_id
