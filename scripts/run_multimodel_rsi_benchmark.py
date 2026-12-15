from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
load_dotenv(REPO / ".env")

from public_agent.harness.genome import HarnessArchive
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.tools.model_router import ModelCatalogRouter
from public_agent.harness.model_upgrade_adapter import ModelUpgradeAdapter

SAMPLE_JSON = REPO / "tests/fixtures/coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO / "tests/fixtures/coupang_6561756988_main.jpg"

PROBES = [
    "callout_anchor_precision",
    "grid_2x2_infographic_ar",
    "verbatim_ko_copy_compliance",
    "tryon_physical_scale",
]

MODEL_SPECS = [
    ("gpt-image-1.5", 0.18),
    ("gemini-3.1-flash-image", 0.28),
    ("gpt-image-2.5-sunburst", 0.38),
]


async def main() -> None:
    t0 = time.monotonic()
    out_root = REPO / "data/outputs/multimodel_rsi_benchmark"
    out_root.mkdir(parents=True, exist_ok=True)
    archive_root = out_root / "harness_archive"
    archive = HarnessArchive(archive_root)
    archive.ensure_baseline()

    client = OpenLuxClient()
    adapter = ModelUpgradeAdapter(
        client=client,
        archive=archive,
        skills_root=REPO / "skills",
        sample_product_json=SAMPLE_JSON,
        sample_image=SAMPLE_IMG,
    )

    reports: List[Dict[str, Any]] = []
    total_spend = 0.0

    for model_id, budget in MODEL_SPECS:
        print(f"\n>>> Benchmarking & Adapting [{model_id}] (budget cap=${budget:.2f}, 4 probes + pruning + Pairwise AB/BA)...", flush=True)
        rep = await adapter.adapt_image_model(
            candidate_model_id=model_id,
            output_dir=out_root / model_id.replace("/", "_"),
            max_budget_usd=budget,
            probe_ids=PROBES,
            run_pruning=True,
            enable_pairwise_tiebreak=True,
        )
        total_spend = round(total_spend + rep.total_adaptation_cost_usd, 6)
        reports.append(rep.model_dump())
        print(
            f"    DONE {model_id}: overall={rep.fingerprint.overall_score:.3f} "
            f"pass_rate={rep.fingerprint.compliance_pass_rate:.1%} "
            f"scores={rep.fingerprint.probe_scores} "
            f"pruned={rep.pruned_crutch_ids} retained={rep.retained_crutch_ids} "
            f"spend=${rep.total_adaptation_cost_usd:.3f}",
            flush=True,
        )

    all_fps = archive.list_fingerprints()
    final_matrix = ModelCatalogRouter.recompute_pareto_routing_matrix(all_fps, min_acceptable_score=0.78)
    frontier = archive.pareto_frontier()

    # Write consolidated Markdown summary
    md = [
        "# Multi-Model RSI & Auto-Judge Benchmark Report (3 Models × 4 Archetypes + Pruning + Pairwise AB/BA)",
        "",
        f"- **Total Runtime**: `{time.monotonic() - t0:.1f}s` | **Total Spend**: `${total_spend:.4f}` (Zero Video)",
        f"- **Judge Engine**: Hybrid `AutoJudgeEngine` (Deterministic AR/OCR Compliance Firewall + 5-Dim Rubric + CoVe Callout Check + Position-Swapped Pairwise A/B Tie-Break)",
        "",
        "## 1. Multi-Model Capability Fingerprint Matrix",
        "| Model | Unit Cost | Avg Lat | Callout Tag | 2×2 Infographic | Verbatim KO Hero | Try-On | Overall | Pass Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        fp = r["fingerprint"]
        ps = fp["probe_scores"]
        md.append(
            f"| `{fp['model_id']}` | `${fp['est_unit_cost_usd']:.3f}` | `{fp['avg_latency_sec']}s` | "
            f"`{ps.get('callout_anchor_precision', 0):.3f}` | `{ps.get('grid_2x2_infographic_ar', 0):.3f}` | "
            f"`{ps.get('verbatim_ko_copy_compliance', 0):.3f}` | `{ps.get('tryon_physical_scale', 0):.3f}` | "
            f"**`{fp['overall_score']:.3f}`** | `{fp['compliance_pass_rate']:.1%}` |"
        )

    md += [
        "",
        "## 2. Leave-One-Crutch-Out Subtractive Pruning + Pairwise A/B Tie-Break Results",
        "| Model | Crutch Module | Probe | With | Without | ΔScore | Pairwise A/B | Decision | Tokens Saved |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for r in reports:
        mid = r["candidate_model_id"]
        for ab in r["ablation_results"]:
            md.append(
                f"| `{mid}` | `{ab['module_id']}` | `{ab['probe_id']}` | `{ab['score_with_crutch']:.3f}` | "
                f"`{ab['score_without_crutch']:.3f}` | `{ab['delta_score']:+.3f}` | `{ab['pairwise_verdict']}` | "
                f"**{ab['decision']}** | `{ab['tokens_saved']}` |"
            )

    md += [
        "",
        "## 3. Recomputed Data-Driven Pareto Routing Matrix (Zero Code Edits)",
        "| Archetype | Ranked Models (Primary → Fallback) |",
        "| --- | --- |",
    ]
    for arch, chain in final_matrix.items():
        md.append(f"| `{arch}` | `{' -> '.join(chain)}` |")

    md += [
        "",
        "## 4. DGM Archive Pareto Frontier Genomes",
        "| Genome ID | Bound Model | Quality | Est Unit Cost | Latency | Active Crutches |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for g in frontier:
        md.append(
            f"| `{g.genome_id}` | `{g.model_binding_key}` | `{g.overall_quality_score:.3f}` | "
            f"`${g.est_cost_per_sku_usd:.3f}` | `{g.avg_latency_sec}s` | `{len(g.active_crutches())}` |"
        )

    summary_md_path = out_root / "multimodel_rsi_summary.md"
    summary_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_root / "multimodel_rsi_results.json").write_text(
        json.dumps(
            {
                "elapsed_sec": round(time.monotonic() - t0, 1),
                "total_spend_usd": total_spend,
                "reports": reports,
                "final_pareto_routing_matrix": final_matrix,
                "pareto_frontier_ids": [g.genome_id for g in frontier],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n" + "\n".join(md), flush=True)
    print(f"\nSaved report to {summary_md_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
