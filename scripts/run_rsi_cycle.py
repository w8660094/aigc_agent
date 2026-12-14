from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.harness.genome import HarnessArchive
from public_agent.harness.model_upgrade_adapter import DevelopmentSample
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.harness.rsi_proposer import GEPATraceCurator, MetaHarnessRSIProposer


REPO_ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run Offline GEPA Trace Curation + Meta-Harness RSI Proposal Cycle")
    parser.add_argument("--outputs-root", type=Path, default=REPO_ROOT / "data" / "outputs")
    parser.add_argument("--archive-root", type=Path, default=REPO_ROOT / "data" / "harness_archive")
    parser.add_argument("--propose-additive", action="store_true", help="Invoke Meta-Harness LLM proposer on curated failures")
    parser.add_argument("--min-failures", type=int, default=2)
    parser.add_argument("--min-positive", type=int, default=3)
    parser.add_argument("--only-genome-id", default=None, help="Optionally scan only runs produced by this genome ID")
    parser.add_argument("--no-dedup", action="store_true", help="Disable archive failure-code deduplication")
    parser.add_argument("--llm-model", default=None, help="Optional LLM model override (e.g. 'cfm')")
    parser.add_argument("--dataset", type=Path, help="Versioned product manifest (use with --sku-id)")
    parser.add_argument("--sku-id", help="Select one dev SKU. Regression and holdout are excluded.")
    args = parser.parse_args()
    try:
        sample = DevelopmentSample.load(REPO_ROOT, args.dataset, args.sku_id)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    product_key = None
    if sample.product:
        facts, _ = load_coupang_product_pack(sample.product_json, sample.image)
        product_key = facts.product_key
    curator = GEPATraceCurator(only_product_key=product_key)
    curation = curator.curate_outputs_root(
        args.outputs_root,
        min_failure_count=args.min_failures,
        min_positive_samples=args.min_positive,
        only_genome_id=args.only_genome_id,
    )
    print("=== GEPA TRACE CURATION REPORT ===")
    print(curation.model_dump_json(indent=2))

    archive = HarnessArchive(args.archive_root / sample.namespace)
    archive.ensure_baseline()

    if args.propose_additive:
        proposer = MetaHarnessRSIProposer(
            client=OpenLuxClient(),
            archive=archive,
            skills_root=REPO_ROOT / "skills",
            sample_product_json=sample.product_json,
            sample_image=sample.image,
            llm_model=args.llm_model,
        )
        proposer.curator = curator
        proposed = await proposer.propose_additive_evolution(
            args.outputs_root,
            min_failure_count=args.min_failures,
            only_genome_id=args.only_genome_id,
            deduplicate_archive=not args.no_dedup,
        )
        print("\n=== ADDITIVE RSI PROPOSAL ===")
        print(proposed.model_dump_json(indent=2) if proposed else "No recurring failure clusters to propose.")
        drafts = proposer.distill_positive_workflow_skill_drafts(
            args.outputs_root, min_positive_samples=args.min_positive
        )
        print(f"\n=== POSITIVE WORKFLOW SKILL DRAFTS ({len(drafts)}) ===")
        for d in drafts:
            print(f"- {d['skill_name']}: samples={d['sample_count']} avg_score={d['avg_score']} skills={d['source_skills']}")


if __name__ == "__main__":
    asyncio.run(main())
