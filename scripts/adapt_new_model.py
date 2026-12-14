from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from public_agent.harness.genome import HarnessArchive
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.harness.model_upgrade_adapter import DevelopmentSample, ModelUpgradeAdapter


REPO_ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Fast low-cost (<$1.50) Base Model Upgrade Adapter: Capability Fingerprint -> Pareto Routing -> Leave-One-Crutch-Out Pruning"
    )
    parser.add_argument("--candidate-model", required=True, help="New OpenLux image model ID (e.g. gpt-image-2.6-sunburst)")
    parser.add_argument("--max-budget-usd", type=float, default=1.50, help="Estimated image admission budget in USD (default $1.50)")
    parser.add_argument("--probes", nargs="*", default=None, help="Optional subset of Golden Probe IDs")
    parser.add_argument("--no-pruning", action="store_true", help="Skip Leave-One-Crutch-Out pruning")
    parser.add_argument("--repeats", type=int, default=1, help="Repeats per probe to reduce variance (default 1)")
    parser.add_argument("--vlm-model", default=None, help="Optional VLM Critic model override (defaults to gpt-5.4)")
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=REPO_ROOT / "data" / "harness_archive",
        help="DGM HarnessArchive directory",
    )
    parser.add_argument("--dataset", type=Path, help="Versioned product manifest (use with --sku-id)")
    parser.add_argument("--sku-id", help="Select one dev SKU. Regression and holdout are excluded.")
    args = parser.parse_args()
    try:
        sample = DevelopmentSample.load(REPO_ROOT, args.dataset, args.sku_id)
        sample.validate_request(args.candidate_model, args.max_budget_usd, args.repeats, args.probes)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    archive = HarnessArchive(args.archive_root)
    adapter = ModelUpgradeAdapter(
        client=OpenLuxClient(),
        archive=archive,
        skills_root=REPO_ROOT / "skills",
        sample=sample,
        vlm_model=args.vlm_model,
    )
    out_dir = REPO_ROOT / "data" / "outputs" / f"model_upgrade_{args.candidate_model.replace('/', '_')}"
    report = await adapter.adapt_image_model(
        candidate_model_id=args.candidate_model,
        output_dir=out_dir,
        max_budget_usd=args.max_budget_usd,
        probe_ids=args.probes,
        run_pruning=not args.no_pruning,
        repeats=args.repeats,
    )
    print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
