from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from public_agent.harness.genome import HarnessArchive
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.harness.model_upgrade_adapter import ModelUpgradeAdapter


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Fast low-cost (<$1.50) Base Model Upgrade Adapter: Capability Fingerprint -> Pareto Routing -> Leave-One-Crutch-Out Pruning"
    )
    parser.add_argument("--candidate-model", required=True, help="New OpenLux image model ID (e.g. gpt-image-2.6-sunburst)")
    parser.add_argument("--max-budget-usd", type=float, default=1.50, help="Hard USD budget cap (default $1.50)")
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
    args = parser.parse_args()

    archive = HarnessArchive(args.archive_root)
    archive.ensure_baseline()
    adapter = ModelUpgradeAdapter(
        client=OpenLuxClient(),
        archive=archive,
        skills_root=REPO_ROOT / "skills",
        sample_product_json=SAMPLE_JSON,
        sample_image=SAMPLE_IMG,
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
