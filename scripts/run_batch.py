#!/usr/bin/env python3
"""Multi-SKU headless batch runner for korea-ecommerce-product-pack-v1 directories."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from aigc_agent.batch_runner import AsyncBatchRunner, discover_product_packs
from aigc_agent.media_gateway import OpenLuxClient
from aigc_agent.memory import LongTermMemoryStore
from aigc_agent.runtime import DesignAgentRuntime
from aigc_agent.schemas import TypographyMode
from aigc_agent.skill_engine import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Batch enrich Coupang Product Packs")
    parser.add_argument("--packs-root", type=Path, required=True, help="Directory containing */product.json packs")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "data/batch_outputs")
    parser.add_argument("--mode", choices=["track_a_vector", "track_b_native"], default="track_a_vector")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--with-images", action="store_true")
    parser.add_argument("--with-video", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run even if SKU already passed")
    args = parser.parse_args()

    items = discover_product_packs(args.packs_root)
    if not items:
        raise SystemExit(f"No product.json files found under {args.packs_root}")

    memory = LongTermMemoryStore(REPO_ROOT / "data/memory.db")
    await memory.init_schema()
    runtime = DesignAgentRuntime(
        openlux_client=OpenLuxClient(),
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=memory,
    )
    runner = AsyncBatchRunner(runtime=runtime, output_root=args.output_root, max_concurrency=args.concurrency)
    summary = await runner.run_batch(
        items=items,
        typography_mode=TypographyMode(args.mode),
        generate_images=args.with_images,
        generate_video=args.with_video,
        force=args.force,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
