#!/usr/bin/env python3
"""Multi-SKU headless batch runner for korea-ecommerce-product-pack-v1 directories."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from lovart_replica.batch_runner import AsyncBatchRunner, discover_product_packs
from lovart_replica.media_gateway import OpenLuxClient
from lovart_replica.memory import LongTermMemoryStore
from lovart_replica.runtime import DesignAgentRuntime
from lovart_replica.schemas import TypographyMode
from lovart_replica.skill_engine import SkillRegistry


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
