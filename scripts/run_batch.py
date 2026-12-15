#!/usr/bin/env python3
"""Multi-SKU headless batch runner for Coupang Product Packs (DAGReActOrchestrator + Budget Cap + L1 Operators)."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from public_agent.batch_runner import AsyncBatchRunner, discover_product_packs
from public_agent.harness.genome import HarnessArchive
from public_agent.kb import KnowledgeBaseRegistry
from public_agent.judge.l1_operators import register_default_l1_text_operators, register_default_l1_visual_operators
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.sop.skill_engine import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Batch enrich Coupang Product Packs via DAGReActOrchestrator")
    parser.add_argument("--packs-root", type=Path, required=True, help="Directory containing */product.json packs")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "data/batch_outputs")
    parser.add_argument("--prompt", default="Generate Coupang-compliant Korean title, USP, product summary, review summary, and hero visual.")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--max-budget-usd", type=float, default=None, help="Stop starting new SKUs once recorded costs reach this USD threshold. In-flight work may exceed it.")
    parser.add_argument(
        "--with-l1-judges",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable L1 Coupang text & visual Judge operators (--no-with-l1-judges to disable)",
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if SKU already passed")
    parser.add_argument("--planner-model", default=None, help="Optional Planner/Router model override (e.g. 'cfm')")
    parser.add_argument("--text-model", default=None, help="Optional Text generation model override (e.g. 'cfm')")
    parser.add_argument("--use-openai-tool-calling", action="store_true", default=None)
    args = parser.parse_args()

    items = discover_product_packs(args.packs_root)
    if not items:
        raise SystemExit(f"No product.json files found under {args.packs_root}")

    memory = LongTermMemoryStore(REPO_ROOT / "data/memory.db")
    await memory.init_schema()
    archive_dir = REPO_ROOT / "data/harness_archive"
    archive = HarnessArchive(archive_dir) if archive_dir.exists() else None
    kb_dir = REPO_ROOT / "knowledge_base"
    kb = KnowledgeBaseRegistry(kb_dir) if kb_dir.exists() else None

    orch = DAGReActOrchestrator(
        client=OpenLuxClient(),
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=memory,
        planner_model=args.planner_model,
        text_model=args.text_model,
        harness_archive=archive,
        judge_registrar=register_default_l1_visual_operators if args.with_l1_judges else None,
        text_judge_registrar=register_default_l1_text_operators if args.with_l1_judges else None,
        kb_registry=kb,
        use_openai_tool_calling=args.use_openai_tool_calling,
    )
    runner = AsyncBatchRunner(
        orchestrator=orch,
        output_root=args.output_root,
        max_concurrency=args.concurrency,
        max_budget_usd=args.max_budget_usd,
    )
    summary = await runner.run_batch(
        items=items,
        user_prompt=args.prompt,
        force=args.force,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
