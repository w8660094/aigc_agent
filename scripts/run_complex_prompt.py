#!/usr/bin/env python3
"""Run ANY complex natural-language prompt through DynamicTaskPlanner + DAGReActOrchestrator (Text + Images only, no video)."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from public_agent.harness.genome import HarnessArchive
from public_agent.judge.l1_operators import register_default_l1_text_operators, register_default_l1_visual_operators
from public_agent.kb.store import KnowledgeBaseRegistry
from public_agent.memory.store import LongTermMemoryStore, SemanticMemoryItem
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.sop.skill_engine import SkillRegistry
from public_agent.tools.media_gateway import OpenLuxClient


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRODUCT_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
DEFAULT_PRODUCT_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"
DEFAULT_COMPLEX_PROMPT = (
    "请把以下复杂需求自动拆解为多步并行任务并全程自动验收（不要生成视频）："
    "1) 先盘点商品参考图特征并生成零幻觉韩语 AI 商品文字字段（标题、摘要、卖点、主图短标题与副标题）；"
    "2) 生成 1 张 Track B 原生韩文极简棚拍主图（带主/副标题），并用语义 OCR 校对韩文；"
    "3) 并行生成 1 张韩系大理石梳妆台无字场景底图，随后用 Track A 前景避障矢量引擎叠加同一套韩文主/副标题；"
    "4) 若任意步骤质检未通过，自主决定精修 Prompt、语义改字、或自动切 Track A 矢量排版重试。"
)


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Execute complex prompt via Dynamic DAG + ReAct Orchestrator")
    parser.add_argument("--prompt", type=str, default=DEFAULT_COMPLEX_PROMPT)
    parser.add_argument("--product-json", type=Path, default=DEFAULT_PRODUCT_JSON)
    parser.add_argument("--main-image", type=Path, default=DEFAULT_PRODUCT_IMG)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/outputs/complex-dag-demo")
    parser.add_argument("--enable-item-understanding", action="store_true", default=False)
    parser.add_argument("--enable-user-profiling", action="store_true", default=False)
    parser.add_argument("--planner-model", type=str, default=None, help="Optional Planner/Router model override (e.g. 'cfm')")
    parser.add_argument("--text-model", type=str, default=None, help="Optional Text generation model override (e.g. 'cfm')")
    parser.add_argument("--use-openai-tool-calling", action="store_true", default=None)
    args = parser.parse_args()

    memory = LongTermMemoryStore(REPO_ROOT / "data/memory.db")
    await memory.init_schema()
    await memory.upsert_semantic_memory(
        SemanticMemoryItem(
            memory_id="global-kr-tone",
            scope_level="global",
            scope_key="default",
            dimension="domain_context",
            content="한국어 카피는 자연스러운 해요체로 작성하고, 수집 데이터에 없는 치수·중량·기능성 문구는 절대 포함하지 않습니다.",
        )
    )

    kb_root = REPO_ROOT / "knowledge_base"
    kb = KnowledgeBaseRegistry(kb_root) if kb_root.exists() else None
    harness_archive = HarnessArchive(REPO_ROOT / "data/harness_archive")

    orch = DAGReActOrchestrator(
        client=OpenLuxClient(),
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=memory,
        planner_model=args.planner_model,
        text_model=args.text_model,
        harness_archive=harness_archive,
        kb_registry=kb,
        use_openai_tool_calling=args.use_openai_tool_calling,
    )
    register_default_l1_visual_operators(orch.auto_judge)
    register_default_l1_text_operators(orch.text_auto_judge)

    summary = await orch.execute_complex_prompt(
        user_prompt=args.prompt,
        product_json_path=args.product_json,
        main_image_path=args.main_image,
        output_dir=args.output_dir,
        enable_item_understanding=args.enable_item_understanding,
        enable_user_profiling=args.enable_user_profiling,
    )
    print("\n=== DYNAMIC DAG + REACT COMPLETE ===")
    print("Plan Summary      :", summary["plan"]["plan_summary"])
    print("Planned Tasks     :", [(t["task_id"], t["tool_name"], t["depends_on"]) for t in summary["plan"]["tasks"]])
    print("Needs Human Review:", summary["needs_human_review"])
    print("Verdicts          :", json.dumps(summary["task_verdicts"], ensure_ascii=False, indent=2)[:1600])
    print("Output Dir        :", summary["output_dir"])


if __name__ == "__main__":
    asyncio.run(main())
