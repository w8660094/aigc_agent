#!/usr/bin/env python3
"""End-to-end live runner on real Korean Coupang product pid-6561756988 via OpenLux."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.memory.store import LongTermMemoryStore, SemanticMemoryItem
from public_agent.runtime import DesignAgentRuntime
from public_agent.schemas import TypographyMode
from public_agent.sop.skill_engine import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRODUCT_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
DEFAULT_PRODUCT_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run public_agent on a Korean Coupang Product Pack")
    parser.add_argument("--product-json", type=Path, default=DEFAULT_PRODUCT_JSON)
    parser.add_argument("--main-image", type=Path, default=DEFAULT_PRODUCT_IMG)
    parser.add_argument("--mode", choices=["track_a_vector", "track_b_native"], default="track_a_vector")
    parser.add_argument("--with-images", action="store_true", help="Generate 2 AI product images via OpenLux")
    parser.add_argument("--with-video", action="store_true", help="Also generate 5s Seedance 2.5 video via OpenLux")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/outputs/pid-6561756988")
    args = parser.parse_args()

    memory = LongTermMemoryStore(REPO_ROOT / "data/memory.db")
    await memory.init_schema()
    # Seed L2 Semantic Memory (4-level hierarchy example)
    await memory.upsert_semantic_memory(
        SemanticMemoryItem(
            memory_id="global-kr-tone",
            scope_level="global",
            scope_key="default",
            dimension="domain_context",
            content="한국어 상품 카피는 자연스러운 해요체를 사용하고, 데이터에 없는 치수·중량·기능성 문구는 절대 작성하지 않습니다.",
        )
    )
    await memory.upsert_semantic_memory(
        SemanticMemoryItem(
            memory_id="cat-hair-matte-bg",
            scope_level="category",
            scope_key="헤어액세서리 > 머리핀/머리끈",
            dimension="aesthetic_memory",
            content="무광 블랙 헤어 집게핀은 밝고 따뜻한 아이보리/대리석 배경에서 4종 실루엣이 또렷하게 분리되도록 연출합니다.",
        )
    )

    runtime = DesignAgentRuntime(
        openlux_client=OpenLuxClient(),
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=memory,
    )
    result = await runtime.run_product_enrichment(
        product_json_path=args.product_json,
        main_image_path=args.main_image,
        output_dir=args.output_dir,
        typography_mode=TypographyMode(args.mode),
        generate_images=args.with_images,
        generate_video=args.with_video,
    )

    print("\n=== ENRICHMENT COMPLETE ===")
    print("Product Key :", result.product_key)
    print("Skill Used  :", result.skill_used)
    print("Typography  :", result.typography_mode.value)
    print("Output Dir  :", result.output_dir)
    print("Critics     :", [(v.target, v.passed, v.score, [i.code for i in v.issues]) for v in result.critic_verdicts])
    print("Images      :", json.dumps(result.generated_images, ensure_ascii=False, indent=2))
    print("Videos      :", json.dumps(result.generated_videos, ensure_ascii=False, indent=2))
    if result.ai_text_fields:
        print("AI Title KO :", result.ai_text_fields.ai_title_ko)
        print("AI Hero KO  :", result.ai_text_fields.ai_hero_headline_ko, "/", result.ai_text_fields.ai_hero_subheadline_ko)
        print("Selling Pts :", result.ai_text_fields.ai_selling_points_ko)


if __name__ == "__main__":
    asyncio.run(main())
