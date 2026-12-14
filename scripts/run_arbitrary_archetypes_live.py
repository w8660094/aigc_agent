from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.sop.skill_engine import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


ARBITRARY_MULTI_ARCHETYPE_PROMPT = (
    "无需提问直接生成（不要生成文案 JSON，也不要视频），请基于上传的韩国哑光黑抓夹 4 件套商品图，并行生成以下 3 张完全不同类型的电商视觉图，"
    "每张图都必须先按 Visual Director Blueprint 扩写完整构图蓝图，并设置对应图型的验收标准（acceptance_criteria）：\n"
    "1) `tryon_wearing`（Try-On 佩戴实拍图，tool_hint='tryon', typography_mode='none'）："
    "一位留着自然深棕色微卷长发的年轻韩国女生，侧后方 3/4 视角半扎发造型，自然佩戴其中 1 款【镂空矩形哑光黑抓夹】，"
    "真实物理尺寸比例、发丝自然穿过夹齿、柔和自然窗光、圣水洞韩系杂志感，画面 100% 无文字；\n"
    "2) `callout_tag_diagram`（卖点画线 Tag 标注图，tool_hint='callout_tag', typography_mode='track_b_native'）："
    "暖米白极简棚拍背景，中央 50% 清晰展示哑光黑抓夹，四周留白 25%，用 3 条极细不交叉的炭灰色直线引线与小圆点锚标精准指向产品具体可见部位，"
    "并配清晰无错字的韩文标签：expected_lines=['무광 매트 텍스처', '4가지 데일리 쉐입', '촘촘한 이빨 구조']，严禁编造尺寸或克重；\n"
    "3) `spec_infographic`（参数/造型讲解对比信息图，tool_hint='infographic', typography_mode='track_b_native'）："
    "韩系极简杂志感 2×2 四宫格圆角卡片信息图，顶部居中标题『무광 블랙 집게핀 4종 가이드』，四格以极细分割线分别清晰展示并对比本套 4 款造型"
    "（구름 쉐입 / 스퀘어 오픈 / 반달 아치 / 리본 루프）与真实材质属性（소재: 플라스틱 / 컬러: 매트 블랙），"
    "expected_lines=['무광 블랙 집게핀 4종 가이드', '구름 쉐입', '스퀘어 오픈', '반달 아치', '리본 루프']，严禁编造尺寸、克重或价格。"
)


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    out_dir = REPO_ROOT / "data" / "outputs" / "arbitrary_archetypes_live"
    out_dir.mkdir(parents=True, exist_ok=True)

    store = LongTermMemoryStore(out_dir / "mem.db")
    await store.init_schema()
    orch = DAGReActOrchestrator(
        client=OpenLuxClient(),
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=store,
    )

    t0 = time.monotonic()
    res = await orch.execute_complex_prompt(
        user_prompt=ARBITRARY_MULTI_ARCHETYPE_PROMPT,
        product_json_path=SAMPLE_JSON,
        main_image_path=SAMPLE_IMG,
        output_dir=out_dir,
        allow_ask_human=False,
    )
    elapsed = round(time.monotonic() - t0, 2)

    summary = {
        "elapsed_sec": elapsed,
        "status": res["status"],
        "needs_human_review": res["needs_human_review"],
        "active_skills": res["active_skills"],
        "cost_summary": res["cost_summary"],
        "tasks": {
            tid: {
                "model": out.get("model"),
                "mode": out.get("mode"),
                "route_reason": out.get("route_reason"),
                "qc_passed": out.get("qc_passed"),
                "qc_score": out.get("qc_score"),
                "ocr_ok": out.get("ocr_ok"),
                "path": out.get("path"),
            }
            for tid, out in res["task_outputs"].items()
            if isinstance(out, dict) and out.get("path")
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
