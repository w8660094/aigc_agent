from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.sop.skill_engine import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


ITER2_REGRESSION_PROMPT = (
    "无需提问确认，不要生成文案JSON，也不要生成视频。请基于上传的韩国哑光黑抓夹 4 件套商品图，规划并生成以下 5 张 1:1 方形韩系电商图（严禁编造尺寸 cm/mm、克重 g、价格或折扣）：\n\n"
    "1) `callout_tag_diagram`（卖点画线 Tag 标注图，1:1，tool_hint='callout_tag', typography_mode='track_b_native'）："
    "暖米白极简棚拍背景，中央 50% 完整展示全部 4 只哑光黑抓夹（不可漏件），四周留白 25%，用 3 条极细不交叉的炭灰色直线引线与高对比白色小圆点锚标精准点在黑色抓夹具体可见部位（严禁锚点落空在背景上），"
    "配清晰无错字的韩文标签：expected_lines=['무광 매트 텍스처', '4가지 데일리 쉐입', '촘촘한 이빨 구조']；\n\n"
    "2) `spec_infographic`（2×2 参数/造型讲解对比信息图，严格 1:1 正方形，tool_hint='infographic', typography_mode='track_b_native', aspect_ratio='1:1'）："
    "顶部居中标题『무광 블랙 집게핀 4종 가이드』，四张等大圆角白卡分别清晰展示并对比本套 4 款造型（구름 쉐입 / 스퀘어 오픈 / 반달 아치 / 리본 루프），底部一行「소재: 플라스틱 / 컬러: 매트 블랙」，"
    "expected_lines=['무광 블랙 집게핀 4종 가이드', '구름 쉐입', '스퀘어 오픈', '반달 아치', '리본 루프']；\n\n"
    "3) `hero_selling_point`（卖点氛围主图，1:1，typography_mode='track_b_native'）："
    "韩系温暖晨光大理石梳妆台氛围主图，完整保留全部 4 只哑光黑抓夹与原造型不变，在右上留白区只排版以下两行指定韩文（严禁添加任何其他文字、价格或尺寸）："
    "expected_lines=['무광 블랙 텍스처', '하루 종일 깔끔한 업스타일']；\n\n"
    "4) `story_scene_1_morning`（故事线场景1 · 08:00 早晨梳妆台，1:1，纯图无文字，tool_hint='tryon'）："
    "一位留着深棕微卷长发、身穿米白色针织毛衣的年轻韩国女生，侧后方视角在浅橡木梳妆台前用镂空矩形款哑光黑抓夹盘起半扎发，桌边陶瓷盘里摆放着其余 3 只抓夹，柔和晨光；\n\n"
    "5) `story_scene_2_afternoon`（故事线场景2 · 14:00 午后圣水洞咖啡馆，1:1，纯图无文字，MUST depend on `story_scene_1_morning` 且把 `story_scene_1_morning` 作为人物一致性参考传入 `extra_reference_image_paths`）："
    "与场景1完全同一位年轻韩国女生（锁死同一发色、卷度、侧颜轮廓与同一件米白色针织毛衣），在阳光木桌咖啡馆办公，侧后方抓拍她用云朵款哑光黑抓夹低盘发，桌上有笔记本电脑与冰美式。"
)


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    out_dir = REPO_ROOT / "data" / "outputs" / "iter2_regression_vs_lovart"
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
        user_prompt=ITER2_REGRESSION_PROMPT,
        product_json_path=SAMPLE_JSON,
        main_image_path=SAMPLE_IMG,
        output_dir=out_dir,
        allow_ask_human=False,
    )
    elapsed = round(time.monotonic() - t0, 2)

    tasks_out = {}
    for tid, out in res["task_outputs"].items():
        if isinstance(out, dict) and out.get("path"):
            p = Path(out["path"])
            dims = list(Image.open(p).size) if p.exists() else None
            tasks_out[tid] = {
                "model": out.get("model"),
                "mode": out.get("mode"),
                "dims": dims,
                "qc_passed": out.get("qc_passed"),
                "qc_score": out.get("qc_score"),
                "ocr_ok": out.get("ocr_ok"),
                "path": str(p),
            }

    summary = {
        "elapsed_sec": elapsed,
        "status": res["status"],
        "needs_human_review": res["needs_human_review"],
        "stages": [[t["task_id"] for t in res["plan"]["tasks"]]],
        "cost_summary": res["cost_summary"],
        "tasks": tasks_out,
    }
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
