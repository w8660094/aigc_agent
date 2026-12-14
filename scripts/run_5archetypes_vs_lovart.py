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

SHARED_VERBATIM_PROMPT = (
    "无需提问确认，不要生成视频，也不要生成冗长文案JSON，请直接基于我上传的韩国哑光黑抓夹 4 件套商品图，"
    "一次性规划并生成以下 7 张不同类型的高质量韩系电商图（所有图严禁编造尺寸 cm/mm、克重 g、价格或折扣）：\n\n"
    "1. 【卖点氛围图（指定卖点）】：1:1 韩系温暖晨光大理石梳妆台氛围主图，完整保留全部 4 只哑光黑抓夹与原造型不变，在留白区自然排版以下指定韩文卖点标题与副标：\n"
    "   - 主标：무광 블랙 텍스처\n"
    "   - 副标：하루 종일 깔끔한 업스타일\n\n"
    "2. 【使用场景故事线套图 · 3 张连贯场景（同一款产品 + 同一位年轻韩系深棕微卷发女生，保持主体与人物形象高度一致，纯图无文字）】：\n"
    "   - 场景1（08:00 早晨梳妆台）：女生侧后方视角在浅橡木梳妆台前用其中 1 款镂空矩形哑光黑抓夹随手盘起半扎发，桌边托盘上隐约可见其余抓夹，柔和晨光；\n"
    "   - 场景2（14:00 午后圣水洞咖啡馆）：同一位女生在阳光木桌咖啡馆办公，侧后方抓拍她用云朵款哑光黑抓夹低盘发，桌上有笔记本电脑与冰美式；\n"
    "   - 场景3（21:00 晚间暖光居家收纳）：柔和米色台灯下的韩系卧室桌面，全部 4 只哑光黑抓夹整齐收纳于奶油陶瓷盘中，旁有针织开衫与护手霜，静谧温馨收尾。\n\n"
    "3. 【色卡对比图（同图多 SKU 配色对比）】：1:1 极简棚拍 2×2 四宫格色卡对比图，严格锁定参考图中的【镂空矩形抓夹】同一造型与夹齿结构不变，仅变换材质色彩，清晰对比 4 款韩系配色 SKU，每格下方配对应圆形色卡点与准确韩文色号名：\n"
    "   - 매트 블랙\n"
    "   - 크림 아이보리\n"
    "   - 모카 브라운\n"
    "   - 올리브 카키\n\n"
    "4. 【微距材质细节特写图】：1:1 商业微距摄影特写，极近距离展示哑光黑抓夹的细腻磨砂微颗粒表层、圆润整齐夹齿与金属弹簧转轴细节，柔和侧逆光凸显高级做工质感（纯图无文字）。\n\n"
    "5. 【质感平铺 Flat-Lay 礼赠/通勤搭配图】：1:1 90度俯拍韩系 Ins 风平铺构图，全部 4 只哑光黑抓夹与米白棉麻丝带礼盒、帆布托特包一角、极简墨镜与奶油白手霜整齐陈列于暖米色亚麻桌布上，柔和自然光（纯图无文字）。"
)


async def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    out_dir = REPO_ROOT / "data" / "outputs" / "head_to_head_5archetypes_public_agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verbatim_prompt.txt").write_text(SHARED_VERBATIM_PROMPT, encoding="utf-8")

    store = LongTermMemoryStore(out_dir / "mem.db")
    await store.init_schema()
    orch = DAGReActOrchestrator(
        client=OpenLuxClient(),
        skill_registry=SkillRegistry(REPO_ROOT / "skills"),
        memory_store=store,
    )

    t0 = time.monotonic()
    res = await orch.execute_complex_prompt(
        user_prompt=SHARED_VERBATIM_PROMPT,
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
        "plan_summary": res["plan"]["plan_summary"],
        "cost_summary": res["cost_summary"],
        "tasks": {
            tid: {
                "model": out.get("model"),
                "mode": out.get("mode"),
                "qc_passed": out.get("qc_passed"),
                "qc_score": out.get("qc_score"),
                "ocr_ok": out.get("ocr_ok"),
                "path": out.get("path"),
            }
            for tid, out in res["task_outputs"].items()
            if isinstance(out, dict) and out.get("path")
        },
    }
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
