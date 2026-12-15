from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator, ThreadOrchestrator
from public_agent.memory.session import ThreadSessionStore
from public_agent.sop.skill_engine import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


async def run_benchmark() -> Dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env")
    out_root = REPO_ROOT / "data" / "outputs" / "p0_p1_vs_lovart_benchmark"
    out_root.mkdir(parents=True, exist_ok=True)

    store = LongTermMemoryStore(out_root / "benchmark_memory.db")
    await store.init_schema()
    client = OpenLuxClient()
    skills = SkillRegistry(REPO_ROOT / "skills")
    dag_orch = DAGReActOrchestrator(
        client=client,
        skill_registry=skills,
        memory_store=store,
    )
    tstore = ThreadSessionStore(out_root / "threads")
    thread_orch = ThreadOrchestrator(dag_orch, tstore)

    report: Dict[str, Any] = {}

    # =========================================================================
    # EXPERIMENT 1: Zero-Source Stage-1 Pure T2I shared_anchor -> Stage-2 Parallel I2I
    # (Direct comparison against Lovart Probe 1: YUZU LAB 抹茶气泡饮 3 图!)
    # =========================================================================
    print("\n=== [EXP 1] Zero-Source T2I shared_anchor 3-Image DAG (vs Lovart Probe 1 YUZU LAB) ===")
    yuzu_prompt = (
        "无需提问直接生成（不要视频）：无原始商品图，请为新锐气泡饮品牌「YUZU LAB」的『青柚抹茶气泡饮 330ml 细长铝罐』"
        "自动规划两阶段任务："
        "1) Stage-1 纯文生图（force_t2i=true, is_anchor=true）先生成 1 张干净白底棚拍标准产品锚点图（绿色极简罐身、清晰印有 YUZU LAB 极简字标）；"
        "2) Stage-2 严格基于 Stage-1 锚点图（{{anchor_t2i.path}}）并行生成 2 张 I2I 衍生图："
        "   a) 冰块与鲜切青柚片环绕的清爽夏日桌面场景图（无文字，tool_hint='editorial_fast'）；"
        "   b) 带原生中文主标「0糖冷萃·一口回甘」的大促主图海报（typography_mode='track_b_native', tool_hint='native_text', expected_lines=['0糖冷萃·一口回甘']）。"
    )
    t1_start = time.monotonic()
    exp1 = await dag_orch.execute_complex_prompt(
        user_prompt=yuzu_prompt,
        product_json_path=None,
        main_image_path=None,
        output_dir=out_root / "exp1_yuzu_shared_anchor",
        allow_ask_human=False,
    )
    exp1_elapsed = round(time.monotonic() - t1_start, 2)
    report["exp1_yuzu_shared_anchor"] = {
        "elapsed_sec": exp1_elapsed,
        "status": exp1["status"],
        "needs_human_review": exp1["needs_human_review"],
        "active_skills": exp1["active_skills"],
        "stages": [[t["task_id"] for t in exp1["plan"]["tasks"]]],
        "plan_summary": exp1["plan"]["plan_summary"],
        "cost_summary": exp1["cost_summary"],
        "models_used": {
            tid: {"model": out.get("model"), "mode": out.get("mode"), "qc_passed": out.get("qc_passed"), "qc_score": out.get("qc_score"), "path": out.get("path")}
            for tid, out in exp1["task_outputs"].items()
            if isinstance(out, dict) and out.get("path")
        },
    }
    print(json.dumps(report["exp1_yuzu_shared_anchor"], ensure_ascii=False, indent=2))

    # =========================================================================
    # EXPERIMENT 2: P1 Multi-Turn Thread + ask_human Suspend/Resume + Multi-Skill + Turn 2 Touch Edit
    # (Direct comparison against Lovart Coupang Turn 1 + Probe 2A Touch Edit + SSE Streaming!)
    # =========================================================================
    print("\n=== [EXP 2A] Multi-Turn Thread Turn 1: ask_human Suspension ===")
    tid = "thr_coupang_p0p1_live"
    exp2_ask = await thread_orch.run_turn(
        user_prompt="请先向我提问确认（调用 ask_human）：我想给这款韩国 Coupang 哑光黑抓夹 4 件套做一组大促宣传图，请确认我的韩文排版方式（Track A 矢量 / Track B 原生）与主场景风格偏好后再执行。",
        thread_id=tid,
        product_json_path=SAMPLE_JSON,
        main_image_path=SAMPLE_IMG,
        allow_ask_human=True,
    )
    print(
        json.dumps(
            {
                "thread_id": exp2_ask["thread_id"],
                "thread_status": exp2_ask["thread_status"],
                "elapsed_sec": exp2_ask["elapsed_sec"],
                "ask_human_request": exp2_ask.get("ask_human_request"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n=== [EXP 2B] Multi-Turn Thread Resume: Multi-Skill Copy + Clean Scene + Track A Vector Overlay ===")
    if exp2_ask["thread_status"] == "awaiting_human":
        qs = (exp2_ask.get("ask_human_request") or {}).get("questions") or []
        answers = {}
        for idx, q in enumerate(qs):
            qid = q.get("question_id") or f"q{idx+1}"
            answers[qid] = (
                "选择 Track A 无字底图 + 矢量韩文叠加，并结合 Coupang 火箭大促促销规范与圣水洞韩系极简梳妆台风格："
                "请生成 1) 零幻觉韩语 AI 文字字段；2) 1 张无字韩系大理石梳妆台精修底图（保留全部 4 只哑光黑抓夹不变）；"
                "3) 基于该底图执行 Track A 矢量叠加韩文主副标题。不要生成视频。"
            )
        exp2_resumed = await thread_orch.resume_turn(thread_id=tid, human_answers=answers)
    else:
        exp2_resumed = exp2_ask

    print(
        json.dumps(
            {
                "thread_id": exp2_resumed["thread_id"],
                "turn_index": exp2_resumed["turn_index"],
                "thread_status": exp2_resumed["thread_status"],
                "elapsed_sec": exp2_resumed["elapsed_sec"],
                "active_skills": exp2_resumed["active_skills"],
                "needs_human_review": exp2_resumed["needs_human_review"],
                "cost_summary": exp2_resumed["cost_summary"],
                "copy_qc": exp2_resumed["task_verdicts"].get("copy_fields"),
                "assets": {
                    k: {"one_id": v.get("one_id"), "model": v.get("model"), "qc_passed": v.get("qc_passed"), "qc_score": v.get("qc_score"), "path": v.get("path")}
                    for k, v in exp2_resumed["task_outputs"].items()
                    if isinstance(v, dict) and v.get("path")
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n=== [EXP 2C] Multi-Turn Thread Turn 2: Incremental Touch Edit on Turn 1 one_id Asset ===")
    exp2_turn2 = await thread_orch.run_turn(
        user_prompt=(
            "基于上一轮刚生成的无字梳妆台底图（不要重新生成文案，直接调用 touch_edit 工具对上一轮无字底图做局部微调）："
            "在画面背景右侧增加一枝柔和失焦的奶油白色郁金香花蕾和淡淡的清晨窗棂光影，严格保持 4 只哑光黑抓夹造型、数量与位置 100% 不变。"
        ),
        thread_id=tid,
        allow_ask_human=False,
        user_override_note="Add soft blurred cream tulip bud and window light shadow on right background; lock all 4 matte black clips unchanged.",
    )
    bus = thread_orch.get_event_bus(tid)
    report["exp2_multi_turn_thread"] = {
        "thread_id": tid,
        "ask_human_suspended": exp2_ask["thread_status"] == "awaiting_human",
        "ask_human_questions_count": len((exp2_ask.get("ask_human_request") or {}).get("questions") or []),
        "resumed_turn": {
            "elapsed_sec": exp2_resumed["elapsed_sec"],
            "active_skills": exp2_resumed["active_skills"],
            "needs_human_review": exp2_resumed["needs_human_review"],
            "cost_usd": exp2_resumed["cost_summary"]["total_cost_usd"],
            "assets": {
                k: {"one_id": v.get("one_id"), "model": v.get("model"), "qc_passed": v.get("qc_passed"), "qc_score": v.get("qc_score"), "path": v.get("path")}
                for k, v in exp2_resumed["task_outputs"].items()
                if isinstance(v, dict) and v.get("path")
            },
        },
        "turn2_touch_edit": {
            "elapsed_sec": exp2_turn2["elapsed_sec"],
            "status": exp2_turn2["status"],
            "needs_human_review": exp2_turn2["needs_human_review"],
            "cost_usd": exp2_turn2["cost_summary"]["total_cost_usd"],
            "total_thread_cost_usd": exp2_turn2["total_thread_cost_usd"],
            "assets": {
                k: {"one_id": v.get("one_id"), "model": v.get("model"), "qc_passed": v.get("qc_passed"), "qc_score": v.get("qc_score"), "path": v.get("path")}
                for k, v in exp2_turn2["task_outputs"].items()
                if isinstance(v, dict) and v.get("path")
            },
        },
        "sse_events_emitted": len(bus.history),
        "sse_event_types": sorted({e["event"] for e in bus.history}),
    }
    print(json.dumps(report["exp2_multi_turn_thread"], ensure_ascii=False, indent=2))

    summary_path = out_root / "benchmark_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBenchmark summary saved to: {summary_path}")
    return report


if __name__ == "__main__":
    asyncio.run(run_benchmark())
