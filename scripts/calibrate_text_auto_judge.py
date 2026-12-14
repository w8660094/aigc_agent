from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
load_dotenv(REPO / ".env")

from public_agent.judge.l1_operators import register_default_l1_text_operators
from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.judge.text_judge import TextAutoJudgeEngine
from public_agent.judge.text_eval_suite import COUPANG_TEXT_GOLD_CASES, run_text_calibration


async def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate TextAutoJudgeEngine (+ L1 Coupang Operators) against human-verified Coupang text gold cases."
    )
    parser.add_argument("--with-l1", action="store_true", default=True, help="Register default L1 Coupang text operators.")
    parser.add_argument("--no-l1", dest="with_l1", action="store_false", help="Run baseline L0+L2 without L1 operators.")
    parser.add_argument("--output", default="data/outputs/text_judge_calibration.json", help="Output JSON report path.")
    parser.add_argument("--llm-model", default=None, help="Optional LLM model override (e.g. 'cfm').")
    args = parser.parse_args()

    client = OpenLuxClient()
    engine = TextAutoJudgeEngine(client, llm_model=args.llm_model)
    if args.with_l1:
        register_default_l1_text_operators(engine)

    report = await run_text_calibration(
        engine=engine,
        cases=COUPANG_TEXT_GOLD_CASES,
        judge_name="TextAutoJudgeEngine+L1" if args.with_l1 else "TextAutoJudgeEngine(Baseline)",
    )
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    m = report["metrics"]
    print(
        json.dumps(
            {
                "judge_name": m["judge_name"],
                "total_cases": m["total_cases"],
                "pass_fail_accuracy": m["pass_fail_accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "false_positive_rate": m["false_positive_rate"],
                "false_negative_rate": m["false_negative_rate"],
                "spearman_rank_corr": m["spearman_rank_corr"],
                "score_separation": m["score_separation"],
                "l0_l1_short_circuit_rate": report["l0_l1_short_circuit_rate"],
                "report_path": str(out_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(_main())
