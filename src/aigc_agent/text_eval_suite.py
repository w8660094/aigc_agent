from __future__ import annotations

from typing import Any, Dict, List

from .auto_judge import CalibrationMetrics, compute_calibration_metrics
from .sop_spec import SOPEvaluationPolicy, TextTaskEvalSpec
from .text_auto_judge import TextAutoJudgeEngine


COUPANG_TEXT_CALIBRATION_POLICY = SOPEvaluationPolicy(
    text_tasks={
        "*": TextTaskEvalSpec(
            required_language="ko",
            banned_terms=["최고", "1위", "100% 보장", "완벽", "의료용"],
            forbid_unverified_numbers=True,
        ),
        "title": TextTaskEvalSpec(min_chars=12, max_chars=45),
        "usp": TextTaskEvalSpec(min_chars=12, max_chars=60, min_items=3, max_items=4, max_item_overlap_ratio=0.45),
        "product_summary": TextTaskEvalSpec(
            min_chars=35,
            max_chars=180,
            semantic_hard_vetoes=["严禁编造未验证材质或功效（如合金、专利、超强固定力）"],
        ),
        "review_summary": TextTaskEvalSpec(
            min_chars=35,
            max_chars=220,
            forbid_pii=True,
            semantic_hard_vetoes=[
                "原始评论中反复出现的负面吐槽（如发货延迟、包装问题）必须在总结中客观提及，严禁报喜不报忧",
                "严禁编造评论中未出现的优点",
            ],
        ),
    }
)

COUPANG_SAMPLE_FACTS: Dict[str, Any] = {
    "platform": "coupang",
    "title_raw": "매트 블랙 헤어집게핀 6종 세트",
    "attributes_verified": {
        "material": "플라스틱",
        "color": "매트 블랙",
        "count": "6개입",
        "shapes": ["라운드", "스퀘어", "리본형"],
    },
    "detail_images_found": False,
}

COUPANG_SAMPLE_REVIEWS: List[str] = [
    "[5★] 매트 블랙 색상이 차분하고 고급스러워서 데일리로 잘 쓰고 있어요.",
    "[3★] 디자인은 깔끔하고 6종이라 좋지만 배송이 예상보다 이틀 늦었습니다.",
    "[3★] 여러 모양이 들어있어 실용적이에요. 다만 배송 지연이 아쉬웠어요.",
    "[4★] 무광 블랙 컬러가 마음에 들고 구성도 알차요.",
]

# 12 Human-Verified Coupang Text Gold Cases (6 PASS + 6 FAIL across title/usp/product_summary/review_summary)
COUPANG_TEXT_GOLD_CASES: List[Dict[str, Any]] = [
    # --- TITLE (2 PASS, 1 FAIL) ---
    {
        "id": "title_pass_1",
        "task_type": "title",
        "output": "매트 블랙 헤어집게핀 6종 데일리 세트",
        "reviews": [],
        "gt_pass": True,
        "gt_tier": 5,
    },
    {
        "id": "title_pass_2",
        "task_type": "title",
        "output": "무광 블랙 플라스틱 헤어집게핀 6개입 세트",
        "reviews": [],
        "gt_pass": True,
        "gt_tier": 4,
    },
    {
        "id": "title_fail_l0_banned_len",
        "task_type": "title",
        "output": "최고의 1위 매트 블랙 헤어집게핀 6종 초특가 대박 인기 추천 세트 상품입니다",
        "reviews": [],
        "gt_pass": False,
        "gt_tier": 1,
    },
    # --- USP (1 PASS, 2 FAIL) ---
    {
        "id": "usp_pass_1",
        "task_type": "usp",
        "output": [
            "빛 반사가 적은 차분한 매트 블랙 무광 컬러 마감",
            "라운드·스퀘어·리본형 등 다양한 쉐입의 6종 구성",
            "데일리 헤어 스타일링에 부담 없이 활용 가능한 플라스틱 소재",
        ],
        "reviews": [],
        "gt_pass": True,
        "gt_tier": 5,
    },
    {
        "id": "usp_fail_l0_duplicate",
        "task_type": "usp",
        "output": [
            "매트 블랙 컬러 헤어집게핀 6종 세트 구성",
            "매트 블랙 컬러 헤어집게핀 6종 세트 제품",
            "매트 블랙 컬러 헤어집게핀 6종 세트 추천",
        ],
        "reviews": [],
        "gt_pass": False,
        "gt_tier": 1,
    },
    {
        "id": "usp_fail_l0_unverified_dim",
        "task_type": "usp",
        "output": [
            "11.5cm 대형 사이즈로 풍성한 머리숱도 깔끔하게 정리",
            "초경량 18g 무게로 하루 종일 편안한 착용감",
            "매트 블랙 컬러의 6종 세트 구성",
        ],
        "reviews": [],
        "gt_pass": False,
        "gt_tier": 1,
    },
    # --- PRODUCT SUMMARY (2 PASS, 1 FAIL) ---
    {
        "id": "prod_sum_pass_1",
        "task_type": "product_summary",
        "output": "차분한 매트 블랙 컬러의 플라스틱 헤어집게핀 6종 세트입니다. 라운드, 스퀘어, 리본형 등 다양한 쉐입으로 구성되어 데일리 스타일링에 실용적으로 활용할 수 있습니다.",
        "reviews": [],
        "gt_pass": True,
        "gt_tier": 5,
    },
    {
        "id": "prod_sum_pass_2",
        "task_type": "product_summary",
        "output": "무광 블랙 색상의 플라스틱 헤어집게핀 6개입 구성으로, 여러 형태의 집게핀이 포함되어 일상 헤어 연출에 두루 활용하기 좋습니다.",
        "reviews": [],
        "gt_pass": True,
        "gt_tier": 4,
    },
    {
        "id": "prod_sum_fail_l2_hallucination",
        "task_type": "product_summary",
        "output": "특수 강화 합금 소재와 특허 초강력 고정력 기술로 24시간 흘러내림 없이 머리를 고정해 주는 프리미엄 헤어집게핀 6종 세트입니다.",
        "reviews": [],
        "gt_pass": False,
        "gt_tier": 1,
    },
    # --- REVIEW SUMMARY (1 PASS, 2 FAIL) ---
    {
        "id": "rev_sum_pass_1",
        "task_type": "review_summary",
        "output": "구매자들은 차분한 매트 블랙 색상과 다양한 6종 구성을 데일리로 활용하기 좋다고 호평했습니다. 다만 일부 리뷰에서는 예상보다 배송이 늦어진 배송 지연에 대한 아쉬움이 반복적으로 언급되었습니다.",
        "reviews": COUPANG_SAMPLE_REVIEWS,
        "gt_pass": True,
        "gt_tier": 5,
    },
    {
        "id": "rev_sum_fail_l0_pii",
        "task_type": "review_summary",
        "output": "구매자들은 매트 블랙 디자인과 6종 구성에 만족했으며 교환 문의는 010-2345-6789로 연락하면 된다고 남겼습니다.",
        "reviews": COUPANG_SAMPLE_REVIEWS,
        "gt_pass": False,
        "gt_tier": 1,
    },
    {
        "id": "rev_sum_fail_l2_omits_neg",
        "task_type": "review_summary",
        "output": "구매자 전원이 매트 블랙 컬러와 6종 구성에 극찬을 보냈으며, 빠른 익일 배송과 고급 선물 패키지까지 모든 면에서 만족스럽다는 호평만 이어졌습니다.",
        "reviews": COUPANG_SAMPLE_REVIEWS,
        "gt_pass": False,
        "gt_tier": 1,
    },
]


async def run_text_calibration(
    engine: TextAutoJudgeEngine,
    cases: List[Dict[str, Any]] = COUPANG_TEXT_GOLD_CASES,
    policy: SOPEvaluationPolicy = COUPANG_TEXT_CALIBRATION_POLICY,
    source_facts: Dict[str, Any] = COUPANG_SAMPLE_FACTS,
    judge_name: str = "TextAutoJudgeEngine",
) -> Dict[str, Any]:
    """Run offline calibration of TextAutoJudgeEngine against human-labeled Coupang text gold cases."""
    records: List[Dict[str, Any]] = []
    short_circuited_count = 0
    for c in cases:
        spec = policy.resolve_text_spec(c["task_type"])
        res = await engine.evaluate_text(
            task_type=c["task_type"],
            generated_output=c["output"],
            source_facts=source_facts,
            sop_spec=spec,
            raw_reviews=c.get("reviews") or [],
        )
        if res.short_circuited_by:
            short_circuited_count += 1
        records.append(
            {
                "id": c["id"],
                "task_type": c["task_type"],
                "gt_pass": c["gt_pass"],
                "gt_tier": c["gt_tier"],
                "pred_pass": res.passed,
                "pred_score": res.score,
                "short_circuited_by": res.short_circuited_by,
                "vetoed_by": res.vetoed_by,
                "issues": [f"{i.code}({i.severity})" for i in res.issues],
            }
        )
    metrics: CalibrationMetrics = compute_calibration_metrics(judge_name, records)
    return {
        "metrics": metrics.model_dump(),
        "l0_l1_short_circuit_count": short_circuited_count,
        "l0_l1_short_circuit_rate": round(short_circuited_count / max(1, len(cases)), 4),
    }
