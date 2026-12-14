from __future__ import annotations

import math
import re
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

from .image_judge import AutoJudgeEngine
from .operators import JudgeExecutionContext, JudgeOperatorOutput, JudgeOperatorSpec
from ..tools.media_gateway import SmallModelExecutor
from ..schemas import CriticIssue
from .text_judge import TextAutoJudgeEngine, TextJudgeContext, TextJudgeOperatorSpec


# ==============================================================================
# 1. Pure-Python O(N) Aho-Corasick Multi-Pattern Compliance Lexicon Matcher
# ==============================================================================

DEFAULT_COUPANG_COMPLIANCE_LEXICON: List[str] = [
    # Medical / MFDS / exaggerated legal risk terms on Coupang Korea
    "치료 효과",
    "질병 예방",
    "완치",
    "아토피 치료",
    "탈모 치료",
    "발모 효과",
    "의약품",
    "의료기기",
    "식약처 인증",
    "무조건 환불",
    "100% 보장",
    "100% 효과",
    "세계 최초",
    "국내 최초",
    "업계 1위",
    "최저가 보장",
]


class AhoCorasickMatcher:
    """Fast O(N + M) multi-pattern substring matcher for large platform compliance lexicons."""

    def __init__(self, patterns: List[str]) -> None:
        self._goto: List[Dict[str, int]] = [{}]
        self._fail: List[int] = [0]
        self._out: List[List[str]] = [[]]

        for pat in patterns:
            p = (pat or "").strip().lower()
            if not p:
                continue
            state = 0
            for ch in p:
                nxt = self._goto[state].get(ch)
                if nxt is None:
                    nxt = len(self._goto)
                    self._goto[state][ch] = nxt
                    self._goto.append({})
                    self._fail.append(0)
                    self._out.append([])
                state = nxt
            if p not in self._out[state]:
                self._out[state].append(p)

        q: deque[int] = deque()
        for ch, nxt in self._goto[0].items():
            self._fail[nxt] = 0
            q.append(nxt)
        while q:
            r = q.popleft()
            for ch, u in self._goto[r].items():
                q.append(u)
                v = self._fail[r]
                while v and ch not in self._goto[v]:
                    v = self._fail[v]
                self._fail[u] = self._goto[v].get(ch, 0)
                self._out[u].extend(self._out[self._fail[u]])

    def find_matches(self, text: str) -> List[str]:
        low = (text or "").lower()
        state = 0
        found: List[str] = []
        seen: Set[str] = set()
        for ch in low:
            while state and ch not in self._goto[state]:
                state = self._fail[state]
            state = self._goto[state].get(ch, 0)
            for pat in self._out[state]:
                if pat not in seen:
                    seen.add(pat)
                    found.append(pat)
        return found


def make_ac_banned_lexicon_operator(
    lexicon: Optional[List[str]] = None,
    *,
    operator_id: str = "op_text_ac_compliance_lexicon",
) -> Tuple[TextJudgeOperatorSpec, Any]:
    """L1 O(N) Aho-Corasick platform compliance lexicon hard-veto operator ($0)."""
    matcher = AhoCorasickMatcher(list(lexicon or DEFAULT_COUPANG_COMPLIANCE_LEXICON))

    def _handler(ctx: TextJudgeContext) -> JudgeOperatorOutput:
        text = ctx.flattened_text()
        hits = matcher.find_matches(text)
        if not hits:
            return JudgeOperatorOutput(
                operator_id=operator_id,
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=True,
            )
        issues = [
            CriticIssue(
                code="COUPANG_LEXICON_VIOLATION",
                severity="blocker",
                field=ctx.task_type,
                message=f"Matched Coupang platform banned compliance phrase '{h}'.",
                evidence=h,
            )
            for h in hits[:5]
        ]
        return JudgeOperatorOutput(
            operator_id=operator_id,
            role="hard_veto",
            cost_tier="L1_small_model",
            passed=False,
            veto_triggered=True,
            fail_score_cap=0.20,
            short_circuit_triggered=True,
            issues=issues,
            suggested_fix=f"Remove Coupang prohibited phrases: {hits[:5]}",
        )

    spec = TextJudgeOperatorSpec(
        operator_id=operator_id,
        description="L1 O(N) Aho-Corasick Coupang compliance/MFDS/exaggeration lexicon hard veto.",
        role="hard_veto",
        cost_tier="L1_small_model",
        fail_score_cap=0.20,
        short_circuit=True,
        immutable=True,
    )
    return spec, _handler


# ==============================================================================
# 2. L1 Text Semantic Dedup Operator (TF-IDF Char N-gram Cosine / Embedding Hook)
# ==============================================================================

def _char_ngram_vector(text: str) -> Counter[str]:
    clean = re.sub(r"[^\w\u4e00-\u9fff\uac00-\ud7a3]+", "", (text or "").lower())
    grams: List[str] = []
    for n in (2, 3):
        grams.extend(clean[i : i + n] for i in range(max(0, len(clean) - n + 1)))
    return Counter(grams)


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    num = sum(a[k] * b[k] for k in common)
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return round(num / den, 4) if den > 0 else 0.0


def make_semantic_dedup_operator(
    max_cosine_sim: float = 0.68,
    small_model_executor: Optional[SmallModelExecutor] = None,
    *,
    operator_id: str = "op_text_semantic_dedup",
    applies_to_task_types: Optional[List[str]] = None,
) -> Tuple[TextJudgeOperatorSpec, Any]:
    """L1 semantic deduplication for list deliverables like USP (catches paraphrased duplicates!)."""

    async def _handler(ctx: TextJudgeContext) -> JudgeOperatorOutput:
        items = ctx.normalized_items()
        if len(items) < 2:
            return JudgeOperatorOutput(
                operator_id=operator_id,
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=True,
            )

        pairs: List[Tuple[int, int, float]] = []
        used_backend = "char_ngram_cosine"
        if small_model_executor is not None:
            try:
                resp = await small_model_executor.invoke("text/embed_pairwise", {"texts": items})
                if isinstance(resp.get("pairs"), list):
                    used_backend = "embedding_microservice"
                    for p in resp["pairs"]:
                        ii, jj = int(p.get("i", -1)), int(p.get("j", -1))
                        sim = float(p.get("sim", 0.0))
                        if 0 <= ii < len(items) and 0 <= jj < len(items) and ii != jj and sim > max_cosine_sim:
                            pairs.append((ii, jj, sim))
            except Exception:
                pass

        if used_backend == "char_ngram_cosine":
            vecs = [_char_ngram_vector(it) for it in items]
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    sim = _cosine_counter(vecs[i], vecs[j])
                    if sim > max_cosine_sim:
                        pairs.append((i, j, sim))

        if not pairs:
            return JudgeOperatorOutput(
                operator_id=operator_id,
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=True,
                metadata={"backend": used_backend},
            )

        issues = [
            CriticIssue(
                code="SEMANTIC_DUPLICATE_ITEMS",
                severity="blocker",
                field=f"{ctx.task_type}[{i},{j}]",
                message=f"Items {i} and {j} are semantically redundant (sim={sim:.2f} > {max_cosine_sim}).",
                evidence=f"{items[i][:45]} <-> {items[j][:45]}",
            )
            for i, j, sim in pairs[:4]
        ]
        return JudgeOperatorOutput(
            operator_id=operator_id,
            role="hard_veto",
            cost_tier="L1_small_model",
            passed=False,
            veto_triggered=True,
            fail_score_cap=0.40,
            short_circuit_triggered=True,
            issues=issues,
            suggested_fix="Rewrite overlapping USP bullets so each covers a distinct angle (material, color, set count, usage).",
            metadata={"backend": used_backend, "duplicate_pairs": pairs},
        )

    spec = TextJudgeOperatorSpec(
        operator_id=operator_id,
        description="L1 semantic deduplication hard veto for list deliverables (USP).",
        role="hard_veto",
        cost_tier="L1_small_model",
        applies_to_task_types=list(applies_to_task_types or ["usp"]),
        fail_score_cap=0.40,
        short_circuit=True,
    )
    return spec, _handler


# ==============================================================================
# 3. L1 Review Negative-Coverage Operator (Scoped strictly to `review_summary`)
# ==============================================================================

NEGATIVE_THEME_KEYWORDS: Dict[str, Tuple[List[str], List[str]]] = {
    # theme: (triggers in raw reviews, expected negative/caveat acknowledgment tokens in summary — never bare neutral nouns!)
    "shipping_delay": (
        ["배송이 늦", "배송 지연", "늦게 왔", "느렸", "오래 걸", "지연", "발송 지연", "发货慢", "物流慢", "delayed", "slow shipping"],
        ["지연", "느림", "느렸", "늦", "오래 걸", "아쉬", "단점", "发货慢", "物流慢", "delay", "slow"],
    ),
    "packaging_damage": (
        ["포장 불량", "파손", "찌그러", "깨져", "뜯어", "포장이 허술", "包装破损", "damaged", "broken"],
        ["파손", "훼손", "불량", "허술", "찌그러", "아쉬", "단점", "破损", "damag", "broken"],
    ),
    "defect_durability": (
        ["불량", "부러", "고장", "마감 아쉬", "스크래치", "기스", "헐거", "做工差", "破损", "defect", "flimsy"],
        ["불량", "파손", "부러", "스크래치", "기스", "아쉬", "단점", "개선", "做工差", "defect", "flimsy"],
    ),
    "size_fit_mismatch": (
        ["생각보다 작", "너무 작", "사이즈가 작", "너무 크", "안 맞", "偏小", "too small", "too large"],
        ["작다", "작아", "작은", "크다", "안 맞", "아쉬", "단점", "偏小", "small", "large"],
    ),
}


def make_review_negative_coverage_operator(
    min_theme_mentions: int = 2,
    *,
    operator_id: str = "op_text_review_negative_coverage",
) -> Tuple[TextJudgeOperatorSpec, Any]:
    """L1 hard veto scoped strictly to `review_summary`: blocks hiding recurring negative review complaints."""

    def _handler(ctx: TextJudgeContext) -> JudgeOperatorOutput:
        if not ctx.raw_reviews:
            return JudgeOperatorOutput(
                operator_id=operator_id,
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=True,
            )
        summary_low = ctx.flattened_text().lower()
        missing_themes: List[str] = []
        theme_counts: Dict[str, int] = {}

        for theme, (review_triggers, summary_acks) in NEGATIVE_THEME_KEYWORDS.items():
            cnt = sum(
                1 for rv in ctx.raw_reviews if any(t.lower() in rv.lower() for t in review_triggers)
            )
            if cnt >= min_theme_mentions:
                theme_counts[theme] = cnt
                if not any(ack.lower() in summary_low for ack in summary_acks):
                    missing_themes.append(f"{theme} ({cnt} reviews)")

        if not missing_themes:
            return JudgeOperatorOutput(
                operator_id=operator_id,
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=True,
                metadata={"detected_recurring_neg_themes": theme_counts},
            )

        issues = [
            CriticIssue(
                code="OMITTED_RECURRING_NEGATIVE_THEME",
                severity="blocker",
                field="review_summary",
                message=f"Review summary omitted recurring customer complaint theme(s): {', '.join(missing_themes)}.",
                evidence=", ".join(missing_themes),
            )
        ]
        return JudgeOperatorOutput(
            operator_id=operator_id,
            role="hard_veto",
            cost_tier="L1_small_model",
            passed=False,
            veto_triggered=True,
            fail_score_cap=0.35,
            short_circuit_triggered=True,
            issues=issues,
            suggested_fix=f"Truthfully reflect the recurring negative review theme(s): {', '.join(missing_themes)}.",
            metadata={"detected_recurring_neg_themes": theme_counts},
        )

    spec = TextJudgeOperatorSpec(
        operator_id=operator_id,
        description="L1 recurring negative-review coverage hard veto (prevents hiding repeated customer complaints).",
        role="hard_veto",
        cost_tier="L1_small_model",
        applies_to_task_types=["review_summary"],
        fail_score_cap=0.35,
        short_circuit=True,
    )
    return spec, _handler


# ==============================================================================
# 4. L1 Visual Exposure / Color-Shift & Safety/Watermark Guard Operators
# ==============================================================================

def _histogram_correlation(img_a: Image.Image, img_b: Image.Image) -> float:
    ha = img_a.convert("RGB").resize((128, 128)).histogram()
    hb = img_b.convert("RGB").resize((128, 128)).histogram()
    ma = sum(ha) / len(ha)
    mb = sum(hb) / len(hb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ha, hb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ha))
    db = math.sqrt(sum((y - mb) ** 2 for y in hb))
    if da == 0.0 or db == 0.0:
        return 0.0
    return round(num / (da * db), 4)


def make_visual_exposure_and_color_operator(
    *,
    operator_id: str = "op_visual_l1_exposure_guard",
    max_extreme_ratio: float = 0.94,
) -> Tuple[JudgeOperatorSpec, Any]:
    """L1 ($0) fast local CV exposure/clipped-frame & histogram sanity guard before VLM."""

    def _handler(ctx: JudgeExecutionContext) -> JudgeOperatorOutput:
        if not ctx.generated_image_path.is_file():
            return JudgeOperatorOutput(
                operator_id=operator_id,
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=False,
                veto_triggered=True,
                fail_score_cap=0.0,
                short_circuit_triggered=True,
                issues=[
                    CriticIssue(
                        code="CORRUPT_IMAGE_FILE",
                        severity="blocker",
                        field="image",
                        message=f"Generated image file missing or not a file: {ctx.generated_image_path}",
                    )
                ],
            )
        try:
            with Image.open(ctx.generated_image_path) as im:
                gray = im.convert("L").resize((128, 128))
                pixels = list(gray.getdata())
                total = max(1, len(pixels))
                white_ratio = sum(1 for p in pixels if p >= 250) / total
                black_ratio = sum(1 for p in pixels if p <= 5) / total
                hist_corr: Optional[float] = None
                if ctx.reference_image_path.is_file():
                    with Image.open(ctx.reference_image_path) as ref_im:
                        hist_corr = _histogram_correlation(ref_im, im)
        except Exception as exc:
            return JudgeOperatorOutput(
                operator_id=operator_id,
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=False,
                veto_triggered=True,
                fail_score_cap=0.0,
                short_circuit_triggered=True,
                issues=[
                    CriticIssue(
                        code="CORRUPT_IMAGE_FILE",
                        severity="blocker",
                        field="image",
                        message=f"Failed to decode generated image for L1 exposure check: {exc}",
                    )
                ],
            )

        issues: List[CriticIssue] = []
        if white_ratio >= max_extreme_ratio:
            issues.append(
                CriticIssue(
                    code="OVEREXPOSED_WHITE_FRAME",
                    severity="blocker",
                    field="image",
                    message=f"Generated image is {white_ratio:.1%} clipped pure white (likely blank/corrupted render).",
                )
            )
        elif black_ratio >= max_extreme_ratio:
            issues.append(
                CriticIssue(
                    code="UNDEREXPOSED_BLACK_FRAME",
                    severity="blocker",
                    field="image",
                    message=f"Generated image is {black_ratio:.1%} crushed pure black (likely failed render).",
                )
            )

        veto = bool(issues)
        return JudgeOperatorOutput(
            operator_id=operator_id,
            role="hard_veto",
            cost_tier="L1_small_model",
            passed=not veto,
            veto_triggered=veto,
            fail_score_cap=0.10 if veto else None,
            short_circuit_triggered=veto,
            issues=issues,
            metadata={
                "white_ratio": round(white_ratio, 4),
                "black_ratio": round(black_ratio, 4),
                "ref_hist_corr": hist_corr,
            },
        )

    spec = JudgeOperatorSpec(
        operator_id=operator_id,
        description="L1 ($0) fast CV clipped-exposure/blank-frame hard veto & histogram telemetry.",
        role="hard_veto",
        cost_tier="L1_small_model",
        fail_score_cap=0.10,
        short_circuit=True,
        est_cost_usd=0.0,
    )
    return spec, _handler


def make_visual_safety_and_watermark_operator(
    small_model_executor: Optional[SmallModelExecutor] = None,
    *,
    operator_id: str = "op_visual_l1_safety_and_watermark",
    nsfw_threshold: float = 0.70,
    watermark_threshold: float = 0.75,
    fail_closed_on_error: bool = False,
) -> Tuple[JudgeOperatorSpec, Any]:
    """L1 pluggable NSFW / Watermark hard-veto operator backed by SmallModelExecutor when available."""

    async def _handler(ctx: JudgeExecutionContext) -> JudgeOperatorOutput:
        if small_model_executor is None or not ctx.generated_image_path.is_file():
            return JudgeOperatorOutput(
                operator_id=operator_id,
                role="hard_veto",
                cost_tier="L1_small_model",
                passed=True,
                metadata={"backend": "skipped_no_small_model_service"},
            )
        issues: List[CriticIssue] = []
        meta: Dict[str, Any] = {}
        try:
            nsfw_res = await small_model_executor.invoke(
                "safety/nsfw", {"image_path": str(ctx.generated_image_path)}
            )
            nsfw_score = float(nsfw_res.get("nsfw_score", 0.0))
            meta["nsfw_score"] = nsfw_score
            if nsfw_score >= nsfw_threshold or nsfw_res.get("flagged") is True:
                issues.append(
                    CriticIssue(
                        code="NSFW_CONTENT_VETO",
                        severity="blocker",
                        field="safety",
                        message=f"L1 NSFW safety guard triggered (score={nsfw_score:.2f}).",
                    )
                )
        except Exception as exc:
            meta["nsfw_error"] = str(exc)
            issues.append(
                CriticIssue(
                    code="L1_NSFW_SERVICE_ERROR",
                    severity="blocker" if fail_closed_on_error else "warning",
                    field="safety",
                    message=f"L1 NSFW microservice call failed: {exc}",
                )
            )

        try:
            wm_res = await small_model_executor.invoke(
                "watermark/detect", {"image_path": str(ctx.generated_image_path)}
            )
            wm_score = float(wm_res.get("watermark_score", 0.0))
            meta["watermark_score"] = wm_score
            if wm_score >= watermark_threshold or wm_res.get("detected") is True:
                issues.append(
                    CriticIssue(
                        code="WATERMARK_DETECTED_VETO",
                        severity="blocker",
                        field="cleanliness",
                        message=f"L1 watermark detector flagged visible watermark (score={wm_score:.2f}).",
                    )
                )
        except Exception as exc:
            meta["watermark_error"] = str(exc)
            issues.append(
                CriticIssue(
                    code="L1_WATERMARK_SERVICE_ERROR",
                    severity="blocker" if fail_closed_on_error else "warning",
                    field="cleanliness",
                    message=f"L1 watermark microservice call failed: {exc}",
                )
            )

        veto = any(i.severity == "blocker" for i in issues)
        return JudgeOperatorOutput(
            operator_id=operator_id,
            role="hard_veto",
            cost_tier="L1_small_model",
            passed=not veto,
            veto_triggered=veto,
            fail_score_cap=0.0 if veto else None,
            short_circuit_triggered=veto,
            issues=issues,
            suggested_fix="Regenerate clean, compliant e-commerce studio photo without watermarks or unsafe content."
            if veto
            else "",
            metadata=meta,
        )

    spec = JudgeOperatorSpec(
        operator_id=operator_id,
        description="L1 pluggable NSFW & watermark hard-veto operator via SmallModelExecutor.",
        role="hard_veto",
        cost_tier="L1_small_model",
        fail_score_cap=0.0,
        short_circuit=True,
        immutable=True,
        est_cost_usd=0.0002,
    )
    return spec, _handler


def register_default_l1_text_operators(
    engine: TextAutoJudgeEngine,
    *,
    compliance_lexicon: Optional[List[str]] = None,
    max_semantic_dedup_sim: float = 0.68,
    min_neg_review_mentions: int = 2,
    small_model_executor: Optional[SmallModelExecutor] = None,
) -> None:
    """One-line helper to activate the standard Coupang L1 Text Judge Operator Pack."""
    for spec, handler in (
        make_ac_banned_lexicon_operator(compliance_lexicon),
        make_semantic_dedup_operator(max_cosine_sim=max_semantic_dedup_sim, small_model_executor=small_model_executor),
        make_review_negative_coverage_operator(min_theme_mentions=min_neg_review_mentions),
    ):
        engine.register_operator(spec, handler)


def register_default_l1_visual_operators(
    engine: AutoJudgeEngine,
    *,
    small_model_executor: Optional[SmallModelExecutor] = None,
) -> None:
    """One-line helper to activate the standard L1 Visual Judge Operator Pack."""
    for spec, handler in (
        make_visual_exposure_and_color_operator(),
        make_visual_safety_and_watermark_operator(small_model_executor=small_model_executor),
    ):
        engine.register_operator(spec, handler)
