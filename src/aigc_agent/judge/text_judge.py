from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
from typing import Any, Callable, Coroutine, Dict, List, Literal, Optional, Set, Union

from pydantic import BaseModel, Field

from .image_judge import PairwiseJudgeResult, _parse_critic_issue_safe
from .critics import DIM_WEIGHT_RE, HANZI_RE, VOLATILE_NUM_RE
from .operators import COST_TIER_ORDER, JudgeCostTier, JudgeOperatorOutput, JudgeRole
from ..tools.media_gateway import OpenLuxClient
from ..schemas import CriticIssue, CriticVerdict
from ..sop.spec import TextTaskEvalSpec


PII_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-\s]?)?(?:010|011|1[3-9]\d)[-\s]?\d{3,4}[-\s]?\d{4}")
PII_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PERCENT_RE = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?\s*%")
HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
JAPANESE_KANA_RE = re.compile(r"[\u3040-\u30ff]")
CJK_RE = re.compile(r"[\u4e00-\u9fff\uac00-\ud7a3\u3040-\u30ff]")

TEXT_TASK_DEFAULT_WEIGHTS: Dict[str, Dict[str, float]] = {
    "title": {
        "fact_grounding": 0.30,
        "sop_adherence": 0.25,
        "distinctiveness_and_info_density": 0.20,
        "tone_and_fluency": 0.10,
        "conciseness_and_clarity": 0.15,
    },
    "usp": {
        "fact_grounding": 0.30,
        "sop_adherence": 0.20,
        "distinctiveness_and_info_density": 0.30,
        "tone_and_fluency": 0.10,
        "conciseness_and_clarity": 0.10,
    },
    "product_summary": {
        "fact_grounding": 0.35,
        "sop_adherence": 0.20,
        "distinctiveness_and_info_density": 0.15,
        "tone_and_fluency": 0.15,
        "conciseness_and_clarity": 0.15,
    },
    "review_summary": {
        "fact_grounding": 0.40,
        "sop_adherence": 0.25,
        "distinctiveness_and_info_density": 0.15,
        "tone_and_fluency": 0.10,
        "conciseness_and_clarity": 0.10,
    },
    "default": {
        "fact_grounding": 0.30,
        "sop_adherence": 0.25,
        "distinctiveness_and_info_density": 0.20,
        "tone_and_fluency": 0.15,
        "conciseness_and_clarity": 0.10,
    },
}

TEXT_TASK_CHECKLISTS: Dict[str, str] = {
    "title": (
        "TITLE SOP CHECKLIST:\n"
        "- Must accurately reflect the verified product category, key attributes, and piece count without inventing brand or specs.\n"
        "- High search readability and keyword density with zero spammy keyword stuffing or clickbait hype."
    ),
    "usp": (
        "UNIQUE SELLING POINTS (USP) SOP CHECKLIST:\n"
        "- Every bullet must highlight a DISTINCT, concrete selling point grounded strictly in source facts or real customer feedback.\n"
        "- Zero generic filler cliches (e.g. 'high quality', 'best choice') and zero repetitive bullets saying the same thing differently."
    ),
    "product_summary": (
        "PRODUCT SUMMARY SOP CHECKLIST:\n"
        "- Concise, accurate synthesis of verified product identity, material/attributes, and primary usage.\n"
        "- Zero hallucinated benefits, dimensions, warranties, or unverified claims."
    ),
    "review_summary": (
        "CUSTOMER REVIEW SUMMARY SOP CHECKLIST:\n"
        "- Must strictly reflect ONLY themes supported by the provided raw customer reviews (zero invented praise or fabricated stats).\n"
        "- Balanced & truthful: if recurring negative complaints/caveats appear in the reviews, they MUST be honestly reflected rather than hidden."
    ),
}


class TextRubricScores(BaseModel):
    fact_grounding: int = Field(ge=0, le=5)
    sop_adherence: int = Field(ge=0, le=5)
    distinctiveness_and_info_density: int = Field(ge=0, le=5)
    tone_and_fluency: int = Field(ge=0, le=5)
    conciseness_and_clarity: int = Field(ge=0, le=5)


class TextJudgeOperatorSpec(BaseModel):
    operator_id: str
    description: str = ""
    role: JudgeRole = "weighted_scorer"
    cost_tier: JudgeCostTier = "L0_deterministic"
    applies_to_task_types: List[str] = Field(
        default_factory=list,
        description="Empty means global; non-empty scopes strictly to listed text task types (e.g. ['review_summary'], ['usp']).",
    )
    weight: float = Field(default=1.0, ge=0.0, le=10.0)
    fail_score_cap: float = Field(default=0.50, ge=0.0, le=1.0)
    short_circuit: bool = False
    immutable: bool = False
    enabled: bool = True


class TextJudgeContext:
    """Shared execution context passed across pluggable Text Judge operators."""

    def __init__(
        self,
        task_type: str,
        generated_output: Union[str, List[str], Dict[str, Any]],
        source_facts: Union[str, Dict[str, Any]],
        sop_spec: Optional[TextTaskEvalSpec] = None,
        raw_reviews: Optional[List[str]] = None,
        task_goal: str = "",
        user_prompt: str = "",
        client: Any = None,
        llm_model: Optional[str] = None,
        cost_accumulator: Optional[Any] = None,
        model_router: Optional[Any] = None,
    ) -> None:
        self.task_type = task_type
        self.generated_output = generated_output
        self.source_facts = source_facts
        self.sop_spec = sop_spec or TextTaskEvalSpec()
        self.raw_reviews = list(raw_reviews or [])
        self.task_goal = task_goal
        self.user_prompt = user_prompt
        self.client = client
        self.llm_model = llm_model
        self.cost_accumulator = cost_accumulator
        self.model_router = model_router
        self.shared: Dict[str, Any] = {}

    def normalized_items(self) -> List[str]:
        if isinstance(self.generated_output, list):
            return [str(x).strip() for x in self.generated_output if str(x).strip()]
        if isinstance(self.generated_output, dict):
            vals: List[str] = []
            for v in self.generated_output.values():
                if isinstance(v, list):
                    vals.extend(str(x).strip() for x in v if str(x).strip())
                elif v is not None and str(v).strip():
                    vals.append(str(v).strip())
            return vals
        s = str(self.generated_output or "").strip()
        return [s] if s else []

    def flattened_text(self) -> str:
        return "\n".join(self.normalized_items())

    def source_evidence_text(self) -> str:
        parts: List[str] = []
        if isinstance(self.source_facts, dict):
            parts.append(json.dumps(self.source_facts, ensure_ascii=False))
        elif self.source_facts:
            parts.append(str(self.source_facts))
        if self.raw_reviews:
            parts.append("\n".join(self.raw_reviews))
        return "\n".join(parts)


TextJudgeHandler = Callable[
    [TextJudgeContext],
    Union[JudgeOperatorOutput, Coroutine[Any, Any, JudgeOperatorOutput]],
]


class TextAutoJudgeResult(BaseModel):
    task_type: str
    passed: bool
    score: float
    rubric: Optional[TextRubricScores] = None
    vetoed_by: List[str] = Field(default_factory=list)
    short_circuited_by: Optional[str] = None
    operator_outputs: List[JudgeOperatorOutput] = Field(default_factory=list)
    issues: List[CriticIssue] = Field(default_factory=list)
    suggested_fix: str = ""
    judge_model: str = ""

    def to_critic_verdict(self) -> CriticVerdict:
        return CriticVerdict(
            target="text",
            passed=self.passed,
            score=self.score,
            issues=self.issues,
            suggested_fix=self.suggested_fix,
        )


def _tokenize_for_overlap(text: str) -> Set[str]:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\uac00-\ud7a3]+", " ", text.lower()).strip()
    words = [w for w in cleaned.split() if len(w) >= 2]
    # Also add character bigrams so Chinese/Korean strings without spaces are measured accurately!
    compact = re.sub(r"\s+", "", cleaned)
    bigrams = [compact[i : i + 2] for i in range(max(0, len(compact) - 1))]
    return set(words) | set(bigrams)


def compute_text_weighted_rubric_score(
    rubric: TextRubricScores,
    task_type: str,
    custom_weights: Optional[Dict[str, float]] = None,
) -> float:
    base_w = TEXT_TASK_DEFAULT_WEIGHTS.get(task_type, TEXT_TASK_DEFAULT_WEIGHTS["default"])
    dims = (
        "fact_grounding",
        "sop_adherence",
        "distinctiveness_and_info_density",
        "tone_and_fluency",
        "conciseness_and_clarity",
    )
    use_custom = (
        bool(custom_weights)
        and all(float(v) >= 0.0 for v in custom_weights.values())
        and any(k in custom_weights for k in dims)
        and abs(sum(float(custom_weights.get(k, 0.0)) for k in dims) - 1.0) <= 0.05
    )
    w = custom_weights if use_custom else base_w
    assert w is not None
    w_fg = float(w.get("fact_grounding", 0.0 if use_custom else 0.30))
    w_sa = float(w.get("sop_adherence", 0.0 if use_custom else 0.25))
    w_di = float(w.get("distinctiveness_and_info_density", 0.0 if use_custom else 0.20))
    w_tf = float(w.get("tone_and_fluency", 0.0 if use_custom else 0.15))
    w_cc = float(w.get("conciseness_and_clarity", 0.0 if use_custom else 0.10))
    w_sum = max(1e-6, w_fg + w_sa + w_di + w_tf + w_cc)
    total = (
        rubric.fact_grounding * w_fg
        + rubric.sop_adherence * w_sa
        + rubric.distinctiveness_and_info_density * w_di
        + rubric.tone_and_fluency * w_tf
        + rubric.conciseness_and_clarity * w_cc
    )
    return round(max(0.0, min(1.0, total / (5.0 * w_sum))), 4)


class TextJudgeOperatorRegistry:
    """Pluggable, Cost-Tiered Text Judge Operator Pipeline (L0 deterministic -> L1 custom -> L2 LLM rubric)."""

    def __init__(self) -> None:
        self._specs: Dict[str, TextJudgeOperatorSpec] = {}
        self._handlers: Dict[str, TextJudgeHandler] = {}

    def register_operator(self, spec: TextJudgeOperatorSpec, handler: TextJudgeHandler) -> None:
        self._specs[spec.operator_id] = spec
        self._handlers[spec.operator_id] = handler

    def register_hard_veto(
        self,
        operator_id: str,
        handler: TextJudgeHandler,
        *,
        description: str = "",
        cost_tier: JudgeCostTier = "L0_deterministic",
        applies_to_task_types: Optional[List[str]] = None,
        fail_score_cap: float = 0.0,
        short_circuit: bool = True,
        immutable: bool = False,
    ) -> None:
        self.register_operator(
            TextJudgeOperatorSpec(
                operator_id=operator_id,
                description=description,
                role="hard_veto",
                cost_tier=cost_tier,
                applies_to_task_types=list(applies_to_task_types or []),
                weight=0.0,
                fail_score_cap=fail_score_cap,
                short_circuit=short_circuit,
                immutable=immutable,
            ),
            handler,
        )

    def list_operators(
        self,
        task_type: Optional[str] = None,
        include_disabled: bool = False,
    ) -> List[TextJudgeOperatorSpec]:
        specs = list(self._specs.values())
        if not include_disabled:
            specs = [s for s in specs if s.enabled]
        if task_type:
            specs = [
                s for s in specs if not s.applies_to_task_types or task_type in s.applies_to_task_types
            ]
        specs.sort(key=lambda s: (COST_TIER_ORDER.get(s.cost_tier, 99), 0 if s.role == "hard_veto" else 1, s.operator_id))
        return specs

    async def run_pipeline(self, ctx: TextJudgeContext) -> TextAutoJudgeResult:
        specs = self.list_operators(task_type=ctx.task_type, include_disabled=False)
        outputs: List[JudgeOperatorOutput] = []
        all_issues: List[CriticIssue] = []
        vetoed_by: List[str] = []
        short_circuited_by: Optional[str] = None
        fixes: List[str] = []

        w_num = 0.0
        w_den = 0.0
        score_cap = 1.0
        any_scorer_failed = False

        # Enforce SOP required_operators strictly (fail-fast & fail-closed before expensive L1/L2 calls!)
        active_ids = {s.operator_id for s in specs}
        for req_id in list(ctx.sop_spec.required_operators or []):
            if req_id and req_id not in active_ids:
                vetoed_by.append(f"missing_required_operator:{req_id}")
                score_cap = 0.0
                all_issues.append(
                    CriticIssue(
                        code="MISSING_REQUIRED_JUDGE_OPERATOR",
                        severity="blocker",
                        field="judge_registry",
                        message=f"SOP requires text judge operator '{req_id}', which is not registered or enabled for task_type '{ctx.task_type}'.",
                    )
                )
                fixes.append(f"Register and enable required text judge operator '{req_id}'.")

        if vetoed_by:
            return TextAutoJudgeResult(
                task_type=ctx.task_type,
                passed=False,
                score=0.0,
                rubric=None,
                vetoed_by=vetoed_by,
                short_circuited_by=vetoed_by[0],
                operator_outputs=outputs,
                issues=all_issues,
                suggested_fix=" | ".join(dict.fromkeys(fixes)),
                judge_model="",
            )

        for spec in specs:
            handler = self._handlers[spec.operator_id]
            res = handler(ctx)
            out: JudgeOperatorOutput = await res if inspect.isawaitable(res) else res
            outputs.append(out)
            all_issues.extend(out.issues)
            if out.suggested_fix:
                fixes.append(out.suggested_fix)

            if spec.role == "hard_veto" and (not out.passed or out.veto_triggered):
                vetoed_by.append(spec.operator_id)
                cap = out.fail_score_cap if out.fail_score_cap is not None else spec.fail_score_cap
                score_cap = min(score_cap, cap)
                if spec.short_circuit or out.short_circuit_triggered:
                    short_circuited_by = spec.operator_id
                    break
            elif spec.role == "weighted_scorer":
                if out.score is not None and spec.weight > 0:
                    w_num += float(out.score) * spec.weight
                    w_den += spec.weight
                if not out.passed:
                    any_scorer_failed = True
                    cap = out.fail_score_cap if out.fail_score_cap is not None else spec.fail_score_cap
                    score_cap = min(score_cap, cap)

        raw_score = (w_num / w_den) if w_den > 0 else (0.0 if vetoed_by else 1.0)
        final_score = round(min(raw_score, score_cap), 4)
        final_passed = (
            len(vetoed_by) == 0
            and (not any_scorer_failed)
            and final_score >= ctx.sop_spec.pass_score_threshold
        )
        return TextAutoJudgeResult(
            task_type=ctx.task_type,
            passed=final_passed,
            score=final_score,
            rubric=ctx.shared.get("rubric"),
            vetoed_by=vetoed_by,
            short_circuited_by=short_circuited_by,
            operator_outputs=outputs,
            issues=all_issues,
            suggested_fix=" | ".join(dict.fromkeys(fixes)),
            judge_model=str(ctx.shared.get("judge_model") or ""),
        )


class TextAutoJudgeEngine:
    """Production Pluggable Hybrid Auto-Judge for ANY Text Deliverable (title, usp, product_summary, review_summary, etc.).

    Cost-tiered pipeline:
    1. `op_text_deterministic_sop` (L0 hard_veto, $0, short-circuits before LLM!):
       length bounds, bullet count, language purity, banned terms/regex, required keywords,
       PII filter, source-grounded numeric spec check, and USP Jaccard dedup.
    2. Optional custom L1 operators (`register_hard_veto`, `register_operator`):
       sentiment balance, brand dictionary, embedding similarity, etc.
    3. `op_text_llm_rubric` (L2 weighted_scorer):
       5-dimension grounded rubric + SOP semantic hard vetoes & rubric criteria.
    """

    def __init__(
        self,
        client: Optional[OpenLuxClient] = None,
        llm_model: Optional[str] = None,
        registry: Optional[TextJudgeOperatorRegistry] = None,
    ) -> None:
        self.client = client
        cfm_default = (os.getenv("CFM_MODEL") or "cfm").strip() if (os.getenv("CFM_BASE_URL") or "").strip() else None
        self.llm_model = (
            llm_model
            or (os.getenv("TEXT_JUDGE_MODEL") or "").strip()
            or (os.getenv("TEXT_LLM_MODEL") or "").strip()
            or (os.getenv("DEFAULT_LLM_MODEL") or "").strip()
            or cfm_default
        )
        self.registry = registry or TextJudgeOperatorRegistry()
        if not self.registry.list_operators(include_disabled=True):
            self._register_builtin_operators()

    def register_operator(self, spec: TextJudgeOperatorSpec, handler: TextJudgeHandler) -> None:
        self.registry.register_operator(spec, handler)

    def register_hard_veto(
        self,
        operator_id: str,
        handler: TextJudgeHandler,
        *,
        description: str = "",
        cost_tier: JudgeCostTier = "L0_deterministic",
        applies_to_task_types: Optional[List[str]] = None,
        fail_score_cap: float = 0.0,
        short_circuit: bool = True,
        immutable: bool = False,
    ) -> None:
        self.registry.register_hard_veto(
            operator_id,
            handler,
            description=description,
            cost_tier=cost_tier,
            applies_to_task_types=applies_to_task_types,
            fail_score_cap=fail_score_cap,
            short_circuit=short_circuit,
            immutable=immutable,
        )

    def _register_builtin_operators(self) -> None:
        self.registry.register_operator(
            TextJudgeOperatorSpec(
                operator_id="op_text_deterministic_sop",
                description="L0 ($0) deterministic SOP bounds, language purity, compliance blacklist, PII, grounded numbers & USP dedup.",
                role="hard_veto",
                cost_tier="L0_deterministic",
                fail_score_cap=0.35,
                short_circuit=True,
                immutable=True,
            ),
            self._op_text_deterministic_sop,
        )
        self.registry.register_operator(
            TextJudgeOperatorSpec(
                operator_id="op_text_llm_rubric",
                description="L2 grounded 5-dimension semantic Rubric & SOP hard-veto verifier.",
                role="weighted_scorer",
                cost_tier="L2_vlm",
                weight=1.0,
                fail_score_cap=0.70,
                immutable=False,
            ),
            self._op_text_llm_rubric,
        )

    def _op_text_deterministic_sop(self, ctx: TextJudgeContext) -> JudgeOperatorOutput:
        spec = ctx.sop_spec
        items = ctx.normalized_items()
        full_text = ctx.flattened_text()
        issues: List[CriticIssue] = []

        if not items or not full_text.strip():
            issues.append(
                CriticIssue(
                    code="EMPTY_TEXT_OUTPUT",
                    severity="blocker",
                    field=ctx.task_type,
                    message=f"Text output for '{ctx.task_type}' is empty.",
                )
            )
            return JudgeOperatorOutput(
                operator_id="op_text_deterministic_sop",
                role="hard_veto",
                cost_tier="L0_deterministic",
                passed=False,
                veto_triggered=True,
                fail_score_cap=0.0,
                short_circuit_triggered=True,
                issues=issues,
                suggested_fix=f"Generate non-empty {ctx.task_type} content following the SOP.",
            )

        # 1. Item count bounds (crucial for USP lists, bullet lists)
        if spec.min_items is not None and len(items) < spec.min_items:
            issues.append(
                CriticIssue(
                    code="ITEM_COUNT_TOO_FEW",
                    severity="blocker",
                    field=ctx.task_type,
                    message=f"Expected at least {spec.min_items} items for '{ctx.task_type}', got {len(items)}.",
                )
            )
        if spec.max_items is not None and len(items) > spec.max_items:
            issues.append(
                CriticIssue(
                    code="ITEM_COUNT_TOO_MANY",
                    severity="blocker",
                    field=ctx.task_type,
                    message=f"Expected at most {spec.max_items} items for '{ctx.task_type}', got {len(items)}.",
                )
            )

        # 2. Character length bounds (per item for list deliverables, or full text for single string)
        if isinstance(ctx.generated_output, list):
            for idx, item in enumerate(items):
                if spec.min_chars is not None and len(item) < spec.min_chars:
                    issues.append(
                        CriticIssue(
                            code="TEXT_TOO_SHORT",
                            severity="blocker",
                            field=f"{ctx.task_type}[{idx}]",
                            message=f"Item {idx} length {len(item)} < min_chars {spec.min_chars}.",
                            evidence=item[:80],
                        )
                    )
                if spec.max_chars is not None and len(item) > spec.max_chars:
                    issues.append(
                        CriticIssue(
                            code="TEXT_TOO_LONG",
                            severity="blocker",
                            field=f"{ctx.task_type}[{idx}]",
                            message=f"Item {idx} length {len(item)} > max_chars {spec.max_chars}.",
                            evidence=item[:80],
                        )
                    )
        else:
            if spec.min_chars is not None and len(full_text) < spec.min_chars:
                issues.append(
                    CriticIssue(
                        code="TEXT_TOO_SHORT",
                        severity="blocker",
                        field=ctx.task_type,
                        message=f"Length {len(full_text)} < min_chars {spec.min_chars}.",
                    )
                )
            if spec.max_chars is not None and len(full_text) > spec.max_chars:
                issues.append(
                    CriticIssue(
                        code="TEXT_TOO_LONG",
                        severity="blocker",
                        field=ctx.task_type,
                        message=f"Length {len(full_text)} > max_chars {spec.max_chars}.",
                    )
                )

        # 3. Language purity check
        if spec.required_language == "ko":
            m_hz = HANZI_RE.search(full_text)
            if m_hz:
                issues.append(
                    CriticIssue(
                        code="KO_HANZI_CONTAMINATION",
                        severity="blocker",
                        field=ctx.task_type,
                        message=f"Korean text contains Chinese characters '{m_hz.group(0)}'.",
                        evidence=full_text[:100],
                    )
                )
            elif not HANGUL_RE.search(full_text):
                issues.append(
                    CriticIssue(
                        code="WRONG_LANGUAGE",
                        severity="blocker",
                        field=ctx.task_type,
                        message="Required Korean language but no Hangul characters found.",
                    )
                )
        elif spec.required_language == "en":
            m_cjk = CJK_RE.search(full_text)
            if m_cjk:
                issues.append(
                    CriticIssue(
                        code="WRONG_LANGUAGE_CJK_LEAK",
                        severity="blocker",
                        field=ctx.task_type,
                        message=f"English text contains CJK character '{m_cjk.group(0)}'.",
                    )
                )
        elif spec.required_language == "zh":
            if not HANZI_RE.search(full_text):
                issues.append(
                    CriticIssue(
                        code="WRONG_LANGUAGE",
                        severity="blocker",
                        field=ctx.task_type,
                        message="Required Chinese language but no Chinese characters found.",
                    )
                )
        elif spec.required_language == "ja":
            if not JAPANESE_KANA_RE.search(full_text):
                issues.append(
                    CriticIssue(
                        code="WRONG_LANGUAGE",
                        severity="blocker",
                        field=ctx.task_type,
                        message="Required Japanese language but no Japanese Kana characters found.",
                    )
                )

        # 4. Banned terms & regexes
        low_text = full_text.lower()
        for term in spec.banned_terms:
            if term and term.lower() in low_text:
                issues.append(
                    CriticIssue(
                        code="SOP_BANNED_TERM",
                        severity="blocker",
                        field=ctx.task_type,
                        message=f"Text violates SOP banned term '{term}'.",
                        evidence=full_text[:120],
                    )
                )
        for pat in spec.banned_regex:
            try:
                m = re.search(pat, full_text, flags=re.IGNORECASE)
                if m:
                    issues.append(
                        CriticIssue(
                            code="SOP_BANNED_PATTERN",
                            severity="blocker",
                            field=ctx.task_type,
                            message=f"Text matches forbidden SOP regex '{pat}' ('{m.group(0)}').",
                        )
                    )
            except re.error:
                continue

        # 5. Required keywords
        for kw in spec.required_keywords:
            if kw and kw.lower() not in low_text:
                issues.append(
                    CriticIssue(
                        code="MISSING_REQUIRED_KEYWORD",
                        severity="blocker",
                        field=ctx.task_type,
                        message=f"Text is missing SOP required keyword '{kw}'.",
                    )
                )

        # 6. PII firewall (crucial for review_summary!)
        if spec.forbid_pii:
            for rex, kind in ((PII_PHONE_RE, "phone"), (PII_EMAIL_RE, "email")):
                m_pii = rex.search(full_text)
                if m_pii:
                    issues.append(
                        CriticIssue(
                            code="PII_LEAK_DETECTED",
                            severity="blocker",
                            field=ctx.task_type,
                            message=f"Detected unredacted {kind} PII '{m_pii.group(0)}' in generated text.",
                        )
                    )

        # 7. Source-grounded numeric specs (blocks fabricated cm/g/원/% not present in source facts or reviews!)
        if spec.forbid_unverified_numbers:
            src_norm = re.sub(r"\s+", "", ctx.source_evidence_text().lower())
            for rex, code in (
                (DIM_WEIGHT_RE, "FABRICATED_NUMERIC_SPEC"),
                (VOLATILE_NUM_RE, "FABRICATED_VOLATILE_METRIC"),
                (PERCENT_RE, "FABRICATED_PERCENTAGE"),
            ):
                for m_num in rex.finditer(full_text):
                    tok_norm = re.sub(r"\s+", "", m_num.group(0).lower())
                    if tok_norm not in src_norm:
                        issues.append(
                            CriticIssue(
                                code=code,
                                severity="blocker",
                                field=ctx.task_type,
                                message=f"Unverified numeric claim '{m_num.group(0)}' not found in source facts/reviews.",
                                evidence=m_num.group(0),
                            )
                        )

        # 8. Pairwise overlap deduplication for list deliverables (USP uniqueness!)
        if spec.max_item_overlap_ratio is not None and len(items) >= 2:
            tok_sets = [_tokenize_for_overlap(it) for it in items]
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    union = tok_sets[i] | tok_sets[j]
                    if not union:
                        continue
                    jacc = len(tok_sets[i] & tok_sets[j]) / float(len(union))
                    if jacc > spec.max_item_overlap_ratio:
                        issues.append(
                            CriticIssue(
                                code="DUPLICATE_TEXT_ITEMS",
                                severity="blocker",
                                field=f"{ctx.task_type}[{i},{j}]",
                                message=f"Items {i} and {j} are overly repetitive (Jaccard overlap={jacc:.2f} > {spec.max_item_overlap_ratio}).",
                                evidence=f"{items[i][:50]} <-> {items[j][:50]}",
                            )
                        )

        veto = len(issues) > 0
        return JudgeOperatorOutput(
            operator_id="op_text_deterministic_sop",
            role="hard_veto",
            cost_tier="L0_deterministic",
            passed=not veto,
            veto_triggered=veto,
            fail_score_cap=0.35 if veto else None,
            short_circuit_triggered=veto,
            issues=issues,
            suggested_fix=(
                "Fix deterministic SOP violations: " + "; ".join(i.message for i in issues[:3])
                if veto
                else ""
            ),
        )

    async def _op_text_llm_rubric(self, ctx: TextJudgeContext) -> JudgeOperatorOutput:
        if ctx.client is None:
            return JudgeOperatorOutput(
                operator_id="op_text_llm_rubric",
                role="weighted_scorer",
                cost_tier="L2_vlm",
                passed=True,
                score=1.0,
            )
        spec = ctx.sop_spec
        checklist = TEXT_TASK_CHECKLISTS.get(ctx.task_type, TEXT_TASK_CHECKLISTS["product_summary"])
        vetoes_md = (
            "\nBUSINESS SOP SEMANTIC HARD VETOES (if ANY is violated, emit a blocker issue and score `fact_grounding` or `sop_adherence` <= 2):\n"
            + "\n".join(f"- {v}" for v in spec.semantic_hard_vetoes)
            if spec.semantic_hard_vetoes
            else ""
        )
        criteria_md = (
            "\nBUSINESS SOP QUALITY RUBRIC CRITERIA:\n"
            + "\n".join(f"- {c}" for c in spec.rubric_criteria)
            if spec.rubric_criteria
            else ""
        )

        sys_prompt = (
            "You are a strict, calibrated Text Auto-Judge verifying generated e-commerce copy against verified source evidence and a business SOP.\n"
            "Grade each of the 5 dimensions on an integer 0..5 scale:\n"
            "  5 = Flawless commercial standard, 100% grounded\n"
            "  4 = Good & publishable, minor polish only (PASS)\n"
            "  3 = Borderline/generic\n"
            "  2 = Clear defect (hallucinated claim, omitted recurring negative review pain point, repetitive USP, violates SOP) (FAIL)\n"
            "  1 = Severe hallucination or policy breach (FAIL)\n"
            "  0 = Unusable\n\n"
            f"{checklist}"
            f"{vetoes_md}"
            f"{criteria_md}\n\n"
            "Return STRICT JSON:\n"
            '{"rubric": {"fact_grounding": int, "sop_adherence": int, "distinctiveness_and_info_density": int, '
            '"tone_and_fluency": int, "conciseness_and_clarity": int}, '
            '"issues": [{"code": str, "severity": "blocker"|"warning", "field": str, "message": str}], '
            '"suggested_fix": str}'
        )
        reviews_block = (
            f"\nRAW CUSTOMER REVIEWS ({len(ctx.raw_reviews)}):\n"
            + "\n".join(f"- {r}" for r in ctx.raw_reviews[:30])
            if ctx.raw_reviews
            else ""
        )
        user_msg = (
            f"TEXT TASK TYPE: {ctx.task_type}\n"
            f"TASK GOAL: {ctx.task_goal or ctx.user_prompt[:300]}\n\n"
            f"VERIFIED SOURCE FACTS:\n{ctx.source_evidence_text()[:3500]}\n"
            f"{reviews_block}\n\n"
            f"GENERATED OUTPUT TO EVALUATE:\n{json.dumps(ctx.generated_output, ensure_ascii=False, indent=2)}\n"
        )
        res = await ctx.client.chat_json(
            model=ctx.llm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
        )
        if ctx.cost_accumulator is not None and ctx.model_router is not None:
            ctx.cost_accumulator.record_llm(
                f"text_judge_{ctx.task_type}",
                res.get("model") or ctx.llm_model or "",
                res.get("usage") or {},
                ctx.model_router,
            )
        d = res["data"] if isinstance(res.get("data"), dict) else {}
        ctx.shared["judge_model"] = str(res.get("model") or "")
        text_dims = (
            "fact_grounding",
            "sop_adherence",
            "distinctiveness_and_info_density",
            "tone_and_fluency",
            "conciseness_and_clarity",
        )
        r_raw = d.get("rubric")
        if not isinstance(r_raw, dict) or not any(k in r_raw for k in text_dims):
            if any(k in d for k in text_dims):
                r_raw = d
            else:
                invalid_rubric = TextRubricScores(
                    fact_grounding=0,
                    sop_adherence=0,
                    distinctiveness_and_info_density=0,
                    tone_and_fluency=0,
                    conciseness_and_clarity=0,
                )
                ctx.shared["rubric"] = invalid_rubric
                return JudgeOperatorOutput(
                    operator_id="op_text_llm_rubric",
                    role="weighted_scorer",
                    cost_tier="L2_vlm",
                    passed=False,
                    score=0.0,
                    fail_score_cap=0.0,
                    issues=[
                        CriticIssue(
                            code="INVALID_JUDGE_RUBRIC_JSON",
                            severity="blocker",
                            field="rubric",
                            message="Text LLM judge response omitted required 5-dim 'rubric' object.",
                        )
                    ],
                    suggested_fix="Retry text judge evaluation with strict 5-dim rubric JSON schema.",
                )
        rubric = TextRubricScores(
            fact_grounding=max(0, min(5, int(r_raw.get("fact_grounding", 3)))),
            sop_adherence=max(0, min(5, int(r_raw.get("sop_adherence", 3)))),
            distinctiveness_and_info_density=max(0, min(5, int(r_raw.get("distinctiveness_and_info_density", 3)))),
            tone_and_fluency=max(0, min(5, int(r_raw.get("tone_and_fluency", 3)))),
            conciseness_and_clarity=max(0, min(5, int(r_raw.get("conciseness_and_clarity", 3)))),
        )
        ctx.shared["rubric"] = rubric
        issues = [_parse_critic_issue_safe(i, default_field=ctx.task_type) for i in (d.get("issues") or []) if isinstance(i, dict)]
        score = compute_text_weighted_rubric_score(rubric, ctx.task_type, custom_weights=spec.rubric_weights)
        has_blocker = any(i.severity == "blocker" for i in issues)
        hard_fail = rubric.fact_grounding <= 2 or rubric.sop_adherence <= 2
        passed = (not has_blocker) and (not hard_fail)
        if not passed:
            score = min(score, 0.70)
        return JudgeOperatorOutput(
            operator_id="op_text_llm_rubric",
            role="weighted_scorer",
            cost_tier="L2_vlm",
            passed=passed,
            score=round(score, 4),
            fail_score_cap=0.70 if not passed else None,
            issues=issues,
            suggested_fix=str(d.get("suggested_fix") or ""),
            metadata={"rubric": rubric.model_dump()},
        )

    async def evaluate_text(
        self,
        task_type: str,
        generated_output: Union[str, List[str], Dict[str, Any]],
        source_facts: Union[str, Dict[str, Any]],
        sop_spec: Optional[TextTaskEvalSpec] = None,
        raw_reviews: Optional[List[str]] = None,
        task_goal: str = "",
        user_prompt: str = "",
        cost_accumulator: Optional[Any] = None,
        model_router: Optional[Any] = None,
    ) -> TextAutoJudgeResult:
        ctx = TextJudgeContext(
            task_type=task_type,
            generated_output=generated_output,
            source_facts=source_facts,
            sop_spec=sop_spec,
            raw_reviews=raw_reviews,
            task_goal=task_goal,
            user_prompt=user_prompt,
            client=self.client,
            llm_model=self.llm_model,
            cost_accumulator=cost_accumulator,
            model_router=model_router,
        )
        return await self.registry.run_pipeline(ctx)

    async def pairwise_compare_texts(
        self,
        task_type: str,
        candidate_a: Union[str, List[str], Dict[str, Any]],
        candidate_b: Union[str, List[str], Dict[str, Any]],
        source_facts: Union[str, Dict[str, Any]],
        sop_spec: Optional[TextTaskEvalSpec] = None,
        raw_reviews: Optional[List[str]] = None,
        task_goal: str = "",
    ) -> PairwiseJudgeResult:
        """Position-Bias-Debiased Pairwise Blind A/B Text Judge (runs [A, B] and swapped [B, A] in parallel)."""
        if self.client is None:
            raise ValueError("OpenLuxClient is required for pairwise_compare_texts.")
        spec = sop_spec or TextTaskEvalSpec()
        checklist = TEXT_TASK_CHECKLISTS.get(task_type, TEXT_TASK_CHECKLISTS["product_summary"])
        vetoes_md = (
            "\nSOP HARD VETOES:\n" + "\n".join(f"- {v}" for v in spec.semantic_hard_vetoes)
            if spec.semantic_hard_vetoes
            else ""
        )
        sys_prompt = (
            "You are an impartial blind A/B E-Commerce Copy Judge.\n"
            "Inspect Candidate LEFT and Candidate RIGHT independently against the verified facts, raw reviews, and SOP.\n"
            "A candidate with ZERO factual hallucinations, ZERO banned words, and ZERO omitted recurring negative reviews MUST beat one with ANY defect.\n"
            f"{checklist}{vetoes_md}\n"
            'Return STRICT JSON: {"left_defects": [str], "right_defects": [str], "winner": "LEFT"|"RIGHT"|"TIE", "confidence": float, "reasoning": str}'
        )
        facts_str = (
            json.dumps(source_facts, ensure_ascii=False)
            if isinstance(source_facts, dict)
            else str(source_facts)
        )
        reviews_md = (
            "\nRAW REVIEWS:\n" + "\n".join(f"- {r}" for r in (raw_reviews or [])[:25])
            if raw_reviews
            else ""
        )

        async def _single(left: Any, right: Any) -> Dict[str, Any]:
            user_msg = (
                f"TASK TYPE: {task_type}\nGOAL: {task_goal}\n"
                f"VERIFIED FACTS: {facts_str[:2500]}{reviews_md}\n\n"
                f"CANDIDATE LEFT:\n{json.dumps(left, ensure_ascii=False, indent=2)}\n\n"
                f"CANDIDATE RIGHT:\n{json.dumps(right, ensure_ascii=False, indent=2)}\n"
            )
            return await self.client.chat_json(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
            )

        res_ab, res_ba = await asyncio.gather(_single(candidate_a, candidate_b), _single(candidate_b, candidate_a))

        def _map_ab(raw: str) -> Literal["A", "B", "tie"]:
            u = (raw or "").strip().upper()
            return "A" if u == "LEFT" else ("B" if u == "RIGHT" else "tie")

        def _map_ba(raw: str) -> Literal["A", "B", "tie"]:
            u = (raw or "").strip().upper()
            return "B" if u == "LEFT" else ("A" if u == "RIGHT" else "tie")

        d_ab = res_ab["data"] if isinstance(res_ab.get("data"), dict) else {}
        d_ba = res_ba["data"] if isinstance(res_ba.get("data"), dict) else {}
        c_ab = _map_ab(str(d_ab.get("winner", "TIE")))
        c_ba = _map_ba(str(d_ba.get("winner", "TIE")))
        consistent = c_ab == c_ba
        winner: Literal["A", "B", "tie"] = c_ab if consistent else "tie"

        def _safe_conf(raw_val: Any) -> float:
            try:
                v = float(raw_val)
            except (TypeError, ValueError):
                return 0.7
            if 1.0 < v <= 100.0:
                v /= 100.0
            return max(0.0, min(1.0, v))

        conf = (
            round((_safe_conf(d_ab.get("confidence", 0.7)) + _safe_conf(d_ba.get("confidence", 0.7))) / 2.0, 3)
            if consistent
            else 0.0
        )
        return PairwiseJudgeResult(
            winner=winner,
            position_consistent=consistent,
            pass_ab_choice=c_ab,
            pass_ba_mapped_choice=c_ba,
            confidence=conf,
            reasoning_ab=str(d_ab.get("reasoning") or ""),
            reasoning_ba=str(d_ba.get("reasoning") or ""),
            judge_model=str(res_ab.get("model") or ""),
        )
