from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

from ..schemas import CriticIssue, EvidenceFactSheet
from ..sop.spec import VisualEvalSpec


JudgeRole = Literal["hard_veto", "weighted_scorer", "advisory", "tiebreaker"]
JudgeCostTier = Literal["L0_deterministic", "L1_small_model", "L2_vlm", "L3_pairwise"]

COST_TIER_ORDER: Dict[str, int] = {
    "L0_deterministic": 0,
    "L1_small_model": 1,
    "L2_vlm": 2,
    "L3_pairwise": 3,
}


class JudgeOperatorSpec(BaseModel):
    """Declarative metadata for a pluggable Judge Operator (deterministic, CV/small-model, or VLM)."""

    operator_id: str
    description: str = ""
    role: JudgeRole = "weighted_scorer"
    cost_tier: JudgeCostTier = "L0_deterministic"
    applies_to_archetypes: List[str] = Field(
        default_factory=list,
        description="Empty means global; non-empty scopes execution strictly to listed archetype(s).",
    )
    weight: float = Field(default=1.0, ge=0.0, le=10.0)
    fail_score_cap: float = Field(default=0.60, ge=0.0, le=1.0)
    short_circuit: bool = Field(
        default=False,
        description="If role=='hard_veto' and short_circuit=True, failing immediately halts downstream L1/L2/L3 operators.",
    )
    immutable: bool = Field(
        default=False,
        description="Immutable compliance/safety operators cannot be disabled or weakened by Judge RSI.",
    )
    enabled: bool = True
    est_cost_usd: float = 0.0


class JudgeOperatorOutput(BaseModel):
    """Standardized verdict produced by ANY registered Judge operator."""

    operator_id: str
    role: JudgeRole
    cost_tier: JudgeCostTier
    passed: bool
    score: Optional[float] = None
    veto_triggered: bool = False
    fail_score_cap: Optional[float] = None
    short_circuit_triggered: bool = False
    issues: List[CriticIssue] = Field(default_factory=list)
    suggested_fix: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class JudgePipelineResult(BaseModel):
    """Aggregated outcome of executing a JudgeOperatorRegistry pipeline."""

    passed: bool
    score: float
    vetoed_by: List[str] = Field(default_factory=list)
    short_circuited_by: Optional[str] = None
    operator_outputs: List[JudgeOperatorOutput] = Field(default_factory=list)
    issues: List[CriticIssue] = Field(default_factory=list)
    suggested_fix: str = ""


class JudgeExecutionContext:
    """Shared mutable context passed across ordered Judge operators (L0 -> L1 -> L2)."""

    def __init__(
        self,
        reference_image_path: Path,
        generated_image_path: Path,
        fact_sheet: EvidenceFactSheet,
        archetype: str = "default",
        expected_aspect_ratio: str = "1:1",
        expected_lines: Optional[List[str]] = None,
        forbid_text: bool = False,
        run_ocr_gate: bool = True,
        task_goal: str = "",
        acceptance_criteria: Optional[List[str]] = None,
        user_prompt: str = "",
        client: Any = None,
        vlm_model: Optional[str] = None,
        sop_visual_spec: Optional[VisualEvalSpec] = None,
        cost_accumulator: Optional[Any] = None,
        model_router: Optional[Any] = None,
    ) -> None:
        self.reference_image_path = Path(reference_image_path).expanduser().resolve()
        self.generated_image_path = Path(generated_image_path).expanduser().resolve()
        self.fact_sheet = fact_sheet
        self.archetype = archetype
        self.expected_aspect_ratio = expected_aspect_ratio
        self.expected_lines = [s.strip() for s in (expected_lines or []) if s and s.strip()]
        self.forbid_text = forbid_text
        self.run_ocr_gate = run_ocr_gate
        self.task_goal = task_goal
        self.acceptance_criteria = list(acceptance_criteria or [])
        self.user_prompt = user_prompt
        self.client = client
        self.vlm_model = vlm_model
        self.sop_visual_spec = sop_visual_spec
        self.cost_accumulator = cost_accumulator
        self.model_router = model_router
        self.shared: Dict[str, Any] = {}


JudgeOperatorHandler = Callable[
    [JudgeExecutionContext],
    Union[JudgeOperatorOutput, Coroutine[Any, Any, JudgeOperatorOutput]],
]


class JudgeOperatorRegistry:
    """Pluggable, Cost-Tiered Judge Operator Pipeline supporting Hard-Veto Short-Circuiting & Weighted Fusion.

    Supports registering arbitrary custom operators at runtime:
    - L0 deterministic rules (aspect ratio, corrupt/blank check, brand/price regex, color ΔE)
    - L1 small-model/CV checks (NSFW veto, CLIP/DINOv2 product similarity, face ID, watermark detector)
    - L2 VLM semantic evaluators (5-dim rubric, CoVe spatial checks, dual-VLM consensus)
    """

    def __init__(self) -> None:
        self._specs: Dict[str, JudgeOperatorSpec] = {}
        self._handlers: Dict[str, JudgeOperatorHandler] = {}

    def register_operator(self, spec: JudgeOperatorSpec, handler: JudgeOperatorHandler) -> None:
        self._specs[spec.operator_id] = spec
        self._handlers[spec.operator_id] = handler

    def register_hard_veto(
        self,
        operator_id: str,
        handler: JudgeOperatorHandler,
        *,
        description: str = "",
        cost_tier: JudgeCostTier = "L0_deterministic",
        applies_to_archetypes: Optional[List[str]] = None,
        fail_score_cap: float = 0.0,
        short_circuit: bool = True,
        immutable: bool = False,
        est_cost_usd: float = 0.0,
    ) -> None:
        """Ergonomic helper to register a one-vote-veto operator (e.g., NSFW, Logo, FaceID floor, Count lock)."""
        self.register_operator(
            JudgeOperatorSpec(
                operator_id=operator_id,
                description=description,
                role="hard_veto",
                cost_tier=cost_tier,
                applies_to_archetypes=list(applies_to_archetypes or []),
                weight=0.0,
                fail_score_cap=fail_score_cap,
                short_circuit=short_circuit,
                immutable=immutable,
                est_cost_usd=est_cost_usd,
            ),
            handler,
        )

    def get_spec(self, operator_id: str) -> Optional[JudgeOperatorSpec]:
        return self._specs.get(operator_id)

    def list_operators(
        self,
        archetype: Optional[str] = None,
        include_disabled: bool = False,
    ) -> List[JudgeOperatorSpec]:
        specs = list(self._specs.values())
        if not include_disabled:
            specs = [s for s in specs if s.enabled]
        if archetype:
            specs = [
                s
                for s in specs
                if not s.applies_to_archetypes or archetype in s.applies_to_archetypes
            ]
        specs.sort(key=lambda s: (COST_TIER_ORDER.get(s.cost_tier, 99), 0 if s.role == "hard_veto" else 1, s.operator_id))
        return specs

    def immutable_operator_ids(self) -> List[str]:
        return sorted(s.operator_id for s in self._specs.values() if s.immutable)

    async def run_pipeline(
        self,
        ctx: JudgeExecutionContext,
        pass_score_threshold: float = 0.78,
    ) -> JudgePipelineResult:
        """Execute applicable operators in cost-tiered order with hard-veto short-circuiting & weighted fusion."""
        ordered_specs = self.list_operators(archetype=ctx.archetype, include_disabled=False)
        outputs: List[JudgeOperatorOutput] = []
        all_issues: List[CriticIssue] = []
        vetoed_by: List[str] = []
        short_circuited_by: Optional[str] = None
        suggested_fixes: List[str] = []

        weighted_num = 0.0
        weighted_den = 0.0
        score_cap = 1.0
        any_scorer_failed = False

        # Enforce SOP required_operators strictly (fail-fast & fail-closed before expensive L1/L2 calls!)
        required_ops = list(ctx.sop_visual_spec.required_operators) if ctx.sop_visual_spec else []
        active_ids = {s.operator_id for s in ordered_specs}
        for req_id in required_ops:
            if req_id and req_id not in active_ids:
                vetoed_by.append(f"missing_required_operator:{req_id}")
                score_cap = 0.0
                all_issues.append(
                    CriticIssue(
                        code="MISSING_REQUIRED_JUDGE_OPERATOR",
                        severity="blocker",
                        field="judge_registry",
                        message=f"SOP requires visual judge operator '{req_id}', which is not registered or enabled for archetype '{ctx.archetype}'.",
                    )
                )
                suggested_fixes.append(f"Register and enable required visual judge operator '{req_id}'.")

        if vetoed_by:
            return JudgePipelineResult(
                passed=False,
                score=0.0,
                vetoed_by=vetoed_by,
                short_circuited_by=vetoed_by[0],
                operator_outputs=outputs,
                issues=all_issues,
                suggested_fix=" | ".join(dict.fromkeys(suggested_fixes)),
            )

        for spec in ordered_specs:
            handler = self._handlers[spec.operator_id]
            res_or_coro = handler(ctx)
            out: JudgeOperatorOutput = (
                await res_or_coro if inspect.isawaitable(res_or_coro) else res_or_coro
            )
            outputs.append(out)
            all_issues.extend(out.issues)
            if out.suggested_fix:
                suggested_fixes.append(out.suggested_fix)

            # Handle Hard-Veto operators
            if spec.role == "hard_veto" and (not out.passed or out.veto_triggered):
                vetoed_by.append(spec.operator_id)
                cap = out.fail_score_cap if out.fail_score_cap is not None else spec.fail_score_cap
                score_cap = min(score_cap, cap)
                if spec.short_circuit or out.short_circuit_triggered:
                    short_circuited_by = spec.operator_id
                    break

            # Handle Weighted Scorer operators
            elif spec.role == "weighted_scorer":
                if out.score is not None and spec.weight > 0.0:
                    weighted_num += float(out.score) * spec.weight
                    weighted_den += spec.weight
                if not out.passed:
                    any_scorer_failed = True
                    cap = out.fail_score_cap if out.fail_score_cap is not None else spec.fail_score_cap
                    score_cap = min(score_cap, cap)

            # Advisory operators contribute issues/diagnostics without blocking pass or capping score

        raw_score = (weighted_num / weighted_den) if weighted_den > 0.0 else (0.0 if vetoed_by else 1.0)
        final_score = round(min(raw_score, score_cap), 4)
        final_passed = (
            (len(vetoed_by) == 0)
            and (not any_scorer_failed)
            and (final_score >= pass_score_threshold)
        )

        return JudgePipelineResult(
            passed=final_passed,
            score=final_score,
            vetoed_by=vetoed_by,
            short_circuited_by=short_circuited_by,
            operator_outputs=outputs,
            issues=all_issues,
            suggested_fix=" | ".join(dict.fromkeys(suggested_fixes)),
        )
