from __future__ import annotations

import inspect
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple, Union

from PIL import Image, ImageChops, ImageStat
from pydantic import BaseModel, Field

from .image_judge import _parse_critic_issue_safe
from .operators import COST_TIER_ORDER, JudgeCostTier, JudgeOperatorOutput, JudgeRole
from ..tools.media_gateway import OpenLuxClient, SmallModelExecutor, encode_image_data_uri
from ..schemas import CriticIssue, CriticVerdict, EvidenceFactSheet
from ..sop.spec import VideoEvalSpec
from .video_critic import compute_frame_drift_metrics, extract_5frame_contact_sheet, get_ffmpeg_binary


DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
VIDEO_DIM_RE = re.compile(r"Stream #.*Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:\s|,|\[)")
AUDIO_STREAM_RE = re.compile(r"Stream #\d+:\d+.*:\s*Audio:")

VIDEO_DEFAULT_WEIGHTS: Dict[str, float] = {
    "subject_fidelity": 0.30,
    "temporal_consistency": 0.25,
    "motion_naturalness": 0.20,
    "sop_adherence": 0.15,
    "commercial_polish": 0.10,
}


class VideoProbeInfo(BaseModel):
    exists: bool = False
    file_size_bytes: int = 0
    duration_sec: float = 0.0
    width: int = 0
    height: int = 0
    has_audio: bool = False
    probe_error: str = ""


def probe_video_metadata(video_path: str | Path) -> VideoProbeInfo:
    """Deterministic video probe using bundled ffmpeg binary (works even without standalone ffprobe)."""
    vid = Path(video_path).expanduser().resolve()
    if not vid.exists() or not vid.is_file():
        return VideoProbeInfo(exists=False, probe_error="Video file not found")
    size = vid.stat().st_size
    if size <= 0:
        return VideoProbeInfo(exists=True, file_size_bytes=0, probe_error="Empty video file")

    ffmpeg = get_ffmpeg_binary()
    proc = subprocess.run(
        [ffmpeg, "-i", str(vid)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stderr = proc.stderr or ""
    dur = 0.0
    m_dur = DURATION_RE.search(stderr)
    if m_dur:
        dur = round(int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3)), 3)
    w, h = 0, 0
    m_dim = VIDEO_DIM_RE.search(stderr)
    if m_dim:
        w, h = int(m_dim.group(1)), int(m_dim.group(2))
    has_audio = bool(AUDIO_STREAM_RE.search(stderr))
    probe_err = "" if (w > 0 and h > 0 and dur > 0.0) else "Failed to parse video stream metadata"
    return VideoProbeInfo(
        exists=True,
        file_size_bytes=size,
        duration_sec=dur,
        width=w,
        height=h,
        has_audio=has_audio,
        probe_error=probe_err,
    )


def _check_video_ar(w: int, h: int, expected_ar: str) -> bool:
    if w <= 0 or h <= 0 or not expected_ar or ":" not in expected_ar:
        return True
    try:
        ew, eh = [float(x) for x in expected_ar.split(":", 1)]
        if ew <= 0.0 or eh <= 0.0:
            return True
    except ValueError:
        return True
    target = ew / eh
    actual = w / float(h)
    return abs(actual - target) <= 0.12


def _compute_mean_interframe_delta(frame_paths: List[str]) -> float:
    """Normalized [0..1] mean absolute pixel difference between adjacent keyframes (detects frozen videos)."""
    if len(frame_paths) < 2:
        return 0.0
    imgs = [Image.open(p).convert("RGB").resize((128, 128), Image.Resampling.BILINEAR) for p in frame_paths]
    deltas: List[float] = []
    for a, b in zip(imgs[:-1], imgs[1:]):
        diff = ImageChops.difference(a, b)
        mean_val = sum(ImageStat.Stat(diff).mean) / 3.0
        deltas.append(mean_val / 255.0)
    return round(sum(deltas) / max(1, len(deltas)), 4)


class VideoRubricScores(BaseModel):
    subject_fidelity: int = Field(ge=0, le=5)
    temporal_consistency: int = Field(ge=0, le=5)
    motion_naturalness: int = Field(ge=0, le=5)
    sop_adherence: int = Field(ge=0, le=5)
    commercial_polish: int = Field(ge=0, le=5)


def compute_video_weighted_rubric_score(
    rubric: VideoRubricScores,
    custom_weights: Optional[Dict[str, float]] = None,
) -> float:
    dims = (
        "subject_fidelity",
        "temporal_consistency",
        "motion_naturalness",
        "sop_adherence",
        "commercial_polish",
    )
    use_custom = (
        bool(custom_weights)
        and all(float(v) >= 0.0 for v in custom_weights.values())
        and any(k in custom_weights for k in dims)
        and abs(sum(float(custom_weights.get(k, 0.0)) for k in dims) - 1.0) <= 0.05
    )
    w = custom_weights if use_custom else VIDEO_DEFAULT_WEIGHTS
    assert w is not None
    w_sf = float(w.get("subject_fidelity", 0.0 if use_custom else 0.30))
    w_tc = float(w.get("temporal_consistency", 0.0 if use_custom else 0.25))
    w_mn = float(w.get("motion_naturalness", 0.0 if use_custom else 0.20))
    w_sa = float(w.get("sop_adherence", 0.0 if use_custom else 0.15))
    w_cp = float(w.get("commercial_polish", 0.0 if use_custom else 0.10))
    w_sum = max(1e-6, w_sf + w_tc + w_mn + w_sa + w_cp)
    total = (
        rubric.subject_fidelity * w_sf
        + rubric.temporal_consistency * w_tc
        + rubric.motion_naturalness * w_mn
        + rubric.sop_adherence * w_sa
        + rubric.commercial_polish * w_cp
    )
    return round(max(0.0, min(1.0, total / (5.0 * w_sum))), 4)


class VideoJudgeOperatorSpec(BaseModel):
    operator_id: str
    description: str = ""
    role: JudgeRole = "weighted_scorer"
    cost_tier: JudgeCostTier = "L0_deterministic"
    applies_to_archetypes: List[str] = Field(default_factory=list)
    weight: float = Field(default=1.0, ge=0.0, le=10.0)
    fail_score_cap: float = Field(default=0.50, ge=0.0, le=1.0)
    short_circuit: bool = False
    immutable: bool = False
    enabled: bool = True


class VideoJudgeContext:
    """Shared context passed across cost-tiered Video Judge operators (L0 -> L1 -> L2)."""

    def __init__(
        self,
        reference_image_path: Path,
        video_path: Path,
        fact_sheet: EvidenceFactSheet,
        archetype: str = "product_loop",
        sop_video_spec: Optional[VideoEvalSpec] = None,
        work_dir: Optional[Path] = None,
        task_goal: str = "",
        user_prompt: str = "",
        client: Any = None,
        vlm_model: Optional[str] = None,
        small_model_executor: Optional[SmallModelExecutor] = None,
        cost_accumulator: Optional[Any] = None,
        model_router: Optional[Any] = None,
    ) -> None:
        self.reference_image_path = Path(reference_image_path).expanduser().resolve()
        self.video_path = Path(video_path).expanduser().resolve()
        self.fact_sheet = fact_sheet
        self.archetype = archetype
        self.sop_video_spec = sop_video_spec or VideoEvalSpec()
        self.work_dir = (work_dir or self.video_path.parent / f"{self.video_path.stem}_qa").expanduser().resolve()
        self.task_goal = task_goal
        self.user_prompt = user_prompt
        self.client = client
        self.vlm_model = vlm_model
        self.small_model_executor = small_model_executor
        self.cost_accumulator = cost_accumulator
        self.model_router = model_router
        self.shared: Dict[str, Any] = {}


VideoJudgeHandler = Callable[
    [VideoJudgeContext],
    Union[JudgeOperatorOutput, Coroutine[Any, Any, JudgeOperatorOutput]],
]


class VideoAutoJudgeResult(BaseModel):
    archetype: str
    passed: bool
    score: float
    probe: VideoProbeInfo = Field(default_factory=VideoProbeInfo)
    contact_sheet_path: str = ""
    drift_metrics: Dict[str, Any] = Field(default_factory=dict)
    mean_motion_delta: float = 0.0
    rubric: Optional[VideoRubricScores] = None
    vetoed_by: List[str] = Field(default_factory=list)
    short_circuited_by: Optional[str] = None
    operator_outputs: List[JudgeOperatorOutput] = Field(default_factory=list)
    issues: List[CriticIssue] = Field(default_factory=list)
    suggested_fix: str = ""
    judge_model: str = ""

    def to_critic_verdict(self) -> CriticVerdict:
        return CriticVerdict(
            target="video",
            passed=self.passed,
            score=self.score,
            issues=self.issues,
            suggested_fix=self.suggested_fix,
        )


class VideoJudgeOperatorRegistry:
    """Pluggable, Cost-Tiered Video Judge Operator Pipeline (L0 probe/silent -> L1 keyframes/drift -> L2 VLM rubric)."""

    def __init__(self) -> None:
        self._specs: Dict[str, VideoJudgeOperatorSpec] = {}
        self._handlers: Dict[str, VideoJudgeHandler] = {}

    def register_operator(self, spec: VideoJudgeOperatorSpec, handler: VideoJudgeHandler) -> None:
        self._specs[spec.operator_id] = spec
        self._handlers[spec.operator_id] = handler

    def register_hard_veto(
        self,
        operator_id: str,
        handler: VideoJudgeHandler,
        *,
        description: str = "",
        cost_tier: JudgeCostTier = "L0_deterministic",
        applies_to_archetypes: Optional[List[str]] = None,
        fail_score_cap: float = 0.0,
        short_circuit: bool = True,
        immutable: bool = False,
    ) -> None:
        self.register_operator(
            VideoJudgeOperatorSpec(
                operator_id=operator_id,
                description=description,
                role="hard_veto",
                cost_tier=cost_tier,
                applies_to_archetypes=list(applies_to_archetypes or []),
                weight=0.0,
                fail_score_cap=fail_score_cap,
                short_circuit=short_circuit,
                immutable=immutable,
            ),
            handler,
        )

    def list_operators(
        self,
        archetype: Optional[str] = None,
        include_disabled: bool = False,
    ) -> List[VideoJudgeOperatorSpec]:
        specs = list(self._specs.values())
        if not include_disabled:
            specs = [s for s in specs if s.enabled]
        if archetype:
            specs = [
                s for s in specs if not s.applies_to_archetypes or archetype in s.applies_to_archetypes
            ]
        specs.sort(key=lambda s: (COST_TIER_ORDER.get(s.cost_tier, 99), 0 if s.role == "hard_veto" else 1, s.operator_id))
        return specs

    async def run_pipeline(self, ctx: VideoJudgeContext) -> VideoAutoJudgeResult:
        specs = self.list_operators(archetype=ctx.archetype, include_disabled=False)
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
        for req_id in list(ctx.sop_video_spec.required_operators or []):
            if req_id and req_id not in active_ids:
                vetoed_by.append(f"missing_required_operator:{req_id}")
                score_cap = 0.0
                all_issues.append(
                    CriticIssue(
                        code="MISSING_REQUIRED_JUDGE_OPERATOR",
                        severity="blocker",
                        field="judge_registry",
                        message=f"SOP requires video judge operator '{req_id}', which is not registered or enabled for archetype '{ctx.archetype}'.",
                    )
                )
                fixes.append(f"Register and enable required video judge operator '{req_id}'.")

        if vetoed_by:
            return VideoAutoJudgeResult(
                archetype=ctx.archetype,
                passed=False,
                score=0.0,
                probe=VideoProbeInfo(),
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
            and final_score >= ctx.sop_video_spec.pass_score_threshold
        )
        return VideoAutoJudgeResult(
            archetype=ctx.archetype,
            passed=final_passed,
            score=final_score,
            probe=ctx.shared.get("probe") or VideoProbeInfo(),
            contact_sheet_path=str(ctx.shared.get("contact_sheet_path") or ""),
            drift_metrics=dict(ctx.shared.get("drift_metrics") or {}),
            mean_motion_delta=float(ctx.shared.get("mean_motion_delta") or 0.0),
            rubric=ctx.shared.get("rubric"),
            vetoed_by=vetoed_by,
            short_circuited_by=short_circuited_by,
            operator_outputs=outputs,
            issues=all_issues,
            suggested_fix=" | ".join(dict.fromkeys(fixes)),
            judge_model=str(ctx.shared.get("judge_model") or ""),
        )


class VideoAutoJudgeEngine:
    """Production Pluggable Hybrid Video Auto-Judge (L0 ffmpeg probe/silent -> L1 5-frame drift/motion -> L2 VLM Rubric)."""

    def __init__(
        self,
        client: Optional[OpenLuxClient] = None,
        vlm_model: Optional[str] = None,
        small_model_executor: Optional[SmallModelExecutor] = None,
        registry: Optional[VideoJudgeOperatorRegistry] = None,
    ) -> None:
        self.client = client
        self.vlm_model = vlm_model
        self.small_model_executor = small_model_executor
        self.registry = registry or VideoJudgeOperatorRegistry()
        if not self.registry.list_operators(include_disabled=True):
            self._register_builtin_operators()

    def register_operator(self, spec: VideoJudgeOperatorSpec, handler: VideoJudgeHandler) -> None:
        self.registry.register_operator(spec, handler)

    def register_hard_veto(
        self,
        operator_id: str,
        handler: VideoJudgeHandler,
        *,
        description: str = "",
        cost_tier: JudgeCostTier = "L0_deterministic",
        applies_to_archetypes: Optional[List[str]] = None,
        fail_score_cap: float = 0.0,
        short_circuit: bool = True,
        immutable: bool = False,
    ) -> None:
        self.registry.register_hard_veto(
            operator_id,
            handler,
            description=description,
            cost_tier=cost_tier,
            applies_to_archetypes=applies_to_archetypes,
            fail_score_cap=fail_score_cap,
            short_circuit=short_circuit,
            immutable=immutable,
        )

    def _register_builtin_operators(self) -> None:
        self.registry.register_operator(
            VideoJudgeOperatorSpec(
                operator_id="op_video_probe_and_silent_guard",
                description="L0 ($0) FFmpeg video integrity, duration bounds, aspect ratio & Coupang silent-track hard veto.",
                role="hard_veto",
                cost_tier="L0_deterministic",
                fail_score_cap=0.25,
                short_circuit=True,
                immutable=True,
            ),
            self._op_video_probe_and_silent_guard,
        )
        self.registry.register_operator(
            VideoJudgeOperatorSpec(
                operator_id="op_video_frames_and_drift_guard",
                description="L1 5-frame contact-sheet extraction, frozen-video motion guard & DINOv2/cosine temporal drift check.",
                role="hard_veto",
                cost_tier="L1_small_model",
                fail_score_cap=0.45,
                short_circuit=True,
                immutable=False,
            ),
            self._op_video_frames_and_drift_guard,
        )
        self.registry.register_operator(
            VideoJudgeOperatorSpec(
                operator_id="op_video_vlm_rubric",
                description="L2 5-dim calibrated VLM Temporal Video Rubric (Reference Image vs 1x5 Contact Sheet + SOP vetoes).",
                role="weighted_scorer",
                cost_tier="L2_vlm",
                weight=1.0,
                fail_score_cap=0.70,
                immutable=False,
            ),
            self._op_video_vlm_rubric,
        )

    def _op_video_probe_and_silent_guard(self, ctx: VideoJudgeContext) -> JudgeOperatorOutput:
        probe = probe_video_metadata(ctx.video_path)
        ctx.shared["probe"] = probe
        spec = ctx.sop_video_spec
        issues: List[CriticIssue] = []

        if not probe.exists or probe.probe_error:
            issues.append(
                CriticIssue(
                    code="CORRUPT_OR_MISSING_VIDEO",
                    severity="blocker",
                    field="video",
                    message=probe.probe_error or f"Unreadable video file: {ctx.video_path}",
                )
            )
            return JudgeOperatorOutput(
                operator_id="op_video_probe_and_silent_guard",
                role="hard_veto",
                cost_tier="L0_deterministic",
                passed=False,
                veto_triggered=True,
                fail_score_cap=0.0,
                short_circuit_triggered=True,
                issues=issues,
                suggested_fix="Regenerate a valid MP4 video stream.",
            )

        if spec.min_duration_sec is not None and probe.duration_sec < (spec.min_duration_sec - 0.15):
            issues.append(
                CriticIssue(
                    code="VIDEO_DURATION_TOO_SHORT",
                    severity="blocker",
                    field="duration_sec",
                    message=f"Video duration {probe.duration_sec}s < SOP min_duration_sec {spec.min_duration_sec}s.",
                )
            )
        if spec.max_duration_sec is not None and probe.duration_sec > (spec.max_duration_sec + 0.25):
            issues.append(
                CriticIssue(
                    code="VIDEO_DURATION_TOO_LONG",
                    severity="blocker",
                    field="duration_sec",
                    message=f"Video duration {probe.duration_sec}s > SOP max_duration_sec {spec.max_duration_sec}s.",
                )
            )
        if spec.require_silent and probe.has_audio:
            issues.append(
                CriticIssue(
                    code="AUDIO_TRACK_NOT_SILENT",
                    severity="blocker",
                    field="audio",
                    message="Coupang autoplay video SOP requires a silent video (no audio stream), but an audio track was detected.",
                )
            )
        if spec.required_aspect_ratio and not _check_video_ar(probe.width, probe.height, spec.required_aspect_ratio):
            issues.append(
                CriticIssue(
                    code="VIDEO_ASPECT_RATIO_MISMATCH",
                    severity="blocker",
                    field="aspect_ratio",
                    message=f"Expected video aspect ratio {spec.required_aspect_ratio}, got {probe.width}x{probe.height}.",
                )
            )

        veto = bool(issues)
        return JudgeOperatorOutput(
            operator_id="op_video_probe_and_silent_guard",
            role="hard_veto",
            cost_tier="L0_deterministic",
            passed=not veto,
            veto_triggered=veto,
            fail_score_cap=0.25 if veto else None,
            short_circuit_triggered=veto,
            issues=issues,
            suggested_fix=(
                "Fix deterministic video SOP violations: " + "; ".join(i.message for i in issues[:3])
                if veto
                else ""
            ),
        )

    async def _op_video_frames_and_drift_guard(self, ctx: VideoJudgeContext) -> JudgeOperatorOutput:
        probe: VideoProbeInfo = ctx.shared.get("probe") or probe_video_metadata(ctx.video_path)
        dur = max(0.5, probe.duration_sec or 5.0)
        sheet_info = extract_5frame_contact_sheet(
            video_path=ctx.video_path,
            frames_dir=ctx.work_dir / "frames",
            sheet_path=ctx.work_dir / "contact_sheet_5f.jpg",
            duration_sec=dur,
        )
        frame_paths = sheet_info["frame_paths"]
        ctx.shared["frame_paths"] = frame_paths
        ctx.shared["contact_sheet_path"] = sheet_info["contact_sheet_path"]

        motion_delta = _compute_mean_interframe_delta(frame_paths)
        ctx.shared["mean_motion_delta"] = motion_delta

        drift = await compute_frame_drift_metrics(
            frame_paths,
            small_model_executor=ctx.small_model_executor,
            drift_threshold=ctx.sop_video_spec.drift_threshold,
        )
        ctx.shared["drift_metrics"] = drift

        issues: List[CriticIssue] = []
        veto = False
        if ctx.sop_video_spec.min_motion_delta > 0.0 and motion_delta < ctx.sop_video_spec.min_motion_delta:
            veto = True
            issues.append(
                CriticIssue(
                    code="VIDEO_FROZEN_STATIC",
                    severity="blocker",
                    field="motion",
                    message=f"Video appears frozen/static (mean inter-frame delta={motion_delta} < {ctx.sop_video_spec.min_motion_delta}).",
                )
            )

        min_sim = float(drift.get("min_sim", 1.0))
        if min_sim < max(0.35, ctx.sop_video_spec.drift_threshold - 0.25):
            veto = True
            issues.append(
                CriticIssue(
                    code="VIDEO_SEVERE_TEMPORAL_COLLAPSE",
                    severity="blocker",
                    field="temporal_drift",
                    message=f"Severe frame-to-frame collapse detected (min_sim={min_sim}).",
                )
            )
        elif drift.get("drift_flagged"):
            issues.append(
                CriticIssue(
                    code="CV_TEMPORAL_DRIFT_HIGH",
                    severity="warning",
                    field="temporal_drift",
                    message=f"Frame similarity dipped to {min_sim} (< {ctx.sop_video_spec.drift_threshold}).",
                )
            )

        return JudgeOperatorOutput(
            operator_id="op_video_frames_and_drift_guard",
            role="hard_veto",
            cost_tier="L1_small_model",
            passed=not veto,
            veto_triggered=veto,
            fail_score_cap=0.45 if veto else None,
            short_circuit_triggered=veto,
            issues=issues,
            suggested_fix=(
                "Reduce chaotic camera motion or add smooth subtle turntable motion to preserve product geometry."
                if veto
                else ""
            ),
            metadata={"mean_motion_delta": motion_delta, "drift_metrics": drift},
        )

    async def _op_video_vlm_rubric(self, ctx: VideoJudgeContext) -> JudgeOperatorOutput:
        if ctx.client is None:
            return JudgeOperatorOutput(
                operator_id="op_video_vlm_rubric",
                role="weighted_scorer",
                cost_tier="L2_vlm",
                passed=True,
                score=1.0,
            )
        raw_sheet = str(ctx.shared.get("contact_sheet_path") or "").strip()
        sheet_path = Path(raw_sheet) if raw_sheet else None
        if sheet_path is None or not sheet_path.is_file():
            return JudgeOperatorOutput(
                operator_id="op_video_vlm_rubric",
                role="weighted_scorer",
                cost_tier="L2_vlm",
                passed=False,
                score=0.0,
                issues=[
                    CriticIssue(
                        code="MISSING_CONTACT_SHEET",
                        severity="blocker",
                        field="video",
                        message="5-frame contact sheet missing for VLM video inspection.",
                    )
                ],
            )

        ref_uri = encode_image_data_uri(ctx.reference_image_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
        sheet_uri = encode_image_data_uri(sheet_path, max_dim=1600, as_jpeg=True, jpeg_quality=88)
        expected_count = ctx.fact_sheet.visual_inventory.item_count if ctx.fact_sheet.visual_inventory else None
        spec = ctx.sop_video_spec
        vetoes_md = (
            "\nBUSINESS SOP VIDEO HARD VETOES:\n" + "\n".join(f"- {v}" for v in spec.video_hard_vetoes)
            if spec.video_hard_vetoes
            else ""
        )
        criteria_md = (
            "\nBUSINESS SOP VIDEO QUALITY CRITERIA:\n" + "\n".join(f"- {c}" for c in spec.rubric_criteria)
            if spec.rubric_criteria
            else ""
        )

        sys_prompt = (
            "You are a calibrated Multimodal E-Commerce Video Auto-Judge.\n"
            "Image 1 is the ground-truth product reference photo. Image 2 is a 1x5 chronological contact sheet extracted from the AI-generated video.\n"
            "Grade each of the 5 dimensions on an integer 0..5 rubric scale:\n"
            "  5 = Flawless commercial product video, rigid geometry & smooth motion\n"
            "  4 = Good & publishable (PASS)\n"
            "  3 = Borderline\n"
            "  2 = Clear defect (item morphing/disappearing, count change, jitter, stray text/watermark, SOP breach) (FAIL)\n"
            "  1 = Severe distortion (FAIL)\n"
            "  0 = Unusable\n"
            f"{vetoes_md}{criteria_md}\n\n"
            "Return STRICT JSON:\n"
            '{"rubric": {"subject_fidelity": int, "temporal_consistency": int, "motion_naturalness": int, '
            '"sop_adherence": int, "commercial_polish": int}, '
            '"issues": [{"code": str, "severity": "blocker"|"warning", "field": str, "message": str}], '
            '"suggested_fix": str}'
        )
        user_text = (
            f"VIDEO ARCHETYPE: {ctx.archetype}\n"
            f"PRODUCT: {ctx.fact_sheet.title_raw} (expected item count: {expected_count})\n"
            f"TASK GOAL: {ctx.task_goal or ctx.user_prompt[:250]}\n"
            f"CV DRIFT METRICS: {json.dumps(ctx.shared.get('drift_metrics') or {}, ensure_ascii=False)}\n"
        )
        res = await ctx.client.chat_json(
            model=ctx.vlm_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": ref_uri}},
                        {"type": "image_url", "image_url": {"url": sheet_uri}},
                    ],
                },
            ],
            temperature=0.0,
        )
        if ctx.cost_accumulator is not None and ctx.model_router is not None:
            ctx.cost_accumulator.record_llm(
                f"video_judge_{ctx.archetype}",
                res.get("model") or ctx.vlm_model or "",
                res.get("usage") or {},
                ctx.model_router,
            )
        d = res["data"] if isinstance(res.get("data"), dict) else {}
        ctx.shared["judge_model"] = str(res.get("model") or "")
        vid_dims = (
            "subject_fidelity",
            "temporal_consistency",
            "motion_naturalness",
            "sop_adherence",
            "commercial_polish",
        )
        r_raw = d.get("rubric")
        if not isinstance(r_raw, dict) or not any(k in r_raw for k in vid_dims):
            if any(k in d for k in vid_dims):
                r_raw = d
            else:
                invalid_rubric = VideoRubricScores(
                    subject_fidelity=0,
                    temporal_consistency=0,
                    motion_naturalness=0,
                    sop_adherence=0,
                    commercial_polish=0,
                )
                ctx.shared["rubric"] = invalid_rubric
                return JudgeOperatorOutput(
                    operator_id="op_video_vlm_rubric",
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
                            message="Video VLM judge response omitted required 5-dim 'rubric' object.",
                        )
                    ],
                    suggested_fix="Retry video judge evaluation with strict 5-dim rubric JSON schema.",
                )
        rubric = VideoRubricScores(
            subject_fidelity=max(0, min(5, int(r_raw.get("subject_fidelity", 3)))),
            temporal_consistency=max(0, min(5, int(r_raw.get("temporal_consistency", 3)))),
            motion_naturalness=max(0, min(5, int(r_raw.get("motion_naturalness", 3)))),
            sop_adherence=max(0, min(5, int(r_raw.get("sop_adherence", 3)))),
            commercial_polish=max(0, min(5, int(r_raw.get("commercial_polish", 3)))),
        )
        ctx.shared["rubric"] = rubric
        issues = [_parse_critic_issue_safe(i, default_field="video") for i in (d.get("issues") or []) if isinstance(i, dict)]
        score = compute_video_weighted_rubric_score(rubric, custom_weights=spec.rubric_weights)
        has_blocker = any(i.severity == "blocker" for i in issues)
        hard_fail = rubric.subject_fidelity <= 2 or rubric.temporal_consistency <= 2 or rubric.sop_adherence <= 2
        passed = (not has_blocker) and (not hard_fail)
        if not passed:
            score = min(score, 0.70)
        return JudgeOperatorOutput(
            operator_id="op_video_vlm_rubric",
            role="weighted_scorer",
            cost_tier="L2_vlm",
            passed=passed,
            score=round(score, 4),
            fail_score_cap=0.70 if not passed else None,
            issues=issues,
            suggested_fix=str(d.get("suggested_fix") or ""),
            metadata={"rubric": rubric.model_dump()},
        )

    async def evaluate_video(
        self,
        reference_image_path: str | Path,
        video_path: str | Path,
        fact_sheet: EvidenceFactSheet,
        archetype: str = "product_loop",
        sop_video_spec: Optional[VideoEvalSpec] = None,
        work_dir: Optional[Path] = None,
        task_goal: str = "",
        user_prompt: str = "",
        cost_accumulator: Optional[Any] = None,
        model_router: Optional[Any] = None,
    ) -> VideoAutoJudgeResult:
        ctx = VideoJudgeContext(
            reference_image_path=Path(reference_image_path),
            video_path=Path(video_path),
            fact_sheet=fact_sheet,
            archetype=archetype,
            sop_video_spec=sop_video_spec,
            work_dir=work_dir,
            task_goal=task_goal,
            user_prompt=user_prompt,
            client=self.client,
            vlm_model=self.vlm_model,
            small_model_executor=self.small_model_executor,
            cost_accumulator=cost_accumulator,
            model_router=model_router,
        )
        return await self.registry.run_pipeline(ctx)
