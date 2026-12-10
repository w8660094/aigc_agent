from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageDraw

from ..tools.media_gateway import OpenLuxClient, SmallModelExecutor, encode_image_data_uri
from ..schemas import CriticIssue, CriticVerdict, EvidenceFactSheet


def get_ffmpeg_binary() -> str:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def strip_audio_track(src_mp4: str | Path, dst_mp4: str | Path) -> Path:
    """Produce a guaranteed silent MP4 (-c:v copy -an) for e-commerce autoplay slots."""
    src = Path(src_mp4).expanduser().resolve()
    dst = Path(dst_mp4).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_binary()
    subprocess.run(
        [ffmpeg, "-y", "-i", str(src), "-c:v", "copy", "-an", str(dst)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst


def extract_5frame_contact_sheet(
    video_path: str | Path,
    frames_dir: str | Path,
    sheet_path: str | Path,
    duration_sec: float = 5.0,
    thumb_size: int = 384,
) -> Dict[str, Any]:
    """Extract 5 evenly spaced keyframes and stitch a 1x5 labeled Contact Sheet.

    Solves Lovart 2.0's cover-only video QA blind spot so VLM Critic inspects
    the entire temporal trajectory (t=0.1s .. t=4.8s).
    """
    vid = Path(video_path).expanduser().resolve()
    fdir = Path(frames_dir).expanduser().resolve()
    fdir.mkdir(parents=True, exist_ok=True)
    sheet_out = Path(sheet_path).expanduser().resolve()
    sheet_out.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = get_ffmpeg_binary()
    safe_dur = max(0.05, float(duration_sec or 0.0))
    max_ts = max(0.0, round(safe_dur - 0.04, 2))
    raw_ts = [
        min(0.1, max_ts),
        round(safe_dur * 0.25, 2),
        round(safe_dur * 0.50, 2),
        round(safe_dur * 0.75, 2),
        max(0.0, round(safe_dur - 0.2, 2)),
    ]
    timestamps = [round(max(0.0, min(max_ts, t)), 2) for t in raw_ts]

    extracted: List[tuple[Path, float]] = []
    for idx, ts in enumerate(timestamps):
        fp = fdir / f"frame_{idx}_{ts:.2f}s.jpg"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(vid),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(fp),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if fp.exists():
            extracted.append((fp, ts))

    if not extracted:
        raise RuntimeError(f"FFmpeg failed to extract any frames from {vid}")

    banner_h = 34
    sheet = Image.new("RGB", (thumb_size * len(extracted), thumb_size + banner_h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)

    for idx, (fp, ts) in enumerate(extracted):
        im = Image.open(fp).convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
        x = idx * thumb_size
        sheet.paste(im, (x, banner_h))
        draw.text((x + 12, 10), f"Frame {idx+1} | t={ts:.2f}s", fill=(245, 245, 245))

    sheet.save(sheet_out, quality=92)
    return {
        "frame_paths": [str(p) for p, _ in extracted],
        "timestamps": [ts for _, ts in extracted],
        "contact_sheet_path": str(sheet_out),
    }


def _local_structural_vector(image_path: str | Path, grid: int = 32) -> List[float]:
    """Lightweight deterministic structural embedding (normalized luminance + RGB grid)."""
    im = Image.open(image_path).convert("RGB").resize((grid, grid), Image.Resampling.BILINEAR)
    raw = list(im.getdata())
    vec: List[float] = []
    for r, g, b in raw:
        vec.append(r / 255.0)
        vec.append(g / 255.0)
        vec.append(b / 255.0)
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


async def compute_frame_drift_metrics(
    frame_paths: List[str | Path],
    small_model_executor: Optional[SmallModelExecutor] = None,
    drift_threshold: float = 0.82,
) -> Dict[str, Any]:
    """Compute temporal drift between Frame 0 and subsequent keyframes.

    Uses remote DINOv2 small-model microservice when available, falling back seamlessly
    to local structural cosine similarity so CI & local dev run cleanly without GPU.
    """
    if len(frame_paths) < 2:
        return {"backend": "none", "per_frame_sim": [1.0], "min_sim": 1.0, "mean_sim": 1.0, "drift_flagged": False}

    if small_model_executor is not None:
        try:
            resp = await small_model_executor.invoke(
                "dinov2/drift",
                {"frame_paths": [str(p) for p in frame_paths], "threshold": drift_threshold},
            )
            if "min_sim" in resp:
                return {"backend": "dinov2_microservice", **resp}
        except Exception:
            pass

    base_vec = _local_structural_vector(frame_paths[0])
    sims = [1.0]
    for fp in frame_paths[1:]:
        sims.append(round(_cosine(base_vec, _local_structural_vector(fp)), 4))

    min_sim = min(sims[1:])
    mean_sim = round(sum(sims[1:]) / len(sims[1:]), 4)
    return {
        "backend": "local_structural_cosine",
        "per_frame_sim": sims,
        "min_sim": min_sim,
        "mean_sim": mean_sim,
        "threshold": drift_threshold,
        "drift_flagged": min_sim < drift_threshold,
    }


async def vlm_critique_video_5frames(
    client: OpenLuxClient,
    reference_image_path: str | Path,
    contact_sheet_path: str | Path,
    fact_sheet: EvidenceFactSheet,
    drift_metrics: Dict[str, Any],
    vlm_model: Optional[str] = None,
) -> CriticVerdict:
    """Multimodal 5-Frame Temporal Video Critic (Reference Photo vs 1x5 Contact Sheet)."""
    ref_uri = encode_image_data_uri(reference_image_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
    sheet_uri = encode_image_data_uri(contact_sheet_path, max_dim=1600, as_jpeg=True, jpeg_quality=88)
    expected_count = fact_sheet.visual_inventory.item_count if fact_sheet.visual_inventory else None

    system_prompt = (
        "You are a strict Korean e-commerce video temporal QA Critic.\n"
        "Image 1 is the ground-truth product reference photo. Image 2 is a 1x5 contact sheet of 5 frames "
        "(t=0.1s through t=4.8s) extracted from a 5-second AI product video.\n"
        "Check EVERY frame for: (1) exact item count preservation, (2) rigid product geometry & surface texture "
        "(no morphing, melting teeth, disappearing/extra items), (3) zero stray text/watermarks, "
        "(4) smooth camera/lighting continuity.\n"
        'Return strict JSON: {"passed": bool, "score": float (0..1), "temporal_stable": bool, '
        '"issues": [{"code": str, "severity": "blocker"|"warning", "field": str, "message": str}], '
        '"suggested_fix": str}'
    )
    user_text = (
        f"Product: {fact_sheet.title_raw}\n"
        f"Expected item count in every frame: {expected_count}\n"
        f"Automated CV Drift Metrics: {drift_metrics}\n"
        "If any frame exhibits noticeable morphing, item count change, or artifacts, set passed=false and explain."
    )

    res = await client.chat_json(
        model=vlm_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": ref_uri}},
                    {"type": "image_url", "image_url": {"url": sheet_uri}},
                ],
            },
        ],
    )
    d = res["data"] if isinstance(res.get("data"), dict) else {}
    issues: List[CriticIssue] = []
    for raw_i in d.get("issues") or []:
        if isinstance(raw_i, dict):
            sev = "warning" if str(raw_i.get("severity") or "").lower() == "warning" else "blocker"
            issues.append(
                CriticIssue(
                    code=str(raw_i.get("code") or "VIDEO_ISSUE"),
                    severity=sev,  # type: ignore[arg-type]
                    field=str(raw_i.get("field") or "video_frames"),
                    message=str(raw_i.get("message") or raw_i.get("code") or ""),
                )
            )
    if drift_metrics.get("drift_flagged"):
        issues.append(
            CriticIssue(
                code="CV_TEMPORAL_DRIFT_HIGH",
                severity="warning",
                field="video_frames",
                message=f"CV frame similarity dipped to {drift_metrics.get('min_sim')} (< {drift_metrics.get('threshold')}).",
            )
        )
    raw_score = float(d.get("score", 0.0))
    if 1.0 < raw_score <= 100.0:
        raw_score /= 100.0
    return CriticVerdict(
        target="video",
        passed=bool(d.get("passed", False)),
        score=round(max(0.0, min(1.0, raw_score)), 4),
        issues=issues,
        suggested_fix=str(d.get("suggested_fix") or ""),
    )
