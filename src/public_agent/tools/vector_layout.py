from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


KOREAN_FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/NotoSansKR-Bold.otf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansKR-Bold.ttf",
]


def find_korean_font(size: int, font_index: int = 0) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in KOREAN_FONT_CANDIDATES:
        p = Path(candidate)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size, index=font_index)
            except Exception:
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


def estimate_foreground_mask(
    img: Image.Image,
    external_mask_path: Optional[str | Path] = None,
    grid_size: int = 128,
    bg_delta_threshold: float = 38.0,
) -> Image.Image:
    """Compute a binary foreground mask (L mode: 255=product, 0=background).

    Uses an external BiRefNet alpha matte when provided; otherwise falls back to
    a fast border-sampled background-color distance estimator so Track A layout
    stays collision-free even without a GPU microservice running.
    """
    if external_mask_path is not None:
        mp = Path(external_mask_path).expanduser().resolve()
        if mp.exists():
            m = Image.open(mp).convert("L").resize((grid_size, grid_size), Image.Resampling.BILINEAR)
            return m.point(lambda p: 255 if p > 128 else 0)

    small = img.convert("RGB").resize((grid_size, grid_size), Image.Resampling.BILINEAR)
    px = small.load()

    # Sample background color from 4 corner patches (4x4 pixels each)
    samples: List[Tuple[int, int, int]] = []
    for cx in (0, grid_size - 4):
        for cy in (0, grid_size - 4):
            for dx in range(4):
                for dy in range(4):
                    samples.append(px[cx + dx, cy + dy])
    bg_r = sum(c[0] for c in samples) / len(samples)
    bg_g = sum(c[1] for c in samples) / len(samples)
    bg_b = sum(c[2] for c in samples) / len(samples)

    mask = Image.new("L", (grid_size, grid_size), 0)
    mpx = mask.load()
    thresh_sq = bg_delta_threshold * bg_delta_threshold
    for y in range(grid_size):
        for x in range(grid_size):
            r, g, b = px[x, y]
            dist_sq = (r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2
            if dist_sq > thresh_sq:
                mpx[x, y] = 255
    return mask


def _box_foreground_overlap_ratio(
    mask: Image.Image,
    box_px: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> float:
    mw, mh = mask.size
    x0 = max(0, min(mw - 1, int(box_px[0] * mw / img_w)))
    y0 = max(0, min(mh - 1, int(box_px[1] * mh / img_h)))
    x1 = max(x0 + 1, min(mw, int(box_px[2] * mw / img_w)))
    y1 = max(y0 + 1, min(mh, int(box_px[3] * mh / img_h)))
    crop = mask.crop((x0, y0, x1, y1))
    vals = list(crop.getdata())
    if not vals:
        return 0.0
    fg_count = sum(1 for v in vals if v > 128)
    return fg_count / len(vals)


def _wrap_korean_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width_px: int,
) -> List[str]:
    """Wrap Korean/mixed text cleanly by word or character so it stays inside max_width_px."""
    lines: List[str] = []

    def _split_long_word(word: str) -> List[str]:
        chunks: List[str] = []
        buf = ""
        for ch in word:
            cand = buf + ch
            bbox = draw.textbbox((0, 0), cand, font=font)
            if (bbox[2] - bbox[0]) <= max_width_px or not buf:
                buf = cand
            else:
                chunks.append(buf)
                buf = ch
        if buf:
            chunks.append(buf)
        return chunks

    for raw_line in text.splitlines():
        words = [w for w in raw_line.strip().split(" ") if w]
        current = ""
        for word in words:
            w_bbox = draw.textbbox((0, 0), word, font=font)
            if (w_bbox[2] - w_bbox[0]) > max_width_px:
                if current:
                    lines.append(current)
                    current = ""
                sub_chunks = _split_long_word(word)
                lines.extend(sub_chunks[:-1])
                current = sub_chunks[-1] if sub_chunks else ""
                continue
            candidate = f"{current} {word}".strip() if current else word
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if (bbox[2] - bbox[0]) <= max_width_px or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
    return lines or [text]


def render_korean_vector_overlay(
    base_image_path: str | Path,
    output_path: str | Path,
    headline_ko: str,
    subheadline_ko: str,
    position: str = "auto",
    external_mask_path: Optional[str | Path] = None,
    text_color: Tuple[int, int, int, int] = (34, 34, 34, 255),
    sub_color: Tuple[int, int, int, int] = (92, 92, 92, 240),
    add_subtle_scrim: bool = True,
) -> Dict[str, Any]:
    """Track A Mask-Aware Collision-Free Korean Vector Overlay Engine.

    - Wraps headline/subheadline cleanly inside a compact width budget.
    - Computes foreground occupancy via BiRefNet mask (or built-in border-delta fallback).
    - Automatically tests scale & candidate corners to minimize foreground overlap (< 2%).
    """
    src = Path(base_image_path).expanduser().resolve()
    dst = Path(output_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(src).convert("RGBA")
    w, h = img.size
    fg_mask = estimate_foreground_mask(img, external_mask_path=external_mask_path)

    margin_x = int(w * 0.048)
    margin_y = int(h * 0.048)
    pad_x = int(w * 0.020)
    pad_y = int(h * 0.016)

    valid_corners = ("top-left", "top-right", "bottom-left", "bottom-right")
    norm_pos = (position or "auto").strip().lower().replace("_", "-")
    if norm_pos not in valid_corners:
        norm_pos = "auto"
    corners = (
        list(valid_corners)
        if norm_pos == "auto"
        else [norm_pos, "top-left", "bottom-left", "top-right", "bottom-right"]
    )
    # Deduplicate preserving order
    seen_c = set()
    ordered_corners = [c for c in corners if not (c in seen_c or seen_c.add(c))]

    best_choice: Optional[Dict[str, Any]] = None
    probe_img = Image.new("RGBA", img.size, (0, 0, 0, 0))
    probe_draw = ImageDraw.Draw(probe_img)

    # Try full scale first, then compact scales if foreground collision > 2%
    for scale, max_w_ratio in ((1.0, 0.44), (0.88, 0.40), (0.78, 0.36)):
        h_px = max(24, int(w * 0.044 * scale))
        s_px = max(18, int(w * 0.026 * scale))
        f_bold = find_korean_font(h_px, font_index=6)
        f_reg = find_korean_font(s_px, font_index=0)
        max_text_w = int(w * max_w_ratio)

        has_head = bool((headline_ko or "").strip())
        h_lines = _wrap_korean_text(probe_draw, headline_ko, f_bold, max_text_w) if has_head else []
        has_sub = bool((subheadline_ko or "").strip())
        s_lines = _wrap_korean_text(probe_draw, subheadline_ko, f_reg, max_text_w) if has_sub else []

        line_gap_h = int(h_px * 0.28)
        line_gap_s = int(s_px * 0.32)
        section_gap = int(h_px * 0.38) if (has_head and has_sub) else 0

        h_dims = [probe_draw.textbbox((0, 0), ln, font=f_bold) for ln in h_lines]
        s_dims = [probe_draw.textbbox((0, 0), ln, font=f_reg) for ln in s_lines]
        h_widths = [b[2] - b[0] for b in h_dims]
        h_heights = [b[3] - b[1] for b in h_dims]
        s_widths = [b[2] - b[0] for b in s_dims]
        s_heights = [b[3] - b[1] for b in s_dims]

        tw = max(h_widths + s_widths) if (h_widths or s_widths) else 10
        th = (
            sum(h_heights)
            + line_gap_h * max(0, len(h_lines) - 1)
            + section_gap
            + sum(s_heights)
            + line_gap_s * max(0, len(s_lines) - 1)
        )

        for corner in ordered_corners:
            x = margin_x if "left" in corner else max(margin_x, w - tw - margin_x)
            y = margin_y if "top" in corner else max(margin_y, h - th - margin_y)
            scrim_box = (x - pad_x, y - pad_y, x + tw + pad_x, y + th + pad_y)
            overlap = _box_foreground_overlap_ratio(fg_mask, scrim_box, w, h)

            # Slight preference for requested/top-left corner when ties occur
            penalty = overlap + (0.0 if corner == ordered_corners[0] else 0.015) + (1.0 - scale) * 0.05
            candidate = {
                "corner": corner,
                "scale": scale,
                "overlap": overlap,
                "penalty": penalty,
                "x": x,
                "y": y,
                "scrim_box": scrim_box,
                "h_px": h_px,
                "s_px": s_px,
                "f_bold": f_bold,
                "f_reg": f_reg,
                "h_lines": h_lines,
                "s_lines": s_lines,
                "h_heights": h_heights,
                "s_heights": s_heights,
                "line_gap_h": line_gap_h,
                "line_gap_s": line_gap_s,
                "section_gap": section_gap,
            }
            if best_choice is None or candidate["penalty"] < best_choice["penalty"]:
                best_choice = candidate
            if overlap <= 0.015 and scale == 1.0 and corner == ordered_corners[0]:
                break
        if best_choice and best_choice["overlap"] <= 0.02:
            break

    assert best_choice is not None
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if add_subtle_scrim:
        draw.rounded_rectangle(
            list(best_choice["scrim_box"]),
            radius=int(w * 0.016),
            fill=(252, 249, 244, 195),
        )

    layers: List[Dict[str, Any]] = []
    cur_y = best_choice["y"]
    x = best_choice["x"]
    for idx, (ln, lh) in enumerate(zip(best_choice["h_lines"], best_choice["h_heights"])):
        draw.text((x, cur_y), ln, font=best_choice["f_bold"], fill=text_color)
        layers.append(
            {
                "role": f"headline_{idx}",
                "text": ln,
                "x": x,
                "y": cur_y,
                "font_size_px": best_choice["h_px"],
                "color_rgba": list(text_color),
            }
        )
        cur_y += lh + best_choice["line_gap_h"]

    cur_y += best_choice["section_gap"] - best_choice["line_gap_h"]
    for idx, (ln, lh) in enumerate(zip(best_choice["s_lines"], best_choice["s_heights"])):
        draw.text((x, cur_y), ln, font=best_choice["f_reg"], fill=sub_color)
        layers.append(
            {
                "role": f"subheadline_{idx}",
                "text": ln,
                "x": x,
                "y": cur_y,
                "font_size_px": best_choice["s_px"],
                "color_rgba": list(sub_color),
            }
        )
        cur_y += lh + best_choice["line_gap_s"]

    composed = Image.alpha_composite(img, overlay).convert("RGB")
    composed.save(dst, quality=95)

    return {
        "output_path": str(dst),
        "width": w,
        "height": h,
        "chosen_corner": best_choice["corner"],
        "font_scale": best_choice["scale"],
        "foreground_overlap_ratio": round(best_choice["overlap"], 4),
        "text_render_data": layers,
    }
