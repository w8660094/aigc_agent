from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..tools.media_gateway import OpenLuxClient, encode_image_data_uri, metered_chat_json
from ..schemas import CriticIssue, CriticVerdict, EvidenceFactSheet, KoreanAIFieldsOutput


HANZI_RE = re.compile(r"[\u4e00-\u9fff]+")
# Use ASCII lookarounds instead of \b because Unicode \w includes Hangul/Hanzi (so "X-BG哑光" and "11cm의" have no \b!)
LATIN_BRAND_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9\-]{1,}(?![A-Za-z0-9])")
DIM_WEIGHT_RE = re.compile(
    r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?\s*(?:(?:cm|mm|kg|ml|m|g|L)(?![A-Za-z0-9])|(?:인치|센치))",
    re.IGNORECASE,
)
VOLATILE_NUM_RE = re.compile(r"(?:\d{1,3}(?:,\d{3})+\s*원|\d+%\s*할인|별점\s*\d\.\d|리뷰\s*\d+)")
# Allowed generic e-commerce Latin tokens in Chinese titles (e.g., SKU/SET/DIY)
ALLOWED_ZH_LATIN_TOKENS = {"set", "diy", "ins", "uv", "led", "usb", "xl", "xxl", "xs", "ml", "kg"}


def verify_korean_text_fields(
    output: KoreanAIFieldsOutput,
    fact_sheet: EvidenceFactSheet,
) -> CriticVerdict:
    """Deterministic Fact-Grounding & Korean Purity Verifier (Sprint 2 tightened).

    Catches:
    1. Hanzi contamination in ANY *_ko field (e.g., '原标题의').
    2. Unverified Korean claim leaks (e.g., '가벼운', '고정력', '사계절', 'ABS').
    3. Fabricated dimensions/weights when detail_images_found=False.
    4. Volatile price/discount/rating burned into hero headline/subheadline.
    5. Invented Latin/English brand transliterations in ai_title_zh when brand is missing (e.g., 'X-BG').
    """
    issues: List[CriticIssue] = []

    ko_fields: Dict[str, str] = {
        "ai_title_ko": output.ai_title_ko,
        "ai_summary_ko": output.ai_summary_ko,
        "ai_hero_headline_ko": output.ai_hero_headline_ko,
        "ai_hero_subheadline_ko": output.ai_hero_subheadline_ko,
        "ai_video_script_15s_ko.note": output.ai_video_script_15s_ko.note,
    }
    for idx, sp in enumerate(output.ai_selling_points_ko):
        ko_fields[f"ai_selling_points_ko[{idx}]"] = sp
    for idx, note in enumerate(output.missing_data_guard_notes_ko):
        ko_fields[f"missing_data_guard_notes_ko[{idx}]"] = note
    for idx, sc in enumerate(output.ai_video_script_15s_ko.scenes):
        ko_fields[f"ai_video_script_15s_ko.scenes[{idx}].on_screen_text_ko"] = sc.on_screen_text_ko
        ko_fields[f"ai_video_script_15s_ko.scenes[{idx}].voiceover_ko"] = sc.voiceover_ko

    # 1. Korean language purity check (zero Hanzi characters in *_ko fields)
    for field_name, value in ko_fields.items():
        m = HANZI_RE.search(value)
        if m:
            issues.append(
                CriticIssue(
                    code="KO_HANZI_CONTAMINATION",
                    severity="blocker",
                    field=field_name,
                    message=f"韩语字段 '{field_name}' 中混入中文字符 '{m.group(0)}'，必须全部使用自然韩语。",
                    evidence=value[:120],
                )
            )

    # 2. Banned unverified Korean terms check
    banned_terms = fact_sheet.forbidden_claims.banned_ko_terms
    for field_name, value in ko_fields.items():
        if field_name.startswith("missing_data_guard_notes_ko") or field_name.endswith(".note"):
            continue
        for term in banned_terms:
            if term and term in value:
                issues.append(
                    CriticIssue(
                        code="UNVERIFIED_CLAIM_LEAK",
                        severity="blocker",
                        field=field_name,
                        message=f"字段 '{field_name}' 包含未在采集数据包中证实的违禁推导词 '{term}'。",
                        evidence=value[:120],
                    )
                )

    # 3. Fabricated dimension/weight numbers when detail images are missing
    if not fact_sheet.detail_images_found:
        for field_name, value in ko_fields.items():
            if field_name.startswith("missing_data_guard_notes_ko") or field_name.endswith(".note"):
                continue
            m = DIM_WEIGHT_RE.search(value)
            if m:
                issues.append(
                    CriticIssue(
                        code="FABRICATED_NUMERIC_SPEC",
                        severity="blocker",
                        field=field_name,
                        message=f"detail_images_found=false 时禁止编造尺寸/克重数值 '{m.group(0)}'。",
                        evidence=value[:120],
                    )
                )

    # 4. Volatile price/rating metrics must never be burned into hero image text
    for field_name in ("ai_hero_headline_ko", "ai_hero_subheadline_ko"):
        val = ko_fields[field_name]
        m = VOLATILE_NUM_RE.search(val)
        if m:
            issues.append(
                CriticIssue(
                    code="VOLATILE_METRIC_IN_MEDIA_TEXT",
                    severity="blocker",
                    field=field_name,
                    message=f"图片主/副标题 '{field_name}' 禁止写入实时变动的价格/折扣/评分 '{m.group(0)}'。",
                    evidence=val,
                )
            )

    # 5. Invented Latin/English brand transliteration in ai_title_zh when brand is missing
    if "brand" in fact_sheet.forbidden_claims.missing_fields:
        known_source = (
            fact_sheet.title_raw
            + " "
            + json.dumps(fact_sheet.attributes, ensure_ascii=False)
            + " "
            + json.dumps(fact_sheet.selected_options, ensure_ascii=False)
        ).lower()
        for tok in LATIN_BRAND_TOKEN_RE.findall(output.ai_title_zh):
            if tok.lower() not in ALLOWED_ZH_LATIN_TOKENS and tok.lower() not in known_source:
                issues.append(
                    CriticIssue(
                        code="BRAND_TRANSLITERATION_LEAK",
                        severity="blocker",
                        field="ai_title_zh",
                        message=(
                            f"brand 缺失时禁止在 ai_title_zh 中擅自音译/编造英文品牌名 '{tok}'，"
                            "请直接保留原标题韩文词元或省略品牌名。"
                        ),
                        evidence=output.ai_title_zh,
                    )
                )

    blockers = [i for i in issues if i.severity == "blocker"]
    passed = len(blockers) == 0
    score = max(0.0, 1.0 - 0.25 * len(blockers))
    fix = ""
    if not passed:
        fix = "请严格修复以下合规拦截项并重新输出完整 JSON：\n" + "\n".join(
            f"- [{i.code}] {i.field}: {i.message}" for i in blockers
        )
    return CriticVerdict(
        target="text",
        passed=passed,
        score=score,
        issues=issues,
        suggested_fix=fix,
    )


def build_semantic_text_edit_prompt(
    old_text: str, new_text: str, position_description: str
) -> str:
    """Replicates Lovart's captured VLM Semantic OCR diff-edit prompt template."""
    return (
        f"Based on this image,\n"
        f"change text {old_text} to {new_text}, Position: {position_description}.\n\n"
        "Requirements:\n"
        "- Keep the original font style, color, size, and any effects (shadow, outline, etc.)\n"
        "- If new text is longer/shorter, scale to fit the original text area\n"
        "- Do not modify any other part of the image\n"
    )


async def vlm_semantic_ocr(
    client: OpenLuxClient,
    image_path: str | Path,
    vlm_model: Optional[str] = None,
    cost_accumulator: Optional[Any] = None,
    model_router: Optional[Any] = None,
    strict_response: bool = False,
) -> List[Dict[str, str]]:
    """Replicates Lovart POST /v1/context/vision/ocr returning semantic position descriptions."""
    uri = encode_image_data_uri(image_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
    prompt = (
        "Extract every visible text block in this image verbatim (preserving exact Korean/Chinese/English characters) "
        "along with a clear natural-language position description (e.g., 'top-left, line 1').\n"
        'Return strict JSON: {"regions": [{"text": str, "position_description": str}]}'
    )
    res, _ = await metered_chat_json(
        client, "vlm_semantic_ocr", cost_accumulator, model_router,
        model=vlm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": uri}},
                ],
            }
        ],
    )
    data = res["data"] if isinstance(res.get("data"), dict) else {}
    if strict_response and (
        (vlm_model is not None and res.get("model") != vlm_model)
        or not isinstance(data.get("regions"), list)
        or any(not isinstance(r, dict) or not isinstance(r.get("text"), str) for r in data["regions"])
    ):
        raise ValueError("Invalid OCR response")
    regions = data.get("regions") or []
    return [
        {
            "text": str(r.get("text") or ""),
            "position_description": str(r.get("position_description") or "top-left"),
        }
        for r in regions
        if isinstance(r, dict) and r.get("text")
    ]


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", "", s).strip().lower()


def verify_track_b_ocr_regions(
    ocr_regions: List[Dict[str, str]],
    expected_lines: List[str],
) -> Tuple[bool, List[Dict[str, str]]]:
    """Compare OCR extracted Korean lines against expected lines.

    Returns (all_matched, diffs) where each diff has {old_text, new_text, position_description}
    ready to pass directly into build_semantic_text_edit_prompt().
    """
    ocr_norm = [_normalize_text(r["text"]) for r in ocr_regions]
    diffs: List[Dict[str, str]] = []
    for idx, exp in enumerate(expected_lines):
        exp_clean = exp.strip()
        if not exp_clean:
            continue
        exp_n = _normalize_text(exp_clean)
        if any(exp_n == on for on in ocr_norm):
            continue
        # Pair against nearest OCR region by index for surgical diff replacement
        if idx < len(ocr_regions):
            diffs.append(
                {
                    "old_text": ocr_regions[idx]["text"],
                    "new_text": exp_clean,
                    "position_description": ocr_regions[idx]["position_description"],
                }
            )
        else:
            diffs.append(
                {
                    "old_text": "(missing text)",
                    "new_text": exp_clean,
                    "position_description": f"top-left, line {idx + 1}",
                }
            )
    return len(diffs) == 0, diffs


async def vlm_critique_image(
    client: OpenLuxClient,
    reference_image_path: str | Path,
    generated_image_path: str | Path,
    fact_sheet: EvidenceFactSheet,
    expected_text_ko: str = "",
    vlm_model: str | None = None,
    task_goal: str = "",
    acceptance_criteria: Optional[List[str]] = None,
    user_prompt: str = "",
) -> CriticVerdict:
    """Dynamic Intent-Driven Multimodal VLM Critic (passes BOTH reference & generated image tensors).

    Adapts automatically to ANY image archetype (e-commerce hero, Try-On, Callout Tag Diagram,
    Spec/Comparison Infographic, Poster, Lifestyle) based on `task_goal` & `acceptance_criteria`.
    """
    ref_uri = encode_image_data_uri(reference_image_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
    gen_uri = encode_image_data_uri(generated_image_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)

    expected_count = fact_sheet.visual_inventory.item_count if fact_sheet.visual_inventory else None
    criteria_block = (
        "\n".join(f"- {c}" for c in (acceptance_criteria or []))
        or "- Faithful subject preservation, clean composition, legible typography if text is requested"
    )
    system_prompt = (
        "You are a senior Multimodal Visual QA Critic for a Lovart-grade design agent.\n"
        "Compare Image 1 (reference product/anchor) and Image 2 (AI generated design). "
        "Dynamically evaluate Image 2 according to the exact TASK GOAL and ACCEPTANCE CRITERIA:\n"
        "- For Try-On / Wearing shots: verify natural human anatomy (hands/hair/face), realistic physical scale of the product on the person, and faithful product shape/material/finish (for multi-item sets, wearing 1 representative item cleanly is valid if the goal asks to wear one).\n"
        "- For Callout / Leader-Line Tag Diagrams: verify crisp non-crossing leader lines with high-contrast anchor dots pointing accurately to the exact named physical features on the product surface (never empty space or colliding on the same corner), and sharp readable labels with zero typos.\n"
        "- For Spec / Comparison Infographics: verify clean grid alignment, photorealistic 3D product fidelity (not flat 2D silhouettes), crisp zero-typo text, ZERO unrequested callout leader lines/anchor dots unless asked, and ZERO fabricated numbers/dimensions not in the verified product facts.\n"
        "- For Standard E-Commerce Hero / Lifestyle photos: verify exact product count, shapes, finish, lighting, and zero stray watermarks/leader lines/text when not requested.\n"
        "- IMPORTANT: Penalize cross-archetype visual contamination (e.g., stray callout leader lines or white anchor dots in an infographic or studio shot, or flat cartoon silhouettes instead of photoreal products) as a blocker or major score deduction.\n\n"
        "Return STRICT JSON with keys:\n"
        '{"passed": bool, "score": float (0..1), "item_count_match": bool, '
        '"shape_and_finish_preserved": bool, "text_accurate": bool, '
        '"sub_scores": {"fidelity": float, "composition": float, "typography_or_callouts": float, "cleanliness": float}, '
        '"issues": [{"code": str, "severity": "blocker"|"warning", "field": str, "message": str}], '
        '"suggested_fix": str}'
    )
    user_text = (
        f"USER OVERALL REQUEST: {user_prompt[:400]}\n"
        f"TASK GOAL: {task_goal or 'High-fidelity visual design matching reference'}\n"
        f"ACCEPTANCE CRITERIA:\n{criteria_block}\n\n"
        f"Product / Subject: {fact_sheet.title_raw}\n"
        f"Reference Item Count (if applicable): {expected_count}\n"
        f"Explicit Expected Text (if specified; empty means follow TASK GOAL): {json.dumps(expected_text_ko, ensure_ascii=False)}\n"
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
                    {"type": "image_url", "image_url": {"url": gen_uri}},
                ],
            },
        ],
    )
    d: Dict[str, Any] = res["data"] if isinstance(res.get("data"), dict) else {}
    issues: List[CriticIssue] = []
    for raw_i in d.get("issues") or []:
        if isinstance(raw_i, dict):
            sev = "warning" if str(raw_i.get("severity") or "").lower() == "warning" else "blocker"
            issues.append(
                CriticIssue(
                    code=str(raw_i.get("code") or "VISUAL_ISSUE"),
                    severity=sev,  # type: ignore[arg-type]
                    field=str(raw_i.get("field") or "image"),
                    message=str(raw_i.get("message") or raw_i.get("code") or ""),
                )
            )
    raw_score = float(d.get("score", 0.0))
    if 1.0 < raw_score <= 100.0:
        raw_score /= 100.0
    return CriticVerdict(
        target="image",
        passed=bool(d.get("passed", False)),
        score=round(max(0.0, min(1.0, raw_score)), 4),
        issues=issues,
        suggested_fix=str(d.get("suggested_fix") or ""),
    )
