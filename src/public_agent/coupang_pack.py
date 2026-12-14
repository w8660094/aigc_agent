from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schemas import EvidenceFactSheet, ForbiddenClaims


# Default Korean phrases commonly hallucinated by LLMs when specs/functional proofs are absent
DEFAULT_BANNED_KO_TERMS_WHEN_PARTIAL = [
    "가벼운",
    "초경량",
    "강력한 고정력",
    "안정적으로 고정",
    "착 감기는 고정력",
    "흘러내리지 않",
    "사계절",
    "ABS",
    "아크릴",
    "레진",
    "친환경",
    "알레르기",
    "무독성",
]


def resolve_pack_image(
    json_path: Path, raw: Dict[str, Any], main_image_path: Optional[str | Path]
) -> Optional[Path]:
    """Use the same explicit or first available local image for ingestion and resume."""
    resolved_img: Optional[Path] = None
    if main_image_path is not None and str(main_image_path).strip():
        resolved_img = Path(main_image_path).expanduser().resolve()
    else:
        for im_entry in raw.get("images") or []:
            rel_img = im_entry.get("local_path") if isinstance(im_entry, dict) else (im_entry if isinstance(im_entry, str) else "")
            if rel_img and str(rel_img).strip():
                candidate = (json_path.parent / str(rel_img).strip()).resolve()
                if candidate.is_file():
                    resolved_img = candidate
                    break
    return resolved_img


def load_coupang_product_pack(
    product_json_path: str | Path,
    main_image_path: Optional[str | Path] = None,
) -> Tuple[EvidenceFactSheet, Path]:
    """Deterministically parse korea-ecommerce-product-pack-v1 into EvidenceFactSheet.

    Key rule from Feishu data contract:
    - NEVER treat `description` as factual ground truth (SEO marketing boilerplate).
    - Consume only structured `title`, `attributes`, `selected_options`, `price`, `rating`, `coverage`, and local images.
    """
    json_path = Path(product_json_path).expanduser().resolve()
    raw: Dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))

    platform = str(raw.get("platform") or "coupang")
    product_id = str(raw.get("product_id") or "unknown")
    item_id = str(raw.get("item_id") or "0")
    product_key = f"{platform}:{product_id}:{item_id}"

    category_path: List[str] = list(raw.get("category_path") or [])
    category_leaf = " > ".join(category_path[-2:]) if category_path else ""

    coverage = raw.get("coverage") or {}
    missing_fields: List[str] = list(coverage.get("missing_fields") or [])
    detail_images_found = bool(coverage.get("detail_images_found", False))

    # Automatically expand forbidden inferences based on missing_fields & lack of detail images
    banned_inferences: List[str] = []
    banned_ko_terms: List[str] = []

    if not detail_images_found:
        banned_inferences.extend(
            [
                "具体尺寸/厘米/毫米 (cm/mm) 或开合宽度",
                "克重/轻重体感 (g / 가벼운)",
                "夹持力度/防滑/不掉发等功能宣称 (고정력)",
                "未列出的具体塑料子类 (ABS/레진/아크릴)",
            ]
        )
        banned_ko_terms.extend(DEFAULT_BANNED_KO_TERMS_WHEN_PARTIAL)

    if "brand" in missing_fields or not str(raw.get("brand") or "").strip():
        banned_inferences.append("未经证实的品牌故事或擅自音译英文/中文品牌名")

    attrs = raw.get("attributes") or {}
    season = str(attrs.get("계절") or "")
    if season and season != "사계절":
        banned_inferences.append(f"属性季节仅为 '{season}'，禁止写成 '사계절(四季通用)'")

    resolved_img = resolve_pack_image(json_path, raw, main_image_path)
    if resolved_img is None or not resolved_img.is_file():
        raise FileNotFoundError(
            f"Main product image not found for {product_key}. Pass explicit main_image_path."
        )

    # Optional Coupang customer reviews parsed cleanly into raw_reviews for `preprocess_reviews` & `review_summary`
    raw_reviews: List[str] = []
    for rv in raw.get("reviews") or []:
        if isinstance(rv, str) and rv.strip():
            raw_reviews.append(rv.strip())
        elif isinstance(rv, dict):
            txt = str(rv.get("content") or rv.get("text") or rv.get("body") or rv.get("comment") or "").strip()
            rating = rv.get("rating") if rv.get("rating") is not None else rv.get("stars")
            if txt:
                raw_reviews.append(f"[{rating}★] {txt}" if rating is not None else txt)

    seller = raw.get("seller") or {}
    raw_seller_id = seller.get("id")
    fact_sheet = EvidenceFactSheet(
        product_key=product_key,
        platform=platform,
        product_id=product_id,
        title_raw=str(raw.get("title") or ""),
        category_path=category_path,
        category_leaf=category_leaf,
        seller_id=str(raw_seller_id) if raw_seller_id is not None else None,
        attributes=attrs,
        selected_options=raw.get("selected_options") or {},
        price_snapshot=raw.get("price") or {},
        social_proof_snapshot=raw.get("rating") or {},
        coverage_status=str(coverage.get("status") or "partial"),
        detail_images_found=detail_images_found,
        raw_reviews=raw_reviews,
        forbidden_claims=ForbiddenClaims(
            missing_fields=missing_fields,
            banned_inferences=banned_inferences,
            banned_ko_terms=banned_ko_terms,
        ),
    )
    return fact_sheet, resolved_img
