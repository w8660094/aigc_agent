from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..kb.store import KnowledgeBaseRegistry
from ..schemas import EvidenceFactSheet
from ..tools.media_gateway import OpenLuxClient, encode_image_data_uri
from ..tools.model_router import CostAccumulator, ModelCatalogRouter
from .schemas import CandidateAudienceSegment, ItemUnderstandingResult


class ItemUnderstandingAgent:
    """Multimodal Item Understanding Agent for Coupang commerce generation.

    Consumes structured `EvidenceFactSheet` (+ optional reference product image, preprocessed review digest,
    and Data Catalog / Playbook rules from `KnowledgeBaseRegistry`) to produce:
    1. Grounded product positioning, verified selling angles, visual style DNA, and compliance gaps.
    2. Ranked `candidate_audiences` (2..5 concrete customer cohorts with scenarios, decision drivers,
       copy tone, visual style preferences, and grounding evidence) for downstream cohort targeting
       or user-profile alignment!
    """

    def __init__(
        self,
        client: OpenLuxClient,
        llm_model: Optional[str] = None,
        vlm_model: Optional[str] = None,
        model_router: Optional[ModelCatalogRouter] = None,
        kb_registry: Optional[KnowledgeBaseRegistry] = None,
    ) -> None:
        self.client = client
        self.llm_model = llm_model
        self.vlm_model = vlm_model
        self.model_router = model_router or ModelCatalogRouter()
        self.kb = kb_registry

    async def analyze(
        self,
        fact_sheet: EvidenceFactSheet,
        reference_image_path: Optional[str | Path] = None,
        review_digest: str = "",
        raw_reviews: Optional[List[str]] = None,
        max_audiences: int = 4,
        cost_accumulator: Optional[CostAccumulator] = None,
        kb_context: str = "",
    ) -> ItemUnderstandingResult:
        eff_reviews = list(raw_reviews or fact_sheet.raw_reviews or [])[:25]
        schema_json = json.dumps(ItemUnderstandingResult.model_json_schema(), ensure_ascii=False)
        resolved_kb = kb_context
        if not resolved_kb and self.kb is not None:
            resolved_kb, _ = self.kb.build_role_context(
                "item_agent",
                query=f"coupang_product_pack dwd_coupang_item_reviews audience {fact_sheet.category_leaf} {fact_sheet.title_raw}",
                top_k=3,
                max_chars=2000,
            )
        kb_section = f"\n{resolved_kb}\n" if resolved_kb else ""
        sys_prompt = (
            "You are a Senior E-Commerce Merchandising & Audience Strategist (Item Understanding Agent).\n"
            "Analyze the Coupang product evidence (and reference product photo if provided) to build a 100% fact-grounded "
            "item understanding report.\n"
            "CRITICAL REQUIREMENTS:\n"
            "1. Produce 2 to "
            f"{max(2, max_audiences)} DISTINCT, realistic `candidate_audiences` (`CandidateAudienceSegment`) ranked by `priority_rank` (1 = highest fit).\n"
            "2. Every `key_decision_drivers`, `verified_selling_angles`, and `grounding_evidence` item MUST be strictly grounded "
            "in the verified attributes, visual appearance, or real customer reviews — NEVER invent unverified dimensions, weight, "
            "materials, medical efficacy, or brand claims listed in `forbidden_claims`.\n"
            "3. Surface both positive and recurring negative review insights truthfully.\n"
            "4. For each candidate audience, specify concrete `preferred_copy_tone` and `preferred_visual_style` so downstream "
            "text/image/video generators can tailor framing and styling without violating product fidelity.\n"
            f"Return STRICT JSON matching schema:\n{schema_json}"
        )

        reviews_block = (
            f"\nREVIEW DIGEST: {review_digest}\n" if review_digest else ""
        ) + (
            f"\nSAMPLE CUSTOMER REVIEWS ({len(eff_reviews)}):\n" + "\n".join(f"- {r}" for r in eff_reviews)
            if eff_reviews
            else ""
        )

        user_text = (
            f"{kb_section}"
            f"PRODUCT EVIDENCE FACT SHEET:\n{fact_sheet.model_dump_json(indent=2)}\n"
            f"{reviews_block}\n"
            f"Set `product_key` to '{fact_sheet.product_key}'."
        )

        ref_path = Path(reference_image_path).expanduser().resolve() if reference_image_path else None
        use_vision = ref_path is not None and ref_path.is_file()
        text_only_messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_text},
        ]
        if use_vision and ref_path is not None:
            ref_uri = encode_image_data_uri(ref_path, max_dim=1024, as_jpeg=True, jpeg_quality=88)
            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": ref_uri}},
                    ],
                },
            ]
            chosen_model = self.vlm_model
        else:
            messages = text_only_messages
            chosen_model = self.llm_model

        try:
            try:
                res = await self.client.chat_json(
                    model=chosen_model,
                    messages=messages,
                    temperature=0.15,
                )
            except Exception:
                if not use_vision:
                    raise
                # Graceful fallback for text-only deployments (e.g. internal Qwen 3.5 `cfm` without VLM)
                res = await self.client.chat_json(
                    model=self.llm_model,
                    messages=text_only_messages,
                    temperature=0.15,
                )
            cost = 0.0
            if cost_accumulator is not None:
                cost = cost_accumulator.record_llm(
                    "item_understanding", res["model"], res.get("usage") or {}, self.model_router
                )
            data = dict(res["data"] or {})
            data["product_key"] = fact_sheet.product_key
            data["model_id"] = str(res.get("model") or "")
            data["cost_usd"] = round(cost, 6)
            parsed = ItemUnderstandingResult.model_validate(data)
            if not parsed.candidate_audiences:
                parsed.candidate_audiences = self._fallback_audiences(fact_sheet)
            return parsed
        except Exception:
            return ItemUnderstandingResult(
                product_key=fact_sheet.product_key,
                core_positioning=f"{fact_sheet.title_raw} ({fact_sheet.category_leaf or 'ecommerce'})",
                verified_selling_angles=[
                    f"{k}: {v}" for k, v in list(fact_sheet.attributes.items())[:5]
                ],
                risk_and_compliance_gaps=list(fact_sheet.forbidden_claims.missing_fields),
                candidate_audiences=self._fallback_audiences(fact_sheet),
                model_id="deterministic_fallback",
                cost_usd=0.0,
            )

    @staticmethod
    def _fallback_audiences(fact_sheet: EvidenceFactSheet) -> List[CandidateAudienceSegment]:
        attrs_hint = [f"{k}={v}" for k, v in list(fact_sheet.attributes.items())[:4]]
        return [
            CandidateAudienceSegment(
                segment_id="general_daily_practical",
                label="日常实用型主流消费人群",
                demographics_hint="注重外观整洁与日常实用性的 Coupang 核心买家",
                core_scenarios=["日常高频使用", "基础搭配场景"],
                key_decision_drivers=attrs_hint or [fact_sheet.title_raw],
                preferred_copy_tone="清晰客观、直接呈现已验证商品属性与套装规格",
                preferred_visual_style="干净棚拍光影、柔和中性背景、主体清晰突出",
                priority_rank=1,
                grounding_evidence=attrs_hint or [fact_sheet.title_raw],
            )
        ]
