from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from public_agent.agents import ItemUnderstandingAgent, UserProfileAgent
from public_agent.kb import KnowledgeBaseRegistry
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator
from public_agent.planner import ExecutionPlan, PlanTask
from public_agent.schemas import EvidenceFactSheet, ForbiddenClaims
from public_agent.sop.skill_engine import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[1]
KB_ROOT = REPO_ROOT / "knowledge_base"


class _CapturingFakeLLM:
    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    async def chat_json(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        data = self._responses.pop(0) if self._responses else {}
        return {"data": data, "model": "fake-llm", "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


def _make_coupang_pack(dir_path: Path) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (256, 256), color=(230, 225, 220))
    img.save(dir_path / "main.jpg")
    payload = {
        "platform": "coupang",
        "product_id": "pid_kb_001",
        "item_id": "101",
        "title": "매트 블랙 헤어집게핀 6종 세트",
        "category_path": ["뷰티", "헤어액세서리", "집게핀"],
        "attributes": {"소재": "플라스틱", "색상": "매트 블랙", "구성": "6개입"},
        "selected_options": {"색상": "매트 블랙"},
        "coverage": {"status": "partial", "detail_images_found": False, "missing_fields": ["brand"]},
        "images": [{"local_path": "main.jpg"}],
        "reviews": [
            {"rating": 5, "content": "매트 블랙 색상이 깔끔하고 6종 구성이라 실용적이에요."},
            {"rating": 3, "content": "배송이 예상보다 조금 늦었어요."},
        ],
    }
    pj = dir_path / "product.json"
    pj.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return pj


def test_knowledge_base_loads_data_catalog_and_supports_bilingual_search() -> None:
    kb = KnowledgeBaseRegistry(KB_ROOT)
    tables = kb.list_tables()
    assert "coupang_product_pack" in tables
    assert "dwd_coupang_item_reviews" in tables
    assert "dwd_user_behavior_events" in tables
    assert "dwd_aigc_assets_and_lineage" in tables

    # Column-level trust warnings on coupang_product_pack
    prod_spec = kb.get_table_schema("coupang_product_pack")
    assert prod_spec is not None
    risky_names = {c.name: c.trust_level for c in prod_spec.risky_columns()}
    assert risky_names["description"] == "seo_noise_untrusted"
    assert risky_names["price"] == "volatile_no_media"
    assert risky_names["rating"] == "volatile_no_media"

    # Stage-1 zero-body index
    idx = kb.list_catalog_index(namespace="data_catalog")
    assert len(idx) >= 4
    assert all("table_name" in it and "risky_columns" in it for it in idx)

    # Bilingual search over Data Catalog + Compliance guides
    hits_rev = kb.search("dwd_coupang_item_reviews PII 脱敏 review_summary", top_k=2)
    assert hits_rev
    assert hits_rev[0].table_name == "dwd_coupang_item_reviews"

    hits_user = kb.search("冷启动 user_profile behavior clicks purchases", top_k=2)
    assert hits_user
    assert any(h.table_name == "dwd_user_behavior_events" for h in hits_user)

    # Role-scoped context builder
    ctx_str, cites = kb.build_role_context("profile_agent", query="冷启动 行为", top_k=2)
    assert "dwd_user_behavior_events" in ctx_str
    assert any(c["table_name"] == "dwd_user_behavior_events" for c in cites)


def test_item_and_profile_agents_proactively_ground_with_data_catalog_kb() -> None:
    async def _run() -> None:
        kb = KnowledgeBaseRegistry(KB_ROOT)
        fake = _CapturingFakeLLM(
            [
                {
                    "product_key": "coupang:pid_kb_001:101",
                    "core_positioning": "매트 블랙 플라스틱 헤어집게핀 6종 세트",
                    "verified_selling_angles": ["매트 블랙", "6종 세트"],
                    "candidate_audiences": [
                        {
                            "segment_id": "office_daily",
                            "label": "직장인 데일리",
                            "priority_rank": 1,
                        }
                    ],
                },
                {
                    "user_id": "u_kb_1",
                    "profile_summary": "미니멀 오피스 스타일 선호",
                    "interest_tags": ["미니멀"],
                    "confidence": 0.8,
                },
            ]
        )

        item_agent = ItemUnderstandingAgent(client=fake, kb_registry=kb)  # type: ignore[arg-type]
        profile_agent = UserProfileAgent(client=fake, kb_registry=kb)  # type: ignore[arg-type]

        fs = EvidenceFactSheet(
            product_key="coupang:pid_kb_001:101",
            platform="coupang",
            product_id="pid_kb_001",
            title_raw="매트 블랙 헤어집게핀 6종 세트",
            category_path=["뷰티", "헤어액세서리", "집게핀"],
            category_leaf="집게핀",
            attributes={"소재": "플라스틱"},
            forbidden_claims=ForbiddenClaims(),
        )
        await item_agent.analyze(fs)
        await profile_agent.build_profile({"user_id": "u_kb_1", "recent_clicks": ["오피스 셔츠"]})

        # Verify ItemUnderstandingAgent received coupang_product_pack Data Catalog warnings!
        item_prompt = fake.calls[0]["messages"][1]["content"]
        assert "ENTERPRISE KNOWLEDGE BASE CONTEXT" in item_prompt
        assert "coupang_product_pack" in item_prompt
        assert "seo_noise_untrusted" in item_prompt

        # Verify UserProfileAgent received dwd_user_behavior_events schema & pitfalls!
        prof_prompt = fake.calls[1]["messages"][1]["content"]
        assert "ENTERPRISE KNOWLEDGE BASE CONTEXT" in prof_prompt
        assert "dwd_user_behavior_events" in prof_prompt

    asyncio.run(_run())


def test_orchestrator_kb_proactive_grounding_and_ondemand_kb_tools(tmp_path: Path) -> None:
    async def _run() -> None:
        pj = _make_coupang_pack(tmp_path / "pack")
        skills_dir = tmp_path / "skills"
        sdir = skills_dir / "sop-kb-test"
        sdir.mkdir(parents=True)
        (sdir / "SKILL.md").write_text(
            """---
name: sop-kb-test
title: KB Integration SOP
description: SOP testing KB tools + review_summary
version: "1.0.0"
kind: category
category_match: ["집게핀"]
extended:
  tool_policy:
    allowed_tools: ["kb_describe_table", "kb_search", "generate_text_artifact"]
    mode: restrict
    enforcement: enforce
  evaluation_policy:
    text_tasks:
      review_summary:
        required_language: ko
        forbid_pii: true
---
# KB SOP
Inspect data schema before generating Coupang review_summary.
""",
            encoding="utf-8",
        )

        fake = _CapturingFakeLLM(
            [
                # generate_text_artifact (review_summary)
                {
                    "content": "구매자들은 깔끔한 매트 블랙 색상과 6종 구성을 호평했으나 일부 배송 지연에 대한 아쉬움이 있었습니다."
                },
                # TextAutoJudgeEngine L2 rubric
                {
                    "rubric": {
                        "fact_grounding": 5,
                        "sop_adherence": 5,
                        "distinctiveness_and_info_density": 5,
                        "tone_and_fluency": 5,
                        "conciseness_and_clarity": 5,
                    },
                    "issues": [],
                    "suggested_fix": "",
                },
            ]
        )

        kb = KnowledgeBaseRegistry(KB_ROOT)
        mem = LongTermMemoryStore(tmp_path / "mem.db")
        await mem.init_schema()
        orch = DAGReActOrchestrator(
            client=fake,  # type: ignore[arg-type]
            skill_registry=SkillRegistry(skills_dir),
            memory_store=mem,
            kb_registry=kb,
        )

        plan = ExecutionPlan(
            plan_summary="Describe reviews table -> search compliance KB -> generate review_summary",
            tasks=[
                PlanTask(
                    task_id="desc_rev_tbl",
                    title="Describe Reviews Table",
                    tool_name="kb_describe_table",
                    goal="Inspect dwd_coupang_item_reviews columns and pitfalls",
                    params={"table_name": "dwd_coupang_item_reviews"},
                ),
                PlanTask(
                    task_id="search_comp",
                    title="Search Compliance Rules",
                    tool_name="kb_search",
                    goal="Retrieve Coupang review compliance guidelines",
                    params={"query": "Coupang 评论 PII 静音", "namespace": "compliance"},
                ),
                PlanTask(
                    task_id="rev_sum",
                    title="Review Summary",
                    tool_name="generate_text_artifact",
                    depends_on=["desc_rev_tbl", "search_comp"],
                    goal="Generate grounded Coupang review_summary",
                    params={"task_type": "review_summary"},
                ),
            ],
        )

        out_dir = tmp_path / "out_kb"
        res = await orch.execute_complex_prompt(
            user_prompt="查询评论表结构后生成合规的 리뷰 요약",
            product_json_path=pj,
            main_image_path=None,
            output_dir=out_dir,
            prebuilt_plan=plan,
            enable_progressive_routing=False,
        )

        assert res["status"] == "completed"
        assert res["needs_human_review"] is False
        assert res["task_outputs"]["desc_rev_tbl"]["found"] is True
        assert "content(pii_must_redact)" in res["task_outputs"]["desc_rev_tbl"]["risky_columns"]
        assert len(res["task_outputs"]["search_comp"]["hits"]) >= 1
        assert any(c.get("table_name") == "dwd_coupang_item_reviews" for c in res["kb_citations"])

        # Verify trace.json recorded kb_lookup event
        trace_data = json.loads((out_dir / "trace.json").read_text(encoding="utf-8"))
        assert any(ev["event_type"] == "kb_lookup" for ev in trace_data)

        # Verify downstream text generation prompt received RETRIEVED KNOWLEDGE BASE NOTES!
        gen_prompt = fake.calls[0]["messages"][1]["content"]
        assert "RETRIEVED KNOWLEDGE BASE NOTES" in gen_prompt
        assert "dwd_coupang_item_reviews" in gen_prompt

    asyncio.run(_run())
