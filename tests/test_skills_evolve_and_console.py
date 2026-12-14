from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from public_agent.batch_runner import AsyncBatchRunner, discover_product_packs
from public_agent.coupang_pack import load_coupang_product_pack
from public_agent.judge.critics import verify_korean_text_fields
from public_agent.memory.store import LongTermMemoryStore
from public_agent.review_console import create_review_app
from public_agent.schemas import KoreanAIFieldsOutput, VideoScene, VideoScript15s
from public_agent.sop.skill_engine import SkillRegistry
from public_agent.sop.skill_evolver import SkillSelfEvolver


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSON = REPO_ROOT / "tests" / "fixtures" / "coupang_pid_6561756988_product.json"
SAMPLE_IMG = REPO_ROOT / "tests" / "fixtures" / "coupang_6561756988_main.jpg"


def _make_copy(summary_ko: str) -> KoreanAIFieldsOutput:
    return KoreanAIFieldsOutput(
        platform="coupang",
        product_id="999",
        ai_title_ko="테스트 상품 타이틀",
        ai_title_zh="测试商品标题",
        ai_summary_ko=summary_ko,
        ai_selling_points_ko=["포인트 하나예요.", "포인트 둘이에요.", "포인트 셋이에요."],
        ai_video_script_15s_ko=VideoScript15s(
            duration_sec=15,
            aspect="1:1",
            scenes=[VideoScene(time="0-5s", visual="제품 컷", on_screen_text_ko="데일리 아이템", voiceover_ko="소개해요.")],
            note="사실만 기재했어요.",
        ),
        ai_hero_headline_ko="깔끔한 데일리 아이템",
        ai_hero_subheadline_ko="심플한 구성",
        missing_data_guard_notes_ko=["누락 필드를 제외했어요."],
    )


def test_multi_category_skill_routing_and_compliance_blacklists(tmp_path: Path) -> None:
    registry = SkillRegistry(REPO_ROOT / "skills")
    assert len(registry.list_index()) >= 4

    cases = [
        (["패션잡화", "헤어액세서리", "머리핀/머리끈"], "무광 집게핀 4종", "kr-coupang-hair-accessories", None),
        (["뷰티", "스킨케어", "크림"], "수분 진정 크림", "kr-coupang-beauty", "아토피 개선에 도움을 줘요."),
        (["패션의류", "여성의류", "원피스"], "린넨 롱 원피스", "kr-coupang-fashion", "100% 면 국내 제작 원피스예요."),
        (["생활용품", "주방용품", "수납"], "주방 다용도 정리함", "kr-coupang-home-living", "99.9% 항균 KC 인증 제품이에요."),
    ]

    for cat_path, title, expected_skill, violating_summary in cases:
        skill = registry.match_for_category(cat_path, title)
        assert skill.name == expected_skill

        if violating_summary:
            fact_sheet, _ = load_coupang_product_pack(SAMPLE_JSON, SAMPLE_IMG)
            for term in skill.category_banned_ko_terms:
                if term not in fact_sheet.forbidden_claims.banned_ko_terms:
                    fact_sheet.forbidden_claims.banned_ko_terms.append(term)
            verdict = verify_korean_text_fields(_make_copy(violating_summary), fact_sheet)
            assert verdict.passed is False
            assert any(i.code == "UNVERIFIED_CLAIM_LEAK" for i in verdict.issues)


def test_l4_offline_skill_self_evolver_end_to_end(tmp_path: Path) -> None:
    # Copy skills into isolated tmp_path so real skills/ isn't mutated during tests
    tmp_skills = tmp_path / "skills"
    shutil.copytree(REPO_ROOT / "skills", tmp_skills)
    db_path = tmp_path / "mem.db"

    async def _run() -> None:
        store = LongTermMemoryStore(db_path)
        await store.init_schema()
        registry = SkillRegistry(tmp_skills)
        evolver = SkillSelfEvolver(db_path, registry)
        await evolver.init_schema()

        # 2 signals -> should NOT trigger proposal yet (threshold = 3)
        await store.record_evolve_signal("kr-coupang-beauty", "HUMAN_BANNED_TERM:최고급", "Avoid 최고급 hype word", "sku_1")
        await store.record_evolve_signal("kr-coupang-beauty", "HUMAN_BANNED_TERM:최고급", "Avoid 최고급 hype word", "sku_2")
        props_early = await evolver.scan_and_propose(min_samples=3)
        assert len(props_early) == 0

        # 3rd distinct SKU -> triggers candidate SKILL.md diff proposal!
        await store.record_evolve_signal("kr-coupang-beauty", "HUMAN_BANNED_TERM:최고급", "Avoid 최고급 hype word", "sku_3")
        props = await evolver.scan_and_propose(min_samples=3)
        assert len(props) == 1
        prop = props[0]
        assert prop.skill_name == "kr-coupang-beauty"
        assert prop.new_version == "1.0.1"
        assert "최고급" in prop.proposed_banned_terms
        assert "+- [自进化规则 v1.0.1]" in prop.unified_diff

        # Approve & publish -> backs up v1.0.0 and reloads SkillRegistry
        approved = await evolver.approve_proposal(prop.proposal_id)
        assert approved.status == "approved"
        assert (tmp_skills / "kr-coupang-beauty/.history/SKILL.v1.0.0.md").exists()

        reloaded = registry.get("kr-coupang-beauty")
        assert reloaded.version == "1.0.1"
        assert "최고급" in reloaded.category_banned_ko_terms
        assert "[自进化规则 v1.0.1]" in reloaded.markdown_body

    asyncio.run(_run())


def test_review_console_api_and_zero_cost_vector_rerender(tmp_path: Path) -> None:
    tmp_skills = tmp_path / "skills"
    shutil.copytree(REPO_ROOT / "skills", tmp_skills)
    out_root = tmp_path / "outputs"
    sku_dir = out_root / "pid-test-dlq"
    (sku_dir / "ai_images").mkdir(parents=True)

    base_img = sku_dir / "ai_images/hero_clean_raw.png"
    Image.new("RGB", (512, 512), color=(248, 244, 236)).save(base_img)
    (sku_dir / "ai_fields.json").write_text(
        json.dumps(
            {
                "product_key": "coupang:test:1",
                "skill_used": "kr-coupang-hair-accessories",
                "typography_mode": "track_a_vector",
                "needs_human_review": True,
                "ai_text_fields": {
                    "ai_title_ko": "초기 제목",
                    "ai_title_zh": "初始标题",
                    "ai_summary_ko": "초기 요약이에요.",
                    "ai_hero_headline_ko": "무광 블랙 집게핀",
                    "ai_hero_subheadline_ko": "4종 세트",
                },
                "ai_images": [
                    {"role": "hero_clean", "path": str(base_img), "model": "mock", "qc_passed": False, "qc_score": 0.5}
                ],
                "critic_summary": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    app = create_review_app([out_root], tmp_path / "mem.db", tmp_skills)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200

        dlq = client.get("/api/skus?filter=dlq").json()
        assert dlq["total"] == 1
        assert dlq["skus"][0]["run_id"] == "pid-test-dlq"

        # Zero-cost Track A vector re-render via API
        rerender = client.post(
            "/api/skus/pid-test-dlq/vector-rerender",
            json={"headline_ko": "무광 블랙 4종", "subheadline_ko": "데일리 구성", "position": "auto"},
        )
        assert rerender.status_code == 200
        assert Path(rerender.json()["output_path"]).exists()

        # Save human edit + mark approved + emit L4 evolve signal
        rev = client.post(
            "/api/skus/pid-test-dlq/review",
            json={
                "ai_title_ko": "수정된 제목",
                "mark_approved": True,
                "review_note": "수동 검수 완료",
                "evolve_pattern_key": "HUMAN_BANNED_TERM:과장문구",
            },
        )
        assert rev.status_code == 200
        assert rev.json()["evolve_signal_count"] == 1

        # Now DLQ list is empty and passed list has 1!
        assert client.get("/api/skus?filter=dlq").json()["total"] == 0
        passed = client.get("/api/skus?filter=passed").json()
        assert passed["total"] == 1
        assert passed["skus"][0]["ai_text_fields"]["ai_title_ko"] == "수정된 제목"


def test_discover_multi_category_product_packs(tmp_path: Path) -> None:
    for pid in ("pid-hair-1", "pid-beauty-2", "pid-fashion-3", "pid-home-4"):
        pdir = tmp_path / pid
        pdir.mkdir()
        (pdir / "product.json").write_text("{}", encoding="utf-8")
    discovered = discover_product_packs(tmp_path)
    assert len(discovered) == 4
    assert {d.sku_id for d in discovered} == {"pid-hair-1", "pid-beauty-2", "pid-fashion-3", "pid-home-4"}
