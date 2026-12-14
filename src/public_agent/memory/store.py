from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from uuid import uuid4

import aiosqlite
from pydantic import BaseModel, Field

from ..schemas import CriticVerdict, EvidenceFactSheet, ReferenceLedgerItem, utc_now_iso


MemoryDimension = Literal["domain_context", "workflow_preference", "aesthetic_memory"]
MemoryStatus = Literal["pending", "confirmed"]


class SemanticMemoryItem(BaseModel):
    memory_id: str = Field(default_factory=lambda: str(uuid4()))
    scope_level: Literal["global", "platform", "category", "seller"]
    scope_key: str
    dimension: MemoryDimension
    content: str
    status: MemoryStatus = "confirmed"
    updated_at: str = Field(default_factory=utc_now_iso)


class EpisodicCase(BaseModel):
    case_id: str = Field(default_factory=lambda: str(uuid4()))
    sku_key: str
    category_leaf: str
    outcome: Literal["positive", "negative"]
    task_type: Literal["text", "image", "video"]
    model_id: str
    prompt_or_rule: str
    lesson_summary: str
    score: float
    created_at: str = Field(default_factory=utc_now_iso)


class WorkingMemory(BaseModel):
    """L1 Short-Term Working Memory with pinned slots + Context Compaction.

    Prevents instruction drift / compliance forgetting after long tool outputs
    (the exact failure mode we captured in Lovart live testing).
    """

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    fact_sheet: EvidenceFactSheet
    reference_ledger: List[ReferenceLedgerItem] = Field(default_factory=list)
    item_understanding: Optional[Dict[str, Any]] = None
    user_profile: Optional[Dict[str, Any]] = None
    personalization_brief: Optional[Dict[str, Any]] = None
    kb_citations: List[Dict[str, Any]] = Field(default_factory=list)
    kb_notes: List[str] = Field(default_factory=list)
    project_memory_context: str = ""
    project_memory_citations: List[Dict[str, Any]] = Field(default_factory=list)
    project_memory_writes: List[Dict[str, Any]] = Field(default_factory=list)
    artifacts: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    critic_log: List[CriticVerdict] = Field(default_factory=list)
    remaining_auto_corrections: Dict[str, int] = Field(
        default_factory=lambda: {"text": 2, "image": 2, "video": 2}
    )
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    max_recent_messages: int = 8

    def add_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        self.compact_if_needed()

    def compact_if_needed(self) -> bool:
        """Fold older verbose tool/image turns while pinning compliance + latest artifacts."""
        if len(self.messages) <= self.max_recent_messages:
            return False
        older = self.messages[:-self.max_recent_messages]
        recent = self.messages[-self.max_recent_messages:]
        folded_lines = []
        for m in older:
            snippet = str(m.get("content", ""))[:180].replace("\n", " ")
            folded_lines.append(f"- [{m.get('role')}] {snippet}")

        pinned_summary = (
            "[COMPACTED WORKING MEMORY]\n"
            f"SKU={self.fact_sheet.product_key} | title={self.fact_sheet.title_raw}\n"
            f"PINNED FORBIDDEN CLAIMS={self.fact_sheet.forbidden_claims.banned_inferences}\n"
            f"PINNED MISSING FIELDS={self.fact_sheet.forbidden_claims.missing_fields}\n"
            f"ARTIFACTS={list(self.artifacts.keys())}\n"
            f"RECENT CRITIC ISSUES={[i.message for v in self.critic_log[-2:] for i in v.issues]}\n"
            "FOLDED HISTORY:\n" + "\n".join(folded_lines)
        )
        self.messages = [{"role": "system", "content": pinned_summary}] + recent
        return True

    def build_pinned_guard_context(self) -> str:
        """Always re-injected right before final structured outputs to prevent compliance leakage."""
        fc = self.fact_sheet.forbidden_claims
        base = (
            "=== PINNED FACT & COMPLIANCE GUARD (NON-NEGOTIABLE) ===\n"
            f"- Verified Title: {self.fact_sheet.title_raw}\n"
            f"- Verified Attributes: {json.dumps(self.fact_sheet.attributes, ensure_ascii=False)}\n"
            f"- Selected Options: {json.dumps(self.fact_sheet.selected_options, ensure_ascii=False)}\n"
            f"- Missing Fields (DO NOT FABRICATE): {fc.missing_fields}\n"
            f"- Banned Inferences: {fc.banned_inferences}\n"
            f"- Banned Korean Terms: {fc.banned_ko_terms}\n"
            f"- Volatile Fields Excluded From Visuals: {fc.volatile_fields_excluded_from_media}\n"
        )
        if self.personalization_brief:
            pb = self.personalization_brief
            base += (
                "\n=== AUDIENCE & PERSONALIZATION CONDITIONING (STRICTLY SUBORDINATE TO FACT GUARD ABOVE) ===\n"
                f"- Mode: {pb.get('mode', 'general')} | Target Segment: {pb.get('matched_segment_label', '')} ({pb.get('matched_segment_id', '')})\n"
                f"- Highlighted Verified Angles: {json.dumps(pb.get('highlighted_angles') or [], ensure_ascii=False)}\n"
                f"- Copy Conditioning: {pb.get('copy_conditioning', '')}\n"
                f"- Visual Conditioning: {pb.get('visual_conditioning', '')}\n"
                f"- Avoid Angles: {json.dumps(pb.get('avoid_angles') or [], ensure_ascii=False)}\n"
                f"- Guardrail: {pb.get('non_negotiable_guardrail', '')}\n"
            )
        if self.kb_notes:
            notes_str = "\n".join(f"- {n}" for n in self.kb_notes[-5:])
            base += f"\n=== RETRIEVED KNOWLEDGE BASE NOTES (DATA CATALOG & DOMAIN RULES) ===\n{notes_str}\n"
        if self.project_memory_context:
            base += f"\n{self.project_memory_context[:1800]}\n"
        return base


class LongTermMemoryStore:
    """SQLite-backed L2 (Semantic), L3 (Episodic), and L4 (Self-Evolve Candidates) store.

    Schema mirrors PostgreSQL production tables 1:1 for zero-friction migration, and
    automatically syncs human-readable plaintext Markdown views (`SEMANTIC_MEMORY.md`
    and `EPISODIC_CASES.md`) under `export_root`.
    """

    def __init__(
        self,
        db_path: str | Path,
        export_root: Optional[str | Path] = None,
        auto_export_markdown: bool = True,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.export_root = (
            Path(export_root).expanduser().resolve()
            if export_root is not None
            else (self.db_path.parent / "memory_views")
        )
        self.auto_export_markdown = auto_export_markdown

    async def init_schema(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(
                """
                CREATE TABLE IF NOT EXISTS semantic_memories (
                    memory_id   TEXT PRIMARY KEY,
                    scope_level TEXT NOT NULL,
                    scope_key   TEXT NOT NULL,
                    dimension   TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    status      TEXT NOT NULL DEFAULT 'confirmed',
                    updated_at  TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sem_scope ON semantic_memories(scope_level, scope_key);

                CREATE TABLE IF NOT EXISTS episodic_cases (
                    case_id        TEXT PRIMARY KEY,
                    sku_key        TEXT NOT NULL,
                    category_leaf  TEXT NOT NULL,
                    outcome        TEXT NOT NULL,
                    task_type      TEXT NOT NULL,
                    model_id       TEXT NOT NULL,
                    prompt_or_rule TEXT NOT NULL,
                    lesson_summary TEXT NOT NULL,
                    score          REAL NOT NULL,
                    created_at     TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_epi_cat ON episodic_cases(category_leaf, outcome);

                CREATE TABLE IF NOT EXISTS skill_evolve_signals (
                    signal_id    TEXT PRIMARY KEY,
                    skill_name   TEXT NOT NULL,
                    pattern_key  TEXT NOT NULL,
                    description  TEXT NOT NULL,
                    sku_key      TEXT NOT NULL,
                    created_at   TEXT NOT NULL
                );
                """
            )
            await db.commit()

    async def upsert_semantic_memory(self, item: SemanticMemoryItem) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO semantic_memories
                (memory_id, scope_level, scope_key, dimension, content, status, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.memory_id,
                    item.scope_level,
                    item.scope_key,
                    item.dimension,
                    item.content,
                    item.status,
                    item.updated_at,
                ),
            )
            await db.commit()
            if self.auto_export_markdown:
                await self._sync_semantic_markdown(db)

    async def recall_semantic_hierarchy(
        self,
        platform: str,
        category_leaf: str,
        seller_id: Optional[str] = None,
        include_pending: bool = False,
    ) -> List[SemanticMemoryItem]:
        """4-level scope inheritance: global -> platform -> category -> seller."""
        scopes = [
            ("global", "default"),
            ("platform", platform),
            ("category", category_leaf),
        ]
        if seller_id:
            scopes.append(("seller", seller_id))

        results: List[SemanticMemoryItem] = []
        async with aiosqlite.connect(self.db_path) as db:
            for level, key in scopes:
                q = (
                    "SELECT memory_id, scope_level, scope_key, dimension, content, status, updated_at "
                    "FROM semantic_memories WHERE scope_level=? AND scope_key=?"
                )
                params: List[Any] = [level, key]
                if not include_pending:
                    q += " AND status='confirmed'"
                async with db.execute(q, params) as cur:
                    rows = await cur.fetchall()
                for r in rows:
                    results.append(
                        SemanticMemoryItem(
                            memory_id=r[0],
                            scope_level=r[1],
                            scope_key=r[2],
                            dimension=r[3],
                            content=r[4],
                            status=r[5],
                            updated_at=r[6],
                        )
                    )
        return results

    async def record_episodic_case(self, case: EpisodicCase) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO episodic_cases
                (case_id, sku_key, category_leaf, outcome, task_type, model_id, prompt_or_rule, lesson_summary, score, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case.case_id,
                    case.sku_key,
                    case.category_leaf,
                    case.outcome,
                    case.task_type,
                    case.model_id,
                    case.prompt_or_rule,
                    case.lesson_summary,
                    case.score,
                    case.created_at,
                ),
            )
            await db.commit()
            if self.auto_export_markdown:
                await self._sync_episodic_markdown(db)

    async def recall_episodic_cases(
        self, category_leaf: str, limit_each: int = 3
    ) -> Dict[str, List[EpisodicCase]]:
        out: Dict[str, List[EpisodicCase]] = {"positive": [], "negative": []}
        async with aiosqlite.connect(self.db_path) as db:
            for outcome in ("positive", "negative"):
                async with db.execute(
                    """
                    SELECT case_id, sku_key, category_leaf, outcome, task_type, model_id,
                           prompt_or_rule, lesson_summary, score, created_at
                    FROM episodic_cases
                    WHERE category_leaf=? AND outcome=?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (category_leaf, outcome, limit_each),
                ) as cur:
                    rows = await cur.fetchall()
                for r in rows:
                    out[outcome].append(
                        EpisodicCase(
                            case_id=r[0],
                            sku_key=r[1],
                            category_leaf=r[2],
                            outcome=r[3],
                            task_type=r[4],
                            model_id=r[5],
                            prompt_or_rule=r[6],
                            lesson_summary=r[7],
                            score=r[8],
                            created_at=r[9],
                        )
                    )
        return out

    async def record_evolve_signal(
        self, skill_name: str, pattern_key: str, description: str, sku_key: str
    ) -> int:
        """L4 Self-Evolve signal tracker (triggers candidate SKILL.md diff when count >= 3)."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO skill_evolve_signals (signal_id, skill_name, pattern_key, description, sku_key, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (str(uuid4()), skill_name, pattern_key, description, sku_key, utc_now_iso()),
            )
            await db.commit()
            async with db.execute(
                "SELECT COUNT(DISTINCT sku_key) FROM skill_evolve_signals WHERE skill_name=? AND pattern_key=?",
                (skill_name, pattern_key),
            ) as cur:
                row = await cur.fetchone()
                return int(row[0]) if row else 0

    async def list_semantic_memories(self, include_pending: bool = True) -> List[SemanticMemoryItem]:
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            q = (
                "SELECT memory_id, scope_level, scope_key, dimension, content, status, updated_at "
                "FROM semantic_memories"
            )
            if not include_pending:
                q += " WHERE status='confirmed'"
            q += " ORDER BY scope_level ASC, scope_key ASC, updated_at DESC"
            async with db.execute(q) as cur:
                rows = await cur.fetchall()
        return [
            SemanticMemoryItem(
                memory_id=r[0],
                scope_level=r[1],
                scope_key=r[2],
                dimension=r[3],
                content=r[4],
                status=r[5],
                updated_at=r[6],
            )
            for r in rows
        ]

    async def list_episodic_cases(self, limit: int = 100) -> List[EpisodicCase]:
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                """
                SELECT case_id, sku_key, category_leaf, outcome, task_type, model_id,
                       prompt_or_rule, lesson_summary, score, created_at
                FROM episodic_cases
                ORDER BY created_at DESC LIMIT ?
                """,
                (max(1, int(limit)),),
            ) as cur:
                rows = await cur.fetchall()
        return [
            EpisodicCase(
                case_id=r[0],
                sku_key=r[1],
                category_leaf=r[2],
                outcome=r[3],
                task_type=r[4],
                model_id=r[5],
                prompt_or_rule=r[6],
                lesson_summary=r[7],
                score=r[8],
                created_at=r[9],
            )
            for r in rows
        ]

    async def _sync_semantic_markdown(self, db: aiosqlite.Connection) -> str:
        self.export_root.mkdir(parents=True, exist_ok=True)
        out_path = self.export_root / "SEMANTIC_MEMORY.md"
        async with db.execute(
            "SELECT memory_id, scope_level, scope_key, dimension, content, status, updated_at "
            "FROM semantic_memories ORDER BY scope_level ASC, scope_key ASC, updated_at DESC"
        ) as cur:
            rows = await cur.fetchall()

        order = {"global": 0, "platform": 1, "category": 2, "seller": 3}
        grouped: Dict[str, List[Tuple[Any, ...]]] = {}
        for r in rows:
            grouped.setdefault(str(r[1]), []).append(r)

        lines = [
            "# L2 Semantic Memory View",
            "",
            f"- **Total Entries**: {len(rows)}",
            f"- **Last Synced (UTC)**: {utc_now_iso()}",
            "",
        ]
        for level in sorted(grouped.keys(), key=lambda x: (order.get(x, 99), x)):
            lines.append(f"## Scope: `{level}`")
            for r in grouped[level]:
                lines.append(
                    f"- [{r[0]} | key=`{r[2]}` | {r[3]} | {r[5]}] {r[4]} _(updated: {r[6]})_"
                )
            lines.append("")
        out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return str(out_path)

    async def _sync_episodic_markdown(self, db: aiosqlite.Connection, limit: int = 120) -> str:
        self.export_root.mkdir(parents=True, exist_ok=True)
        out_path = self.export_root / "EPISODIC_CASES.md"
        async with db.execute(
            """
            SELECT case_id, sku_key, category_leaf, outcome, task_type, model_id,
                   prompt_or_rule, lesson_summary, score, created_at
            FROM episodic_cases
            ORDER BY created_at DESC LIMIT ?
            """,
            (limit,),
        ) as cur:
            rows = await cur.fetchall()

        lines = [
            "# L3 Episodic Cases View",
            "",
            f"- **Recent Cases Shown**: {len(rows)}",
            f"- **Last Synced (UTC)**: {utc_now_iso()}",
            "",
        ]
        for r in rows:
            badge = "PASS" if r[3] == "positive" else "FAIL"
            lines.append(
                f"- **[{badge} | score={float(r[8]):.2f}]** `{r[1]}` ({r[2] or 'general'} · {r[4]} · `{r[5]}`): "
                f"{r[7]} _(rule/prompt: {str(r[6])[:80]} | {r[9]})_"
            )
        out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return str(out_path)

    async def export_markdown_views(self) -> Dict[str, str]:
        """Explicitly render human-readable SEMANTIC_MEMORY.md and EPISODIC_CASES.md views."""
        await self.init_schema()
        async with aiosqlite.connect(self.db_path) as db:
            sem_p = await self._sync_semantic_markdown(db)
            epi_p = await self._sync_episodic_markdown(db)
        return {"semantic_md": sem_p, "episodic_md": epi_p}
