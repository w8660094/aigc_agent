from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union
from uuid import uuid4

import aiosqlite
from pydantic import BaseModel, Field

from ..schemas import utc_now_iso


ProjectMemoryCategory = Literal[
    "brand_guideline",
    "decision",
    "preference",
    "fact",
    "lesson",
    "asset_ref",
]
ProjectMemoryStatus = Literal["active", "archived"]

_SAFE_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def validate_project_id(project_id: str) -> str:
    pid = (project_id or "").strip()
    if not _SAFE_PROJECT_ID_RE.match(pid) or ".." in pid:
        raise ValueError(
            f"Invalid project_id: {project_id!r}. Must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}$ with no '..'."
        )
    return pid


def _tokenize_bilingual(text: str) -> Set[str]:
    """Fast $0 bilingual (ZH/KO/EN) tokenizer with snake_case splitting + CJK/Hangul bigrams."""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\uac00-\ud7a3]+", " ", (text or "").lower()).strip()
    tokens: Set[str] = set()
    for w in cleaned.split():
        if len(w) >= 2:
            tokens.add(w)
            if "_" in w:
                for part in w.split("_"):
                    if len(part) >= 2:
                        tokens.add(part)
    for run in re.findall(r"[\u4e00-\u9fff\uac00-\ud7a3]{2,}", cleaned):
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


class ProjectMemoryEntry(BaseModel):
    """Single structured memory unit scoped to a specific project."""

    memory_id: str = Field(default_factory=lambda: f"pmem_{uuid4().hex[:12]}")
    project_id: str
    memory_key: Optional[str] = Field(
        default=None,
        description="Optional stable slot key (e.g. 'hero_bg_palette', 'tone_rule') for idempotent upsert & cross-project precedence override.",
    )
    category: ProjectMemoryCategory = "fact"
    title: str = ""
    content: str
    tags: List[str] = Field(default_factory=list)
    importance: float = Field(default=0.7, ge=0.0, le=1.0)
    source: str = "agent"  # agent | human | orchestrator_auto | markdown_import
    author: str = "system"
    version: int = 1
    status: ProjectMemoryStatus = "active"
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class ProjectMemoryHit(BaseModel):
    entry: ProjectMemoryEntry
    relevance_score: float = 0.0
    project_priority_rank: int = 0
    matched_terms: List[str] = Field(default_factory=list)
    overridden_projects: List[str] = Field(
        default_factory=list,
        description="Lower-priority project_ids whose same `memory_key` was overridden by this entry.",
    )


class ProjectMemoryRecallResult(BaseModel):
    """Result of reading/recalling memories across 1..N projects simultaneously."""

    project_ids: List[str]
    query: str = ""
    hits: List[ProjectMemoryHit] = Field(default_factory=list)
    per_project_counts: Dict[str, int] = Field(default_factory=dict)
    conflicts_resolved: List[Dict[str, Any]] = Field(default_factory=list)
    context_block: str = ""
    citations: List[Dict[str, Any]] = Field(default_factory=list)


class ProjectMemoryWriteResult(BaseModel):
    """Result of writing/upserting a memory entry into 1..N target projects."""

    written_projects: List[str]
    entries: List[ProjectMemoryEntry]
    exported_markdown_paths: Dict[str, str] = Field(default_factory=dict)


class ProjectMemoryStore:
    """Multi-Project Scoped Memory Engine (synthesizing Claude Code + Letta/MemGPT + Mem0 patterns).

    Design highlights:
    1. **Dual-layer persistence**:
       - SQLite (`project_memories` + `project_memory_audit`) for atomic multi-project transactions,
         versioned idempotent upserts (`(project_id, memory_key)`), and fast multi-project queries.
       - Optional auto-synced `<export_root>/<project_id>/MEMORY.md` human-auditable index file
         (Claude Code progressive-disclosure parity).
    2. **Simultaneous Multi-Project Read (`recall_multi_project`)**:
       - Accepts an ordered list `project_ids=[general -> specific]` (e.g. `["brand-core", "kr-q4", "hair-promo"]`).
       - Resolves `memory_key` conflicts deterministically by precedence (later/more-specific project wins,
         recording `conflicts_resolved` & `overridden_projects` transparently).
       - Ranks by bilingual relevance + importance + specificity under a strict `max_chars` context budget.
    3. **Simultaneous Multi-Project Write (`upsert_memory`) with Read/Write Isolation**:
       - Supports writing to 1 or MANY target projects in a single SQLite transaction (`project_ids=[...]`).
       - Enforces `allowed_write_project_ids` so an agent reading 3 projects can be restricted to writing
         only to authorized target project(s) without polluting read-only parent/brand projects.
    """

    def __init__(
        self,
        db_path: str | Path,
        export_root: Optional[str | Path] = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.export_root = Path(export_root).expanduser().resolve() if export_root else None
        if self.export_root is not None:
            self.export_root.mkdir(parents=True, exist_ok=True)

    async def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(
                """
                CREATE TABLE IF NOT EXISTS project_memories (
                    memory_id     TEXT PRIMARY KEY,
                    project_id    TEXT NOT NULL,
                    memory_key    TEXT,
                    category      TEXT NOT NULL,
                    title         TEXT NOT NULL DEFAULT '',
                    content       TEXT NOT NULL,
                    tags_json     TEXT NOT NULL DEFAULT '[]',
                    importance    REAL NOT NULL DEFAULT 0.7,
                    source        TEXT NOT NULL DEFAULT 'agent',
                    author        TEXT NOT NULL DEFAULT 'system',
                    version       INT NOT NULL DEFAULT 1,
                    status        TEXT NOT NULL DEFAULT 'active',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at    TEXT NOT NULL,
                    updated_at    TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pmem_project_status
                    ON project_memories(project_id, status);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_pmem_project_key_active
                    ON project_memories(project_id, memory_key)
                    WHERE memory_key IS NOT NULL AND status = 'active';

                CREATE TABLE IF NOT EXISTS project_memory_audit (
                    audit_id      TEXT PRIMARY KEY,
                    project_id    TEXT NOT NULL,
                    memory_id     TEXT NOT NULL,
                    action        TEXT NOT NULL,
                    actor         TEXT NOT NULL,
                    detail_json   TEXT NOT NULL DEFAULT '{}',
                    created_at    TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pmem_audit_project
                    ON project_memory_audit(project_id, created_at);
                """
            )
            await db.commit()

    @staticmethod
    def _row_to_entry(row: Tuple[Any, ...]) -> ProjectMemoryEntry:
        return ProjectMemoryEntry(
            memory_id=row[0],
            project_id=row[1],
            memory_key=row[2],
            category=row[3],
            title=row[4] or "",
            content=row[5],
            tags=json.loads(row[6] or "[]"),
            importance=float(row[7]),
            source=row[8] or "agent",
            author=row[9] or "system",
            version=int(row[10]),
            status=row[11] or "active",
            metadata=json.loads(row[12] or "{}"),
            created_at=row[13],
            updated_at=row[14],
        )

    def _export_path(self, project_id: str) -> Optional[Path]:
        if self.export_root is None:
            return None
        pid = validate_project_id(project_id)
        pdir = (self.export_root / pid).resolve()
        if os.path.commonpath([str(self.export_root), str(pdir)]) != str(self.export_root) or pdir == self.export_root:
            raise ValueError(f"Unsafe project export directory for {project_id!r}")
        pdir.mkdir(parents=True, exist_ok=True)
        return pdir / "MEMORY.md"

    async def _sync_project_markdown(self, db: aiosqlite.Connection, project_id: str) -> Optional[str]:
        """Auto-render a Claude-Code-style human-readable MEMORY.md index for `project_id`."""
        md_path = self._export_path(project_id)
        if md_path is None:
            return None
        async with db.execute(
            """
            SELECT memory_id, project_id, memory_key, category, title, content,
                   tags_json, importance, source, author, version, status,
                   metadata_json, created_at, updated_at
            FROM project_memories
            WHERE project_id = ? AND status = 'active'
            ORDER BY importance DESC, updated_at DESC
            """,
            (project_id,),
        ) as cur:
            entries = [self._row_to_entry(r) for r in await cur.fetchall()]

        lines = [
            f"# Project Memory Index — `{project_id}`",
            "",
            f"- **Active Entries**: {len(entries)}",
            f"- **Last Synced (UTC)**: {utc_now_iso()}",
            "",
        ]
        by_cat: Dict[str, List[ProjectMemoryEntry]] = {}
        for e in entries:
            by_cat.setdefault(e.category, []).append(e)
        for cat in sorted(by_cat.keys()):
            lines.append(f"## {cat}")
            for e in by_cat[cat]:
                key_tag = f" `key={e.memory_key}`" if e.memory_key else ""
                title_part = f"**{e.title}** — " if e.title else ""
                tags_part = f" _(tags: {', '.join(e.tags)})_" if e.tags else ""
                lines.append(
                    f"- [{e.memory_id} | v{e.version} | imp={e.importance:.2f}]{key_tag} {title_part}{e.content}{tags_part}"
                )
            lines.append("")
        md_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return str(md_path)

    async def upsert_memory(
        self,
        project_ids: Union[str, Sequence[str]],
        content: str,
        *,
        category: ProjectMemoryCategory = "fact",
        title: str = "",
        memory_key: Optional[str] = None,
        tags: Optional[List[str]] = None,
        importance: float = 0.7,
        source: str = "agent",
        author: str = "system",
        metadata: Optional[Dict[str, Any]] = None,
        allowed_write_project_ids: Optional[Sequence[str]] = None,
    ) -> ProjectMemoryWriteResult:
        """Atomically write or upsert a memory into 1..N target projects simultaneously.

        - If `allowed_write_project_ids` is provided, every target `project_id` must be authorized
          (strict read/write isolation so an agent never accidentally mutates read-only projects).
        - If `memory_key` is provided and already exists (active) in a target project, updates in-place
          and increments `version` rather than creating duplicate conflicting entries.
        - If `memory_key` is None and identical `(category, content)` already exists active in a project,
          refreshes metadata/importance/timestamp idempotently.
        """
        await self.init_schema()
        raw_list = [project_ids] if isinstance(project_ids, str) else list(project_ids)
        clean_pids = list(dict.fromkeys(validate_project_id(pid) for pid in raw_list))
        if not clean_pids:
            raise ValueError("At least one valid project_id is required to write project memory.")
        clean_content = (content or "").strip()
        if not clean_content:
            raise ValueError("Project memory content cannot be empty.")

        if allowed_write_project_ids is not None:
            allowed_set = {validate_project_id(p) for p in allowed_write_project_ids}
            unauthorized = [p for p in clean_pids if p not in allowed_set]
            if unauthorized:
                raise PermissionError(
                    f"Write denied for project(s) {unauthorized}; authorized writable projects: {sorted(allowed_set)}"
                )

        clean_key = (memory_key or "").strip() or None
        clean_title = (title or "").strip()
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        clean_imp = max(0.0, min(1.0, float(importance)))
        clean_meta = dict(metadata or {})
        now = utc_now_iso()

        written_entries: List[ProjectMemoryEntry] = []
        exported_paths: Dict[str, str] = {}

        async with aiosqlite.connect(self.db_path) as db:
            for pid in clean_pids:
                existing_row = None
                if clean_key is not None:
                    async with db.execute(
                        """
                        SELECT memory_id, project_id, memory_key, category, title, content,
                               tags_json, importance, source, author, version, status,
                               metadata_json, created_at, updated_at
                        FROM project_memories
                        WHERE project_id = ? AND memory_key = ? AND status = 'active'
                        """,
                        (pid, clean_key),
                    ) as cur:
                        existing_row = await cur.fetchone()
                else:
                    async with db.execute(
                        """
                        SELECT memory_id, project_id, memory_key, category, title, content,
                               tags_json, importance, source, author, version, status,
                               metadata_json, created_at, updated_at
                        FROM project_memories
                        WHERE project_id = ? AND category = ? AND content = ? AND status = 'active'
                        """,
                        (pid, category, clean_content),
                    ) as cur:
                        existing_row = await cur.fetchone()

                if existing_row is not None:
                    prev = self._row_to_entry(existing_row)
                    merged_tags = list(dict.fromkeys(prev.tags + clean_tags))
                    merged_meta = {**prev.metadata, **clean_meta}
                    next_ver = prev.version + 1 if prev.content != clean_content or prev.title != clean_title else prev.version
                    entry = prev.model_copy(
                        update={
                            "category": category,
                            "title": clean_title or prev.title,
                            "content": clean_content,
                            "tags": merged_tags,
                            "importance": clean_imp,
                            "source": source,
                            "author": author,
                            "version": next_ver,
                            "metadata": merged_meta,
                            "updated_at": now,
                        }
                    )
                    await db.execute(
                        """
                        UPDATE project_memories
                        SET category=?, title=?, content=?, tags_json=?, importance=?,
                            source=?, author=?, version=?, metadata_json=?, updated_at=?
                        WHERE memory_id=?
                        """,
                        (
                            entry.category,
                            entry.title,
                            entry.content,
                            json.dumps(entry.tags, ensure_ascii=False),
                            entry.importance,
                            entry.source,
                            entry.author,
                            entry.version,
                            json.dumps(entry.metadata, ensure_ascii=False),
                            entry.updated_at,
                            entry.memory_id,
                        ),
                    )
                    action = "update"
                else:
                    entry = ProjectMemoryEntry(
                        project_id=pid,
                        memory_key=clean_key,
                        category=category,
                        title=clean_title,
                        content=clean_content,
                        tags=clean_tags,
                        importance=clean_imp,
                        source=source,
                        author=author,
                        version=1,
                        status="active",
                        metadata=clean_meta,
                        created_at=now,
                        updated_at=now,
                    )
                    await db.execute(
                        """
                        INSERT INTO project_memories (
                            memory_id, project_id, memory_key, category, title, content,
                            tags_json, importance, source, author, version, status,
                            metadata_json, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry.memory_id,
                            entry.project_id,
                            entry.memory_key,
                            entry.category,
                            entry.title,
                            entry.content,
                            json.dumps(entry.tags, ensure_ascii=False),
                            entry.importance,
                            entry.source,
                            entry.author,
                            entry.version,
                            entry.status,
                            json.dumps(entry.metadata, ensure_ascii=False),
                            entry.created_at,
                            entry.updated_at,
                        ),
                    )
                    action = "create"

                await db.execute(
                    """
                    INSERT INTO project_memory_audit (audit_id, project_id, memory_id, action, actor, detail_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid4().hex[:10]}",
                        pid,
                        entry.memory_id,
                        action,
                        author,
                        json.dumps(
                            {"memory_key": entry.memory_key, "version": entry.version, "category": entry.category},
                            ensure_ascii=False,
                        ),
                        now,
                    ),
                )
                written_entries.append(entry)
                exported = await self._sync_project_markdown(db, pid)
                if exported:
                    exported_paths[pid] = exported
            await db.commit()

        return ProjectMemoryWriteResult(
            written_projects=clean_pids,
            entries=written_entries,
            exported_markdown_paths=exported_paths,
        )

    async def archive_memory(
        self,
        project_id: str,
        *,
        memory_id: Optional[str] = None,
        memory_key: Optional[str] = None,
        actor: str = "system",
        allowed_write_project_ids: Optional[Sequence[str]] = None,
    ) -> int:
        """Soft-archive a memory entry by `memory_id` or `memory_key` and refresh MEMORY.md."""
        await self.init_schema()
        pid = validate_project_id(project_id)
        if allowed_write_project_ids is not None:
            allowed_set = {validate_project_id(p) for p in allowed_write_project_ids}
            if pid not in allowed_set:
                raise PermissionError(f"Archive denied for project '{pid}'; writable={sorted(allowed_set)}")
        if not memory_id and not memory_key:
            raise ValueError("Must specify either memory_id or memory_key to archive.")

        now = utc_now_iso()
        async with aiosqlite.connect(self.db_path) as db:
            if memory_id:
                cur = await db.execute(
                    "UPDATE project_memories SET status='archived', updated_at=? WHERE project_id=? AND memory_id=? AND status='active'",
                    (now, pid, memory_id),
                )
                target_ref = memory_id
            else:
                cur = await db.execute(
                    "UPDATE project_memories SET status='archived', updated_at=? WHERE project_id=? AND memory_key=? AND status='active'",
                    (now, pid, memory_key),
                )
                target_ref = str(memory_key)
            affected = cur.rowcount or 0
            if affected > 0:
                await db.execute(
                    """
                    INSERT INTO project_memory_audit (audit_id, project_id, memory_id, action, actor, detail_json, created_at)
                    VALUES (?, ?, ?, 'archive', ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid4().hex[:10]}",
                        pid,
                        target_ref,
                        actor,
                        json.dumps({"affected": affected}),
                        now,
                    ),
                )
                await self._sync_project_markdown(db, pid)
            await db.commit()
        return affected

    async def list_projects(self) -> List[Dict[str, Any]]:
        """List all projects with active memory counts and last update timestamps."""
        await self.init_schema()
        out: List[Dict[str, Any]] = []
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                """
                SELECT project_id, COUNT(*) as cnt, MAX(updated_at) as last_updated
                FROM project_memories
                WHERE status = 'active'
                GROUP BY project_id
                ORDER BY last_updated DESC
                """
            ) as cur:
                for pid, cnt, last_upd in await cur.fetchall():
                    out.append({"project_id": pid, "active_memories": int(cnt), "last_updated": last_upd})
        return out

    async def list_project_memories(
        self,
        project_ids: Union[str, Sequence[str]],
        *,
        categories: Optional[Sequence[ProjectMemoryCategory]] = None,
        include_archived: bool = False,
    ) -> List[ProjectMemoryEntry]:
        """List raw memory entries across 1..N projects."""
        await self.init_schema()
        raw_list = [project_ids] if isinstance(project_ids, str) else list(project_ids)
        clean_pids = list(dict.fromkeys(validate_project_id(p) for p in raw_list))
        if not clean_pids:
            return []

        placeholders = ",".join("?" for _ in clean_pids)
        params: List[Any] = list(clean_pids)
        q = (
            "SELECT memory_id, project_id, memory_key, category, title, content, "
            "tags_json, importance, source, author, version, status, "
            f"metadata_json, created_at, updated_at FROM project_memories WHERE project_id IN ({placeholders})"
        )
        if not include_archived:
            q += " AND status = 'active'"
        if categories:
            cat_ph = ",".join("?" for _ in categories)
            q += f" AND category IN ({cat_ph})"
            params.extend(categories)
        q += " ORDER BY importance DESC, updated_at DESC"

        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(q, params) as cur:
                return [self._row_to_entry(r) for r in await cur.fetchall()]

    async def recall_multi_project(
        self,
        project_ids: Sequence[str],
        query: str = "",
        *,
        categories: Optional[Sequence[ProjectMemoryCategory]] = None,
        top_k: int = 12,
        max_chars: int = 2400,
        resolve_conflicts: bool = True,
    ) -> ProjectMemoryRecallResult:
        """Simultaneously recall memories from 1..N projects with precedence conflict resolution.

        Precedence rule (general -> specific):
        - `project_ids` is ordered from broadest to most specific (e.g. `["brand-global", "coupang-kr", "hair-q4"]`).
        - When `resolve_conflicts=True` and multiple projects define the same `memory_key`, the later
          (higher-priority) project wins and lower-priority entries are recorded in `conflicts_resolved`.
        - Results are ranked by bilingual relevance + importance + specificity, then packed cleanly
          into `context_block` within `max_chars`.
        """
        clean_pids = list(dict.fromkeys(validate_project_id(p) for p in project_ids))
        if not clean_pids:
            return ProjectMemoryRecallResult(project_ids=[], query=query)

        entries = await self.list_project_memories(clean_pids, categories=categories, include_archived=False)
        prio_rank = {pid: idx for idx, pid in enumerate(clean_pids)}
        per_project_counts = {pid: 0 for pid in clean_pids}
        for e in entries:
            if e.project_id in per_project_counts:
                per_project_counts[e.project_id] += 1

        # Step 1: Deterministic precedence conflict resolution on shared `memory_key`
        conflicts_resolved: List[Dict[str, Any]] = []
        overridden_by_winner: Dict[str, List[str]] = {}
        active_entries: List[ProjectMemoryEntry] = []

        if resolve_conflicts:
            keyed_groups: Dict[str, List[ProjectMemoryEntry]] = {}
            for e in entries:
                if e.memory_key:
                    keyed_groups.setdefault(e.memory_key, []).append(e)
                else:
                    active_entries.append(e)

            for mkey, grp in keyed_groups.items():
                grp.sort(key=lambda x: (prio_rank.get(x.project_id, -1), x.updated_at), reverse=True)
                winner = grp[0]
                active_entries.append(winner)
                if len(grp) > 1:
                    losers = [g.project_id for g in grp[1:]]
                    overridden_by_winner[winner.memory_id] = losers
                    conflicts_resolved.append(
                        {
                            "memory_key": mkey,
                            "winner_project_id": winner.project_id,
                            "winner_memory_id": winner.memory_id,
                            "overridden_projects": losers,
                        }
                    )
        else:
            active_entries = list(entries)

        # Step 2: Bilingual query relevance + importance + project specificity scoring
        q_tokens = _tokenize_bilingual(query)
        scored: List[ProjectMemoryHit] = []
        max_rank = max(1, len(clean_pids) - 1)

        for e in active_entries:
            rank = prio_rank.get(e.project_id, 0)
            spec_bonus = 0.25 * (rank / max_rank) if len(clean_pids) > 1 else 0.0
            matched: List[str] = []
            if q_tokens:
                title_toks = _tokenize_bilingual(
                    f"{e.title} {e.memory_key or ''} {e.category} {' '.join(e.tags)}"
                )
                body_toks = _tokenize_bilingual(e.content)
                t_hits = sorted(q_tokens & title_toks)
                b_hits = sorted((q_tokens & body_toks) - set(t_hits))
                matched = (t_hits + b_hits)[:8]
                lex_score = len(t_hits) * 2.0 + len(b_hits) * 0.8
                # Keep high-importance (>= 0.85) core brand/decision rules even if query tokens don't literally overlap
                if lex_score <= 0.0 and e.importance < 0.85:
                    continue
                total_score = round(lex_score + e.importance * 1.2 + spec_bonus, 4)
            else:
                total_score = round(e.importance * 1.5 + spec_bonus, 4)

            scored.append(
                ProjectMemoryHit(
                    entry=e,
                    relevance_score=total_score,
                    project_priority_rank=rank,
                    matched_terms=matched,
                    overridden_projects=overridden_by_winner.get(e.memory_id, []),
                )
            )

        scored.sort(
            key=lambda h: (-h.relevance_score, -h.project_priority_rank, h.entry.updated_at),
        )
        top_hits = scored[: max(1, top_k)]

        # Step 3: Render concise context_block within `max_chars` progressive budget
        if not top_hits:
            return ProjectMemoryRecallResult(
                project_ids=clean_pids,
                query=query,
                hits=[],
                per_project_counts=per_project_counts,
                conflicts_resolved=conflicts_resolved,
                context_block="",
                citations=[],
            )

        header = (
            f"=== MULTI-PROJECT MEMORY CONTEXT (projects={clean_pids}, precedence=left->right) ==="
        )
        lines: List[str] = [header]
        citations: List[Dict[str, Any]] = []
        used_chars = len(header)

        for h in top_hits:
            e = h.entry
            key_str = f" key={e.memory_key}" if e.memory_key else ""
            ov_str = f" [overrides {h.overridden_projects}]" if h.overridden_projects else ""
            title_str = f"{e.title}: " if e.title else ""
            line = f"- [project={e.project_id} | {e.category}{key_str}{ov_str}] {title_str}{e.content}"
            if used_chars + len(line) + 1 > max_chars:
                remain = max_chars - used_chars - 4
                if remain < 60:
                    break
                line = line[:remain] + "..."
            lines.append(line)
            used_chars += len(line) + 1
            citations.append(
                {
                    "memory_id": e.memory_id,
                    "project_id": e.project_id,
                    "memory_key": e.memory_key,
                    "category": e.category,
                    "title": e.title,
                    "version": e.version,
                    "relevance_score": h.relevance_score,
                    "overridden_projects": h.overridden_projects,
                }
            )

        return ProjectMemoryRecallResult(
            project_ids=clean_pids,
            query=query,
            hits=top_hits,
            per_project_counts=per_project_counts,
            conflicts_resolved=conflicts_resolved,
            context_block="\n".join(lines),
            citations=citations,
        )

    async def import_markdown_file(
        self,
        project_id: str,
        markdown_path: str | Path,
        *,
        default_category: ProjectMemoryCategory = "brand_guideline",
        author: str = "human_markdown",
    ) -> int:
        """Import bulleted rules from a human-maintained PROJECT.md / MEMORY.md into `project_id`."""
        pid = validate_project_id(project_id)
        md = Path(markdown_path).expanduser().resolve()
        if not md.is_file():
            raise FileNotFoundError(f"Markdown memory file not found: {md}")

        valid_cats = {"brand_guideline", "decision", "preference", "fact", "lesson", "asset_ref"}
        cur_cat: ProjectMemoryCategory = default_category
        imported = 0

        for raw_line in md.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith("## "):
                sec = line[3:].strip().lower()
                if sec in valid_cats:
                    cur_cat = sec  # type: ignore[assignment]
                continue
            if line.startswith("- ") or line.startswith("* "):
                body = line[2:].strip()
                if not body or body.startswith("**Active Entries**") or body.startswith("**Last Synced"):
                    continue
                mkey: Optional[str] = None
                m = re.search(r"`key=([A-Za-z0-9_.-]+)`", body)
                if m:
                    mkey = m.group(1)
                    body = body.replace(m.group(0), "").strip()
                # Strip auto-rendered metadata prefix if re-importing an exported MEMORY.md
                body = re.sub(r"^\[pmem_[^\]]+\]\s*", "", body).strip()
                if not body:
                    continue
                await self.upsert_memory(
                    project_ids=[pid],
                    content=body,
                    category=cur_cat,
                    memory_key=mkey,
                    source="markdown_import",
                    author=author,
                )
                imported += 1
        return imported
