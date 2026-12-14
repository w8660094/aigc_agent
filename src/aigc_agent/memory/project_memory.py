from __future__ import annotations

import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union
from uuid import uuid4

import aiosqlite
import yaml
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

_VALID_CATEGORIES: Set[str] = {
    "brand_guideline",
    "decision",
    "preference",
    "fact",
    "lesson",
    "asset_ref",
}
_SAFE_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", re.DOTALL)


def _slugify_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", (name or "").strip()).strip("._")


def _parse_frontmatter(raw_text: str) -> Tuple[Dict[str, Any], str]:
    """Parse optional YAML frontmatter + Markdown body from a plaintext entry file."""
    text = (raw_text or "").lstrip("\ufeff")
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text.strip()
    yaml_block, body = m.group(1), m.group(2)
    try:
        parsed = yaml.safe_load(yaml_block)
        meta = parsed if isinstance(parsed, dict) else {}
    except yaml.YAMLError:
        meta = {}
    return meta, body.strip()


def _entry_filename(entry: "ProjectMemoryEntry") -> str:
    if entry.memory_key:
        slug = _slugify_filename(entry.memory_key)
        if slug:
            return f"{slug}.md"
    return f"{entry.memory_id}.md"


def _render_entry_markdown(entry: "ProjectMemoryEntry") -> str:
    """Render a single ProjectMemoryEntry as a human-editable YAML-frontmatter Markdown file."""
    frontmatter: Dict[str, Any] = {
        "memory_id": entry.memory_id,
        "project_id": entry.project_id,
        "memory_key": entry.memory_key,
        "category": entry.category,
        "title": entry.title,
        "tags": list(entry.tags),
        "importance": entry.importance,
        "version": int(entry.version),
        "status": entry.status,
        "source": entry.source,
        "author": entry.author,
        "updated_at": entry.updated_at,
    }
    yaml_str = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False).strip()
    return f"---\n{yaml_str}\n---\n\n{entry.content.strip()}\n"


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


class ProjectMemoryConflict(ValueError):
    """A disk edit cannot be merged without losing one of the versions."""


def _read_markdown(path: Path) -> Optional[str]:
    return path.read_bytes().decode("utf-8") if path.exists() else None


def _replace_markdown(path: Path, text: Optional[str]) -> None:
    if text is None:
        path.unlink(missing_ok=True)
        return
    # Publish a whole file or leave the previous contents intact.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(text.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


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

                CREATE TABLE IF NOT EXISTS project_memory_publication (
                    slot INTEGER PRIMARY KEY, token TEXT NOT NULL
                );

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

    def _project_dir(self, project_id: str, create: bool = True) -> Optional[Path]:
        if self.export_root is None:
            return None
        pid = validate_project_id(project_id)
        pdir = (self.export_root / pid).resolve()
        if os.path.commonpath([str(self.export_root), str(pdir)]) != str(self.export_root) or pdir == self.export_root:
            raise ValueError(f"Unsafe project export directory for {project_id!r}")
        if create:
            pdir.mkdir(parents=True, exist_ok=True)
        return pdir

    def _export_path(self, project_id: str) -> Optional[Path]:
        pdir = self._project_dir(project_id, create=True)
        return (pdir / "MEMORY.md") if pdir is not None else None

    def _restore_export(self, changes: Dict[str, List[Optional[str]]]) -> None:
        assert self.export_root is not None
        for relative, (before, after) in reversed(list(changes.items())):
            path = (self.export_root / relative).resolve()
            if not path.is_relative_to(self.export_root) or path.suffix != ".md":
                raise ValueError("Invalid project memory export path")
            # Never undo an intervening human edit.
            if _read_markdown(path) == after:
                _replace_markdown(path, before)

    async def _begin_write(self, db: aiosqlite.Connection) -> None:
        await db.execute("BEGIN IMMEDIATE")
        if self.export_root is None:
            return
        # A killed writer may have published some files before SQLite rolled
        # back. Reconcile its undo journal before importing any disk edits.
        for journal in self.export_root.glob(".memory-*.undo"):
            if not re.fullmatch(r"\.memory-[0-9a-f]{32}\.undo", journal.name) or journal.is_symlink():
                continue
            async with db.execute("SELECT token FROM project_memory_publication WHERE slot=1") as cur:
                row = await cur.fetchone()
            if not row or row[0] != journal.name:
                self._restore_export(json.loads(journal.read_text(encoding="utf-8")))
            journal.unlink(missing_ok=True)

    async def _commit_exports(self, db: aiosqlite.Connection, projects: Sequence[str]) -> Dict[str, str]:
        paths: Dict[str, str] = {}
        planned: Dict[Path, Optional[str]] = {}
        for pid in projects:
            exported = await self._plan_project_markdown(db, pid, planned)
            if exported:
                paths[pid] = exported
        if not planned or self.export_root is None:
            await db.commit()
            return paths

        # Stage the complete batch before changing any visible file. A unique
        # journal and a token committed with the data distinguish crashes on
        # either side of COMMIT, including a cancelled commit await.
        changes: Dict[str, List[Optional[str]]] = {}
        for path, text in planned.items():
            if path.resolve() != path or path.suffix != ".md":
                raise ValueError("Invalid project memory export path")
            changes[str(path.relative_to(self.export_root))] = [_read_markdown(path), text]
        journal = self.export_root / f".memory-{uuid4().hex}.undo"
        await db.execute("INSERT OR REPLACE INTO project_memory_publication VALUES (1, ?)", (journal.name,))
        _replace_markdown(journal, json.dumps(changes, ensure_ascii=False))
        try:
            for path, text in planned.items():
                _replace_markdown(path, text)
        except BaseException:
            self._restore_export(changes)
            journal.unlink(missing_ok=True)
            raise
        await db.commit()
        journal.unlink(missing_ok=True)
        return paths

    async def _plan_project_markdown(
        self, db: aiosqlite.Connection, project_id: str, planned: Dict[Path, Optional[str]]
    ) -> Optional[str]:
        """Auto-render Claude-Code-style MEMORY.md index + per-entry YAML-frontmatter files in entries/."""
        pdir = self._project_dir(project_id, create=True)
        if pdir is None:
            return None
        md_path = pdir / "MEMORY.md"
        entries_dir = pdir / "entries"
        archived_dir = pdir / "archived"
        entries_dir.mkdir(parents=True, exist_ok=True)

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

        active_filenames: Dict[str, str] = {}
        used_names: Set[str] = set()
        for e in entries:
            fname = _entry_filename(e)
            if fname in used_names:
                stem = Path(fname).stem
                fname = f"{stem}__{e.memory_id}.md"
            used_names.add(fname)
            active_filenames[e.memory_id] = fname
            entry_file = entries_dir / fname
            rendered = _render_entry_markdown(e)
            if not entry_file.exists() or entry_file.read_text(encoding="utf-8") != rendered:
                planned[entry_file] = rendered

        # Move stale/archived .md files out of active entries/ into archived/
        for existing_file in sorted(entries_dir.glob("*.md")):
            if existing_file.name not in used_names:
                archived_dir.mkdir(parents=True, exist_ok=True)
                dest = archived_dir / existing_file.name
                if dest.exists():
                    dest = archived_dir / f"{existing_file.stem}__{uuid4().hex[:10]}.md"
                planned[dest] = existing_file.read_bytes().decode("utf-8")
                planned[existing_file] = None

        lines = [
            f"# Project Memory Index — `{project_id}`",
            "",
            f"- **Active Entries**: {len(entries)}",
            f"- **Entries Directory**: `entries/` (human-editable YAML-frontmatter `.md` files; edits auto-sync back on read)",
            f"- **Last Synced (UTC)**: {utc_now_iso()}",
            "",
        ]
        by_cat: Dict[str, List[ProjectMemoryEntry]] = {}
        for e in entries:
            by_cat.setdefault(e.category, []).append(e)
        for cat in sorted(by_cat.keys()):
            lines.append(f"## {cat}")
            for e in by_cat[cat]:
                fname = active_filenames[e.memory_id]
                key_tag = f" `key={e.memory_key}`" if e.memory_key else ""
                link_label = e.title or e.memory_key or e.memory_id
                link_part = f"[{link_label}](entries/{fname})"
                tags_part = f" _(tags: {', '.join(e.tags)})_" if e.tags else ""
                first_line = e.content.splitlines()[0].strip() if e.content else ""
                snippet = first_line if len(first_line) <= 180 else first_line[:177] + "..."
                lines.append(
                    f"- [{e.memory_id} | v{e.version} | imp={e.importance:.2f}]{key_tag} {link_part} — {snippet}{tags_part}"
                )
            lines.append("")
        planned[md_path] = "\n".join(lines).strip() + "\n"
        return str(md_path)

    async def _sync_project_from_disk_conn(
        self, db: aiosqlite.Connection, project_id: str
    ) -> Tuple[Dict[str, int], bool]:
        """Ingest human edits or newly dropped `.md` files under `<export_root>/<project_id>/entries/`."""
        stats = {"created": 0, "updated": 0, "archived": 0}
        pdir = self._project_dir(project_id, create=False)
        if pdir is None:
            return stats, False
        entries_dir = pdir / "entries"
        if not entries_dir.is_dir():
            return stats, False

        md_files = sorted(entries_dir.glob("*.md"))
        if not md_files:
            return stats, False

        async with db.execute(
            """
            SELECT memory_id, project_id, memory_key, category, title, content,
                   tags_json, importance, source, author, version, status,
                   metadata_json, created_at, updated_at
            FROM project_memories
            WHERE project_id = ?
            """,
            (project_id,),
        ) as cur:
            all_rows = [self._row_to_entry(r) for r in await cur.fetchall()]

        by_id: Dict[str, ProjectMemoryEntry] = {e.memory_id: e for e in all_rows}
        active_by_key: Dict[str, ProjectMemoryEntry] = {
            e.memory_key: e for e in all_rows if e.status == "active" and e.memory_key
        }

        dirty = False
        now = utc_now_iso()

        seen: Dict[str, str] = {}
        for md_file in md_files:
            try:
                raw_text = md_file.read_text(encoding="utf-8")
            except OSError:
                continue
            meta, body = _parse_frontmatter(raw_text)
            if not body:
                continue

            # Support plain human-dropped Markdown without frontmatter (extract `# Heading` as title)
            title = str(meta.get("title") or "").strip()
            content = body
            if not meta and not title and body.startswith("# "):
                parts = body.splitlines()
                if len(parts) >= 2 and "\n".join(parts[1:]).strip():
                    title = parts[0][2:].strip()
                    content = "\n".join(parts[1:]).strip()

            raw_cat = str(meta.get("category") or "fact").strip().lower()
            category: ProjectMemoryCategory = (
                raw_cat if raw_cat in _VALID_CATEGORIES else "fact"  # type: ignore[assignment]
            )
            raw_tags = meta.get("tags")
            if isinstance(raw_tags, list):
                tags = [str(t).strip() for t in raw_tags if str(t).strip()]
            elif isinstance(raw_tags, str):
                tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
            else:
                tags = []
            try:
                importance = max(0.0, min(1.0, float(meta.get("importance", 0.7))))
            except (TypeError, ValueError):
                importance = 0.7
            status_str = str(meta.get("status") or "active").strip().lower()
            m_id = str(meta.get("memory_id") or "").strip() or None
            m_key_raw = meta.get("memory_key")
            m_key = str(m_key_raw).strip() if m_key_raw is not None and str(m_key_raw).strip() else None
            if m_id is None and m_key is None:
                derived = _slugify_filename(md_file.stem)
                if derived:
                    m_key = derived
            author = str(meta.get("author") or "human_file_edit").strip() or "human_file_edit"

            existing: Optional[ProjectMemoryEntry] = None
            if m_id and m_id in by_id:
                existing = by_id[m_id]
            elif m_key and m_key in active_by_key:
                existing = active_by_key[m_key]

            # The in-memory row snapshot predates all imports in this batch.
            # Do not let two files both update the same version of a row.
            identity = existing.memory_id if existing else m_id
            if identity and identity in seen:
                raise ProjectMemoryConflict(
                    f"Project memory duplicate for {project_id}: {seen[identity]} and {md_file.name}"
                )
            if identity:
                seen[identity] = md_file.name

            if existing is not None:
                disk_version = meta.get("version")
                if existing.status == "active" and disk_version is not None and str(disk_version) != str(existing.version):
                    raise ProjectMemoryConflict(
                        f"Project memory version conflict for {project_id}/{md_file.name}: "
                        f"disk v{disk_version}, database v{existing.version}. Reconcile edits before syncing."
                    )
                if status_str == "archived":
                    if existing.status == "active":
                        await db.execute(
                            "UPDATE project_memories SET status='archived', updated_at=? WHERE memory_id=?",
                            (now, existing.memory_id),
                        )
                        await db.execute(
                            """
                            INSERT INTO project_memory_audit (audit_id, project_id, memory_id, action, actor, detail_json, created_at)
                            VALUES (?, ?, ?, 'human_disk_archive', ?, ?, ?)
                            """,
                            (
                                f"aud_{uuid4().hex[:10]}",
                                project_id,
                                existing.memory_id,
                                author,
                                json.dumps({"file": md_file.name}, ensure_ascii=False),
                                now,
                            ),
                        )
                        stats["archived"] += 1
                        dirty = True
                    continue

                if existing.status == "active":
                    changed = (
                        content != existing.content
                        or title != existing.title
                        or category != existing.category
                        or tags != existing.tags
                        or abs(importance - existing.importance) > 1e-6
                    )
                    if changed:
                        next_ver = existing.version + 1
                        await db.execute(
                            """
                            UPDATE project_memories
                            SET category=?, title=?, content=?, tags_json=?, importance=?,
                                source='human_disk_sync', author=?, version=?, updated_at=?
                            WHERE memory_id=?
                            """,
                            (
                                category,
                                title,
                                content,
                                json.dumps(tags, ensure_ascii=False),
                                importance,
                                author,
                                next_ver,
                                now,
                                existing.memory_id,
                            ),
                        )
                        await db.execute(
                            """
                            INSERT INTO project_memory_audit (audit_id, project_id, memory_id, action, actor, detail_json, created_at)
                            VALUES (?, ?, ?, 'human_disk_sync', ?, ?, ?)
                            """,
                            (
                                f"aud_{uuid4().hex[:10]}",
                                project_id,
                                existing.memory_id,
                                author,
                                json.dumps({"file": md_file.name, "version": next_ver}, ensure_ascii=False),
                                now,
                            ),
                        )
                        stats["updated"] += 1
                        dirty = True
            else:
                if status_str == "archived":
                    dirty = True
                    continue
                new_id = m_id if (m_id and m_id not in by_id) else f"pmem_{uuid4().hex[:12]}"
                new_entry = ProjectMemoryEntry(
                    memory_id=new_id,
                    project_id=project_id,
                    memory_key=m_key,
                    category=category,
                    title=title,
                    content=content,
                    tags=tags,
                    importance=importance,
                    source="human_disk_create",
                    author=author,
                    version=1,
                    status="active",
                    metadata={"disk_file": md_file.name},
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
                        new_entry.memory_id,
                        new_entry.project_id,
                        new_entry.memory_key,
                        new_entry.category,
                        new_entry.title,
                        new_entry.content,
                        json.dumps(new_entry.tags, ensure_ascii=False),
                        new_entry.importance,
                        new_entry.source,
                        new_entry.author,
                        new_entry.version,
                        new_entry.status,
                        json.dumps(new_entry.metadata, ensure_ascii=False),
                        new_entry.created_at,
                        new_entry.updated_at,
                    ),
                )
                await db.execute(
                    """
                    INSERT INTO project_memory_audit (audit_id, project_id, memory_id, action, actor, detail_json, created_at)
                    VALUES (?, ?, ?, 'human_disk_create', ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid4().hex[:10]}",
                        project_id,
                        new_entry.memory_id,
                        author,
                        json.dumps({"file": md_file.name, "memory_key": m_key}, ensure_ascii=False),
                        now,
                    ),
                )
                seen[new_entry.memory_id] = md_file.name
                by_id[new_entry.memory_id] = new_entry
                if new_entry.memory_key:
                    active_by_key[new_entry.memory_key] = new_entry
                stats["created"] += 1
                dirty = True

        # Callers publish Markdown only after all target projects have been checked.
        return stats, dirty

    async def sync_from_disk(
        self, project_ids: Optional[Sequence[str]] = None, *, _listing_conflicts: Optional[Dict[str, str]] = None
    ) -> Dict[str, int]:
        """Bidirectionally sync human edits / newly dropped `.md` files from `export_root` into SQLite."""
        totals = {"created": 0, "updated": 0, "archived": 0}
        if self.export_root is None or not self.export_root.exists():
            return totals
        await self.init_schema()

        target_pids: List[str] = []
        if project_ids is None:
            for child in sorted(self.export_root.iterdir()):
                if child.is_dir() and (child / "entries").is_dir():
                    try:
                        target_pids.append(validate_project_id(child.name))
                    except ValueError:
                        continue
        else:
            target_pids = list(dict.fromkeys(validate_project_id(p) for p in project_ids))

        if not target_pids:
            return totals

        async with aiosqlite.connect(self.db_path) as db:
            await self._begin_write(db)
            pending_exports = []
            for pid in target_pids:
                if _listing_conflicts is not None:
                    await db.execute("SAVEPOINT listing")
                try:
                    st, dirty = await self._sync_project_from_disk_conn(db, pid)
                except ProjectMemoryConflict as exc:
                    if _listing_conflicts is None:
                        raise
                    await db.execute("ROLLBACK TO listing")
                    _listing_conflicts[pid] = str(exc)
                    continue
                finally:
                    if _listing_conflicts is not None:
                        await db.execute("RELEASE listing")
                for k in totals:
                    totals[k] += st[k]
                if dirty:
                    pending_exports.append(pid)
            await self._commit_exports(db, pending_exports)
        return totals

    async def get_project_markdown_info(self, project_id: str) -> Dict[str, Any]:
        """Return synced active entries + plaintext `MEMORY.md` content and per-entry `.md` paths."""
        pid = validate_project_id(project_id)
        entries = await self.list_project_memories([pid], sync_disk_edits=True)
        pdir = self._project_dir(pid, create=False)
        md_path: Optional[Path] = (pdir / "MEMORY.md") if pdir is not None else None
        if md_path is not None and not md_path.exists() and entries:
            async with aiosqlite.connect(self.db_path) as db:
                await self._begin_write(db)
                await self._sync_project_from_disk_conn(db, pid)
                await self._commit_exports(db, [pid])
        md_text = md_path.read_text(encoding="utf-8") if (md_path and md_path.is_file()) else ""
        entry_files: Dict[str, str] = {}
        if pdir is not None:
            entries_dir = pdir / "entries"
            used_names: Set[str] = set()
            for e in entries:
                fname = _entry_filename(e)
                if fname in used_names:
                    fname = f"{Path(fname).stem}__{e.memory_id}.md"
                used_names.add(fname)
                fp = entries_dir / fname
                if fp.is_file():
                    entry_files[e.memory_id] = str(fp)
        return {
            "project_id": pid,
            "memory_md_path": str(md_path) if md_path else None,
            "memory_md_content": md_text,
            "entries_dir": str(pdir / "entries") if pdir else None,
            "entry_files": entry_files,
            "entries": [e.model_dump() for e in entries],
        }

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
        async with aiosqlite.connect(self.db_path) as db:
            await self._begin_write(db)
            for pid in clean_pids:
                # Preserve any un-synced human edits/new files on disk before mutating
                await self._sync_project_from_disk_conn(db, pid)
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
                    effective_title = clean_title or prev.title
                    changed = (
                        prev.content != clean_content or prev.title != effective_title
                        or prev.category != category or prev.tags != merged_tags
                        or prev.importance != clean_imp
                    )
                    next_ver = prev.version + 1 if changed else prev.version
                    entry = prev.model_copy(
                        update={
                            "category": category,
                            "title": effective_title,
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

            exported_paths = await self._commit_exports(db, clean_pids)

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
            await self._begin_write(db)
            _, dirty = await self._sync_project_from_disk_conn(db, pid)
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
            await self._commit_exports(db, [pid] if affected > 0 or dirty else [])
        return affected

    async def list_projects(self, *, sync_disk_edits: bool = True) -> List[Dict[str, Any]]:
        """List all projects with active memory counts and last update timestamps."""
        await self.init_schema()
        conflicts: Dict[str, str] = {}
        if sync_disk_edits and self.export_root is not None:
            await self.sync_from_disk(_listing_conflicts=conflicts)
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
                    pdir = self._project_dir(pid, create=False)
                    out.append(
                        {
                            "project_id": pid,
                            "active_memories": int(cnt),
                            "sync_conflict": conflicts.pop(pid, None),
                            "last_updated": last_upd,
                            "memory_md_path": str(pdir / "MEMORY.md") if pdir is not None else None,
                        }
                    )
        # A project with only conflicting new files may have no committed rows.
        for pid, reason in conflicts.items():
            out.append({"project_id": pid, "active_memories": 0, "last_updated": None,
                        "sync_conflict": reason, "memory_md_path": None})
        return out

    async def list_project_memories(
        self,
        project_ids: Union[str, Sequence[str]],
        *,
        categories: Optional[Sequence[ProjectMemoryCategory]] = None,
        include_archived: bool = False,
        sync_disk_edits: bool = True,
    ) -> List[ProjectMemoryEntry]:
        """List raw memory entries across 1..N projects."""
        await self.init_schema()
        raw_list = [project_ids] if isinstance(project_ids, str) else list(project_ids)
        clean_pids = list(dict.fromkeys(validate_project_id(p) for p in raw_list))
        if not clean_pids:
            return []
        if sync_disk_edits and self.export_root is not None:
            await self.sync_from_disk(clean_pids)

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
        sync_disk_edits: bool = True,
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

        entries = await self.list_project_memories(
            clean_pids,
            categories=categories,
            include_archived=False,
            sync_disk_edits=sync_disk_edits,
        )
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
                if (
                    not body
                    or body.startswith("**Active Entries**")
                    or body.startswith("**Entries Directory**")
                    or body.startswith("**Last Synced")
                ):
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
