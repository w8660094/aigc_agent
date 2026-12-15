from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

import aiosqlite
import yaml
from pydantic import BaseModel, Field

from ..schemas import utc_now_iso
from .skill_engine import SkillRegistry, _parse_frontmatter


class SkillEvolutionProposal(BaseModel):
    proposal_id: str = Field(default_factory=lambda: f"prop_{uuid4().hex[:10]}")
    skill_name: str
    pattern_key: str
    sample_count: int
    sku_keys: List[str] = Field(default_factory=list)
    proposed_rule: str
    proposed_banned_terms: List[str] = Field(default_factory=list)
    unified_diff: str
    new_version: str
    status: Literal["pending", "approved", "rejected"] = "pending"
    created_at: str = Field(default_factory=utc_now_iso)
    reviewed_at: Optional[str] = None


def _bump_patch_version(version: str) -> str:
    parts = [p for p in str(version).strip().split(".") if p.isdigit()]
    if len(parts) == 3:
        return f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"
    return "1.0.1"


def _synthesize_updated_skill_markdown(
    raw_markdown: str,
    proposed_rule: str,
    proposed_banned_terms: List[str],
    crutch_id: str = "",
    introduced_for_model: str = "default",
) -> tuple[str, str]:
    """Deterministically apply a candidate rule + banned terms + version bump + prunable crutch tag to SKILL.md."""
    meta, body = _parse_frontmatter(raw_markdown)
    old_ver = str(meta.get("version") or "1.0.0")
    new_ver = _bump_patch_version(old_ver)
    meta["version"] = new_ver

    ext = meta.setdefault("extended", {})
    existing_banned: List[str] = list(ext.get("category_banned_ko_terms") or [])
    for term in proposed_banned_terms:
        if term and term not in existing_banned:
            existing_banned.append(term)
    if existing_banned:
        ext["category_banned_ko_terms"] = existing_banned

    tag = f" <!-- crutch:id={crutch_id} model={introduced_for_model} -->" if crutch_id else ""
    rule_line = f"- [自进化规则 v{new_ver}] {proposed_rule}{tag}"
    if "## 决策规则" in body:
        idx = body.index("## 决策规则")
        next_sec = body.find("\n## ", idx + 4)
        if next_sec == -1:
            new_body = body.rstrip() + f"\n{rule_line}\n"
        else:
            new_body = body[:next_sec].rstrip() + f"\n{rule_line}\n" + body[next_sec:]
    else:
        new_body = body.rstrip() + f"\n\n## 决策规则\n{rule_line}\n"

    frontmatter_str = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip()
    updated = f"---\n{frontmatter_str}\n---\n\n{new_body.strip()}\n"
    return updated, new_ver


class SkillSelfEvolver:
    """L4 Offline Skill Self-Evolver (replicates Lovart Arti 2.0 `self_evolve` with `sample_count >= 3`).

    Workflow:
    1. Scans `skill_evolve_signals` (populated by Critic rejections & Review Console human edits).
    2. Clusters recurring patterns where `COUNT(DISTINCT sku_key) >= min_samples` (default 3).
    3. Synthesizes a clean unified diff proposal into `skill_evolution_proposals` (`pending`).
    4. Supports explicit Approve & Publish (writes bumped SKILL.md + archives backup) or Reject.
    """

    def __init__(self, db_path: str | Path, skill_registry: SkillRegistry) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.skills = skill_registry

    async def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(
                """
                CREATE TABLE IF NOT EXISTS skill_evolve_signals (
                    signal_id    TEXT PRIMARY KEY,
                    skill_name   TEXT NOT NULL,
                    pattern_key  TEXT NOT NULL,
                    description  TEXT NOT NULL,
                    sku_key      TEXT NOT NULL,
                    created_at   TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS skill_evolution_proposals (
                    proposal_id           TEXT PRIMARY KEY,
                    skill_name            TEXT NOT NULL,
                    pattern_key           TEXT NOT NULL,
                    sample_count          INT NOT NULL,
                    sku_keys_json         TEXT NOT NULL,
                    proposed_rule         TEXT NOT NULL,
                    proposed_banned_json  TEXT NOT NULL,
                    unified_diff          TEXT NOT NULL,
                    new_version           TEXT NOT NULL,
                    status                TEXT NOT NULL DEFAULT 'pending',
                    created_at            TEXT NOT NULL,
                    reviewed_at           TEXT
                );
                """
            )
            await db.commit()

    async def scan_and_propose(self, min_samples: int = 3) -> List[SkillEvolutionProposal]:
        await self.init_schema()
        created: List[SkillEvolutionProposal] = []

        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                """
                SELECT skill_name, pattern_key, COUNT(DISTINCT sku_key) as cnt,
                       GROUP_CONCAT(DISTINCT sku_key) as skus,
                       GROUP_CONCAT(description, ' || ') as descs
                FROM skill_evolve_signals
                GROUP BY skill_name, pattern_key
                HAVING cnt >= ?
                """,
                (min_samples,),
            ) as cur:
                rows = await cur.fetchall()

            for skill_name, pattern_key, cnt, skus_csv, descs in rows:
                # Skip if a pending or approved proposal already exists for this exact pattern
                async with db.execute(
                    """
                    SELECT proposal_id FROM skill_evolution_proposals
                    WHERE skill_name=? AND pattern_key=? AND status IN ('pending', 'approved')
                    """,
                    (skill_name, pattern_key),
                ) as c2:
                    if await c2.fetchone():
                        continue

                try:
                    skill = self.skills.get(skill_name)
                except KeyError:
                    continue

                raw_md = Path(skill.source_path).read_text(encoding="utf-8")
                sku_list = [s for s in (skus_csv or "").split(",") if s]
                sample_desc = (descs or "").split(" || ")[0].strip()

                proposed_rule = (
                    f"高频修正模式 `{pattern_key}`（已在 {cnt} 个独立 SKU 复现）："
                    f"严格避免以下问题——{sample_desc}"
                )
                banned_terms: List[str] = []
                if pattern_key.startswith("HUMAN_BANNED_TERM:"):
                    term = pattern_key.split(":", 1)[1].strip()
                    if term:
                        banned_terms.append(term)

                updated_md, new_ver = _synthesize_updated_skill_markdown(
                    raw_md, proposed_rule, banned_terms, crutch_id=pattern_key
                )
                diff_str = "".join(
                    difflib.unified_diff(
                        raw_md.splitlines(keepends=True),
                        updated_md.splitlines(keepends=True),
                        fromfile=f"{skill_name}/SKILL.md (v{skill.version})",
                        tofile=f"{skill_name}/SKILL.md (v{new_ver})",
                    )
                )
                prop = SkillEvolutionProposal(
                    skill_name=skill_name,
                    pattern_key=pattern_key,
                    sample_count=int(cnt),
                    sku_keys=sku_list,
                    proposed_rule=proposed_rule,
                    proposed_banned_terms=banned_terms,
                    unified_diff=diff_str,
                    new_version=new_ver,
                )
                await db.execute(
                    """
                    INSERT INTO skill_evolution_proposals
                    (proposal_id, skill_name, pattern_key, sample_count, sku_keys_json,
                     proposed_rule, proposed_banned_json, unified_diff, new_version, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        prop.proposal_id,
                        prop.skill_name,
                        prop.pattern_key,
                        prop.sample_count,
                        json.dumps(prop.sku_keys, ensure_ascii=False),
                        prop.proposed_rule,
                        json.dumps(prop.proposed_banned_terms, ensure_ascii=False),
                        prop.unified_diff,
                        prop.new_version,
                        prop.status,
                        prop.created_at,
                    ),
                )
                created.append(prop)
            await db.commit()
        return created

    async def list_proposals(self, status: Optional[str] = None) -> List[SkillEvolutionProposal]:
        await self.init_schema()
        out: List[SkillEvolutionProposal] = []
        async with aiosqlite.connect(self.db_path) as db:
            q = (
                "SELECT proposal_id, skill_name, pattern_key, sample_count, sku_keys_json, "
                "proposed_rule, proposed_banned_json, unified_diff, new_version, status, created_at, reviewed_at "
                "FROM skill_evolution_proposals"
            )
            params: List[Any] = []
            if status:
                q += " WHERE status=?"
                params.append(status)
            q += " ORDER BY created_at DESC"
            async with db.execute(q, params) as cur:
                for r in await cur.fetchall():
                    out.append(
                        SkillEvolutionProposal(
                            proposal_id=r[0],
                            skill_name=r[1],
                            pattern_key=r[2],
                            sample_count=r[3],
                            sku_keys=json.loads(r[4]),
                            proposed_rule=r[5],
                            proposed_banned_terms=json.loads(r[6]),
                            unified_diff=r[7],
                            new_version=r[8],
                            status=r[9],
                            created_at=r[10],
                            reviewed_at=r[11],
                        )
                    )
        return out

    async def approve_proposal(self, proposal_id: str) -> SkillEvolutionProposal:
        """Apply approved diff to SKILL.md, archive previous version backup, and reload registry."""
        await self.init_schema()
        props = [p for p in await self.list_proposals() if p.proposal_id == proposal_id]
        if not props:
            raise KeyError(f"Proposal not found: {proposal_id}")
        prop = props[0]
        if prop.status != "pending":
            raise ValueError(f"Proposal {proposal_id} is already '{prop.status}'")

        skill = self.skills.get(prop.skill_name)
        skill_path = Path(skill.source_path)
        raw_md = skill_path.read_text(encoding="utf-8")

        # Archive backup before mutating SKILL.md
        backup_dir = skill_path.parent / ".history"
        backup_dir.mkdir(exist_ok=True)
        (backup_dir / f"SKILL.v{skill.version}.md").write_text(raw_md, encoding="utf-8")

        updated_md, new_ver = _synthesize_updated_skill_markdown(
            raw_md,
            prop.proposed_rule,
            prop.proposed_banned_terms,
            crutch_id=prop.pattern_key,
        )
        skill_path.write_text(updated_md, encoding="utf-8")
        self.skills.reload()

        now = utc_now_iso()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE skill_evolution_proposals SET status='approved', new_version=?, reviewed_at=? WHERE proposal_id=?",
                (new_ver, now, proposal_id),
            )
            await db.commit()
        prop.status = "approved"
        prop.new_version = new_ver
        prop.reviewed_at = now
        return prop

    async def reject_proposal(self, proposal_id: str) -> SkillEvolutionProposal:
        await self.init_schema()
        props = [p for p in await self.list_proposals() if p.proposal_id == proposal_id]
        if not props:
            raise KeyError(f"Proposal not found: {proposal_id}")
        prop = props[0]
        if prop.status != "pending":
            raise ValueError(f"Proposal {proposal_id} is already '{prop.status}'")
        now = utc_now_iso()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE skill_evolution_proposals SET status='rejected', reviewed_at=? WHERE proposal_id=?",
                (now, proposal_id),
            )
            await db.commit()
        prop.status = "rejected"
        prop.reviewed_at = now
        return prop

    def prune_obsolete_crutch(self, skill_name: str, crutch_id: str) -> Dict[str, Any]:
        """Subtractive RSI (Freehand Bitter Lesson): remove a tagged obsolete crutch line from SKILL.md."""
        skill = self.skills.get(skill_name)
        skill_path = Path(skill.source_path)
        raw_md = skill_path.read_text(encoding="utf-8")
        marker_re = re.compile(rf"crutch:id={re.escape(crutch_id)}(?:\s|-->|$)")
        lines = raw_md.splitlines()
        kept = [ln for ln in lines if not marker_re.search(ln)]
        removed_count = len(lines) - len(kept)
        if removed_count == 0:
            return {"skill_name": skill_name, "crutch_id": crutch_id, "removed": 0, "new_version": skill.version}

        backup_dir = skill_path.parent / ".history"
        backup_dir.mkdir(exist_ok=True)
        (backup_dir / f"SKILL.v{skill.version}.before_prune.md").write_text(raw_md, encoding="utf-8")

        meta, body = _parse_frontmatter("\n".join(kept))
        new_ver = _bump_patch_version(str(meta.get("version") or "1.0.0"))
        meta["version"] = new_ver
        frontmatter_str = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip()
        updated = f"---\n{frontmatter_str}\n---\n\n{body.strip()}\n"
        skill_path.write_text(updated, encoding="utf-8")
        self.skills.reload()
        return {
            "skill_name": skill_name,
            "crutch_id": crutch_id,
            "removed": removed_count,
            "new_version": new_ver,
        }
